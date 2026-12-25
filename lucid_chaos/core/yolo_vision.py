"""
Pure-ONNX YOLO11n Vision Engine for LucidChaos (Zero Torch/Ultralytics Runtime Dependency).

Provides two cached, thread-safe inference pipelines on 16:9 viewport crops:
1. predict_scene(img_bgr) -> YoloScenePred (YOLO11n-cls scene classification)
2. detect_ui(img_bgr)     -> List[YoloBox]  (YOLO11n-det 640x640 UI element box detector)

P0-1 内容指纹缓存（2026/12/19）：
旧键 = id(img)+3 个采样点。每帧新截图都是新数组 → id 必变，缓存从未命中，
而且三点采样还可能让"仅局部变化"的两帧撞键返回旧结果。现在缓存键 = 整帧像素的
blake2b 指纹 + 形状 + (检测的)阈值；同内容的新数组直接复用**结果**（概率/框），
不重复跑 onnxruntime。打分、文字锁定、路由、防抖、动作仍由调用方每帧照常执行。
指纹只用于缓存（不改变识别语义），失败时退化为旧的保守键（只会少命中，不会错命中）。
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("YoloVision")

#: 每类结果缓存保留的最近帧数（同画面 cls+det 可能各被多个调用点以不同阈值请求）
_CACHE_SIZE = 8


@dataclass
class YoloScenePred:
    scene_name: str
    prob: float
    top3: List[Tuple[str, float]]
    latency_ms: float


@dataclass
class YoloBox:
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    cls_name: str
    conf: float


def _resolve_weights_dir() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "lucid_chaos" / "vision" / "weights"
        if cand.exists():
            return cand
    return Path(__file__).resolve().parent.parent / "vision" / "weights"


def _frame_key(img: np.ndarray) -> tuple:
    h, w = img.shape[:2]
    return (
        id(img),
        h,
        w,
        img[0, 0].tobytes(),
        img[h // 2, w // 2].tobytes(),
        img[h // 4, (w * 3) // 4].tobytes(),
    )


def _content_key(img: np.ndarray) -> tuple:
    """整帧内容指纹：1280x720 BGR 实测约 3~4ms（单次推理 35~50ms 的 1/10）。

    使用整幅像素（而不是三点采样）保证"内容相同才命中"：画面任何区域变化都会换键，
    不会把上一帧的 YOLO 结果错用到新画面上；两个内容相同的新数组则命中同一结果。
    """
    try:
        arr = img if img.flags.c_contiguous else np.ascontiguousarray(img)
        digest = hashlib.blake2b(arr, digest_size=16).digest()
        return ("fp", int(img.shape[0]), int(img.shape[1]), getattr(img.dtype, "str", "?"), digest)
    except Exception:  # noqa: BLE001
        return ("legacy",) + _frame_key(img)


def _perf_yolo(kind: str, t0: float, hit: bool) -> None:
    """耗时埋点：真实推理/结果命中都经这里；埋点失败绝不影响识别。"""
    try:
        from . import perf_tracker as _perf
        _perf.record_yolo(kind, (time.perf_counter() - t0) * 1000.0, bool(hit))
    except Exception:  # noqa: BLE001
        pass


def _clone_boxes(boxes: List[YoloBox]) -> List[YoloBox]:
    """返回独立的 YoloBox 副本：缓存命中与冷推理拿到的对象互不共享。

    这样调用方即使原地修改返回框的属性（如把它当可变对象调整坐标），也不会污染缓存里
    的结果或影响其它调用点；命中路径因此付出 µs 级复制，远小于一次 35~50ms 的推理。
    """
    return [YoloBox(x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, cx=b.cx, cy=b.cy, cls_name=b.cls_name, conf=b.conf) for b in boxes]


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> List[int]:
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= iou_thres)[0]
        order = order[inds + 1]
    return keep


class YoloVisionEngine:
    def __init__(self, weights_dir: Optional[Path] = None):
        self.weights_dir = Path(weights_dir) if weights_dir else _resolve_weights_dir()
        self._lock = threading.Lock()
        self._cls_sess = None
        self._cls_in: str = ""
        self._cls_meta: Dict = {}
        self._det_sess = None
        self._det_in: str = ""
        self._det_meta: Dict = {}
        self._loaded = False
        self._cls_cache: "OrderedDict[tuple, Optional[YoloScenePred]]" = OrderedDict()
        self._det_cache: "OrderedDict[tuple, List[YoloBox]]" = OrderedDict()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            try:
                import onnxruntime as ort
            except Exception as e:
                logger.warning(f"onnxruntime unavailable, YoloVisionEngine disabled: {e}")
                return

            avail = set(ort.get_available_providers())
            use_dml = "DmlExecutionProvider" in avail
            if use_dml:
                providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]

            def _make_opts(dml: bool):
                o = ort.SessionOptions()
                o.log_severity_level = 3
                o.intra_op_num_threads = 2
                o.inter_op_num_threads = 1
                if dml:
                    o.enable_mem_pattern = False
                    o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                return o

            def _open_session(model_path: Path):
                if use_dml:
                    try:
                        return ort.InferenceSession(
                            str(model_path), sess_options=_make_opts(True), providers=providers
                        )
                    except Exception as _e:
                        logger.warning(f"DML load failed for {model_path.name}, falling back to CPU: {_e}")
                return ort.InferenceSession(
                    str(model_path), sess_options=_make_opts(False), providers=["CPUExecutionProvider"]
                )

            cls_onnx = self.weights_dir / "scene_cls_yolo11n.onnx"
            cls_meta = self.weights_dir / "scene_cls_meta.json"
            if cls_onnx.exists() and cls_meta.exists():
                try:
                    self._cls_meta = json.loads(cls_meta.read_text(encoding="utf-8"))
                    self._cls_sess = _open_session(cls_onnx)
                    self._cls_in = self._cls_sess.get_inputs()[0].name
                    logger.info(
                        f"Loaded YOLO11n-cls ({len(self._cls_meta.get('classes', []))} classes, "
                        f"val_top1={self._cls_meta.get('val_top1')}, provider={self._cls_sess.get_providers()[0]})"
                    )
                except Exception as e:
                    logger.warning(f"Failed loading YOLO11n-cls: {e}")
                    self._cls_sess = None

            det_onnx = self.weights_dir / "ui_det_yolo11n.onnx"
            det_meta = self.weights_dir / "ui_det_meta.json"
            if det_onnx.exists() and det_meta.exists():
                try:
                    self._det_meta = json.loads(det_meta.read_text(encoding="utf-8"))
                    self._det_sess = _open_session(det_onnx)
                    self._det_in = self._det_sess.get_inputs()[0].name
                    logger.info(
                        f"Loaded YOLO11n-det ({len(self._det_meta.get('classes', []))} UI classes, "
                        f"mAP50={self._det_meta.get('map50')}, provider={self._det_sess.get_providers()[0]})"
                    )
                except Exception as e:
                    logger.warning(f"Failed loading YOLO11n-det: {e}")
                    self._det_sess = None

    @property
    def is_cls_ready(self) -> bool:
        self._ensure_loaded()
        return self._cls_sess is not None and bool(self._cls_meta.get("classes"))

    @property
    def is_det_ready(self) -> bool:
        self._ensure_loaded()
        return self._det_sess is not None and bool(self._det_meta.get("classes"))

    def predict_scene(self, img_bgr: np.ndarray) -> Optional[YoloScenePred]:
        if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
            return None
        if not self.is_cls_ready:
            return None

        t0 = time.perf_counter()
        key = _content_key(img_bgr)
        with self._lock:
            if key in self._cls_cache:
                self._cls_cache.move_to_end(key)
                _perf_yolo("cls", t0, True)
                return self._cls_cache[key]

        imgsz = int(self._cls_meta.get("imgsz", 256))
        mode = self._cls_meta.get("preprocess", "rect")
        h, w = img_bgr.shape[:2]
        if mode == "rect":
            in_w = int(self._cls_meta.get("input_w", imgsz))
            in_h = int(self._cls_meta.get("input_h", imgsz))
            crop = cv2.resize(img_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
        elif mode == "letterbox":
            r = min(imgsz / max(1, h), imgsz / max(1, w))
            nw, nh = int(round(w * r)), int(round(h * r))
            resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
            top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
            left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
            crop = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        elif mode == "center_crop":
            scale = imgsz / max(1, min(h, w))
            nw, nh = max(imgsz, int(round(w * scale))), max(imgsz, int(round(h * scale)))
            resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x0 = max(0, (nw - imgsz) // 2)
            y0 = max(0, (nh - imgsz) // 2)
            crop = resized[y0:y0 + imgsz, x0:x0 + imgsz]
        else:
            crop = cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]

        raw = self._cls_sess.run(None, {self._cls_in: inp})[0][0].astype(np.float32)
        s = float(np.sum(raw))
        if not (0.95 <= s <= 1.05) or np.min(raw) < 0.0:
            e = np.exp(raw - np.max(raw))
            probs = e / np.maximum(1e-9, np.sum(e))
        else:
            probs = raw

        classes = self._cls_meta["classes"]
        order = np.argsort(probs)[::-1]
        top3 = [(classes[int(i)], float(probs[int(i)])) for i in order[:3]]
        pred = YoloScenePred(
            scene_name=top3[0][0],
            prob=top3[0][1],
            top3=top3,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        with self._lock:
            self._cls_cache[key] = pred
            while len(self._cls_cache) > _CACHE_SIZE:
                self._cls_cache.popitem(last=False)
        _perf_yolo("cls", t0, False)
        return pred

    def detect_ui(
        self,
        img_bgr: np.ndarray,
        conf_thres: float = 0.35,
        iou_thres: float = 0.45,
    ) -> List[YoloBox]:
        if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
            return []
        if not self.is_det_ready:
            return []

        t0 = time.perf_counter()
        key = (_content_key(img_bgr), round(float(conf_thres), 3), round(float(iou_thres), 3))
        with self._lock:
            if key in self._det_cache:
                self._det_cache.move_to_end(key)
                _perf_yolo("det", t0, True)
                return _clone_boxes(self._det_cache[key])

        try:
            imgsz = int(self._det_meta.get("imgsz", 640))
            h, w = img_bgr.shape[:2]
            r = min(imgsz / max(1, h), imgsz / max(1, w))
            nw, nh = int(round(w * r)), int(round(h * r))
            resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
            dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
            top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
            left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
            canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = np.transpose(rgb, (2, 0, 1))[None, ...]

            out = self._det_sess.run(None, {self._det_in: inp})[0]
            if out.ndim == 3:
                out = out[0]
            classes = self._det_meta["classes"]
            nc = len(classes)
            if out.shape[0] == 4 + nc and out.shape[1] != 4 + nc:
                out = out.T  # -> [N, 4 + nc]

            cls_scores = out[:, 4:]
            cls_ids = np.argmax(cls_scores, axis=1)
            confs = cls_scores[np.arange(len(out)), cls_ids]
            mask = confs >= conf_thres
            if not np.any(mask):
                with self._lock:
                    self._det_cache[key] = []
                    while len(self._det_cache) > _CACHE_SIZE:
                        self._det_cache.popitem(last=False)
                return []

            filt = out[mask]
            f_cls = cls_ids[mask]
            f_conf = confs[mask]

            cx, cy, bw, bh = filt[:, 0], filt[:, 1], filt[:, 2], filt[:, 3]
            x1 = (cx - bw * 0.5 - left) / max(1e-6, r) / max(1, w)
            y1 = (cy - bh * 0.5 - top) / max(1e-6, r) / max(1, h)
            x2 = (cx + bw * 0.5 - left) / max(1e-6, r) / max(1, w)
            y2 = (cy + bh * 0.5 - top) / max(1e-6, r) / max(1, h)
            xyxy = np.stack([
                np.clip(x1, 0.0, 1.0),
                np.clip(y1, 0.0, 1.0),
                np.clip(x2, 0.0, 1.0),
                np.clip(y2, 0.0, 1.0),
            ], axis=1)

            results: List[YoloBox] = []
            for cid in np.unique(f_cls):
                idxs = np.where(f_cls == cid)[0]
                kept = _nms_xyxy(xyxy[idxs], f_conf[idxs], iou_thres)
                for k in kept:
                    b = xyxy[idxs[k]]
                    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                    results.append(YoloBox(
                        x1=bx1,
                        y1=by1,
                        x2=bx2,
                        y2=by2,
                        cx=(bx1 + bx2) * 0.5,
                        cy=(by1 + by2) * 0.5,
                        cls_name=classes[int(cid)],
                        conf=float(f_conf[idxs[k]]),
                    ))
            results.sort(key=lambda b: b.conf, reverse=True)

            with self._lock:
                self._det_cache[key] = results
                while len(self._det_cache) > _CACHE_SIZE:
                    self._det_cache.popitem(last=False)
            return _clone_boxes(results)
        finally:
            # 真实推理（含无框/异常路径）记 miss；异常照常向上抛，不改变调用方行为
            _perf_yolo("det", t0, False)


YOLO_VISION = YoloVisionEngine()
