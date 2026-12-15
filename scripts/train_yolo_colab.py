"""
Colab GPU (T4) training script for LucidChaos lightweight vision models:
1. YOLO11n-cls -> scene_cls_yolo11n.onnx + scene_cls_meta.json
2. YOLO11n-det -> ui_det_yolo11n.onnx   + ui_det_meta.json
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np


def ensure_packages():
    pkgs = ["ultralytics", "onnx", "onnxruntime"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def preprocess_cls_bgr(img_bgr: np.ndarray, imgsz: int, mode: str) -> np.ndarray:
    """
    Reproduce exact cls preprocessing in pure NumPy/OpenCV:
      - 'stretch': direct cv2.resize(img, (imgsz, imgsz))
      - 'center_crop': resize shortest side to imgsz, then center-crop (imgsz, imgsz)
    RGB, float32 / 255.0, NCHW (zero ImageNet mean/std for Ultralytics YOLOv8/11 cls!).
    """
    h, w = img_bgr.shape[:2]
    if mode == "center_crop":
        scale = imgsz / min(h, w)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = max(0, (nw - imgsz) // 2)
        y0 = max(0, (nh - imgsz) // 2)
        crop = resized[y0:y0 + imgsz, x0:x0 + imgsz]
    else:
        crop = cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None, ...]


def letterbox_bgr(img_bgr: np.ndarray, imgsz: int = 640):
    h, w = img_bgr.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (imgsz - nw) / 2.0, (imgsz - nh) / 2.0
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None, ...]


def main():
    t0 = time.time()
    ensure_packages()

    import onnxruntime as ort
    from ultralytics import YOLO

    content = Path("/content")
    ds_cls = content / "ds_cls"
    ds_det = content / "ds_det"
    export_dir = content / "export"
    for d in (ds_cls, ds_det, export_dir):
        if d.exists():
            shutil.rmtree(d)
    export_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(content / "yolo_scene_cls.zip", "r") as zf:
        zf.extractall(ds_cls)
    with zipfile.ZipFile(content / "yolo_ui_det.zip", "r") as zf:
        zf.extractall(ds_det)

    # Fix data.yaml path cleanly
    yaml_path = ds_det / "data.yaml"
    yaml_txt = yaml_path.read_text(encoding="utf-8")
    yaml_lines = []
    for line in yaml_txt.splitlines():
        if line.startswith("path:"):
            yaml_lines.append(f"path: {ds_det.as_posix()}")
        else:
            yaml_lines.append(line)
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # ---------------------------------------------------------
    # 1. Train YOLO11n-cls (Scene Classifier)
    # ---------------------------------------------------------
    print("=== [1/2] Training YOLO11n-cls ===")
    cls_model = YOLO("yolo11n-cls.pt")
    cls_res = cls_model.train(
        data=str(ds_cls),
        epochs=55,
        imgsz=256,
        batch=32,
        fliplr=0.0,
        flipud=0.0,
        hsv_h=0.03,
        hsv_s=0.40,
        hsv_v=0.35,
        translate=0.06,
        scale=0.12,
        erasing=0.10,
        patience=16,
        project="/content/runs",
        name="scene_cls",
        exist_ok=True,
        verbose=False,
    )
    best_cls_pt = Path("/content/runs/scene_cls/weights/best.pt")
    best_cls = YOLO(str(best_cls_pt))
    onnx_cls_tmp = Path(best_cls.export(format="onnx", imgsz=256, opset=12))
    onnx_cls_out = export_dir / "scene_cls_yolo11n.onnx"
    shutil.copy2(onnx_cls_tmp, onnx_cls_out)

    # Evaluate ONNX vs PyTorch on all val images to lock down exact preprocess
    class_names = [best_cls.names[i] for i in sorted(best_cls.names.keys())]
    sess_cls = ort.InferenceSession(str(onnx_cls_out), providers=["CPUExecutionProvider"])
    in_name = sess_cls.get_inputs()[0].name

    val_dir = ds_cls / "val"
    val_imgs = sorted(val_dir.rglob("*.jpg"))
    best_mode = "center_crop"
    best_acc = -1.0
    best_match = -1.0

    # Sample PyTorch predictions to compare preprocess parity
    pt_preds = []
    for p in val_imgs[:32]:
        r = best_cls.predict(str(p), imgsz=256, verbose=False)[0]
        pt_preds.append(int(r.probs.top1))

    for mode in ("center_crop", "stretch"):
        correct = 0
        agree = 0
        for idx, p in enumerate(val_imgs):
            gt = p.parent.name
            img = cv2.imread(str(p))
            inp = preprocess_cls_bgr(img, 256, mode)
            probs = sess_cls.run(None, {in_name: inp})[0][0]
            pred_id = int(np.argmax(probs))
            if class_names[pred_id] == gt:
                correct += 1
            if idx < len(pt_preds) and pred_id == pt_preds[idx]:
                agree += 1
        acc = correct / max(1, len(val_imgs))
        agr = agree / max(1, len(pt_preds))
        print(f"CLS ONNX eval mode={mode}: val_top1={acc:.4f} ({correct}/{len(val_imgs)}), pt_agree={agr:.4f}")
        if (acc, agr) > (best_acc, best_match):
            best_acc, best_match, best_mode = acc, agr, mode

    cls_meta = {
        "model": "yolo11n-cls",
        "imgsz": 256,
        "preprocess": best_mode,
        "classes": class_names,
        "val_top1": round(float(best_acc), 4),
        "pt_agree": round(float(best_match), 4),
        "num_train": len(list((ds_cls / "train").rglob("*.jpg"))),
        "num_val": len(val_imgs),
        "size_bytes": onnx_cls_out.stat().st_size,
    }
    (export_dir / "scene_cls_meta.json").write_text(json.dumps(cls_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", onnx_cls_out, cls_meta)

    # ---------------------------------------------------------
    # 2. Train YOLO11n-det (UI Element & Box Detector)
    # ---------------------------------------------------------
    print("=== [2/2] Training YOLO11n-det ===")
    det_model = YOLO("yolo11n.pt")
    det_res = det_model.train(
        data=str(yaml_path),
        epochs=70,
        imgsz=640,
        batch=16,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.45,
        hsv_h=0.03,
        hsv_s=0.40,
        hsv_v=0.35,
        translate=0.08,
        scale=0.22,
        patience=20,
        project="/content/runs",
        name="ui_det",
        exist_ok=True,
        verbose=False,
    )
    best_det_pt = Path("/content/runs/ui_det/weights/best.pt")
    best_det = YOLO(str(best_det_pt))
    val_metrics = best_det.val(data=str(yaml_path), imgsz=640, verbose=False)
    onnx_det_tmp = Path(best_det.export(format="onnx", imgsz=640, opset=12))
    onnx_det_out = export_dir / "ui_det_yolo11n.onnx"
    shutil.copy2(onnx_det_tmp, onnx_det_out)

    sess_det = ort.InferenceSession(str(onnx_det_out), providers=["CPUExecutionProvider"])
    det_in_name = sess_det.get_inputs()[0].name
    sample_val_det = sorted((ds_det / "images" / "val").glob("*.jpg"))[0]
    det_out = sess_det.run(None, {det_in_name: letterbox_bgr(cv2.imread(str(sample_val_det)), 640)})[0]

    det_names = [best_det.names[i] for i in sorted(best_det.names.keys())]
    det_meta = {
        "model": "yolo11n",
        "imgsz": 640,
        "classes": det_names,
        "onnx_output_shape": list(det_out.shape),
        "map50": round(float(val_metrics.box.map50), 4),
        "map50_95": round(float(val_metrics.box.map), 4),
        "num_train": len(list((ds_det / "images" / "train").glob("*.jpg"))),
        "num_val": len(list((ds_det / "images" / "val").glob("*.jpg"))),
        "size_bytes": onnx_det_out.stat().st_size,
    }
    (export_dir / "ui_det_meta.json").write_text(json.dumps(det_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", onnx_det_out, det_meta)
    print(f"=== ALL DONE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
