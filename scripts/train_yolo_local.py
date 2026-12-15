"""
Local RTX GPU (CUDA) training script for LucidChaos lightweight vision models:
1. YOLO11n-det             -> ui_det_yolo11n.onnx   + ui_det_meta.json
2. YOLO11n-cls-spatial2x3  -> scene_cls_yolo11n.onnx + scene_cls_meta.json
All intermediate datasets/runs/weights stay inside an ASCII scratch directory so
OpenCV and Ultralytics never hit Windows non-ASCII path issues, and final ONNX
artifacts + metadata JSONs are copied into lucid_chaos/vision/weights/.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

_torch_lib = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
if _torch_lib.is_dir():
    os.environ["PATH"] = str(_torch_lib) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_torch_lib))

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCRATCH = Path(
    r"C:\Users\xuaner\.gemini\antigravity\brain\26aeca17-ff86-4336-9a26-16438e2eb52e\scratch"
)
INPUT_W = 384
INPUT_H = 192


def imread_safe(path: Path) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    return img


def letterbox_bgr(img_bgr: np.ndarray, imgsz: int = 640) -> np.ndarray:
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


def resize_rect(img_bgr: np.ndarray, w: int = INPUT_W, h: int = INPUT_H) -> np.ndarray:
    resized = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))


def load_split(split_dir: Path, class_to_id: dict):
    xs, ys, names = [], [], []
    for cls_name, cid in sorted(class_to_id.items()):
        cdir = split_dir / cls_name
        if not cdir.exists():
            continue
        for p in sorted(cdir.glob("*.jpg")):
            img = imread_safe(p)
            xs.append(resize_rect(img, INPUT_W, INPUT_H))
            ys.append(cid)
            names.append((cls_name, p.name))
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), names


class Yolo11SpatialCls(nn.Module):
    """YOLO11n backbone -> Conv -> AvgPool2d(2, 3) -> Dropout -> Linear(C*6, nc)."""

    def __init__(self, yolo_net: nn.Module, nc: int):
        super().__init__()
        self.backbone = nn.Sequential(*list(yolo_net.model[:-1]))
        head = yolo_net.model[-1]
        self.conv = head.conv
        with torch.no_grad():
            feat = self.conv(self.backbone(torch.zeros(1, 3, INPUT_H, INPUT_W)))
            _, ch, fh, fw = feat.shape
        self.spatial_pool = nn.AvgPool2d(kernel_size=(fh // 2, fw // 3), stride=(fh // 2, fw // 3))
        gh, gw = fh // (fh // 2), fw // (fw // 3)
        self.drop = nn.Dropout(p=0.25)
        self.linear = nn.Linear(ch * gh * gw, nc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(self.backbone(x))
        x = self.spatial_pool(x).flatten(1)
        return self.linear(self.drop(x))


def ui_augment_batch(xb: torch.Tensor) -> torch.Tensor:
    b = xb.shape[0]
    out = xb.clone()
    if random.random() < 0.75:
        alpha = 0.80 + 0.40 * torch.rand(b, 1, 1, 1, device=xb.device)
        beta = -0.06 + 0.12 * torch.rand(b, 1, 1, 1, device=xb.device)
        out = torch.clamp(out * alpha + beta, 0.0, 1.0)
    if random.random() < 0.65:
        dy = random.randint(-4, 4)
        dx = random.randint(-6, 6)
        out = torch.roll(out, shifts=(dy, dx), dims=(2, 3))
    return out


def train_det(ds_det: Path, runs_dir: Path, export_dir: Path, device_arg):
    print("=== [1/2] Training YOLO11n-det ===", flush=True)
    yaml_path = ds_det / "data.yaml"
    yaml_txt = yaml_path.read_text(encoding="utf-8")
    yaml_lines = [
        f"path: {ds_det.as_posix()}" if line.startswith("path:") else line
        for line in yaml_txt.splitlines()
    ]
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    det_model = YOLO("yolo11n.pt")
    det_model.train(
        data=str(yaml_path),
        epochs=70,
        imgsz=640,
        batch=16,
        device=device_arg,
        amp=False,
        workers=0,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.45,
        hsv_h=0.03,
        hsv_s=0.40,
        hsv_v=0.35,
        translate=0.08,
        scale=0.22,
        patience=20,
        project=str(runs_dir),
        name="ui_det",
        exist_ok=True,
        verbose=False,
    )
    best_det_pt = runs_dir / "ui_det" / "weights" / "best.pt"
    best_det = YOLO(str(best_det_pt))
    val_metrics = best_det.val(data=str(yaml_path), imgsz=640, device=device_arg, workers=0, verbose=False)
    onnx_det_tmp = Path(best_det.export(format="onnx", imgsz=640, opset=12))
    onnx_det_out = export_dir / "ui_det_yolo11n.onnx"
    shutil.copy2(onnx_det_tmp, onnx_det_out)

    sess_det = ort.InferenceSession(str(onnx_det_out), providers=["CPUExecutionProvider"])
    det_in_name = sess_det.get_inputs()[0].name
    sample_val_det = sorted((ds_det / "images" / "val").glob("*.jpg"))[0]
    det_out = sess_det.run(None, {det_in_name: letterbox_bgr(imread_safe(sample_val_det), 640)})[0]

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
    print("Saved DET:", onnx_det_out, det_meta, flush=True)


def train_cls(ds_cls: Path, export_dir: Path, device: torch.device):
    print("=== [2/2] Training YOLO11n-cls-spatial2x3 ===", flush=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    classes = sorted([d.name for d in (ds_cls / "train").iterdir() if d.is_dir()])
    cls_to_id = {c: i for i, c in enumerate(classes)}
    nc = len(classes)

    x_tr, y_tr, _ = load_split(ds_cls / "train", cls_to_id)
    x_va, y_va, va_names = load_split(ds_cls / "val", cls_to_id)
    print(f"Loaded native 16:9 {INPUT_W}x{INPUT_H}: train={len(x_tr)}, val={len(x_va)}, classes={nc}", flush=True)

    rng = np.random.default_rng(42)
    cnt = Counter(y_tr.tolist())
    extra_x, extra_y = [], []
    for cid in range(nc):
        idxs = np.where(y_tr == cid)[0]
        if 0 < len(idxs) < 14:
            picks = rng.choice(idxs, size=14 - len(idxs), replace=True)
            extra_x.append(x_tr[picks])
            extra_y.append(y_tr[picks])
    x_tr_bal = np.concatenate([x_tr, *extra_x], axis=0) if extra_x else x_tr
    y_tr_bal = np.concatenate([y_tr, *extra_y], axis=0) if extra_y else y_tr

    weights = np.array([1.0 / np.sqrt(max(1, cnt[i])) for i in range(nc)], dtype=np.float32)
    weights = weights / weights.mean()

    base = YOLO("yolo11n-cls.pt").model
    net = Yolo11SpatialCls(base, nc).to(device)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr_bal), torch.from_numpy(y_tr_bal)),
        batch_size=32, shuffle=True, drop_last=False,
    )
    x_va_t = torch.from_numpy(x_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    w_t = torch.from_numpy(weights).to(device)

    for p in net.backbone.parameters():
        p.requires_grad_(False)
    for p in list(net.conv.parameters()) + list(net.linear.parameters()):
        p.requires_grad_(True)
    opt_warm = torch.optim.AdamW(filter(lambda p: p.requires_grad, net.parameters()), lr=2.0e-3, weight_decay=2e-4)

    best_acc = -1.0
    best_state = copy.deepcopy(net.state_dict())

    for ep in range(1, 5):
        net.train()
        for xb, yb in tr_loader:
            xb, yb = ui_augment_batch(xb.to(device)), yb.to(device)
            loss = F.cross_entropy(net(xb), yb, weight=w_t, label_smoothing=0.05)
            opt_warm.zero_grad()
            loss.backward()
            opt_warm.step()
        net.eval()
        with torch.no_grad():
            acc = float((net(x_va_t).argmax(dim=1) == y_va_t).float().mean().item())
        if acc >= best_acc:
            best_acc = acc
            best_state = copy.deepcopy(net.state_dict())
        print(f"Warmup {ep:02d}/04: val_top1={acc:.4f}", flush=True)

    for p in net.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([
        {"params": net.backbone.parameters(), "lr": 3.5e-4},
        {"params": list(net.conv.parameters()) + list(net.linear.parameters()), "lr": 1.5e-3},
    ], weight_decay=2e-4)
    epochs = 65
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)

    for ep in range(1, epochs + 1):
        net.train()
        for xb, yb in tr_loader:
            xb, yb = ui_augment_batch(xb.to(device)), yb.to(device)
            loss = F.cross_entropy(net(xb), yb, weight=w_t, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            acc = float((net(x_va_t).argmax(dim=1) == y_va_t).float().mean().item())
        if acc >= best_acc:
            best_acc = acc
            best_state = copy.deepcopy(net.state_dict())
        if ep in (1, 15, 30, 45, epochs):
            print(f"Epoch {ep:02d}/{epochs}: val_top1={acc:.4f} (best={best_acc:.4f})", flush=True)

    net.load_state_dict(best_state)
    net.eval().cpu()

    onnx_out = export_dir / "scene_cls_yolo11n.onnx"
    dummy = torch.randn(1, 3, INPUT_H, INPUT_W)
    torch.onnx.export(
        net, dummy, str(onnx_out),
        opset_version=12,
        dynamo=False,
        input_names=["images"],
        output_names=["logits"],
    )

    with torch.no_grad():
        pt_preds = np.argmax(net(torch.from_numpy(x_va)).numpy(), axis=1)

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    onnx_preds = np.array([int(np.argmax(sess.run(None, {in_name: x_va[i:i + 1]})[0][0])) for i in range(len(x_va))])

    val_top1 = float(np.mean(onnx_preds == y_va))
    pt_agree = float(np.mean(onnx_preds == pt_preds))
    per_class = {}
    for cid, cname in enumerate(classes):
        m = (y_va == cid)
        if np.any(m):
            per_class[cname] = f"{int(np.sum(onnx_preds[m] == cid))}/{int(np.sum(m))}"

    print("Per-class val:", per_class, flush=True)
    for idx in np.where(onnx_preds != y_va)[0]:
        print(f"  MISS val[{idx}] gt={classes[y_va[idx]]} pred={classes[onnx_preds[idx]]} file={va_names[idx]}", flush=True)

    meta = {
        "model": "yolo11n-cls-spatial2x3",
        "imgsz": INPUT_W,
        "input_w": INPUT_W,
        "input_h": INPUT_H,
        "preprocess": "rect",
        "classes": classes,
        "val_top1": round(val_top1, 4),
        "pt_agree": round(pt_agree, 4),
        "per_class_acc": per_class,
        "num_train": int(len(x_tr)),
        "num_val": int(len(x_va)),
        "size_bytes": onnx_out.stat().st_size,
    }
    (export_dir / "scene_cls_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved CLS -> val_top1={val_top1:.4f}, pt_agree={pt_agree:.4f}, size={onnx_out.stat().st_size}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cls-zip", type=Path, default=DEFAULT_SCRATCH / "yolo_scene_cls.zip")
    parser.add_argument("--det-zip", type=Path, default=DEFAULT_SCRATCH / "yolo_ui_det.zip")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_SCRATCH / "local_train")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "lucid_chaos" / "vision" / "weights")
    args = parser.parse_args()

    t0 = time.time()
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    device_arg = 0 if use_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"Local training device: {device} ({gpu_name})", flush=True)

    work_dir = args.work_dir.resolve()
    ds_cls = work_dir / "ds_cls"
    ds_det = work_dir / "ds_det"
    runs_dir = work_dir / "runs"
    export_dir = work_dir / "export"
    for d in (ds_cls, ds_det, runs_dir, export_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    os.chdir(str(work_dir))

    with zipfile.ZipFile(args.cls_zip, "r") as zf:
        zf.extractall(ds_cls)
    with zipfile.ZipFile(args.det_zip, "r") as zf:
        zf.extractall(ds_det)

    train_det(ds_det, runs_dir, export_dir, device_arg)
    train_cls(ds_cls, export_dir, device)

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("ui_det_yolo11n.onnx", "ui_det_meta.json", "scene_cls_yolo11n.onnx", "scene_cls_meta.json"):
        shutil.copy2(export_dir / fname, args.weights_dir / fname)
        print(f"Deployed -> {args.weights_dir / fname}", flush=True)

    print(f"=== ALL DONE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
