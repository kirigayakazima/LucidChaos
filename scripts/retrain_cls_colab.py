"""
Step 3B: Train YOLO11n-cls with native 16:9 (320x192) input + 2x3 spatial-grid pooling.
Preserves 100% of 16:9 HUD layout with zero black padding or cropping, then exports ONNX cleanly.
"""
import copy
import json
import random
import subprocess
import sys
import time


def _ensure_deps():
    """Colab 基础镜像可能缺 ultralytics/onnxruntime; 按需安装 (本地跑时已装则秒过)."""
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        import ultralytics  # noqa: F401
        return
    except ImportError:
        pass
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "onnxruntime", "onnx"])


_ensure_deps()
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from ultralytics import YOLO

INPUT_W = 384
INPUT_H = 192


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
            img = cv2.imread(str(p))
            if img is None:
                continue
            xs.append(resize_rect(img, INPUT_W, INPUT_H))
            ys.append(cid)
            names.append((cls_name, p.name))
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64), names


class Yolo11SpatialCls(nn.Module):
    """YOLO11n backbone -> Conv -> AdaptiveAvgPool2d(2, 3) -> Dropout -> Linear(C*6, nc)."""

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


def main():
    t0 = time.time()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    ds_cls = Path("/content/ds_cls")
    # 单格流程: 若数据集未解压且 zip 在 /content, 自动解压 (用户只需上传 zip + 贴本文件)
    zip_path = Path("/content/yolo_scene_cls.zip")
    if not (ds_cls / "train").exists() and zip_path.exists():
        import zipfile
        print(f"Extracting {zip_path} -> {ds_cls}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(ds_cls)
    classes = sorted([d.name for d in (ds_cls / "train").iterdir() if d.is_dir()])
    cls_to_id = {c: i for i, c in enumerate(classes)}
    nc = len(classes)

    x_tr, y_tr, _ = load_split(ds_cls / "train", cls_to_id)
    x_va, y_va, va_names = load_split(ds_cls / "val", cls_to_id)
    print(f"Loaded native 16:9 {INPUT_W}x{INPUT_H}: train={len(x_tr)}, val={len(x_va)}, classes={nc}")

    # Oversample minority train classes up to 14 samples (val stays untouched!)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = YOLO("yolo11n-cls.pt").model
    net = Yolo11SpatialCls(base, nc).to(device)

    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr_bal), torch.from_numpy(y_tr_bal)),
        batch_size=32, shuffle=True, drop_last=False,
    )
    x_va_t = torch.from_numpy(x_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    w_t = torch.from_numpy(weights).to(device)

    # Phase 1 (4 epochs): warmup linear head with frozen backbone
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
        print(f"Warmup {ep:02d}/04: val_top1={acc:.4f}")

    # Phase 2 (65 epochs): differential LR fine-tuning across full model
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
            print(f"Epoch {ep:02d}/{epochs}: val_top1={acc:.4f} (best={best_acc:.4f})")

    net.load_state_dict(best_state)
    net.eval().cpu()

    export_dir = Path("/content/export")
    export_dir.mkdir(parents=True, exist_ok=True)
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

    print("Per-class val:", per_class)
    for idx in np.where(onnx_preds != y_va)[0]:
        print(f"  MISS val[{idx}] gt={classes[y_va[idx]]} pred={classes[onnx_preds[idx]]} file={va_names[idx]}")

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
    print(f"Done in {time.time() - t0:.1f}s -> val_top1={val_top1:.4f}, pt_agree={pt_agree:.4f}, size={onnx_out.stat().st_size}")


if __name__ == "__main__":
    main()
