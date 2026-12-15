"""
Step 3A: Export already-trained YOLO11n-det best.pt (91.2% mAP50) on kept Colab runtime.
"""
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO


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
    ds_det = Path("/content/ds_det")
    yaml_path = ds_det / "data.yaml"
    export_dir = Path("/content/export")
    export_dir.mkdir(parents=True, exist_ok=True)

    best_det = YOLO("/content/runs/ui_det/weights/best.pt")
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
    print(f"Exported {onnx_det_out} in {time.time() - t0:.1f}s:", det_meta)


if __name__ == "__main__":
    main()
