"""对比新旧 scene_cls onnx 在今日 fixtures_auto 截图上的预测（rect 384x192 预处理）。"""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

W = Path("lucid_chaos/vision/weights")
OLD = W / "scene_cls_yolo11n.onnx.bak_20251213"
NEW = W / "scene_cls_yolo11n.onnx"
META = json.loads((W / "scene_cls_meta.json").read_text(encoding="utf-8"))
CLASSES = META["classes"]

FIXTURES = [
    "20261213-181646_DIALOG_-.png",
    "20261213-181729_DIALOG_剧情对白演出.png",
    "20261213-181715_BATTLE_战斗中.png",
    "20261213-181746_VICTORY_SETTLEMENT_战后结算战利品.png",
    "20261213-181757_EPIPHANY_SELECTION_灵光一闪选牌.png",
]


def prep(p: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    r = cv2.resize(img, (384, 192), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose(rgb, (2, 0, 1))[None]


def classes_top(classes, out, idxs):
    return " | ".join(f"{classes[i]}={out[i]:.2f}" for i in idxs)


for tag, path in (("old", OLD), ("new", NEW)):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    for name in FIXTURES:
        f = Path("lucid_chaos/fixtures_auto") / name
        if not f.exists():
            print(f"{tag} {name}: MISSING")
            continue
        out = sess.run(None, {iname: prep(f)})[0][0]
        top2 = np.argsort(out)[-2:][::-1]
        print(f"{tag} {name}: {classes_top(CLASSES, out, top2)}")