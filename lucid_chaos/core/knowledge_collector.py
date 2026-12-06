"""
Deduplicated Full-Node Knowledge Collector (全节点去重图鉴采集器).

Designed to capture ~90%+ of all Chaos dungeon events, blessings, shops,
epiphanies, equipment, and neutral cards within 5~10 runs without bloating
disk or slowing down the hot loop:
  1. Appends structured OCR + decision metadata for every decision node to
     `lucid_chaos/data/knowledge_catalog.jsonl` (<0.3ms per node).
  2. Computes a canonical node fingerprint `(route, normalized_ocr_tokens)` and
     saves a 1280px JPEG (~120KB) + matching `.json` OCR box dump to
     `lucid_chaos/data/node_gallery/` ONLY the first time a unique node is seen
     (capped at `max_gallery=300`, never overwrites like 16-file debug ring buffers).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import cv2
import numpy as np


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Only collect meaningful decision/knowledge scenes (skip noisy combat animation & black frames)
COLLECT_ROUTES: Set[str] = {
    "局内互动事件",
    "灵光一闪选牌",
    "灵光一闪选人",
    "获得装备分配",
    "营地与商店",
    "肉鸽选路",
    "战后结算战利品",
    "銀河系災害",
    "银河系灾害",
    "治療中心",
}


class KnowledgeCollector:
    def __init__(self, data_dir: Optional[Path] = None, max_gallery: int = 300, enabled: bool = True):
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.catalog_path = self.data_dir / "knowledge_catalog.jsonl"
        self.gallery_dir = self.data_dir / "node_gallery"
        self.max_gallery = max(20, int(max_gallery))
        self.enabled = bool(enabled)

        self._seen_fingerprints: Set[str] = set()
        self._last_fp: str = ""
        self._last_ts: float = 0.0
        self._loaded_existing = False

    def _ensure_loaded(self) -> None:
        if self._loaded_existing:
            return
        self._loaded_existing = True
        try:
            if self.gallery_dir.exists():
                for p in self.gallery_dir.glob("*.jpg"):
                    # Filename format: <route>_<fp10>.jpg
                    parts = p.stem.rsplit("_", 1)
                    if len(parts) == 2 and len(parts[1]) == 10:
                        self._seen_fingerprints.add(parts[1])
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _fingerprint(route: str, texts: List[str]) -> str:
        """Stable fingerprint ignoring volatile numbers (HP, gold, turn counters)."""
        norm_tokens = []
        for t in texts:
            s = re.sub(r"[0-9/,:：%+\-\.\s]+", "", (t or "").strip())
            if len(s) >= 2 and s not in ("CTRL", "ENTER", "ESC", "CAPS", "AUTO", "F1", "F2", "F3", "F5"):
                norm_tokens.append(s)
        # Keep top 8 unique Chinese/semantic tokens in sorted order for stability
        key_str = f"{route}|" + "|".join(sorted(set(norm_tokens))[:8])
        return hashlib.sha1(key_str.encode("utf-8", errors="ignore")).hexdigest()[:10]

    def record(
        self,
        img_bgr: Optional[np.ndarray],
        route: str,
        targets: Optional[List[Any]],
        action: str = "",
        decision: str = "",
    ) -> Optional[str]:
        """Record a decision node to JSONL catalog and save deduplicated gallery snapshot if unseen."""
        if not self.enabled or not route or route not in COLLECT_ROUTES:
            return None
        texts = [str(getattr(t, "text", "") or "").strip() for t in (targets or []) if getattr(t, "text", "")]
        if not texts:
            return None

        self._ensure_loaded()
        fp = self._fingerprint(route, texts)
        now = time.time()
        # Avoid logging the exact same node twice back-to-back within 4s
        if fp == self._last_fp and (now - self._last_ts) < 4.0:
            return None
        self._last_fp = fp
        self._last_ts = now

        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            rec = {
                "ts": round(now, 2),
                "fp": fp,
                "route": route,
                "decision": decision,
                "action": action,
                "texts": texts[:32],
            }
            with open(self.catalog_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if fp not in self._seen_fingerprints and len(self._seen_fingerprints) < self.max_gallery:
                self._seen_fingerprints.add(fp)
                if img_bgr is not None and getattr(img_bgr, "size", 0) > 0:
                    self.gallery_dir.mkdir(parents=True, exist_ok=True)
                    safe_route = re.sub(r"[^\w\u4e00-\u9fff]+", "_", route).strip("_") or "node"
                    stem = f"{safe_route}_{fp}"
                    h, w = img_bgr.shape[:2]
                    if w > 1280:
                        scale = 1280.0 / float(w)
                        out_img = cv2.resize(img_bgr, (1280, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
                    else:
                        out_img = img_bgr
                    ok, buf = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    if ok:
                        (self.gallery_dir / f"{stem}.jpg").write_bytes(buf.tobytes())
                    meta = {
                        "fp": fp,
                        "route": route,
                        "decision": decision,
                        "action": action,
                        "targets": [
                            {
                                "text": str(getattr(t, "text", "") or ""),
                                "rel": [round(float(getattr(t, "center_rel", (0, 0))[0]), 3),
                                        round(float(getattr(t, "center_rel", (0, 0))[1]), 3)],
                            }
                            for t in (targets or [])
                        ],
                    }
                    (self.gallery_dir / f"{stem}.json").write_text(
                        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    return stem
        except Exception:  # noqa: BLE001
            pass
        return None


def summarize_gallery(data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Summarize collected unique nodes & catalog frequency by route."""
    d = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    cat = d / "knowledge_catalog.jsonl"
    gal = d / "node_gallery"
    route_counts: Counter = Counter()
    unique_fps: Set[str] = set()
    total = 0
    if cat.exists():
        with open(cat, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    total += 1
                    route_counts[rec.get("route", "unknown")] += 1
                    if rec.get("fp"):
                        unique_fps.add(rec["fp"])
                except Exception:  # noqa: BLE001
                    continue
    n_imgs = len(list(gal.glob("*.jpg"))) if gal.exists() else 0
    return {
        "catalog_records": total,
        "unique_nodes": len(unique_fps),
        "gallery_images": n_imgs,
        "by_route": dict(route_counts),
    }
