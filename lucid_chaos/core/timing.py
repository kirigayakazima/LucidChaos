"""
OK-script inspired frame-polling & scaled timing helpers.
Replaces blind fixed sleeps with responsive wait_until_changed polling.
"""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np


def _thumb(img_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if img_bgr is None or getattr(img_bgr, "size", 0) == 0:
        return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)


def frame_diff_mean(img_a: Optional[np.ndarray], img_b: Optional[np.ndarray]) -> float:
    """Fast mean absolute pixel delta between two BGR frames (0..255 scale)."""
    ta, tb = _thumb(img_a), _thumb(img_b)
    if ta is None or tb is None or ta.shape != tb.shape:
        return 255.0
    return float(np.mean(np.abs(ta.astype(np.float32) - tb.astype(np.float32))))


def wait_until_changed(
    capture,
    ref_img: Optional[np.ndarray],
    timeout: float = 1.0,
    interval: float = 0.06,
    threshold: float = 2.0,
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Poll `capture.capture()` until frame diverges from `ref_img` by >= `threshold`.
    Returns `(changed, latest_img)` immediately on transition instead of sleeping full timeout.
    """
    if capture is None:
        return False, None
    ref_thumb = _thumb(ref_img)
    deadline = time.perf_counter() + max(0.05, float(timeout))
    latest = None
    while True:
        img = capture.capture()
        if img is not None and getattr(img, "size", 0) > 0:
            latest = img
            if ref_thumb is None:
                return True, latest
            cur_thumb = _thumb(img)
            if cur_thumb is not None and cur_thumb.shape == ref_thumb.shape:
                diff = float(np.mean(np.abs(cur_thumb.astype(np.float32) - ref_thumb.astype(np.float32))))
                if diff >= threshold:
                    return True, latest
        now = time.perf_counter()
        if now >= deadline:
            return False, latest
        time.sleep(min(interval, max(0.01, deadline - now)))
