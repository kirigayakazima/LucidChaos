"""
High-performance screen capture module.

优先使用窗口级截图 PrintWindow(PW_RENDERFULLCONTENT)：抓取目标窗口自己的表面，
即使被其他窗口遮挡也能拿到游戏画面（MAA 式后台挂机体验）。
若当前进程权限不足（PrintWindow 返回 0 / 黑图），自动回退到 mss 屏幕区域抓取。

注意：UIPI 下只有与游戏同等级（管理员/高完整性）的进程才能 PrintWindow 成功；
这也是机器人需要提权运行的原因之一。
"""

import ctypes
import logging
from typing import Optional

import mss
import numpy as np
import win32gui
import win32ui

from .window import GameWindow, compute_active_16_9_viewport

logger = logging.getLogger("ScreenCapture")


class ScreenCapture:
    def __init__(self, window: GameWindow):
        self.window = window
        self.sct = mss.mss()
        self._pw_state = None  # None=未知, True=可用, False=不可用
        self._pw_probe_fails = 0
        self._pw_fail_streak = 0
        self._pw_logged = False
        self._mss_logged = False
        # 复用 PrintWindow GDI 缓冲（避免每帧 CreateDC/CreateBitmap/DeleteObject 的系统调用抖动）
        self._pw_cache = None  # tuple: (hwnd, bw, bh, hwndDC, mfcDC, saveDC, bmp)

    def _release_pw_cache(self) -> None:
        cache = self._pw_cache
        self._pw_cache = None
        if not cache:
            return
        hwnd, _bw, _bh, hwndDC, mfcDC, saveDC, bmp = cache
        for fn in (
            lambda: win32gui.DeleteObject(bmp.GetHandle()) if bmp is not None else None,
            lambda: saveDC.DeleteDC() if saveDC is not None else None,
            lambda: mfcDC.DeleteDC() if mfcDC is not None else None,
            lambda: win32gui.ReleaseDC(hwnd, hwndDC) if hwndDC else None,
        ):
            try:
                fn()
            except Exception:
                pass

    def close(self) -> None:
        self._release_pw_cache()

    def __del__(self):
        try:
            self._release_pw_cache()
        except Exception:
            pass

    def _ensure_pw_cache(self, hwnd: int, bw: int, bh: int):
        cache = self._pw_cache
        if cache is not None and cache[0] == hwnd and cache[1] == bw and cache[2] == bh:
            return cache
        self._release_pw_cache()
        hwndDC = win32gui.GetWindowDC(hwnd)
        if not hwndDC:
            return None
        mfcDC = win32ui.CreateDCFromHandle(hwndDC)
        saveDC = mfcDC.CreateCompatibleDC()
        bmp = win32ui.CreateBitmap()
        bmp.CreateCompatibleBitmap(mfcDC, bw, bh)
        saveDC.SelectObject(bmp)
        self._pw_cache = (hwnd, bw, bh, hwndDC, mfcDC, saveDC, bmp)
        return self._pw_cache

    def _capture_printwindow(self) -> Optional[np.ndarray]:
        """窗口级抓取（PrintWindow + PW_RENDERFULLCONTENT），不受前台遮挡影响。"""
        hwnd = getattr(self.window, "hwnd", None)
        if not hwnd:
            return None
        try:
            l, t, r, b = win32gui.GetClientRect(hwnd)
            cw, ch = r - l, b - t
            if cw <= 0 or ch <= 0:
                return None
            # PrintWindow(PW_RENDERFULLCONTENT) 返回整窗（含标题栏）；按整窗分配位图并用 ClientToScreen 偏移裁出客户区。
            wl, wt, wr, wb = win32gui.GetWindowRect(hwnd)
            ww, wh = max(1, wr - wl), max(1, wb - wt)
            pt = win32gui.ClientToScreen(hwnd, (0, 0))
            off_x, off_y = pt[0] - wl, pt[1] - wt
            use_full = (ww >= cw and wh >= ch and 0 <= off_x and off_x + cw <= ww and 0 <= off_y and off_y + ch <= wh
                        and (ww, wh) != (cw, ch))
            bw, bh = (ww, wh) if use_full else (cw, ch)
            cache = self._ensure_pw_cache(hwnd, bw, bh)
            if cache is None:
                return None
            _, _, _, _, _, saveDC, bmp = cache
            ok = ctypes.windll.user32.PrintWindow(hwnd, saveDC.GetSafeHdc(), 2)
            if not ok:
                self._release_pw_cache()
                return None
            bits = bmp.GetBitmapBits(True)
            raw = np.frombuffer(bits, dtype=np.uint8).reshape(bh, bw, 4)[:, :, :3]
            if use_full:
                img = raw[off_y:off_y + ch, off_x:off_x + cw]
                if img.size == 0 or float(img.std()) < 1.0:
                    img = raw[:ch, :cw]
            else:
                img = raw[:ch, :cw]
            if float(img.std()) < 1.0:
                return None  # 全黑/纯色：渲染表面没拿到
            out = img.copy()
            pad_x, pad_y, vw, vh = compute_active_16_9_viewport(cw, ch)
            return out[pad_y:pad_y + vh, pad_x:pad_x + vw]
        except Exception:
            self._release_pw_cache()
            return None

    def capture(self) -> Optional[np.ndarray]:
        """
        Capture the current client area of the game window.
        Returns a BGR numpy image (OpenCV compatible) or None if window is invalid.
        """
        if not self.window.is_valid:
            if not self.window.find_window():
                return None

        # 1) 优先窗口级截图（被遮挡也能用）
        if self._pw_state is not False:
            pw_img = self._capture_printwindow()
            if pw_img is not None:
                self._pw_state = True
                self._pw_fail_streak = 0
                if not self._pw_logged:
                    self._pw_logged = True
                    logger.info("【截图】窗口级截图 PrintWindow(PW_RENDERFULLCONTENT) 已启用：前台遮挡不影响识别")
                return pw_img
            self._pw_fail_streak += 1
            if self._pw_state is None:
                self._pw_probe_fails += 1
                if self._pw_probe_fails >= 3:
                    self._pw_state = False
                    logger.info("【截图】PrintWindow 不可用（可能未提权）-> 回退 mss 屏幕区域抓取（需要窗口可见无遮挡）")

        sx, sy, w, h = self.window.get_viewport_rect()
        if w <= 0 or h <= 0:
            return None

        monitor = {"top": sy, "left": sx, "width": w, "height": h}
        try:
            # mss grab returns BGRA
            shot = self.sct.grab(monitor)
            img = np.array(shot, dtype=np.uint8)
            # Drop Alpha channel to get standard BGR
            if not self._mss_logged:
                self._mss_logged = True
                logger.info("【截图】使用 mss 屏幕抓取模式（前台遮挡/最小化会截错，请保持游戏可见）")
            return img[:, :, :3]
        except Exception:
            # 捕获 GDI / BitBlt 临时抖动，重建 mss 实例并返回 None 由主循环重试
            try:
                self.sct = mss.mss()
            except Exception:
                pass
            return None

    def capture_roi_rel(self, rx: float, ry: float, rw: float, rh: float) -> Optional[np.ndarray]:
        """
        Capture a Region of Interest (ROI) defined by relative bounding box (0.0 ~ 1.0).
        """
        full_img = self.capture()
        if full_img is None:
            return None
        h, w = full_img.shape[:2]
        x1 = max(0, int(round(rx * w)))
        y1 = max(0, int(round(ry * h)))
        x2 = min(w, int(round((rx + rw) * w)))
        y2 = min(h, int(round((ry + rh) * h)))
        return full_img[y1:y2, x1:x2]
