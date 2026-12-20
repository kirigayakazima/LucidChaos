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

    def _capture_printwindow(self) -> Optional[np.ndarray]:
        """窗口级抓取（PrintWindow + PW_RENDERFULLCONTENT），不受前台遮挡影响。"""
        hwnd = getattr(self.window, "hwnd", None)
        if not hwnd:
            return None
        hwndDC = None
        saveDC = None
        mfcDC = None
        bmp = None
        try:
            l, t, r, b = win32gui.GetClientRect(hwnd)
            cw, ch = r - l, b - t
            if cw <= 0 or ch <= 0:
                return None
            # 2026/12/20 18:49 复现实锤：auto 保存帧顶部 46px 为纯白 236（标题栏「卡厄思梦境」+边框），
            # 底部真实内容被裁 → 装备二选一页 OCR 少了「提煉/請選擇」被评 EQUIP75 走错确认键。
            # PrintWindow(PW_RENDERFULLCONTENT) 返回的是**整窗**（1302x776，含标题栏），旧代码只分配客户区
            # cw×ch 位图 → 错位 45px。改为按整窗外框分配位图，再用 ClientToScreen 动态偏移裁出客户区。
            wl, wt, wr, wb = win32gui.GetWindowRect(hwnd)
            ww, wh = max(1, wr - wl), max(1, wb - wt)
            pt = win32gui.ClientToScreen(hwnd, (0, 0))
            off_x, off_y = pt[0] - wl, pt[1] - wt
            use_full = (ww >= cw and wh >= ch and 0 <= off_x and off_x + cw <= ww and 0 <= off_y and off_y + ch <= wh
                        and (ww, wh) != (cw, ch))
            bw, bh = (ww, wh) if use_full else (cw, ch)
            hwndDC = win32gui.GetWindowDC(hwnd)
            if not hwndDC:
                return None
            mfcDC = win32ui.CreateDCFromHandle(hwndDC)
            saveDC = mfcDC.CreateCompatibleDC()
            bmp = win32ui.CreateBitmap()
            bmp.CreateCompatibleBitmap(mfcDC, bw, bh)
            saveDC.SelectObject(bmp)
            ok = ctypes.windll.user32.PrintWindow(hwnd, saveDC.GetSafeHdc(), 2)
            if not ok:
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
            return None
        finally:
            try:
                if bmp is not None:
                    win32gui.DeleteObject(bmp.GetHandle())
            except Exception:
                pass
            try:
                if saveDC is not None:
                    saveDC.DeleteDC()
            except Exception:
                pass
            try:
                if mfcDC is not None:
                    mfcDC.DeleteDC()
            except Exception:
                pass
            try:
                if hwndDC:
                    win32gui.ReleaseDC(hwnd, hwndDC)
            except Exception:
                pass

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
