"""
Hyperspace Basin Runner (月活动 · 超空間的流域 -> 次元黃昏自动化状态机).
Automates monthly Hyperspace Basin Dimensional Twilight clearing:
  1. Enters 模擬 -> 超空間的流域 -> 次元黃昏 from Lobby (or Simulation).
  2. Finds the first unlocked stage whose star bar still contains unfilled dark stars.
  3. Configures Team 1 support effect (default #3 生成卡牌) and Team 2 support effect (default #2 減益效果).
  4. Enters 存檔資料配置 -> 進入 and delegates combat to BattleManager (native AUTO + 2X speed).
  5. Detects 挑戰成功 / 挑戰失敗 before battle HUD (immune to decorative EPENFT:O text) and loops cleanly.
"""

import logging
import re
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from ..core.keys import KEYS
from .battle_manager import BattleManager

logger = logging.getLogger("HyperspaceRunner")


class HyperspaceRunner:
    """State runner for Monthly Event: Hyperspace Basin -> Dimensional Twilight."""

    TEAM1_SLOT = (0.935, 0.375)
    TEAM2_SLOT = (0.935, 0.655)
    EFFECT_Y: Dict[int, float] = {
        1: 0.380,  # 凝聚
        2: 0.550,  # 減益效果
        3: 0.720,  # 生成卡牌
    }
    EFFECT_X = 0.230
    EFFECT_CONFIRM = (0.235, 0.870)

    def __init__(self, ctx, config: Dict[str, Any], battle_mgr: Optional[BattleManager] = None):
        self.ctx = ctx
        self.config = config or {}
        hs_cfg = (self.config.get("hyperspace_basin", {}) or {}) if isinstance(self.config, dict) else {}

        self.team1_effect: int = self._clamp_effect(hs_cfg.get("team1_effect", 3))
        self.team2_effect: int = self._clamp_effect(hs_cfg.get("team2_effect", 2))
        self.stop_on_fail: bool = bool(hs_cfg.get("stop_on_fail", True))
        self.max_retries: int = max(0, int(hs_cfg.get("max_retries", 2)))

        self.battle_mgr: BattleManager = battle_mgr or BattleManager(ctx)
        self.is_finished: bool = False
        self._effects_configured: bool = False
        self._current_stage: Optional[str] = None
        self._current_stage_stars: int = 3
        self._stage_fail_counts: Dict[str, int] = {}
        self._settled_current_run: bool = False

    @staticmethod
    def _clamp_effect(val: Any) -> int:
        try:
            n = int(val)
        except Exception:  # noqa: BLE001
            return 3
        return n if n in (1, 2, 3) else 3

    @staticmethod
    def _is_settlement(corpus: str) -> Tuple[bool, bool]:
        """Return (is_settlement, is_fail). Evaluated BEFORE combat to avoid decorative 'EPENFT:O' confusion."""
        if "CTRL" in corpus or "/10" in corpus:
            return False, False
        if any(k in corpus for k in ["挑戰失敗", "挑失敗", "挑战失败", "失敗", "失败"]):
            return True, True
        if "TIP" in corpus and any(k in corpus for k in ["下一步", "強化記憶碎片", "强化记忆碎片", "戰鬥員潛力", "战斗员潜力"]):
            return True, True
        is_prep = any(k in corpus for k in ["第1隊", "第1隧", "第1队", "存檔資料", "存檔餐料", "存档资料"])
        if not is_prep and (
            any(k in corpus for k in ["挑戰成功", "挑成功", "挑战成功", "繼續挑戰", "继续挑战"])
            or ("完成關卡" in corpus or "完成关卡" in corpus)
        ):
            return True, False
        return False, False

    @staticmethod
    def _count_unfilled_star_blobs(img: Optional[np.ndarray], rx: float, ry: float) -> int:
        """Count distinct dark star icons under a map node (returns 3 for 3-star stages, 5 for 5-star final stage)."""
        if img is None or getattr(img, "size", 0) == 0:
            return 3
        h, w = img.shape[:2]
        y1, y2 = max(0, int((ry + 0.060) * h)), min(h, int((ry + 0.145) * h))
        x1, x2 = max(0, int((rx - 0.065) * w)), min(w, int((rx + 0.065) * w))
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return 3
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 2] < 85) & (hsv[:, :, 1] < 80)).astype(np.uint8) * 255
        _n, _labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        min_area = max(15, int(150 * (w * h) / (2560.0 * 1600.0)))
        return sum(1 for s in stats[1:] if s[4] >= min_area)

    def _find_unstarred_stage(self, img: Optional[np.ndarray], state=None) -> Optional[Tuple[str, float, float]]:
        """Find the lowest-numbered unlocked stage node with 0 stars (unfilled dark stars, zero purple stars)."""
        if img is None or getattr(img, "size", 0) == 0:
            return None
        h, w = img.shape[:2]
        targets = getattr(state, "targets", None) or []
        if not targets and getattr(self.ctx, "vision", None) is not None:
            targets = self.ctx.vision.locate_all_texts(img, min_score=0.35)

        nodes = []
        for t in targets:
            txt = (getattr(t, "text", "") or "").strip()
            rx, ry = getattr(t, "center_rel", (0.0, 0.0))
            if re.fullmatch(r"0[1-9]|1[0-2]", txt) and 0.08 <= rx <= 0.90 and 0.28 <= ry <= 0.78:
                nodes.append((int(txt), txt, rx, ry))

        for num, label, rx, ry in sorted(nodes):
            y1, y2 = max(0, int((ry + 0.060) * h)), min(h, int((ry + 0.115) * h))
            x1, x2 = max(0, int((rx - 0.045) * w)), min(w, int((rx + 0.045) * w))
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            total_px = float(crop.shape[0] * crop.shape[1])
            dark_pixels = int(np.count_nonzero((hsv[:, :, 2] < 85) & (hsv[:, :, 1] < 80)))
            purple_pixels = int(
                np.count_nonzero((hsv[:, :, 0] >= 120) & (hsv[:, :, 0] <= 170) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 140))
            )
            dark_ratio = dark_pixels / total_px
            purple_ratio = purple_pixels / total_px
            # Only fight stages with 0 stars (unfilled dark stars, no glowing purple stars)
            if dark_ratio >= 0.015 and purple_ratio < 0.015:
                star_blobs = self._count_unfilled_star_blobs(img, rx, ry)
                self._current_stage_stars = 5 if (star_blobs >= 4 or num >= 8) else 3
                return label, rx, ry
        return None

    def _select_support_effects(self) -> None:
        """Open Team 1 and Team 2 support effect drawers and pick configured options."""
        logger.info(
            f"【超空间流域】配置饰品支援效果：第1队=#{self.team1_effect}，第2队=#{self.team2_effect}..."
        )
        self.ctx.input.click_rel(*self.TEAM1_SLOT, delay_after=0.9, label="【超空间流域】打开1队支援效果")
        self.ctx.input.click_rel(
            self.EFFECT_X, self.EFFECT_Y[self.team1_effect], delay_after=0.6,
            label=f"【超空间流域】选择1队效果#{self.team1_effect}",
        )
        self.ctx.input.click_rel(*self.EFFECT_CONFIRM, delay_after=0.8, label="【超空间流域】确认1队支援")

        self.ctx.input.click_rel(*self.TEAM2_SLOT, delay_after=0.9, label="【超空间流域】打开2队支援效果")
        self.ctx.input.click_rel(
            self.EFFECT_X, self.EFFECT_Y[self.team2_effect], delay_after=0.6,
            label=f"【超空间流域】选择2队效果#{self.team2_effect}",
        )
        self.ctx.input.click_rel(*self.EFFECT_CONFIRM, delay_after=0.8, label="【超空间流域】确认2队支援")
        self._effects_configured = True

    @staticmethod
    def _has_battle_ep(state) -> bool:
        """Only treat standalone left-rail 'EP' token as a combat indicator (ignore decorative 'EPENFT:O')."""
        for t in (getattr(state, "targets", None) or []):
            txt = (getattr(t, "text", "") or "").strip().upper()
            rx, ry = getattr(t, "center_rel", (1.0, 0.0))
            if txt == "EP" and rx < 0.15 and ry > 0.55:
                return True
        return False

    def step(self, game_state) -> None:
        if self.is_finished:
            return

        frame = getattr(game_state, "frame", None)
        img = getattr(frame, "raw_bgr", None) if frame is not None else None
        if img is None:
            img = self.ctx.capture.capture()
        raw_texts = getattr(game_state, "raw_texts", None) or []
        corpus = " ".join(raw_texts)

        # 1. Settlement screen (check BEFORE battle to avoid decorative top HUD 'EPENFT:O')
        is_settle, is_fail = self._is_settlement(corpus)
        if is_settle:
            self._effects_configured = False
            m_stage = re.search(r"第\s*(\d{1,2})\s*流域", corpus)
            if m_stage:
                self._current_stage = f"{int(m_stage.group(1)):02d}"
            is_final_5star = (
                (self._current_stage_stars >= 4)
                or (self._current_stage is not None and int(self._current_stage) >= 8)
                or ("第8流域" in corpus)
            )
            if is_fail:
                self.ctx.input.click_rel(0.875, 0.875, delay_after=1.5, label="【超空间流域】确认失败结算")
                # 失败弹窗为两段（挑戰失敗 -> TIP 下一步），若第二段出现再点一次确认直接回到地图
                if any(k in corpus for k in ["挑戰失敗", "挑失敗", "挑战失败", "失敗", "失败"]):
                    self.ctx.input.click_rel(0.875, 0.875, delay_after=1.8, label="【超空间流域】关闭失败TIP提示")
                if not self._settled_current_run:
                    self._settled_current_run = True
                    if is_final_5star:
                        logger.warning("【超空间流域】5星关卡挑战失败，按规则不重试、直接停止！")
                        if self.stop_on_fail:
                            self.is_finished = True
                    else:
                        key = self._current_stage or "unknown"
                        fails = self._stage_fail_counts.get(key, 0) + 1
                        self._stage_fail_counts[key] = fails
                        if fails <= self.max_retries:
                            logger.warning(
                                f"【超空间流域】3星关卡 {key} 挑战失败，按规则重打（第 {fails}/{self.max_retries} 次重试）..."
                            )
                        else:
                            logger.warning(
                                f"【超空间流域】3星关卡 {key} 重打已达上限 ({self.max_retries} 次)，自动停止。"
                            )
                            if self.stop_on_fail:
                                self.is_finished = True
                return
            if not self._settled_current_run:
                self._settled_current_run = True
                if self._current_stage:
                    self._stage_fail_counts.pop(self._current_stage, None)
                logger.info(f"【超空间流域】关卡 {self._current_stage or ''} 挑战成功！点击【確認】返回次元黄昏地图...")
            self.ctx.input.click_rel(0.875, 0.875, delay_after=2.0, label="【超空间流域】确认胜利结算")
            return

        # 2. Save Data Config screen (存檔資料配置 -> 進入)
        if (
            any(k in corpus for k in ["存檔資料配置", "存檔餐料配置", "存档资料配置"])
            and any(k in corpus for k in ["進入", "进入", "TB", "預設", "頂設"])
        ):
            logger.info("【超空间流域】当前在【存檔資料配置】，点击右下【進入】开始战斗...")
            self.ctx.input.click_rel(0.880, 0.873, delay_after=2.5, label="【超空间流域】進入战斗")
            return

        # 3. Support effect picker drawer open (1隊支援效果 / 2隊支援效果)
        if any(k in corpus for k in ["1隊支援效果", "1隧支援效果", "2隊支援效果", "2隧支援效果", "選擇支援效果", "遥撑支援效果"]):
            eff = self.team1_effect if ("1隊" in corpus or "1隧" in corpus or "1队" in corpus) else self.team2_effect
            self.ctx.input.click_rel(self.EFFECT_X, self.EFFECT_Y[eff], delay_after=0.6, label=f"【超空间流域】选择支援#{eff}")
            self.ctx.input.click_rel(*self.EFFECT_CONFIRM, delay_after=0.8, label="【超空间流域】确认支援效果")
            return

        # 4. Stage Prep screen (第N流域: 第1隊 + 第2隊 + 存檔資料配置)
        if (
            any(k in corpus for k in ["第1隊", "第1隧", "第1队"])
            and any(k in corpus for k in ["存檔資料配置", "存檔餐料配置", "存档资料配置"])
        ):
            self._settled_current_run = False
            m_stage = re.search(r"第\s*(\d{1,2})\s*流域", corpus)
            if m_stage:
                self._current_stage = f"{int(m_stage.group(1)):02d}"
            obj_lines = sum(
                1 for t in (getattr(game_state, "targets", None) or [])
                if getattr(t, "center_rel", (1.0, 0.0))[0] < 0.25
                and 0.35 <= getattr(t, "center_rel", (1.0, 0.0))[1] <= 0.72
                and any(k in (getattr(t, "text", "") or "") for k in ("完成關卡", "完成关卡", "回合"))
            )
            if obj_lines >= 4 or (self._current_stage is not None and int(self._current_stage) >= 8):
                self._current_stage_stars = 5
            elif obj_lines in (1, 2, 3) and self._current_stage_stars < 4:
                self._current_stage_stars = 3
            if not self._effects_configured:
                self._select_support_effects()
            logger.info("【超空间流域】支援效果已就绪，点击【存檔資料配置】...")
            self.ctx.input.click_rel(0.865, 0.873, delay_after=1.5, label="【超空间流域】打开存檔資料配置")
            return

        screen_name = getattr(getattr(game_state, "screen", None), "name", "")
        conf = float(getattr(game_state, "confidence", 0.0) or 0.0)

        # 5. Dimensional Twilight Stage Map (checked BEFORE combat so 1% observer BATTLE guesses never misclick)
        if (
            any(k in corpus for k in ["次元黃昏", "次元黄昏"])
            and any(k in corpus for k in ["支援效果", "次元同步", "商店"])
        ):
            self._effects_configured = False
            self._settled_current_run = False
            target = self._find_unstarred_stage(img, game_state)
            if target is None:
                logger.info("【超空间流域】当前无未打星星关卡，全部处理完毕，自动停止！")
                self.is_finished = True
                return
            label, rx, ry = target
            self._current_stage = label
            logger.info(
                f"【超空间流域】选中无星星关卡 {label} ({self._current_stage_stars}星关, {rx:.3f}, {ry:.3f}) -> 进入配队..."
            )
            self.ctx.input.click_rel(rx, ry, delay_after=1.5, label=f"【超空间流域】选择关卡 {label}")
            return

        # 6. Hyperspace Sub-Hub (次元黎明 vs 次元黃昏)
        if any(k in corpus for k in ["次元黎明"]) and any(k in corpus for k in ["次元黃昏", "次元黄昏"]):
            logger.info("【超空间流域】当前在流域入口，点击进入【次元黃昏】...")
            self.ctx.input.click_rel(0.711, 0.697, delay_after=2.0, label="【超空间流域】进入次元黃昏")
            return

        # 7. Simulation menu (模擬 -> 超空間的流域)
        if any(k in corpus for k in ["超空間的流域", "超空间的流域", "超空間流域"]) and any(k in corpus for k in ["模擬", "模凝", "模拟", "螺旋塔", "全力", "次元黃昏", "次元黄昏"]):
            logger.info("【超空间流域】当前在模擬菜单，点击进入【超空間的流域】...")
            self.ctx.input.click_rel(0.383, 0.672, delay_after=2.0, label="【超空间流域】进入超空間的流域")
            return

        # 8. Home Lobby
        if screen_name == "HOME_LOBBY" or any(k in corpus for k in ["方舟都市", "特務"]):
            logger.info("【超空间流域】当前在大厅，优先按快捷键 3 进入【模擬】...")
            if not self.ctx.input.send_key(KEYS["3"], delay_after=2.0, label="【超空间流域】按3进入模擬"):
                self.ctx.input.click_rel(0.899, 0.368, delay_after=2.0, label="【超空间流域】点击模擬")
            return

        # 9. In-battle popups & combat (Native AUTO + 2X speed)
        if any(w in corpus for w in ["結束這回合", "结束这回合", "可用的卡牌"]):
            self.ctx.input.tap_action("confirm", delay_after=1.5, label="【超空间流域】确认结束回合")
            return
        if any(w in corpus for w in ["點數不足", "点数不足", "自我意識點數"]):
            self.ctx.input.tap_action("cancel", delay_after=1.0, label="【超空间流域】取消选牌(ESC)")
            return
        if self.battle_mgr.is_card_discover_screen(img, game_state):
            self.battle_mgr.handle_card_discover_selection(img, game_state)
            return

        if "CTRL" in corpus or "/10" in corpus or self._has_battle_ep(game_state) or (screen_name == "BATTLE" and conf >= 20.0):
            self._settled_current_run = False
            self.battle_mgr.play_round(game_state, raw_img=img)
            time.sleep(1.5)
            return

        # 10. Transition / dialogue fallback
        if "SPACE" in corpus:
            self.ctx.input.tap_action("advance_dialogue", delay_after=1.0)
        else:
            time.sleep(1.0)
