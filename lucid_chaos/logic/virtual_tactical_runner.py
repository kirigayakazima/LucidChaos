"""
Virtual Tactical Simulation Runner (活動 · 虛擬戰術模擬自动化状态机).
Automates character trial stages where native AUTO is locked:
  1. Enters 活動 -> 虛擬戰術模擬 from Lobby or switches tab on Activity Hub.
  2. Iterates character slots (1..4), skipping slots already marked 「完成」.
  3. Closes opening Character Guide modal [X], enables 2X speed (CTRL),
     plays manual turns via BattleManager (with allow_enhance=True & 0-cost priority).
  4. Confirms victory settlement and claims the preview reward automatically.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import win32con

from .battle_manager import BattleManager

logger = logging.getLogger("VirtualTacticalRunner")


class VirtualTacticalRunner:
    """State runner for Event -> Virtual Tactical Simulation (活動 · 虛擬戰術模擬)."""

    SLOT_POSITIONS: List[Tuple[float, float]] = [
        (0.755, 0.515),
        (0.818, 0.515),
        (0.880, 0.515),
        (0.942, 0.515),
    ]

    def __init__(self, ctx, config: Dict[str, Any], battle_mgr: Optional[BattleManager] = None):
        self.ctx = ctx
        self.config = config or {}
        vt_cfg = (self.config.get("virtual_tactical", {}) or {}) if isinstance(self.config, dict) else {}

        self.auto_claim_rewards: bool = bool(vt_cfg.get("auto_claim_rewards", True))
        self.allow_enhance: bool = bool(vt_cfg.get("allow_enhance", True))
        self.max_slots: int = max(1, min(len(self.SLOT_POSITIONS), int(vt_cfg.get("max_slots", 4))))

        self.battle_mgr: BattleManager = battle_mgr or BattleManager(ctx)
        self.is_finished: bool = False
        self._slot_idx: int = 0
        self._in_battle: bool = False
        self._pending_claim: bool = False
        self._hub_scroll_ticks: int = 0
        self._slot_fails: Dict[int, int] = {}

    def _is_reward_completed(self, img: Optional[np.ndarray], state=None) -> bool:
        """Check whether the currently selected trial character already shows 「完成」 on the reward bar."""
        if state is not None:
            for t in (getattr(state, "targets", None) or []):
                txt = (getattr(t, "text", "") or "").strip()
                rx, ry = getattr(t, "center_rel", (0.0, 0.0))
                if "完成" in txt and 0.65 <= rx <= 0.88 and 0.65 <= ry <= 0.85:
                    return True
        if img is None or getattr(img, "size", 0) == 0:
            return False
        h, w = img.shape[:2]
        crop = img[int(0.66 * h):int(0.84 * h), int(0.68 * w):int(0.86 * w)]
        if crop.size == 0:
            return False
        ocr_hits = self.ctx.vision.locate_all_texts(crop, min_score=0.35)
        return any("完成" in (getattr(t, "text", "") or "") for t in ocr_hits)

    @staticmethod
    def _is_event_page(corpus: str) -> bool:
        if "EP" in corpus or "/10" in corpus:
            return False
        if any(k in corpus for k in (
            "戰鬥失敗", "战斗失败", "失敗", "失败", "信號消失", "信号消失", "信媒消失",
            "沒有獲得的戰利品", "没有获得的战利品", "利品",
            "MVP", "勝利", "胜利", "戰鬥結束", "战斗结束",
        )):
            return False
        return any(k in corpus for k in [
            "虛擬戰術模擬", "虚拟战术模拟", "虚擬戟術模凝", "虛凝戟術模凝", "虚凝戟術模凝",
            "開始體驗", "开始体验", "前往救援",
        ])

    @staticmethod
    def _is_activity_hub(corpus: str) -> bool:
        if "EP" in corpus or "/10" in corpus:
            return False
        return any(k in corpus for k in ["推薦活動", "推荐活动", "定期活動", "定期活动", "活動"])

    def step(self, game_state) -> None:
        if self.is_finished:
            return

        frame = getattr(game_state, "frame", None)
        img = getattr(frame, "raw_bgr", None) if frame is not None else None
        if img is None:
            img = self.ctx.capture.capture()
        raw_texts = getattr(game_state, "raw_texts", None) or []
        corpus = " ".join(raw_texts)

        # 1. Reward / item detail popup (獲得道具 / 點擊畫面可關閉視窗 / 持有數量)
        if any(k in corpus for k in ["獲得道具", "获得道具", "點擊畫面可關閉視窗", "点击画面可关闭视窗"]):
            logger.info("【虚拟战术模拟】关闭奖励弹窗 (ENTER)...")
            self.ctx.input.send_key(win32con.VK_RETURN, delay_after=1.2, label="【虚拟战术模拟】关闭奖励弹窗")
            return
        if any(k in corpus for k in ["持有數量", "持有数量", "通行證", "通行证", "阿爾基亞"]):
            logger.info("【虚拟战术模拟】检测到道具详情/通行证浮层，按 ESC 关闭...")
            self.ctx.input.send_key(win32con.VK_ESCAPE, delay_after=1.2, label="【虚拟战术模拟】ESC关闭浮层")
            return

        # 2. Trial Character Guide Modal [X]
        if self.battle_mgr.is_trial_guide_modal(img, game_state):
            self.battle_mgr.close_trial_guide_modal(img)
            return

        # 3. Victory / Defeat Settlement screen
        is_defeat = any(k in corpus for k in ["戰鬥失敗", "战斗失败", "失敗", "失败", "信號消失", "信号消失", "信媒消失"])
        if (
            (is_defeat or any(k in corpus for k in ["MVP", "勝利", "胜利", "戰鬥結束", "战斗结束", "獲得的戰利品", "没有獲得的", "沒有獲得的", "利品"]))
            and "EP" not in corpus
            and "/10" not in corpus
            and "結束這回合" not in corpus
            and not self._is_event_page(corpus)
            and not self._is_activity_hub(corpus)
        ):
            if is_defeat:
                fails = self._slot_fails.get(self._slot_idx, 0) + 1
                self._slot_fails[self._slot_idx] = fails
                logger.warning(f"【虚拟战术模拟】体验关战败结算 (slot={self._slot_idx + 1}, fails={fails})，按 ENTER 返回活动页...")
                if fails >= 2:
                    logger.warning(f"【虚拟战术模拟】第 {self._slot_idx + 1} 号角色连续战败 {fails} 次，跳过该槽位...")
                    self._slot_idx += 1
                self._pending_claim = False
            else:
                logger.info("【虚拟战术模拟】体验关已胜利结算，按 ENTER 返回活动页...")
                self._pending_claim = True
            self.ctx.input.send_key(win32con.VK_RETURN, delay_after=1.8, label="【虚拟战术模拟】确认结算")
            self._in_battle = False
            return

        # 4. In-battle popups & combat
        if any(w in corpus for w in ["結束這回合", "结束这回合", "可用的卡牌"]):
            self.ctx.input.tap_action("confirm", delay_after=1.5, label="【虚拟战术模拟】确认结束回合")
            return
        if any(w in corpus for w in ["點數不足", "点数不足", "自我意識點數"]):
            self.ctx.input.tap_action("cancel", delay_after=1.0, label="【虚拟战术模拟】取消选牌(ESC)")
            return
        if self.battle_mgr.is_card_discover_screen(img, game_state):
            self.battle_mgr.handle_card_discover_selection(img, game_state)
            return

        screen_name = getattr(getattr(game_state, "screen", None), "name", "")
        has_real_battle_hud = (
            "EP" in corpus or "/10" in corpus or "CTRL" in corpus
            or (self._in_battle and screen_name == "BATTLE" and not self._is_event_page(corpus) and not self._is_activity_hub(corpus))
        )
        if has_real_battle_hud:
            self._in_battle = True
            self.battle_mgr.play_round(game_state, raw_img=img, allow_enhance=self.allow_enhance)
            time.sleep(1.2)
            return

        # 5. On Virtual Tactical Simulation event page
        if self._is_event_page(corpus):
            if self._pending_claim and self.auto_claim_rewards:
                logger.info("【虚拟战术模拟】战后返回活动页，自动领取预览奖励...")
                self.ctx.input.click_rel(0.746, 0.743, delay_after=1.5, label="【虚拟战术模拟】领取预览奖励")
                self.ctx.input.send_key(win32con.VK_RETURN, delay_after=1.2, label="【虚拟战术模拟】确认奖励弹窗")
                self._pending_claim = False
                return

            if self._slot_idx >= self.max_slots:
                logger.info("【虚拟战术模拟】全部体验角色已遍历完成并领奖！")
                self.is_finished = True
                return

            sx, sy = self.SLOT_POSITIONS[self._slot_idx]
            logger.info(f"【虚拟战术模拟】选中第 {self._slot_idx + 1}/{self.max_slots} 号体验角色...")
            self.ctx.input.click_rel(sx, sy, delay_after=1.0, label=f"【虚拟战术模拟】选中角色#{self._slot_idx + 1}")
            check_img = self.ctx.capture.capture()
            if self._is_reward_completed(check_img):
                logger.info(f"【虚拟战术模拟】第 {self._slot_idx + 1} 号体验角色已完成，跳过...")
                self._slot_idx += 1
                return

            logger.info(f"【虚拟战术模拟】点击【開始體驗】进入第 {self._slot_idx + 1} 号角色关卡...")
            self.ctx.input.click_rel(0.835, 0.855, delay_after=2.5, label=f"【虚拟战术模拟】開始體驗#{self._slot_idx + 1}")
            self._in_battle = True
            return

        # 6. On Activity Hub (other activity tab active)
        if self._is_activity_hub(corpus):
            # 优先 OCR 定位左侧【虛擬戰術模擬】标签
            tab_hit = None
            for t in (getattr(game_state, "targets", None) or []):
                txt = (getattr(t, "text", "") or "").strip()
                rx, ry = getattr(t, "center_rel", (1.0, 1.0))
                if rx <= 0.28 and "特別" not in txt and "特别" not in txt and any(
                    k in txt for k in ("虛擬戰術", "虚拟战术", "戰術模擬", "战术模拟", "戟術模凝", "戰術模", "战术模")
                ):
                    tab_hit = (rx, ry, txt)
                    break
            if tab_hit is not None:
                logger.info(f"【虚拟战术模拟】OCR 定位活动标签「{tab_hit[2]}」({tab_hit[0]:.3f}, {tab_hit[1]:.3f})，点击进入...")
                self._hub_scroll_ticks = 0
                self.ctx.input.click_rel(tab_hit[0], tab_hit[1], delay_after=1.4, label="【虚拟战术模拟】点击活动标签")
                return
            self._hub_scroll_ticks += 1
            at_bottom = any(k in corpus for k in ("已完成活動", "已完成活动", "哀嚎螺旋塔", "零號系統", "零号系统"))
            scroll_up = at_bottom or ((self._hub_scroll_ticks // 3) % 2 == 1)
            if scroll_up:
                logger.info(f"【虚拟战术模拟】当前在活动总览，上滑左侧活动列表查找【虛擬戰術模擬】(tick={self._hub_scroll_ticks})...")
                self.ctx.input.drag_rel(0.11, 0.28, 0.11, 0.72, steps=10, duration=0.35, delay_after=1.2, label="【虚拟战术模拟】上滑活动列表")
            else:
                logger.info(f"【虚拟战术模拟】当前在活动总览，下滑左侧活动列表查找【虛擬戰術模擬】(tick={self._hub_scroll_ticks})...")
                self.ctx.input.drag_rel(0.11, 0.72, 0.11, 0.28, steps=10, duration=0.35, delay_after=1.2, label="【虚拟战术模拟】下滑活动列表")
            return

        # 7. On Home Lobby
        if screen_name == "HOME_LOBBY" or any(k in corpus for k in ["方舟都市", "模擬", "零號系統", "特務"]):
            logger.info("【虚拟战术模拟】当前在大厅，按 F1 打开活動界面...")
            self.ctx.input.send_key(win32con.VK_F1, delay_after=1.8, label="【虚拟战术模拟】打开活動(F1)")
            return

        # 8. Dialogue / transition fallback
        if "SPACE" in corpus:
            self.ctx.input.tap_action("advance_dialogue", delay_after=1.0)
        else:
            time.sleep(1.0)
