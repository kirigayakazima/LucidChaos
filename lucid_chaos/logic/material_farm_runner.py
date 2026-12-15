"""
Standalone Simulation Training material farming runner (刷材料 · 模擬戰鬥訓練).

Supports farming any category/stage in SIM_CATEGORIES (defaults to 潛力材料—正義),
automatically scrolls below-the-fold stage lists, adjusts battle efficiency when
remaining stamina or max_runs requires fewer multiplier stacks, fights with
BattleManager (16:10-safe native AUTO + CTRL 2X), and enforces strict prohibition
against crystal stamina refills.
"""

import logging
import time
from types import SimpleNamespace
from typing import Any, Dict, Optional

import win32con

from ..core.frame import FrameContext
from ..core.keys import KEYS
from ..state.screen_state import ScreenState
from .battle_manager import BattleManager
from .daily_runner import (
    PREP_STAMINA_PLUS_POS,
    SIM_CATEGORIES,
    TOP_BACK_POS,
    TOP_HOME_POS,
    adjust_prep_efficiency_and_enter,
    classify_outer_scene,
    dismiss_stamina_refill_modal,
    handle_stamina_refill_modal,
    is_sim_battle,
    is_sim_settlement,
    is_stamina_refill_modal,
    parse_stamina,
    prep_stage_matches,
    select_sim_training_stage,
)

logger = logging.getLogger("MaterialFarm")


class MaterialFarmRunner:
    """Dedicated FSM runner for farming Simulation Training material stages."""

    def __init__(self, ctx, config: Dict[str, Any], battle_mgr: Optional[BattleManager] = None):
        self.ctx = ctx
        self.config = config
        self.mat_cfg = config.get("material_farm", {}) if isinstance(config, dict) else {}
        self.battle_mgr = battle_mgr or BattleManager(ctx)

        self.cat_key = str(self.mat_cfg.get("sim_category", "potential"))
        if self.cat_key not in SIM_CATEGORIES:
            self.cat_key = "potential"
        self.cat = SIM_CATEGORIES[self.cat_key]
        self.cost = int(self.cat.get("cost", 20))
        self.stages = self.cat.get("stages", [])
        stage_name = str(self.mat_cfg.get("sim_stage", "正義")).strip()
        self.stage_cfg = next(
            (s for s in self.stages if s["name"] == stage_name),
            self.stages[0] if self.stages else None,
        )
        self.max_runs = int(self.mat_cfg.get("max_runs", 0) or 0)
        self.auto_refill_stamina = bool(self.mat_cfg.get("auto_refill_stamina", True))
        raw_slots = self.mat_cfg.get("refill_slots", [1, 2, 3])
        self.refill_slots = [s for s in (raw_slots or ()) if s in (1, 2, 3)] or [1, 2, 3]

        self.is_finished = False
        self._runs_done = 0
        self._last_efficiency = 1
        self._settled_current_run = False
        self._refill_exhausted = False
        self._refill_select_attempts = 0
        self._in_sim_battle = False
        self._battle_last_seen_ts = 0.0
        self.last_scene_tag = "MAT_INIT"

    def step(self, game_state=None) -> bool:
        if self.is_finished:
            return True

        frame = getattr(game_state, "frame", None) if game_state is not None else None
        if frame is None or not getattr(frame, "valid", False):
            img = self.ctx.capture.capture()
            if img is None:
                time.sleep(0.4)
                return False
            frame = FrameContext.from_image(img, ocr=self.ctx.vision)

        img = frame.img
        targets = list(frame.targets)
        texts = [t.text for t in targets]
        corpus = " ".join(texts)
        self.last_scene_tag = classify_outer_scene(corpus, targets, game_state=game_state)

        # 0. Safety modals: settings guard + strict crystal-refill prohibition
        if any(w in corpus for w in ("圖像設定", "图像设定", "解析度", "全螢幕")):
            logger.warning("【刷材料】检测到设置弹窗意外开启 -> 按 ESC 关闭...")
            self.ctx.input.send_key(win32con.VK_ESCAPE, delay_after=1.0)
            return True

        if is_stamina_refill_modal(corpus):
            res = handle_stamina_refill_modal(
                self.ctx,
                img,
                targets,
                corpus,
                allow_non_crystal_refill=(self.auto_refill_stamina and not self._refill_exhausted),
                allowed_slots=self.refill_slots,
                log_prefix="【刷材料】",
            )
            if res == "selecting":
                self._refill_select_attempts += 1
                if self._refill_select_attempts >= 3:
                    logger.warning("【刷材料】补体道具选中校验连续超限，安全退出（严禁水晶补体）...")
                    dismiss_stamina_refill_modal(self.ctx, log_prefix="【刷材料】")
                    self._refill_exhausted = True
                    self.is_finished = True
            elif res == "refilled":
                self._refill_select_attempts = 0
            elif res in ("exhausted", "dismissed"):
                self._refill_exhausted = True
                self.is_finished = True
            return True

        # 1. In-battle modals & combat (16:10 safe BattleManager native AUTO + CTRL 2X)
        if any(w in corpus for w in ("結束這回合", "结束这回合", "可用的卡牌")):
            self.ctx.input.tap_action("confirm", delay_after=1.2, label="【刷材料】确认结束回合")
            return True
        if any(w in corpus for w in ("點數不足", "点数不足", "自我意識點數")):
            self.ctx.input.tap_action("cancel", delay_after=0.8, label="【刷材料】取消选牌(ESC)")
            return True

        gs = game_state if game_state is not None else SimpleNamespace(
            raw_texts=texts, targets=targets, screen=ScreenState.BATTLE, frame=frame
        )
        if self.battle_mgr.is_card_discover_screen(img, gs):
            self.battle_mgr.handle_card_discover_selection(img, gs)
            return True

        if is_sim_battle(targets, corpus, game_state=game_state) and not is_sim_settlement(corpus):
            self._settled_current_run = False
            self._in_sim_battle = True
            self._battle_last_seen_ts = time.time()
            self.battle_mgr.play_round(gs, raw_img=img)
            time.sleep(1.2)
            return True

        # 2. Battle settlement screen
        if is_sim_settlement(corpus):
            self._in_sim_battle = False
            stam = parse_stamina(texts)
            cur_stam = stam[0] if stam else 0
            max_stam = stam[1] if stam else 245

            if any(k in corpus for k in ("失敗", "失败", "挑戰失敗")):
                logger.warning("【刷材料】关卡挑战失败，点击【確認】退出并停止...")
                self.ctx.input.click_rel(0.880, 0.875, delay_after=2.0, label="【刷材料】确认失败退出")
                self.is_finished = True
                return True

            if not self._settled_current_run:
                self._settled_current_run = True
                self._runs_done += max(1, self._last_efficiency)
                logger.info(
                    f"【刷材料】累计完成 {self._runs_done} 次"
                    + (f"/{self.max_runs}" if self.max_runs > 0 else "")
                    + f" ({self.stage_cfg['name'] if self.stage_cfg else self.cat_key})，当前体力 {cur_stam}/{max_stam}..."
                )

            reached_limit = self.max_runs > 0 and self._runs_done >= self.max_runs
            if reached_limit:
                logger.info(f"【刷材料】已达指定次数 ({self._runs_done}/{self.max_runs})，点击【確認】退出结算...")
                self.ctx.input.click_rel(0.880, 0.875, delay_after=2.0, label="【刷材料】確認退出")
                self.is_finished = True
                return True

            if cur_stam < self.cost:
                if self.auto_refill_stamina and not self._refill_exhausted:
                    logger.info(f"【刷材料】剩余体力 {cur_stam} < {self.cost}，点击【確認】回备战界面补体（仅限前3格非水晶）...")
                    self.ctx.input.click_rel(0.880, 0.875, delay_after=2.0, label="【刷材料】確認回备战补体")
                    return True
                logger.info(f"【刷材料】体力不足单次消耗 ({cur_stam} < {self.cost})，点击【確認】退出结算（严禁补体）...")
                self.ctx.input.click_rel(0.880, 0.875, delay_after=2.0, label="【刷材料】確認退出")
                self.is_finished = True
                return True

            remaining_runs = (self.max_runs - self._runs_done) if self.max_runs > 0 else 999
            if cur_stam >= self._last_efficiency * self.cost and remaining_runs >= self._last_efficiency:
                self._settled_current_run = False
                self._in_sim_battle = True
                self._battle_last_seen_ts = time.time()
                logger.info(f"【刷材料】体力充足 ({cur_stam}/{max_stam})，点击【重新開始】继续刷取...")
                self.ctx.input.click_rel(0.660, 0.875, delay_after=2.2, label="【刷材料】重新開始")
                return True

            # Efficiency multiplier needs lowering before next battle -> exit to prep screen
            logger.info("【刷材料】剩余体力/次数需下调戰鬥效率倍率，先退出结算回备战界面调整...")
            self.ctx.input.click_rel(0.880, 0.875, delay_after=2.0, label="【刷材料】回备战调倍率")
            return True

        # 3. Prep screen (配置隊伍 + 進入)
        if any(k in corpus for k in ("配置隊伍", "配置隧伍", "配置伍", "配置队伍")):
            self._settled_current_run = False
            self._in_sim_battle = False
            if self.stage_cfg and not prep_stage_matches(targets, self.cat_key, self.stage_cfg):
                logger.warning(f"【刷材料】当前备战关卡与设定【{self.stage_cfg['name']}】不符，点击返回重选...")
                self.ctx.input.click_rel(*TOP_BACK_POS, delay_after=1.4, label="【刷材料】返回重选副本")
                return True
            if self.max_runs > 0 and self._runs_done >= self.max_runs:
                logger.info(f"【刷材料】已完成设定次数 ({self._runs_done}/{self.max_runs})，安全停止。")
                self.is_finished = True
                return True

            stam = parse_stamina(texts)
            cur_stam = stam[0] if stam is not None else None
            remaining = (self.max_runs - self._runs_done) if self.max_runs > 0 else None
            max_allowed = remaining * self.cost if remaining is not None else None
            stage_label = self.stage_cfg["name"] if self.stage_cfg else self.cat_key

            action, eff_used = adjust_prep_efficiency_and_enter(
                self.ctx,
                targets,
                corpus,
                cur_stam,
                self.cost,
                stage_label,
                max_allowed_stam=max_allowed,
                log_prefix="【刷材料】",
            )
            if action == "insufficient":
                if self.auto_refill_stamina and not self._refill_exhausted:
                    logger.info(
                        f"【刷材料】当前体力 {stam[0]}/{stam[1]} < {self.cost}，点击右上角【+】打开补体弹窗（仅限前3格非水晶）..."
                    )
                    self.ctx.input.click_rel(*PREP_STAMINA_PLUS_POS, delay_after=1.2, label="【刷材料】打开补体弹窗(+)")
                    return True
                logger.info(f"【刷材料】当前自然体力 {stam[0]}/{stam[1]} < {self.cost}，严格禁止补体，任务完成！")
                self.is_finished = True
                return True
            if action == "entered":
                self._last_efficiency = max(1, eff_used)
                self._in_sim_battle = True
                self._battle_last_seen_ts = time.time()
            return True

        # 4. 戰鬥訓練 stage list (left category + right scrollable cards)
        if any(k in corpus for k in ("内容介绍", "內容介紹", "記憶碎片", "潛力", "潜力", "成長", "成长")) and any(
            k in corpus for k in ("20", "30", "60")
        ):
            self._in_sim_battle = False
            select_sim_training_stage(self.ctx, targets, self.cat_key, self.cat, self.stage_cfg, log_prefix="【刷材料】")
            return True

        # 5. 模擬 hub (戰鬥訓練 / 超空間的流域 / 哀嚎螺旋塔)
        if any(k in corpus for k in ("戰鬥訓練", "战斗训练", "超空間的流域", "哀嚎螺旋塔", "哀濠螺旋塔")):
            self._in_sim_battle = False
            logger.info("【刷材料】进入模擬第 1 项【戰鬥訓練】...")
            self.ctx.input.click_rel(0.145, 0.550, delay_after=1.6, label="【刷材料】戰鬥訓練")
            return True

        # 6. Lobby
        if "方舟都市" in corpus and any(k in corpus for k in ("卡厄思", "模擬", "模凝", "救援", "故事")):
            self._in_sim_battle = False
            stam = parse_stamina(texts)
            if stam is not None and stam[0] < self.cost and (not self.auto_refill_stamina or self._refill_exhausted):
                logger.info(f"【刷材料】大厅检测到体力 {stam[0]}/{stam[1]} < {self.cost}，直接安全停止。")
                self.is_finished = True
                return True
            logger.info("【刷材料】在大厅界面，优先按快捷键 3 进入【模擬】...")
            if not self.ctx.input.send_key(KEYS["3"], delay_after=1.6, label="【刷材料】按3进入模擬"):
                self.ctx.input.click_rel(0.899, 0.368, delay_after=1.6, label="【刷材料】点击模擬")
            return True

        if not corpus.strip():
            self.ctx.input.click_rel(0.50, 0.50, delay_after=0.8)
            return True

        # Battle animation / wave transition guard: never click Home mid-combat
        if self._in_sim_battle and (time.time() - self._battle_last_seen_ts) < 25.0:
            logger.info("【刷材料】模拟战动画/切波过渡中，等待战斗界面稳定（禁止中途返回主页）...")
            time.sleep(0.8)
            return True

        # Fallback: return to lobby via top-right Home icon
        self.ctx.input.click_rel(*TOP_HOME_POS, delay_after=1.6, label="【刷材料】返回主页")
        return True
