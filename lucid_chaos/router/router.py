"""
Global Scene Router (场景路由器).
Binds the Dynamic Scene Feature Scoring Pool to operational phase handlers:
- ROGUELIKE_MAP    -> PathPlanner.execute_branch_selection
- EVENT_CHOICE     -> NodeDecisionEngine.handle_event / in-scene search bubble
- EPIPHANY_CARDS   -> NodeDecisionEngine.handle_epiphany_selection
- BATTLE           -> BattleManager.play_round / StoryPusher.handle_battle
- CAMP_SHOP        -> NodeDecisionEngine.handle_camp
- EQUIP_ASSIGN     -> NodeDecisionEngine.handle_equip_selection
- STAGE_MAP        -> StoryPusher.handle_stage_map
- CUTSCENE_DIALOG  -> StoryPusher.handle_cutscene_dialog
- SETTLEMENT_LOOT  -> StoryPusher.handle_settlement / BattleManager.check_battle_ended
- UNKNOWN          -> Interstitial cruise click / leave button check
"""

import time
import logging
import re
import cv2
import numpy as np
import win32con
from typing import Dict, Any, Optional

from .scene_types import SceneType, SCENE_TO_SCREEN, text_locked_scene, OUTER_SCENES, DUNGEON_SCENES
from .scene_pool import ScenePoolClassifier, SceneResult
from ..core.keys import KEYS
from ..state.screen_state import GameState
from ..core.features import is_blank_frame, blank_stats

logger = logging.getLogger("SceneRouter")

class SceneRouter:
    def __init__(self, ctx, config: Dict[str, Any], story_pusher=None, node_engine=None, path_planner=None, battle_mgr=None):
        self.ctx = ctx
        self.config = config
        router_cfg = config.get("router", {})
        self.classifier = ScenePoolClassifier(
            min_threshold=router_cfg.get("min_threshold", 50.0),
            min_margin=router_cfg.get("min_margin", 15.0),
            max_jitter=router_cfg.get("max_jitter", 2),
        )
        self.story_pusher = story_pusher
        self.node_engine = node_engine
        # 2026/12/22：反查指针，让 NodeDecisionEngine.handle_shop 能读到本 router 的单局删牌计数（max_auto_deletions 上限共用同一个事实源）。
        try:
            if node_engine is not None:
                node_engine._remove_router = self
        except Exception:  # noqa: BLE001
            pass
        self.path_planner = path_planner
        self.battle_mgr = battle_mgr
        # 「谁说了算」：默认 observer（兼容无配置单测）；线上 config.json 设为 router 单真值
        cls_cfg = config.get("classification", {}) if isinstance(config, dict) else {}
        self.authority = cls_cfg.get("authority", "observer")
        self._phase = "outer"
        self._unknown_streak = 0
        self._remove_scroll_count = 0
        self._remove_cap_hits = 0
        self._remove_last_time = 0.0
        self._mem_cap_modal_streak = 0
        self._mem_cap_modal_last_ts = 0.0
        self._copy_hero_attempt = 0
        self._copy_hero_last_time = 0.0
        self._engrave_attempt = 0
        self._engrave_last_time = 0.0

    def classify_frame(self, frame, state: Optional[GameState] = None) -> SceneResult:
        """
        **唯一的场景判定入口**：吃 FrameContext（含本帧 OCR + 共用模板库）与 YOLO 版式框，
        产出单一结论 `(场景, 置信度, 证据)`。observer 不再参与"这是哪个场景"的判断。
        """
        if frame is None or not getattr(frame, "valid", False):
            return SceneResult(scene=SceneType.UNKNOWN, confidence=0.0)
        yolo_boxes = []
        try:
            from ..core.yolo_vision import YOLO_VISION
            if YOLO_VISION.is_det_ready:
                yolo_boxes = YOLO_VISION.detect_ui(frame.img, conf_thres=0.40)
        except Exception:  # noqa: BLE001
            pass
        locked = text_locked_scene(frame.corpus, yolo_boxes=yolo_boxes)
        if locked is not None:
            return SceneResult(scene=locked[0], confidence=100.0, second_scene=SceneType.UNKNOWN,
                               second_score=0.0, margin=100.0, all_scores={},
                               details={"text_lock": locked[1]})
        exclude = OUTER_SCENES if self._phase == "dungeon" else None
        return self.classifier.classify(
            frame.img, frame.corpus, frame.targets, exclude_scenes=exclude, yolo_boxes=yolo_boxes
        )

    def _record(self, state: GameState, decision: str, res: Optional[SceneResult] = None) -> None:
        """把本帧的决策写到 state 上（一行日志/诊断就能看清"这一帧到底判成什么、为什么"）。"""
        if state is None:
            return
        state.decision = decision
        if res is not None:
            state.route = res.scene
            state.scene_result = res

    def _reconcile_screen(self, state: GameState, res: SceneResult) -> None:
        """
        把 router 的结论挂到 state 上，并按配置决定「谁说了算」。

        - `state.route` / `state.scene_result` 始终记录 router 的结论（供 handler 与日志使用）
        - `classification.authority == "router"` 时，用映射把 `state.screen` 也改成路由结论
          （默认 "observer"：保持改造前的行为不变，只记录分歧，等真机验证后再切）
        """
        self._record(state, f"route:{res.scene.value}", res)

        mapped = SCENE_TO_SCREEN.get(res.scene)
        obs_screen = getattr(state, "screen", None)
        obs_conf = float(getattr(state, "confidence", 0.0) or 0.0)
        obs_conf_pct = obs_conf * 100.0 if obs_conf <= 1.0 else obs_conf      # 观察者是 0~1，路由是 0~100
        if mapped is not None and obs_screen is not None and obs_screen != mapped:
            if self.authority == "router":
                logger.debug(f"【判定分歧】observer={obs_screen.name}({obs_conf_pct:.0f}分) "
                             f"路由={res.scene.value}({res.confidence:.0f}分) -> 路由映射为 {mapped.name}"
                             f"（authority={self.authority}）")
            else:
                logger.info(f"【判定分歧】observer={obs_screen.name}({obs_conf_pct:.0f}分) "
                            f"路由={res.scene.value}({res.confidence:.0f}分) -> 路由映射为 {mapped.name}"
                            f"（authority={self.authority}）")
                # **谁分高听谁的**：观察者只是"另一个候选人"。
                # 真机教训（主人 2026/10/6）：肉鸽里的「注視希爾德的欲望」事件框，
                # 观察者判 VICTORY_SETTLEMENT(50)，路由判 局内互动事件(65)，
                # 旧逻辑无条件采信观察者 -> 去点"关闭橙色大按钮" -> 动作完全错（主人："搞麻了"）。
                if res.confidence > obs_conf_pct + 5.0:
                    logger.info(f"【判定裁决】路由分更高（{res.confidence:.0f} > 观察者 {obs_conf_pct:.0f}）"
                                f"-> 采用路由结论: {res.scene.value}")
                    state.screen = mapped
        if self.authority == "router" and mapped is not None:
            state.screen = mapped

    def dispatch_frame(self, frame, state: GameState) -> bool:
        """按 FrameContext 路由（与 dispatch 同一套逻辑，只是不再自己重新截图/OCR）。"""
        if frame is None or not getattr(frame, "valid", False):
            return False
        return self._dispatch_impl(frame.img, state, frame.corpus, list(frame.targets))

    def dispatch(self, raw_img: np.ndarray, state: GameState) -> bool:
        """
        Evaluate current frame in the dynamic scene pool and route to the winning handler.
        """
        if raw_img is None or raw_img.size == 0:
            return False

        text_corpus = " ".join(state.raw_texts)
        if state.raw_texts:
            try:
                from ..logic.roster_db import LIVE_ROSTER_DETECTOR
                LIVE_ROSTER_DETECTOR.observe_texts(state.raw_texts)
            except Exception:  # noqa: BLE001
                pass
        # 必须用 state.targets（不去重的完整列表）：elements 按 text 去重，
        # 「卡牌獎勵→選擇欲領取卡牌的戰鬥員」界面三个同名「等級」标签会只剩一个，
        # 打分池的「>=2 行」结构特征就永远命中不了。
        ocr_targets = (list(getattr(state, "targets", None) or [])
                       or (list(state.elements.values()) if state.elements
                           else self.ctx.vision.locate_all_texts(raw_img)))
        return self._dispatch_impl(raw_img, state, text_corpus, ocr_targets)

    def _dispatch_impl(self, raw_img: np.ndarray, state: GameState,
                       text_corpus: str, ocr_targets: list) -> bool:
        """真正的路由主体：dispatch 与 dispatch_frame 共用。"""

        # -------------------------------------------------------------
        # 压力风险追踪（2026/12/19 LV130 实锤）：战后崩溃画面显示
        # 「米卡的不安：牌組中移除自身卡牌時，自身壓力增加4」——删牌会涨压力。
        # 一旦 OCR 在任意画面读到该负面状态/精神异常预警，标记本局为压力风险，
        # 后续自动删牌一律跳过（见 is_remove_card_screen 的 delete_stress_guard）。
        # -------------------------------------------------------------
        try:
            _stress_kws = ("精神嚴重", "精神严重", "精神崩潰", "精神崩溃", "觸發精神異常", "触发精神异常")
            _debuff_hit = any(w in text_corpus for w in ("不安", "壓力增加", "压力增加", "壓力+", "压力+")) and any(
                w in text_corpus for w in ("壓力", "压力", "精神", "牌組", "牌组", "移除", "崩潰", "崩溃"))
            if not getattr(self, "_stress_risk_seen", False) and (_debuff_hit or any(w in text_corpus for w in _stress_kws)):
                self._stress_risk_seen = True
                logger.warning("【压力风险】OCR 读到精神/压力负面状态 -> 本局标记为压力风险，自动删牌将被禁止")
        except Exception:  # noqa: BLE001
            pass

        # -------------------------------------------------------------
        # Universal Safety Check: 过渡/全黑帧（进出关卡、剧情的淡入淡出）
        # 黑屏时所有评估器都是 0 分，防抖会沿用上一帧场景，于是"拿旧场景在黑屏上乱点"
        # （真机踩到：黑屏上拖动地图，直到看门狗 20 秒超时 ESC）。这里直接跳过，等画面恢复。
        # -------------------------------------------------------------
        if is_blank_frame(raw_img, targets=ocr_targets):
            mean, std = blank_stats(raw_img)
            self._unknown_streak = 0
            self._record(state, "skip:blank_frame")
            logger.info(f"【过渡帧】画面近乎全黑 (均值={mean:.1f}, 标准差={std:.1f}) 且无任何游戏文字，"
                        f"本轮不动作，等画面恢复...")
            return True

        # -------------------------------------------------------------
        # 非战斗误入护栏：戰鬥員列表/名册界面（2026/12/19 13:47 实锤）
        #   名册卡片网格让 eval_battle 拿到 80 分，智能出牌把角色名当手牌盲按 82 轮。
        #   eval_battle 已加硬否决；这里再兜底：OCR 看到名册特征就按 ESC 退回上一层。
        # -------------------------------------------------------------
        # 2026/12/19 P0 扩充：名册/角色档案（商紀）帧的 OCR 常只读出角色名或档案词，
        # 旧判据只认「戰鬥員列表/列表+等級」字样会漏（15:16–15:19 实锤 29 次误判）。
        # 统一用 evaluators.is_roster_or_profile（多角色名连片 / 档案词≥2 / 角色名+ID串）。
        try:
            from .evaluators import is_roster_or_profile as _is_rp
            _roster_hit, _rp_ev = _is_rp(text_corpus, ocr_targets or [])
        except Exception:  # noqa: BLE001
            _roster_hit = any(k in text_corpus for k in ("戰鬥員列表", "战斗员列表", "戟闺眞列表", "戟闺真列表", "戟闺真列表")) or (
                "列表" in text_corpus and any(k in text_corpus for k in ("等級", "等级", "培育", "同步", "共鳴", "共鸣", "全部"))
            )
            _rp_ev = {}
        if _roster_hit:
            _now_r = time.time()
            if _now_r - getattr(self, "_roster_back_ts", 0.0) > 3.0:
                self._roster_back_ts = _now_r
                logger.warning(f"【非战斗误入】检测到戰鬥員列表/角色档案界面 ({_rp_ev.get('kind', '')}) -> 按 ESC 返回上一层（绝不出牌）...")
                self._record(state, "safety:roster_list_back")
                self.ctx.input.tap_action("cancel", delay_after=1.2, label="【战斗员列表】返回(ESC)")
            else:
                time.sleep(0.5)
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 游戏设置/系统设置弹窗（ESC误按导致开启「圖像設定」等）
        # 真机证据：ESC导致打开了「圖像設定」，包含「解析度」「全螢幕」「水面反射」等。
        # 弹窗右上角有 [X] (约 rx: 0.938, ry: 0.095)，官方快捷键也是 ESC。
        # -------------------------------------------------------------
        if any(w in text_corpus for w in ["圖像設定", "图像设定", "聲音設定", "声音设定",
                                          "快捷鍵設定", "快捷键设定", "系統設定", "系统设定",
                                          "遊戲設定", "游戏设定", "水面反射", "全螢幕", "全屏幕",
                                          "邊界陰影", "边界阴影", "陰影效果", "阴影效果",
                                          "顯示模式", "显示模式"]):
            logger.warning("【安全兜底】检测到游戏设置/系统设置窗口意外开启 -> 点击右上角 [X] 并发送 ESC 关闭...")
            self._record(state, "safety:settings_dialog")
            self.ctx.input.click_area_rel(0.925, 0.080, 0.950, 0.110, delay_after=0.6, label="【设置】点击关闭[X]")
            self.ctx.input.tap_action("cancel", delay_after=1.0, label="【设置】退出设置(ESC)")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 「補充埃忒耳」体力补充弹窗（默认不补体，严禁水晶消耗）
        # 真机证据（主人 2026/12/05 截图 media_1796463268715_51e9579b.jpg）：
        #   标题「補充埃忒耳 / 請選擇補充方式。」，第4格默认选中水晶，右下为橙色【確認】。
        #   铁律：绝不点右侧橙色確認，立即点击左侧【取消】并按 ESC 退回。
        # -------------------------------------------------------------
        if (
            any(w in text_corpus for w in ["補充埃忒耳", "补充埃忒耳", "請選擇補充方式", "请选择补充方式", "選擇補充方式", "选择补充方式"])
            or ("水晶" in text_corpus and "埃忒耳" in text_corpus and ("補充" in text_corpus or "补充" in text_corpus))
        ):
            logger.warning("【安全拦截】检测到「補充埃忒耳」体力补充弹窗（默认不补体且严禁消耗水晶）-> 立即取消关闭...")
            self._record(state, "safety:stamina_refill_cancel")
            self.ctx.input.click_area_rel(0.22, 0.74, 0.46, 0.80, delay_after=0.6, label="【补体拦截】点击取消")
            self.ctx.input.tap_action("cancel", delay_after=0.8, label="【补体拦截】ESC取消")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 账号资讯/个人资料弹窗（误点头像进入，点击左上角[<]或按ESC退回）
        # 真机证据（主人 2026/10/11 截图 media_1791716405752_574259e2.png）：
        #   标题「帳號資訊」，包含「ID卡」「展示櫃」「好友列表」「UID:」。
        # -------------------------------------------------------------
        if any(w in text_corpus for w in ["帳號資訊", "账号资讯", "展示櫃", "展示柜", "UID:"]) and any(w in text_corpus for w in ["ID卡", "好友列表", "代表戰鬥員", "代表战斗员", "封鎖列表", "封锁列表", "編輯ID卡", "编辑ID卡"]):
            logger.info("【账号资讯】检测到账号资讯/个人资料窗口，点击左上角【<】或按ESC退出返回主界面...")
            self._record(state, "safety:account_info_exit")
            self.ctx.input.click_area_rel(0.02, 0.02, 0.06, 0.07, delay_after=0.8, label="【账号资讯】点击返回")
            self.ctx.input.tap_action("cancel", delay_after=1.0, label="【账号资讯】ESC返回")
            return True

        # 大厅误触「設定首頁背景 / 插圖模式 / 插圖配置 / 點唱機」弹窗 -> 按 ESC 退回主界面大厅
        if any(w in text_corpus for w in ["設定首頁背景", "设定首页背景", "設定首真背景", "插圖配置", "插图配置", "點唱機", "点唱机"]):
            logger.info("【首页背景设置】检测到误触打开的大厅背景/点唱机界面 -> 按 ESC 返回主界面大厅...")
            self._record(state, "safety:lobby_bg_exit")
            self.ctx.input.tap_action("cancel", delay_after=1.0, label="【首页背景】ESC返回大厅")
            return True

        # 大厅右侧快捷菜单抽屉（F1 活動 / F2 阿爾基亞農補給 / F4 優尼格拉姆 / F6 保管箱 / ESC）-> 按 ESC 收起
        if any(w in text_corpus for w in ["阿爾基亞農補給", "阿尔基亚农补给", "優尼格拉姆", "优尼格拉姆", "保管箱"]) and any(
            w in text_corpus for w in ["方舟都市", "活動", "活动", "日常任務", "日常任务", "ESC"]
        ):
            logger.info("【大厅侧边菜单】检测到主界面右侧菜单抽屉被展开 -> 按 ESC 收起菜单返回大厅...")
            self._record(state, "safety:lobby_drawer_close")
            self.ctx.input.tap_action("cancel", delay_after=0.9, label="【大厅菜单】ESC收起")
            return True

        # 记忆上限 / 模糊記憶上限拦截弹窗（例如「已達模糊記憶上限 / 超過記憶上限 / 無法獲得」）：
        # 当存在「取消/ESC」模态弹窗时必须先按 ESC 关闭弹窗（此时底层 F1 跳過被遮罩拦截无效）；
        # 若无取消弹窗且画面直接提供「跳過/F1」再按 F1 跳过。
        if any(w in text_corpus for w in ["記憶上限", "记忆上限", "模糊記憶上限", "模糊记忆上限", "超過上限", "超过上限", "已達上限", "已达上限"]) and not any(
            w in text_corpus for w in ["卡厄思資訊", "卡厄思资讯", "關卡資訊", "关卡资讯"]
        ):
            now_mc = time.time()
            if now_mc - getattr(self, "_mem_cap_modal_last_ts", 0.0) > 15.0:
                self._mem_cap_modal_streak = 0
            self._mem_cap_modal_last_ts = now_mc
            self._mem_cap_modal_streak += 1
            self._remove_cap_hits += 1
            self._remove_last_time = now_mc
            has_modal_cancel = any(w in text_corpus for w in ("取消", "部分存檔", "部分存档", "發生變異", "发生变异"))
            if self.node_engine is not None:
                self.node_engine._memory_cap_skip_until = now_mc + 15.0
            self._record(state, "safety:memory_cap_skip")
            if has_modal_cancel:
                if self._mem_cap_modal_streak >= 2:
                    logger.warning(
                        f"【记忆上限放行】15秒内连续第 {self._mem_cap_modal_streak} 次遇到记忆上限弹窗"
                        "（底层不可跳过灵光/奖励）-> 按 ENTER 確認放行避免 45s 死循环..."
                    )
                    self._mem_cap_modal_streak = 0
                    if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【记忆上限】ENTER确认放行"):
                        self.ctx.input.click_rel(0.655, 0.625, delay_after=1.0, label="【记忆上限】点击確認")
                else:
                    logger.warning(f"【记忆上限拦截】检测到记忆上限确认弹窗 (cap_hits={self._remove_cap_hits}) -> 先按 ESC 取消弹窗并准备跳过...")
                    if not self.ctx.input.tap_action("cancel", delay_after=1.0, label="【记忆上限】ESC取消"):
                        self.ctx.input.click_rel(0.340, 0.625, delay_after=1.0, label="【记忆上限】点击取消")
            elif not any(w in text_corpus for w in ("跳過", "跳过", "F1")):
                logger.warning(f"【记忆上限拦截】检测到记忆上限确认弹窗 (cap_hits={self._remove_cap_hits}) -> 先按 ESC 取消弹窗并准备跳过...")
                if not self.ctx.input.tap_action("cancel", delay_after=1.0, label="【记忆上限】ESC取消"):
                    self.ctx.input.click_rel(0.340, 0.625, delay_after=1.0, label="【记忆上限】点击取消")
            else:
                logger.warning(f"【记忆上限拦截】检测到记忆/存档点数上限提示 (cap_hits={self._remove_cap_hits}) -> 按 F1 安全跳过...")
                self.ctx.input.send_key(KEYS["F1"], delay_after=1.0, label="【记忆上限】跳过(F1)")
            return True

        # 2026/12/20 19:12 实机 P0（卡死守卫升4安全停止）：这是「复制带神之灵光一闪的卡牌」的确认弹窗，不是上限拦截：
        #   画面:「復製被赋予神之靈光一閃的卡牌時，模糊的記憶將增加20pt。光之劍路是否要進行卡牌的復製？」
        #   按钮:[ESC 取消] [ENTER 確認(橙)]，底部记忆 80/150pt → 100/150pt（仍在上限内）。
        #   底层是「請選擇1張欲複製的卡牌。」列表，OCR 把「複製」读成「復製」→ 旧 is_copy_card 关键词全落空 →
        #   被当「触发灵光一闪选牌」handler：每轮先点卡面（把弹窗点掉/重选）再 ENTER → 弹窗反复重开 → 卡死。
        #   正确动作：只按 ENTER 確認（绝不点卡面/取消）。若真超上限，上面的 memory_cap 分支已先拦截。
        _god_copy_add = any(w in text_corpus for w in ("模糊的記憶將增加", "模糊的记忆将增加", "模糊的記憶将增加", "模糊的记忆將增加"))
        _god_copy_ask = any(w in text_corpus for w in ("是否要進行卡牌的復製", "是否要进行卡牌的复制", "是否要進行卡牌的複製",
                                                       "是否要进行卡牌的復製", "是否要進行卡牌", "是否要进行卡牌"))
        if _god_copy_add and _god_copy_ask and any(w in text_corpus for w in ("復製", "複製", "复制", "复制", "復制")) \
                and any(w in text_corpus for w in ("取消", "確認", "确认", "ENTER")):
            logger.info("【神闪卡复制确认】检测到「是否要進行卡牌的復製？」确认弹窗（模糊的记忆将增加 20pt，仍在上限内）-> 按 ENTER 確認复制（不点卡面防取消）...")
            self._record(state, "safety:god_card_copy_confirm")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【神闪卡复制】ENTER確認"):
                self.ctx.input.click_rel(0.66, 0.69, delay_after=1.2, label="【神闪卡复制】点击確認")
            return True

        # 2026/12/21 19:11 实机 P0（卡死守卫升4安全停止）：局内事件选「[巧手] 撿起聖物」后弹出「奖励无法获得，将以替代物发放」确认框：
        #   画面:「無法獲得的獎勵將以其他物品代替發放。確定仍要選擇嗎？／無法獲得的獎勵：選擇1張卡牌觸發靈光一閃…／替代獎勵：信用點數120增加」
        #   按钮:[ESC 取消] [ENTER 確認(橙)]，浮层压暗了底层事件选项框。
        #   OCR 读不到「確認」按钮文字，而底层 [巧手] 选项仍在 ry≥0.65 → get_event_choices 以为还是原事件，连点/按1 共10轮全部点在浮层上无效。
        #   正确动作：在路由/事件处理之前捕获该确认框，直接按 ENTER 確認接受替代奖励，继续推进事件。
        _reward_replaced_notice = any(w in text_corpus for w in (
            "代替發放", "代替发放", "替代獎勵", "替代奖励", "替代樊", "替代奖", "替代獎勵", "代替奖励", "代替獎勵",
            "將以其他物品", "将以其他物品", "以其他物品代替", "其他物品代替", "無法獲得的獎勵", "无法获得的奖励",
            "無法瘦得的樊", "无法获得奖励",
        ))
        _reward_replaced_ask = any(w in text_corpus for w in (
            "確定仍要", "确定仍要", "仍要選擇", "仍要选择", "仍要暹撑", "仍要选", "仍要選", "确定仍", "確定仍",
            "確定要選擇", "确定要选择",
        ))
        if _reward_replaced_notice and _reward_replaced_ask and any(
            w in text_corpus for w in ("確認", "确认", "確定", "确定", "取消", "ENTER", "ESO", "ESC")
        ):
            logger.warning("【替代奖励确认】检测到「無法獲得的獎勵將以其他物品代替發放，確定仍要選擇嗎？」确认框 -> 按 ENTER 確認接受替代物（不点底层被压暗的事件框）...")
            self._record(state, "safety:event_reward_replacement_confirm")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【替代奖励】ENTER確認"):
                self.ctx.input.click_rel(0.660, 0.632, delay_after=1.2, label="【替代奖励】点击確認")
            return True

        # 2026/12/21 19:26 实机 P0（卡死守卫 A↔B 振荡安全停止）：本局删牌已达 max_auto_deletions=1，事件又给「請選擇1張欲移除的卡牌。」
        #   截图中此前已按 F1 跳过 → 弹出「跳過後將無法獲得獎勵。確定要跳過嗎？」确认框（ESC 取消 / ENTER 確認(橙)）。
        #   OCR 把「跳過」读成「跳俊」→ 关键词只认「跳过」的跳过确认没有命中；底层卡牌列表仍被 is_remove_card_screen 命中 →
        #   每轮都走 _exit_remove_screen 交替按 F1 / ESC：F1 弹确认、ESC 关确认、卡死守卫发 SPACE，来回 20 步停。
        #   正确动作：识别该确认框并只按 ENTER 確認跳过（不按 F1 再弹框、不点取消）。
        _skip_confirm_leave = any(w in text_corpus for w in (
            "跳過後", "跳过后", "跳過後將", "跳过后将", "跳過将", "跳过将", "跳過將", "跳过將",
            "跳俊將", "跳俊将", "跳俊后", "跳俊後", "跳使後", "跳使后", "跳遇後", "跳遇后",
        )) or (any(w in text_corpus for w in ("跳俊", "跳過", "跳过", "跳使", "跳遇")) and any(w in text_corpus for w in ("無法獲得", "无法获得", "無法得樊", "無法得獎", "無法瘦得", "无法得奖", "無獲得")))
        _skip_confirm_ask = any(w in text_corpus for w in (
            "確定要跳", "确定要跳", "碓定要跳", "確認要跳", "确认要跳", "要跳過嗎", "要跳過嘿", "要跳过吗", "要跳過麼", "要跳過?", "仍要跳",
        ))
        if _skip_confirm_leave and _skip_confirm_ask and any(w in text_corpus for w in ("取消", "確認", "确认", "ENTER", "ESO", "ESC")):
            logger.warning("【跳过确认】检测到「跳過後將無法獲得獎勵。確定要跳過嗎？」确认框 -> 按 ENTER 確認跳过（不再按 F1 重弹框）...")
            self._record(state, "safety:skip_confirm")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【跳过确认】ENTER確認"):
                self.ctx.input.click_rel(0.660, 0.632, delay_after=1.2, label="【跳过确认】点击確認")
            return True

        # 存档资料持有上限已满弹窗（「存檔資料的持有上限已超而無法進入。」）：
        # 防止被「存檔資料收集完成」误锁后反复在 配置隊伍 -> 進入 -> 弹窗 之间死循环，直接安全停机提醒清理存档。
        if any(w in text_corpus for w in (
            "持有上限已超", "持有上限已滿", "持有上限已满",
            "無法進入", "无法进入",
        )) and any(w in text_corpus for w in (
            "存檔", "存档", "資料", "资料", "持有上限",
        )):
            logger.error("【安全停机】检测到「存檔資料的持有上限已超而無法進入。」弹窗 -> 无法继续进入法典，自动安全停止脚本，请先清理多余存档后再启动！")
            self._record(state, "safety:save_data_cap_full_stop")
            self.ctx.running = False
            return True

        # 卡厄思資訊 / 關卡資訊 / 撤退二次确认浮层（含 撤退 / 確定要撤退嗎？ / 撤退後無法繼續）：绝不点撤退或確認，立即点取消/ESC 关闭返回局内
        is_retreat_confirm = any(w in text_corpus for w in [
            "確定要撤退", "确定要撤退", "定要撤退", "撤退後無法", "撤退后无法", "撤退俊无法", "無法繼續進行之前", "无法继续进行之前"
        ])
        is_stage_or_chaos_info = (
            "撤退" in text_corpus
            and any(w in text_corpus for w in [
                "卡厄思資訊", "卡厄思资讯", "卡厄思餐", "存檔資料儲存上限", "存檔餐料储存上限", "存档资料储存上限",
                "關卡資訊", "关卡资讯", "關卡餐讯", "關卡餐訊", "关卡餐讯", "帶回船艦", "带回船舰", "带回船", "End"
            ])
        )
        # 2026/12/19 14:28 实锤：信息面板低对比度时整屏 OCR 几乎读不到字，上面的组合条件失效，
        # 未知巡航在右下角盲点直接命中 End(0.83,0.949) 提前结束整局。
        # 放宽：只要「End + 撤退」成对出现（信息面板右下角独有按钮对），或「撤退 + 卡厄思/存檔/带回船」即判定。
        if not is_stage_or_chaos_info:
            is_stage_or_chaos_info = (
                ("End" in text_corpus and "撤退" in text_corpus)
                or ("撤退" in text_corpus and any(w in text_corpus for w in ("卡厄思", "存檔", "存档", "带回船", "帶回船")))
            )
        if is_retreat_confirm or is_stage_or_chaos_info:
            logger.warning("【安全拦截】检测到误触打开的「關卡/卡厄思資訊」或「確定要撤退嗎？」浮层 -> 绝不撤退，按 ESC 取消返回...")
            self._record(state, "safety:chaos_info_close")
            if not self.ctx.input.tap_action("cancel", delay_after=0.8, label="【關卡/卡厄思資訊】ESC关闭"):
                if is_retreat_confirm or "取消" in text_corpus:
                    self.ctx.input.click_area_rel(0.24, 0.59, 0.44, 0.65, delay_after=0.5, label="【撤退拦截】点击取消")
            return True

        # 誓約將全數刻印界面（2張誓約卡 + 下方 重新探索 1/1 + 右下角 ENTER 確認）：无需选卡，直接按 ENTER！
        if any(w in text_corpus for w in ["誓約將全數刻印", "誓约将全数刻印", "全數刻印", "全数刻印"]) or (
            any(w in text_corpus for w in ["重新探索", "重新探素"]) and "1/1" in text_corpus
        ):
            logger.info("【誓约刻印】检测到「2種誓約將全數刻印」界面 -> 按 ENTER 确认刻印...")
            self._record(state, "safety:oath_inscribe_confirm")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【誓约刻印】ENTER确认"):
                self.ctx.input.click_rel(0.890, 0.880, delay_after=1.0, label="【誓约刻印】点击確認")
            return True

        # 2026/12/25 实机取证（20261225-100413_EVENT）：
        # 左侧「敌人详情面板」会被 eval_event_choice 误判成 95 分事件去点击敌人导致死循环。
        # 在场景路由前优先拦截并按 ESC 关闭。
        if (
            any(k in text_corpus for k in ("行動次數", "行动次数", "行動次数", "行动次數", "此怪物", "變異體", "变异体"))
            and any(k in text_corpus for k in ("弱點", "弱点", "健康", "虛弱", "虚弱", "瀕死", "濒死"))
        ):
            logger.info("【战斗自救】全局捕获左侧「敌人详情面板」-> 按 ESC 关闭并返回战斗...")
            self._record(state, "safety:close_enemy_info_drawer")
            self.ctx.input.tap_action("cancel", delay_after=0.6, label="【战斗】关闭敌人详情(ESC)")
            return True

        # 主线/活动故事跳过确认弹窗（「確定要跳過當前對話嗎？」+ CTRL 下次登入前不再顯示 + 橙色【確認】）
        # 2026/12/25 实机取证（20261225-094044_UNKNOWN_stuck4）：
        #   CTRL 能勾选复选框 (cb_orange: 0 -> 515)，但后台 ENTER 无法点下橙色【確認】(0.51..0.81, 0.72..0.80)。
        #   仅在复选框未勾选时按 CTRL，然后直接点击橙色【確認】按钮！
        if any(w in text_corpus for w in ["跳過當前", "跳过当前", "跳過当前", "跳過這個故事", "跳过这个故事", "確定要跳過", "确定要跳過", "确定要跳过"]):
            has_no_show = any(w in text_corpus for w in ["下次登入前", "不再顯示", "不再显示", "不再示"])
            logger.info("【剧情跳过】全局捕获「確定要跳過」弹窗 -> 按弹窗类型确认跳过！")
            self._record(state, "safety:story_skip_confirm")
            if has_no_show:
                _cb_checked = False
                if raw_img is not None and raw_img.size > 0:
                    _sih, _siw = raw_img.shape[:2]
                    _cb = raw_img[int(0.63 * _sih):int(0.685 * _sih), int(0.405 * _siw):int(0.440 * _siw)]
                    if _cb.size > 0:
                        _cbhsv = cv2.cvtColor(_cb, cv2.COLOR_BGR2HSV)
                        _cb_orange = int(
                            np.count_nonzero(
                                (_cbhsv[:, :, 0] >= 5)
                                & (_cbhsv[:, :, 0] <= 28)
                                & (_cbhsv[:, :, 1] >= 120)
                                & (_cbhsv[:, :, 2] >= 150)
                            )
                        )
                        _cb_checked = _cb_orange >= 150
                if not _cb_checked:
                    self.ctx.input.tap_action("toggle_speed", delay_after=0.25, label="【剧情跳过】CTRL勾选不再提示")
                self.ctx.input.click_area_rel(0.55, 0.73, 0.77, 0.79, delay_after=1.0, label="【剧情跳过】点击橙色確認")
            else:
                # 通用跳过确认弹窗（如面具刻印/卡牌转换/奖励跳过）：橙色【確認】在 y=0.632，优先按 ENTER
                if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【跳过确认】ENTER確認"):
                    self.ctx.input.click_rel(0.660, 0.632, delay_after=1.0, label="【跳过确认】点击橙色確認")
            return True

        # 故事/体验关卡开局「角色指南 / 戰鬥員說明」全屏弹窗（如 達莉亞 疊加上限增加 + 右上角 [X]）-> 立即点击 [X] 关闭
        if self.story_pusher and self.story_pusher.battle_mgr.is_trial_guide_modal(raw_img, state):
            logger.info("【角色指南】全局捕获故事/体验关角色介绍弹窗 -> 点击右上角 [X] 关闭...")
            self._record(state, "safety:trial_guide_close")
            self.story_pusher.battle_mgr.close_trial_guide_modal(raw_img)
            return True

        # 主线/活动故事模式：右上角出现 CTRL（非战斗、非选关）且处于剧情/居中选项画面 -> 直接处理，绝不掉进未知巡航！
        if self.config.get("mode") == "main_story" and bool((self.config.get("main_story", {}) or {}).get("auto_skip_dialog", True)):
            has_top_ctrl = any(
                "CTRL" in (getattr(t, "text", "") or "").upper()
                and getattr(t, "center_rel", (0, 1))[0] >= 0.75
                and getattr(t, "center_rel", (0, 1))[1] <= 0.18
                for t in (ocr_targets or [])
            )
            not_battle_or_map = (
                getattr(getattr(state, "screen", None), "name", "") != "BATTLE"
                and not any(
                    k in text_corpus for k in (
                        "EP", "/10", "回合", "進入", "进入", "配置隊伍", "配置队伍", "故事", "進度",
                        "強化", "强化", "攻擊", "攻击", "攻擎", "護盾", "护盾", "弱點", "弱点", "剩餘行動", "剩余行动",
                        "靈光", "灵光", "鎏光", "移除", "稀有", "傳說", "傅説", "装備", "裝備", "中立", "銘記",
                        "怪物的HP", "最大HP", "HP30%", "信用點", "保存材料", "採集", "派遣",
                    )
                )
            )
            if has_top_ctrl and not_battle_or_map:
                # 若场景中出现故事调查点（[F1 🔍] / [F2 🔍] / [F3 🔍]，位于场景中部 ry 0.25~0.78），点击并按对应 F1/F2/F3 调查！
                investigate_target = next(
                    (
                        t for t in (ocr_targets or [])
                        if (getattr(t, "text", "") or "").strip().upper() in ("F1", "F2", "F3")
                        and 0.25 <= getattr(t, "center_rel", (0, 0))[1] <= 0.78
                    ),
                    None,
                )
                if investigate_target is not None:
                    fk_name = (getattr(investigate_target, "text", "") or "").strip().upper()
                    fk_vk = {"F1": 0x70, "F2": 0x71, "F3": 0x72}.get(fk_name, 0x70)
                    ix, iy = getattr(investigate_target, "center_rel", (0.68, 0.50))
                    logger.info(f"【剧情调查】捕获场景调查点 [{fk_name} 🔍] (坐标: {ix:.3f}, {iy:.3f}) -> 按 {fk_name} 并点击放大镜调查...")
                    self._record(state, f"safety:story_investigate_{fk_name}")
                    self.ctx.input.send_key(fk_vk, delay_after=0.35, label=f"【剧情调查】按{fk_name}")
                    self.ctx.input.click_rel(ix, min(0.82, iy + 0.04), delay_after=0.8, label=f"【剧情调查】点击{fk_name}放大镜")
                    return True
                # 若画面中出现剧情选项（如「① 是，這樣就夠了。」或双分支「回到最初 / 為了你」），先点选项，同时尝试 Z 跳过
                # 严禁匹配纯数字/血条护盾数字（如 6877 / 9819），必须包含至少 2 个中文/字母字符！
                center_choice = next(
                    (
                        t for t in (ocr_targets or [])
                        if 0.22 <= getattr(t, "center_rel", (0, 0))[1] <= 0.68
                        and 0.12 <= getattr(t, "center_rel", (0, 0))[0] <= 0.88
                        and sum(1 for ch in (getattr(t, "text", "") or "").strip() if '\u4e00' <= ch <= '\u9fff' or ch.isalpha()) >= 2
                        and (getattr(t, "text", "") or "").strip().upper() not in ("CTRL", "SPACE", "AUTO", "SKIP", "ESC", "ENTER", "LOG")
                    ),
                    None,
                )
                if center_choice is not None:
                    logger.info(f"【剧情选项】主线模式捕获居中选项 [{center_choice.text}] -> 点击选定并按 Z 尝试跳过...")
                    self._record(state, "safety:story_center_choice")
                    self.ctx.input.click_target(center_choice, delay_after=0.5, label="【剧情】点击居中选项")
                    self.ctx.input.tap_action("skip_cutscene", delay_after=0.5, label="【剧情】Z尝试跳过")
                    return True
                has_z_badge = any(
                    (getattr(t, "text", "") or "").strip() == "Z"
                    and getattr(t, "center_rel", (0, 1))[0] >= 0.70
                    and getattr(t, "center_rel", (0, 1))[1] <= 0.18
                    for t in (ocr_targets or [])
                )
                if has_z_badge:
                    logger.info("【剧情跳过】右上角直读 [▷| Z] 跳过键 -> 立即按 Z 跳过整段剧情...")
                    self._record(state, "safety:story_z_skip")
                    self.ctx.input.tap_action("skip_cutscene", delay_after=0.7, label="【剧情】Z一键跳过")
                    return True
                # 若全屏仅有右上角 CTRL/R/Q 图标（无任何对白文字），说明处于故事场景「放大镜调查点 [F1/F2/F3 🔍]」画面！
                # OCR 常漏读小字 F1/F2，直接轮询发送 F1 / F2 / F3 触发调查推进剧情！
                non_top_texts = [
                    t for t in (ocr_targets or [])
                    if getattr(t, "center_rel", (0, 0))[1] > 0.20
                    and len((getattr(t, "text", "") or "").strip()) >= 2
                ]
                if not non_top_texts:
                    fk_seq = [("F1", 0x70), ("F2", 0x71), ("F3", 0x72)]
                    idx = getattr(self, "_story_fk_idx", 0) % len(fk_seq)
                    self._story_fk_idx = idx + 1
                    fk_name, fk_vk = fk_seq[idx]
                    logger.info(f"【剧情调查】检测到无台词故事探索画面（仅有右上角 CTRL）-> 轮询按 {fk_name} 触发场景放大镜调查...")
                    self._record(state, f"safety:story_field_{fk_name}")
                    self.ctx.input.send_key(fk_vk, delay_after=1.0, label=f"【剧情调查】轮询按{fk_name}")
                    return True

        # 战后「觸發精神異常」界面（幹員們的精神嚴重崩潰 / 轉換為損傷資料 + 右下 治療中心 / 下一步）：
        # 按主人规则：进入【治療中心】自动用「消除記憶」解除深层创伤，避免角色带崩溃状态卡住下一把
        if any(w in text_corpus for w in ["觸發精神異常", "触发精神异常", "發精神常", "精神嚴重崩潰", "精神殿重崩溃", "損傷資料", "损傷餐料"]):
            logger.info("【精神异常结算】检测到战后「觸發精神異常」界面 -> 点击绿色【治療中心】(0.675, 0.875) 自动消除记忆治疗...")
            # 熔断（2026/12/19 14:55 实锤）：该界面 2 分钟内反复出现 >=8 次（治疗→退出→又崩溃）说明陷入死循环，
            # 不能再无限点治疗中心；记录并请求安全停止。
            _now_cb = time.time()
            _cb_times = [t for t in getattr(self, "_trauma_loop_ts", []) if _now_cb - t < 120.0]
            _cb_times.append(_now_cb)
            self._trauma_loop_ts = _cb_times
            if len(_cb_times) >= 8:
                logger.error(f"【精神异常熔断】2 分钟内第 {len(_cb_times)} 次回到『觸發精神異常』界面 -> 判定治疗/退出死循环，安全停止脚本...")
                try:
                    self.ctx.running = False
                except Exception:  # noqa: BLE001
                    pass
                return True
            # P3 遥测（主人 2026/12/19）：崩溃点自动存整帧证据，下次直接看图定位死因
            try:
                import time as _time
                from pathlib import Path as _Path
                _ev = _Path(__file__).resolve().parent.parent.parent / "runs" / "failures"
                _ev.mkdir(parents=True, exist_ok=True)
                _ts = _time.strftime("%Y%m%d-%H%M%S")
                _img = self.ctx.capture.capture() if getattr(self, "ctx", None) else None
                if _img is not None and getattr(_img, "size", 0):
                    import cv2 as _cv2
                    _cv2.imencode(".png", _img)[1].tofile(str(_ev / f"trauma_{_ts}.png"))
                (_ev / f"trauma_{_ts}.txt").write_text(text_corpus[:4000], encoding="utf-8")
                logger.info(f"【遥测】已保存崩溃证据 -> runs/failures/trauma_{_ts}.png/.txt")
            except Exception:  # noqa: BLE001
                pass
            try:
                from ..core.sample_logger import SAMPLE_LOGGER
                SAMPLE_LOGGER.log("run_end", outcome="trauma")
            except Exception:  # noqa: BLE001
                pass
            self._record(state, "safety:mental_trauma_therapy")
            self.ctx.input.click_rel(0.675, 0.875, delay_after=2.0, label="【精神异常】进入治療中心")
            return True

        # 治療中心「消除記憶」二次确认弹窗 -> 点击右侧橙色【消除記憶】(0.645, 0.675)
        if any(w in text_corpus for w in ["解除深層創傷", "解除深层创伤", "無法復原", "无法复原", "即將消滅", "即将消灭", "即將将消减"]) and any(w in text_corpus for w in ["消除記憶", "消除记忆"]):
            logger.info("【治療中心】检测到「消除記憶」确认弹窗 -> 点击右侧橙色【消除記憶】(0.645, 0.675)...")
            self._record(state, "safety:therapy_erase_confirm")
            self.ctx.input.click_rel(0.645, 0.675, delay_after=2.2, label="【治療中心】确认消除記憶")
            return True

        # 治療中心治疗完成过场动画（「荷爾蒙數值正常化」）-> 点击画面跳过
        if any(w in text_corpus for w in ["荷爾蒙數值", "荷尔蒙数值", "正常化確認", "正常化碓懿"]):
            logger.info("【治療中心】推进消除记忆治疗动画...")
            self._record(state, "safety:therapy_cutscene")
            self.ctx.input.click_rel(0.50, 0.50, delay_after=1.4, label="【治療中心】跳过治疗动画")
            return True

        # 治療中心主界面（2026/12/19 15:06 修复）：原先此处有一段内联"点选首位患者/点消除記憶"逻辑，
        # 与 story_pusher.handle_treatment_center 的紫徽章坐标检测同时生效、互相打架（一个点(0.42,0.37)一个退出去），
        # 导致治疗永远不成功+精神异常死循环。现统一交由 story_pusher.handle_treatment_center 全权处理：
        #   - 用放宽后的紫色徽章区域定位受创角色头像 → 点选 → 点【消除記憶】→ 下一帧识别确认弹窗点橙色确认。

        # -------------------------------------------------------------
        # Universal Safety Check: 全力战界面（誤入全力戰內部/強敵挑戰，點擊左上角返回上層）
        # 真机证据（主人 2026/10/11 截图 media_1791715910129_97cbdfcc.png）：
        #   标题为「全力戰」(OCR可能只认出「全力」)，展示渴望的啟動、巨像、阿巴爾克等Boss，右下角「準備戰鬥」。
        #   注意：必须排除主界面大厅（大厅右下角仅为全力战入口Banner，绝不能在大厅点左上角返回误开账号信息！）
        # -------------------------------------------------------------
        is_home_lobby_signs = any(w in text_corpus for w in ["出擊", "出击", "方舟都市", "救援", "戰鬥員", "战斗员"]) or (
            "/240" in text_corpus and any(w in text_corpus for w in ["卡厄思", "故事", "模擬", "模拟"])
        )
        is_all_out_interior = (not is_home_lobby_signs) and (
            any(w in text_corpus for w in ["巨像", "阿巴爾克", "阿巴尔克", "渴望的啟動", "渴望的启动"])
            or (any(w in text_corpus for w in ["我的排名", "排名"]) and any(w in text_corpus for w in ["準備戰鬥", "准备战斗", "0/9"]))
        )
        if is_all_out_interior:
            logger.info("【安全回退】检测到误入「全力戰」强敌挑战界面 -> 点击左上角【<】安全返回...")
            self._record(state, "safety:all_out_battle_exit")
            self.ctx.input.click_area_rel(0.02, 0.02, 0.06, 0.07, delay_after=1.2, label="【全力战】点击返回")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: Item detail popup (误触物品详情弹窗兜底关闭)
        # -------------------------------------------------------------
        if any(w in text_corpus for w in ["持有数量", "持有數量", "获得途径", "獲得途徑", "经验值材料", "經驗值材料", "支援资料", "支援資料"]):
            logger.info("【物品详情】检测到物品/材料信息弹窗，点击右上角 [X] 或空白处关闭...")
            self._record(state, "safety:item_detail_popup")
            self.ctx.input.click_area_rel(0.81, 0.26, 0.84, 0.29, delay_after=0.6)
            self.ctx.input.click_rel(0.15, 0.50, delay_after=0.8)
            return True

        # -------------------------------------------------------------
        # Universal Safety Check:「自我意識點數不足」选择界面（按了买不起的卡/技能会弹出来）
        # 真机证据（主人 2026/10/6 截图）：EP 不够时按编号键 -> 游戏弹出卡牌预览 +
        # `自我意識點數不足。`，左侧提示 `ENTER 使用卡牌` / `ESC 取消選擇`。
        # 脚本如果不管它就会一直卡在这个选择态里 -> 这里统一按 **ESC 取消選擇**（官方快捷键取消=ESC）。
        # -------------------------------------------------------------
        if any(w in text_corpus for w in ["點數不足", "点数不足", "自我意識點數", "自我意识点数",
                                          "取消選擇", "取消选择"]):
            if any(w in text_corpus for w in ["點數不足", "点数不足"]):
                logger.warning("【战斗自救】检测到「自我意識點數不足」-> 按 ESC 取消選擇（官方：取消/返回 = ESC）...")
                self._record(state, "safety:ep_insufficient")
                self.ctx.input.tap_action("cancel", delay_after=1.0, label="【战斗】取消選擇(ESC)")
                return True

        # -------------------------------------------------------------
        # -------------------------------------------------------------
        # Universal Safety Check: 宝物库/场景未开启宝箱 (Treasure Chests)
        # 主人 2026/10/11 核心规则："这里没点击箱子，看到箱子应该点击，然后开完了在继续前进"
        # ⚠️ 绝对不能在宝箱尚未开启时直接按「繼續進行」跳过房间！
        # -------------------------------------------------------------
        from ..core.features import detect_treasure_chests
        chests = detect_treasure_chests(raw_img)
        if chests:
            click_cnt = getattr(self, "_chest_click_count", 0)
            target_idx = click_cnt % len(chests)
            cx, cy, sc = chests[target_idx]
            self._chest_click_count = click_cnt + 1

            # 宝物库宝箱头顶带紫色 [F1 / F2 / F3] 交互图标：点箱体本身无效，必须优先按官方快捷键 F1/F2/F3！
            fk_pool = [("F1", 0x70), ("F2", 0x71), ("F3", 0x72)]
            ocr_fks = [fk for fk in fk_pool if fk[0] in text_corpus]
            use_fks = ocr_fks if ocr_fks else fk_pool[:min(3, len(chests))]
            has_vault_hint = bool(ocr_fks) or any(w in text_corpus for w in ("傳送門彼端", "传送门彼端", "堆滿寶物", "堆满宝物", "豪華空間", "豪华空间"))
            if has_vault_hint or click_cnt < len(use_fks):
                fk_name, fk_vk = use_fks[click_cnt % len(use_fks)]
                logger.info(
                    f"【宝物库】发现场景中存在 {len(chests)} 个未开启宝箱 (置信度={sc:.2f}) -> "
                    f"优先按官方快捷键 {fk_name} 开启宝箱..."
                )
                self._record(state, f"safety:open_treasure_chest_{fk_name}")
                self.ctx.input.send_key(fk_vk, delay_after=1.8, label=f"【宝物库】开启宝箱({fk_name})")
                return True

            # 兜底：若 F1/F2/F3 未生效，先点箱体上方交互气泡 (cy - 0.13)，再点箱体本身
            click_y = max(0.32, cy - 0.13) if (click_cnt - len(use_fks)) % 2 == 0 else cy
            logger.info(f"【宝物库】发现场景中存在 {len(chests)} 个未开启宝箱 (置信度={sc:.2f}) -> "
                        f"兜底点击第 {target_idx + 1} 个宝箱 (坐标: {cx:.3f}, {click_y:.3f}) 开启战利品...")
            self._record(state, "safety:open_treasure_chest")
            if getattr(self.ctx, "overlay", None):
                bw = int(120 * (raw_img.shape[0] / 576.0))
                bh = int(70 * (raw_img.shape[0] / 576.0))
                px, py = int(cx * raw_img.shape[1]), int(click_y * raw_img.shape[0])
                self.ctx.overlay.show_boxes([{
                    'bbox': (px - bw // 2, py - bh // 2, bw, bh),
                    'label': f"【宝箱】开启宝箱 #{target_idx + 1}",
                    'click': (px, py),
                    'color': '#00FFFF'
                }], duration=1.2)
            self.ctx.input.click_rel(cx, click_y, delay_after=1.8, label=f"【宝物库】开启宝箱 #{target_idx + 1}")
            return True
        else:
            self._chest_click_count = 0

        # -------------------------------------------------------------
        # Universal Safety Check:「繼續進行」门（肉鸽里的"继续前进"提示）
        # 真机证据（主人 2026/10/6 截图）：肉鸽里一扇门 + 右下角橙色大按钮 `ENTER 繼續進行`。
        # OCR 把「繼續」读成了「缆」（`缆進行`），所以这里用**短子串 + 区域限定**：
        # 右下角出现含 `進行`/`继续`/`繼續` 的文字 -> 按 ENTER。
        #
        # ⚠️ 教训（主人立刻纠正："不能看到了 enter 就去点，搞麻了"）：
        #   **不能**写成"右下角有 ENTER 字样就按 ENTER" —— 很多场景（交互点、探索提示）
        #   右下角都有个通用 `⚔ ENTER` 图标，照着按会抢掉真正该做的动作（比如 `① 注視…`）。
        #   所以只认这条**具体文案**。
        # -------------------------------------------------------------
        try:
            proceed_hits = [t for t in (ocr_targets or [])
                            if any(w in (getattr(t, "text", "") or "") for w in ("進行", "进行", "繼續", "继续"))
                            and not any(neg in (getattr(t, "text", "") or "") for neg in ("進行中", "进行中", "進行度", "进行度", "條約", "条约", "協議", "协议", "任務", "任务"))
                            and t.center_rel[0] >= 0.55 and t.center_rel[1] >= 0.70]
        except Exception:  # noqa: BLE001
            proceed_hits = []
        # -------------------------------------------------------------
        # Boss 战后每周免费战利品领取（默认每周 4 张免費認證卡牌，有券 1/4~4/4 时优先按 F2 / 点(0.890, 0.398)领取，0/4 时绝不用体力换）
        # 真机证据 (media_1796482446823_caedd812.jpg)：
        #   右上角 `3/4`，中部右侧 `額外戰利品` + `消耗1個戰利品認證` + 按钮 `F2 ⬇ 獲得 1` (0.890, 0.398)。
        #   领取后按钮消失、文案变为「獲得了額外戰利品。」，再按 ENTER 繼續進行。
        # -------------------------------------------------------------
        claim_weekly = bool(self.config.get("archive", {}).get("claim_weekly_boss_loot", True))
        if claim_weekly and not any(w in text_corpus for w in ("補充戰利品", "补充战利品", "消耗60個埃忒耳", "消耗60个埃忒耳")):
            m_voucher = re.search(r"(\d+)\s*/\s*4", text_corpus)
            has_free_voucher = (m_voucher is not None and int(m_voucher.group(1)) > 0)
            # 跳过战利品警告弹窗：「尚有可獲得的額外戰利品 / 不使用戰利品認證卡牌直接繼續嗎？」
            is_skip_loot_warning = any(
                k in text_corpus for k in (
                    "尚有可", "不使用戰利品", "不使用战利品", "不使用利品",
                    "直接繼續", "直接继续", "直接縫", "不再顯示", "不再显示",
                )
            ) and any(k in text_corpus for k in ("戰利品", "战利品", "利品", "戟利品", "認證卡牌", "认证卡牌", "懿證卡牌"))
            if is_skip_loot_warning:
                if has_free_voucher:
                    logger.info(
                        f"【每周战利品 -> 拦截跳过】检测到「尚有可獲得的額外戰利品」警告弹窗 (剩余 {m_voucher.group(0)}) -> 按 ESC 取消并返回领取免费战利品..."
                    )
                    self._record(state, "safety:cancel_skip_weekly_loot")
                    self.ctx.input.tap_action("cancel", delay_after=1.4, label="【战利品】取消跳过(ESC)")
                    return True
                else:
                    logger.info("【每周战利品】免费额度已用完 (0/4)，确认直接继续...")
                    self._record(state, "safety:confirm_skip_weekly_loot")
                    self.ctx.input.tap_action("confirm", delay_after=1.4, label="【战利品】确认继续(ENTER)")
                    return True
            # 二次确认弹窗：「卡厄思戰利品 / 使用1張戰利品認證卡牌兌換獎勵」-> 无 ENTER 快捷键，必须直接点击橙色【獲得 1】
            is_loot_confirm_modal = (not is_skip_loot_warning) and any(
                k in text_corpus for k in (
                    "卡厄思戰利品", "卡厄思战利品", "卡厄思戟利品", "卡厄思利品",
                    "兌換獎勵", "兑换奖励", "可獲得獎勵", "可获得奖励", "使用1张利品", "使用1張戰利品",
                )
            ) and any(k in text_corpus for k in ("取消", "獲得", "获得", "認證卡牌", "认证卡牌", "懿證卡牌"))
            if has_free_voucher and is_loot_confirm_modal:
                logger.info(
                    f"【每周战利品 -> 确认兑换】检测到「卡厄思戰利品」确认弹窗 (剩余 {m_voucher.group(0)}) -> 直接点击橙色【獲得 1】..."
                )
                self._record(state, "safety:claim_weekly_boss_loot_confirm")
                claim_t = next(
                    (
                        t for t in (ocr_targets or [])
                        if any(k in (getattr(t, "text", "") or "") for k in ("獲得", "获得"))
                        and 0.50 <= getattr(t, "center_rel", (0, 0))[0] <= 0.80
                        and 0.64 <= getattr(t, "center_rel", (0, 0))[1] <= 0.78
                    ),
                    None,
                )
                if claim_t is not None:
                    self.ctx.input.click_target(claim_t, delay_after=1.8, label="【战利品】确认獲得(1券)")
                else:
                    self.ctx.input.click_rel(0.658, 0.708, delay_after=1.8, label="【战利品】确认獲得(1券)")
                return True
            already_claimed = any(k in text_corpus for k in ("獲得了額外", "获得了额外", "得了额外", "得了額外"))
            has_extra_loot_prompt = (not already_claimed) and (
                any(k in text_corpus for k in (
                    "額外戰利品", "额外战利品", "额外戟利品", "額外戟利品",
                    "额外利品", "額外利品", "消耗1個戰利品", "消耗1个战利品", "戰利品認證", "战利品认证",
                ))
            )
            if has_free_voucher and has_extra_loot_prompt:
                logger.info(
                    f"【每周战利品】检测到剩余免费凭证 ({m_voucher.group(0)}) 且可领取【額外戰利品 (F2 獲得)】-> 按 F2 免费领取..."
                )
                self._record(state, "safety:claim_weekly_boss_loot")
                if not self.ctx.input.send_key(KEYS["F2"], delay_after=1.5, label="【战利品】F2免费领取"):
                    self.ctx.input.click_rel(0.890, 0.398, delay_after=1.8, label="【战利品】点击獲得(1券)")
                return True

        if any(k in text_corpus for k in ("套裝效果", "套装效果", "套裝推薦戰鬥員", "套装推荐战斗员")) and not any(
            k in text_corpus for k in ("配置隊伍", "配置队伍", "德朗商店")
        ):
            logger.info("【弹窗关闭】检测到装备/记忆碎片详情预览框 -> 按 ESC 关闭...")
            self._record(state, "safety:relic_detail_close")
            if not self.ctx.input.tap_action("cancel", delay_after=1.0, label="【装备详情】ESC关闭"):
                self.ctx.input.click_rel(0.825, 0.228, delay_after=1.0, label="【装备详情】点击关闭")
            return True

        # -------------------------------------------------------------
        # 「記憶加工」三选一强化界面（2026/12/19 21:16 实机卡死 10 轮）
        #   顶部居中「記憶加工」+ 三张 記憶：贪婪 卡（0费 强化）+ 底部 ENTER【確認·免費】。
        #   卡面文案「以攻擊卡牌進行全體攻擊3次時…」里的「進行」让 proceed_hits 命中 →
        #   被当成「繼續進行」空按 ENTER 10 次。这里优先识别并按 1 号位 + ENTER 確認。
        # -------------------------------------------------------------
        try:
            from .evaluators import is_memory_process_screen as _is_mem_proc
            _mem_proc_hit = _is_mem_proc(text_corpus, ocr_targets or [])
        except Exception:  # noqa: BLE001
            _mem_proc_hit = False
        if _mem_proc_hit:
            self._record(state, "safety:memory_process_confirm")
            logger.info("【記憶加工】检测到记忆强化三选一界面 -> 选 1 号位并 ENTER 確認（免费，无消耗）...")
            self.ctx.input.tap_card(1, times=1, delay_after=0.4, label="【記憶加工】选1号位(键1)")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【記憶加工】ENTER確認"):
                self.ctx.input.click_rel(0.845, 0.954, delay_after=1.2, label="【記憶加工】点击確認")
            return True

        if proceed_hits or (
            any(k in text_corpus for k in ("探索度分數", "探索度分数", "暫時返回", "暂时返回"))
            and any(k in text_corpus for k in ("結算", "结算", "戰利品", "战利品", "利品"))
        ):
            hit_label = proceed_hits[0].text if proceed_hits else "結算·繼續進行"
            logger.info(f"【按键提示】右下角是「繼續進行」按钮（{hit_label!r}）-> 按 ENTER / 点击(0.890, 0.875)前进...")
            self._record(state, "safety:proceed_button")
            self.ctx.input.tap_action("confirm", delay_after=1.0, label="【肉鸽前进】繼續進行(ENTER)")
            if not proceed_hits:
                self.ctx.input.click_rel(0.890, 0.875, delay_after=1.2, label="【肉鸽前进】点击繼續進行")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check:「還有可用的卡牌…是否要結束這回合?」确认弹窗
        # 真机证据（主人 2026/10/6 截图）：按 E 结束回合时，如果手牌里还有能用的牌，
        # 游戏会弹这个确认框：`[ESC] 取消` / `[ENTER] 確認`。
        # 我们已经决定结束回合 -> 直接按 **ENTER 確認**（否则会一直停在这个弹窗上）。
        # -------------------------------------------------------------
        if any(w in text_corpus for w in ["結束這回合", "结束这回合", "不使用它們", "不使用它们",
                                          "還有可用的卡牌", "还有可用的卡牌"]):
            logger.info("【战斗】检测到「是否結束這回合」确认弹窗 -> 按 ENTER 確認结束回合...")
            self._record(state, "safety:end_turn_confirm")
            self.ctx.input.tap_action("confirm", delay_after=1.5, label="【战斗】確認结束回合(ENTER)")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 局内战斗攻击确认按钮（⚔ 攻擊 / ENTER）
        # 真机证据（主人 2026/10/11 截图 media_1791711090058_fab13cef.jpg）：
        #   "有时候进入战斗了已经是激活的R的状态，但是应该要点一下屏幕的，上面有一个攻击按钮，是enter按键"
        #   战斗中手牌上方中央弹出「⚔ 攻擊」椭圆胶囊框，底部带有「ENTER」按钮提示 (rx: 0.500, ry: 0.858)。
        #   处于该状态时，即便原生 AUTO(R) 已激活，游戏仍暂停等待玩家发起攻击！
        # 动作：
        #   发送 ENTER 确认键发起攻击，并辅以点击中央【攻擊】胶囊框 (0.500, 0.825)！
        # -------------------------------------------------------------
        from ..logic.battle_manager import BattleManager as _BM
        if _BM.is_attack_enter_screen(raw_img, state):
            _atk_now = time.time()
            _atk_prev_ts = float(getattr(self, "_attack_enter_last_ts", 0.0))
            _atk_streak = (int(getattr(self, "_attack_enter_streak", 0)) + 1) if (_atk_now - _atk_prev_ts < 4.0) else 1
            self._attack_enter_last_ts = _atk_now
            self._attack_enter_streak = _atk_streak
            self._record(state, "safety:battle_attack_enter")
            if _atk_streak <= 2:
                logger.info(f"【战斗攻击】检测到屏幕中央「⚔ 攻擊 / [ENTER]」攻击确认按钮 (第{_atk_streak}次) -> 发送 ENTER 发起攻击...")
                if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【战斗】ENTER攻击"):
                    self.ctx.input.click_rel(0.500, 0.825, delay_after=1.0, label="【战斗】点击攻擊按钮")
            elif _atk_streak == 3:
                logger.warning("【战斗攻击】ENTER 连续 2 次未消费 -> 改为直接点击中央【⚔ 攻擊】(0.500, 0.825)...")
                self.ctx.input.click_rel(0.500, 0.825, delay_after=1.0, label="【战斗】点击攻擊按钮")
            else:
                logger.warning("【战斗攻击】攻击确认框连续 3 次未退出 -> 按 ESC / 点击右下取消选靶，避免卡死...")
                self._attack_enter_streak = 0
                if not self.ctx.input.tap_action("cancel", delay_after=1.0, label="【战斗】ESC取消选靶"):
                    self.ctx.input.click_rel(0.916, 0.835, delay_after=1.0, label="【战斗】点击取消选靶")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 底部中央的橙色大按钮（弹窗的【關閉】/【確認】）
        # 例：「查看詳情」卡牌详情弹窗 —— 它没有右上角 [X]，只有一个橙色【關閉】，
        # 而且 OCR 实测**完全认不出**「關閉」两个字，只能靠视觉识别。
        # 只认底部中央 (x 0.30~0.70)，右下角的【確認】/【回合結束】不在此范围，不会误伤。
        # ⚠️ 注意：若处于 3 卡牌等距布局或灵光一闪选牌界面（背景眼球火光会产生橙色像素），
        # 绝不能当成弹窗关闭按钮误点，必须放行至正常选牌逻辑！
        # -------------------------------------------------------------
        from ..core.features import card_layout
        is_card_detail = any(w in text_corpus for w in ["查看詳情", "查看祥情"])
        has_3cards_layout = bool(card_layout(ocr_targets).get('ok', False))
        is_epiphany_screen = (
            any(w in text_corpus for w in ["靈光一閃", "灵光一闪", "靈光一", "靈光"])
            and any(w in text_corpus for w in ["查看內容", "查看内容", "CAPS", "效果選擇", "效果选择"])
            and not is_card_detail
            and not any(w in text_corpus for w in ["詳情", "详情"])
        )
        is_dual_or_assign_bottom = (not is_card_detail) and any(
            w in text_corpus for w in (
                "取消", "購買", "购买", "購置", "長按穿戴中", "长按穿戴中",
                "140pt", "120pt", "提煉", "提炼", "提烦", "提練", "跳過", "跳过", "決定", "决定",
            )
        )
        if is_card_detail or not (has_3cards_layout or is_epiphany_screen or is_dual_or_assign_bottom):
            h_img, w_img = raw_img.shape[:2]
            strip = raw_img[int(0.88 * h_img):int(0.98 * h_img), int(0.30 * w_img):int(0.70 * w_img)]
            if strip.size > 0:
                hsv_s = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
                mask_o = cv2.inRange(hsv_s, np.array([8, 120, 120]), np.array([25, 255, 255]))
                if np.count_nonzero(mask_o) >= 8000:
                    ys, xs = np.nonzero(mask_o)
                    if (xs.max() - xs.min()) >= int(0.10 * w_img):     # 必须是"横向长条"按钮，不是零散色块
                        cx = int(0.30 * w_img + xs.mean())
                        cy = int(0.88 * h_img + ys.mean())
                        rx = cx / float(w_img)
                        if not is_card_detail and not (0.42 <= rx <= 0.58):
                            cx = cy = -1
                        if cx >= 0:
                            self._record(state, "safety:bottom_center_button")
                            if is_card_detail and "ESC" in text_corpus.upper():
                                logger.info("【弹窗关闭】检测到「查看詳情」且有 ESC 快捷键 -> 优先按 ESC 关闭...")
                                if not self.ctx.input.tap_action("cancel", delay_after=1.2, label="【弹窗】ESC關閉"):
                                    self.ctx.input.click_rel(rx, cy / float(h_img), delay_after=1.5, label="【弹窗】關閉/確認")
                            else:
                                logger.info(f"【弹窗关闭】检测到底部中央橙色大按钮（關閉/確認），点击退回上一层 (坐标: {cx}, {cy})...")
                                self.ctx.input.click_rel(rx, cy / float(h_img), delay_after=1.5, label="【弹窗】關閉/確認")
                            return True

        # -------------------------------------------------------------
        # Universal Safety Check:「點擊畫面可關閉視窗」/ 底部中央 [ENTER] 关闭视窗弹窗
        # 真机证据（主人 2026/10/11 截图与 fixtures_auto 深度取证）：
        #   1. 战前灵光一闪卡牌预览：「靈光一閃卡牌」+ 底部「點擊畫面可關閉視窗。ENTER」
        #   2. 局内分析/突发事件结果：研究技术弹窗 + 底部「點擊畫面可關閉視窗。ENTER」
        # 原先因未识别此弹窗，导致在此处原地等待（卡死守卫从 stuck=4 一直升到 stuck=10 后才按 ESC/关闭脱困）。
        # 动作：
        #   立即按 ENTER 确认键（官方快捷键），辅以点击屏幕中央任意处，0.5秒干净关闭弹窗并推进！
        # -------------------------------------------------------------
        # 剧情旁白护栏（主人 2026/12/19，LV110 局实锤二次）：
        #   台词演出（SPACE 提示 + 长句旁白，无 ENTER/选项/出牌证据）会被误判成事件框/弹窗，
        #   幻影选项空点循环直到卡死守卫停机 -> 直接按 SPACE 推进剧情。
        #   真实事件框(ENTER)、灵光一闪触发屏、战斗出牌屏均带排除关键词，绝不误触发。
        _SPACE_TOKENS = ("SPACE", "SFACE", "5PACE", "SPACF", "SPAGE", "SRACE")
        has_space_hint = any(
            (getattr(t, "text", "") or "").strip("()[]（）【】 \t").upper() in _SPACE_TOKENS
            for t in (ocr_targets or [])
        )
        has_mid_bubble_space = any(
            (getattr(t, "text", "") or "").strip("()[]（）【】 \t").upper() in _SPACE_TOKENS
            and 0.15 <= getattr(t, "center_rel", (0.0, 0.0))[1] <= 0.72
            for t in (ocr_targets or [])
        )
        has_bottom_right_space = any(
            (getattr(t, "text", "") or "").strip("()[]（）【】 \t").upper() in _SPACE_TOKENS
            and getattr(t, "center_rel", (0.0, 0.0))[0] >= 0.85
            and getattr(t, "center_rel", (0.0, 0.0))[1] >= 0.80
            for t in (ocr_targets or [])
        )
        has_narration_line = any(
            len((getattr(t, "text", "") or "").strip()) >= 12
            and any(ch in (getattr(t, "text", "") or "") for ch in ("，", "。", "？", "！", "，", "。"))
            for t in (ocr_targets or [])
        ) or (
            has_bottom_right_space
            and any(
                len((getattr(t, "text", "") or "").strip()) >= 8
                and 0.68 <= getattr(t, "center_rel", (0.0, 0.0))[1] <= 0.96
                for t in (ocr_targets or [])
            )
        ) or (
            has_mid_bubble_space
            and any(
                len((getattr(t, "text", "") or "").strip()) >= 3
                and 0.15 <= getattr(t, "center_rel", (0.0, 0.0))[1] <= 0.72
                and any(ch in (getattr(t, "text", "") or "") for ch in ("。", "？", "！", "，", "°", "…"))
                for t in (ocr_targets or [])
            )
        )
        has_option_or_enter = ("ENTER" in text_corpus.upper()) or any(
            w in text_corpus for w in (
                "選項", "选项", "抉擇", "抉择", "選擇", "选择", "3選", "3选", "請選擇", "请选择",
                "關閉視窗", "关闭视窗", "點擊畫面", "点击画面",
                "靈光一閃", "灵光一闪", "欲觸發", "欲触发",
                "攻擊", "攻击", "技能", "強化", "强化", "結束回合", "结束回合", "點數", "点数", "手牌",
            )
        )
        if ((has_space_hint and has_narration_line) or has_bottom_right_space) and not has_option_or_enter:
            _now_z = time.time()
            _auto_skip_s = bool((self.config.get("main_story", {}) or {}).get("auto_skip_dialog", True))
            if _auto_skip_s and (_now_z - getattr(self, "_last_narration_z_ts", 0.0)) >= 8.0:
                self._last_narration_z_ts = _now_z
                logger.info("【剧情旁白护栏】检测到台词演出 -> 尝试按 Z 极速跳过整段剧情（8s 冷却）...")
                self._record(state, "safety:story_narration_skip_z")
                self.ctx.input.tap_action("skip_cutscene", delay_after=0.55, label="【剧情】Z尝试跳过")
                return True
            logger.info("【剧情旁白护栏】检测到台词演出（SPACE 提示且无 ENTER/选项证据）-> 按 SPACE 推进剧情...")
            self._record(state, "safety:story_narration_advance")
            if not self.ctx.input.tap_action("advance_dialogue", delay_after=0.6, label="【剧情】推进台词(SPACE)"):
                self.ctx.input.send_key(0x20, delay_after=0.6, label="【剧情】推进台词(SPACE直发)")
            return True

        has_close_window_text = any(
            any(w in (getattr(t, "text", "") or "") for w in ["關閉視窗", "关闭视窗", "可關閉", "可关闭", "點擊畫面", "点击画面", "點擎", "關朋"])
            and t.center_rel[1] >= 0.85
            for t in (ocr_targets or [])
        ) or any(w in text_corpus for w in ["關閉視窗", "关闭视窗", "點擊畫面可關閉", "点击画面可关闭"])
        # 2026/12/19 17:58 实机：事件奖励「纯白記憶」说明弹窗底部关闭提示 OCR 残字严重——
        #   「點龄书面可閣阴祖窗」「點書面可鼠閣褐窗」「订閣祖窗」（都 ry≈0.99 底部居中）。
        # 原规则未命中 → 卡死守卫空等 12 秒才 ESC。补充残字变体（都要求位于底部 ry>=0.85）。
        if not has_close_window_text:
            _close_frag = ("點龄书", "點書面", "点书面", "點擊书", "关閉祖窗", "關閉祖窗", "關閉褐窗", "可閣阴祖", "可鼠閣", "阁祖窗", "閣祖窗", "閣褐窗", "阴祖窗")
            has_close_window_text = any(
                any(w in (getattr(t, "text", "") or "") for w in _close_frag)
                and getattr(t, "center_rel", (0.5, 0.0))[1] >= 0.85
                for t in (ocr_targets or [])
            )

        has_bottom_enter_center = any(
            (getattr(t, "text", "") or "").strip().upper() == "ENTER"
            and 0.40 <= t.center_rel[0] <= 0.60 and t.center_rel[1] >= 0.92
            for t in (ocr_targets or [])
        )

        if has_close_window_text or has_bottom_enter_center:
            self._record(state, "safety:click_to_close_modal")
            has_enter_hint = has_bottom_enter_center or ("ENTER" in text_corpus.upper())
            if has_enter_hint:
                logger.info("【弹窗推进】检测到 [ENTER] 关闭提示 -> 键盘优先发送 ENTER 推进...")
                if not self.ctx.input.tap_action("confirm", delay_after=0.9, label="【弹窗】ENTER关闭"):
                    self.ctx.input.click_rel(0.50, 0.14, delay_after=0.9, label="【弹窗】安全顶部空白处关闭")
            else:
                logger.info("【弹窗推进】检测到「點擊畫面可關閉視窗」(无ENTER键位) -> 点击画面关闭推进...")
                self.ctx.input.click_rel(0.50, 0.14, delay_after=0.9, label="【弹窗】安全顶部空白处关闭")
            return True

        # -------------------------------------------------------------
        # 「灵光一閃」强化卡单卡展示弹窗（2026/12/19 18:15 实机卡死修复）
        #   线上 OCR 只读到顶部「靈光一罔」+ 卡面描述（「技能」「持1回合，友軍治瘾量 +50%」），
        #   读不到底部「點擊畫面可關閉視窗。ENTER」→ 上面两条弹窗分支都没命中；
        #   而描述文字让 eval_battle 误给 60 分 → 智能出牌盲按 1~10/E 20 轮（全被弹窗吃掉）。
        #   判据见 evaluators.is_epiphany_reveal_popup：顶部居中灵光标题 + 无手牌计数/HP/F1-F3/CTRL。
        # -------------------------------------------------------------
        try:
            from .evaluators import is_epiphany_reveal_popup as _is_reveal
            _reveal_hit = _is_reveal(text_corpus, ocr_targets or [])
        except Exception:  # noqa: BLE001
            _reveal_hit = False
        if _reveal_hit:
            self._record(state, "safety:epiphany_reveal_confirm")
            logger.info("【灵光展示】检测到强化卡单卡展示弹窗（无手牌计数/HP）-> 按 ENTER 关闭推进...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.1, label="【灵光展示】ENTER关闭"):
                self.ctx.input.click_rel(0.50, 0.50, delay_after=1.1, label="【灵光展示】点击画面关闭")
            return True

        # 新赛季「關於不朽的假說」局内料理书签弹窗：
        #   状态1（右侧抽屉已打开，含 僅顯示可製作的料理 / (0/2)/(1/2)/(2/2)）：
        #     - 0/2 时点右下【加入書籤】(0.73..0.96, 0.90..0.95) 把当前默认选中的料理加入书签；
        #     - 1/2 或 2/2 时点右上角 X (0.968, 0.056) 关闭抽屉回到主弹窗。
        #   状态2（主弹窗，右侧抽屉已关闭）：
        #     - 右下【決定】已亮起 -> 按 ENTER / 点击【決定】确认关闭；
        #     - 右下【決定】未亮起 -> 点击左侧【+ 書籤】卡片打开右侧抽屉。
        if any(
            k in text_corpus for k in (
                "加入書籤", "加入书签", "加入書綫", "加入書線", "目標的料理", "目标的料理",
                "製作為目標", "制作为目标", "推薦材料", "推荐材料", "推材料",
                "僅顯示可製作", "仅显示可制作", "懂无示可製作", "僅显示可製作",
            )
        ) or (
            any(k in text_corpus for k in ("書籤", "书签", "書綫", "書線"))
            and any(k in text_corpus for k in ("決定", "决定", "今日不再顯示", "今日不再显示", "今日不再无示"))
        ):
            self._record(state, "safety:cooking_bookmark_confirm")
            drawer_open = any(
                k in text_corpus for k in (
                    "僅顯示可製作", "仅显示可制作", "懂无示可製作", "僅显示可製作",
                    "(0/2)", "(1/2)", "(2/2)", "0/2", "1/2", "2/2",
                )
            )
            if drawer_open:
                if any(k in text_corpus for k in ("(1/2)", "(2/2)", "1/2", "2/2")):
                    logger.info("【新赛季料理书签】抽屉已加入料理书签 -> 点击右上角 X 关闭抽屉...")
                    self.ctx.input.click_rel(0.968, 0.056, delay_after=1.0, label="【料理书签】关闭右侧抽屉X")
                else:
                    # 首次引导时右侧【暗星式早午餐】有白色高亮框、底部【加入書籤】被遮罩变暗(V<155)；
                    # 必须先点击高亮的料理卡片，再点亮起的【加入書籤】。
                    add_btn_bright = True
                    if raw_img is not None and raw_img.size > 0:
                        ih, iw = raw_img.shape[:2]
                        add_roi = raw_img[int(0.90 * ih):int(0.95 * ih), int(0.74 * iw):int(0.95 * iw)]
                        if add_roi.size > 0:
                            hsv_a = cv2.cvtColor(add_roi, cv2.COLOR_BGR2HSV)
                            add_btn_bright = float(np.mean(hsv_a[:, :, 2])) >= 155.0
                    if not add_btn_bright:
                        # 选出右侧抽屉中亮度最高的料理卡片（首次强制引导只会放行白色高亮框所在行）
                        best_row_y = 0.47
                        if raw_img is not None and raw_img.size > 0:
                            ih, iw = raw_img.shape[:2]
                            best_v = -1.0
                            for y1, y2, cy in ((0.27, 0.37, 0.32), (0.41, 0.53, 0.47), (0.56, 0.67, 0.61)):
                                r = raw_img[int(y1 * ih):int(y2 * ih), int(0.72 * iw):int(0.96 * iw)]
                                if r.size > 0:
                                    v = float(np.mean(cv2.cvtColor(r, cv2.COLOR_BGR2HSV)[:, :, 2]))
                                    if v > best_v:
                                        best_v = v
                                        best_row_y = cy
                        logger.info(f"【新赛季料理书签】底部【加入書籤】被引导遮罩 -> 点击高亮料理卡片 (0.84, {best_row_y:.2f})...")
                        self.ctx.input.click_area_rel(0.75, best_row_y - 0.04, 0.94, best_row_y + 0.04, delay_after=1.0, label="【料理书签】点击高亮料理卡片")
                    else:
                        logger.info("【新赛季料理书签】右侧料理抽屉已打开 (0/2) -> 点击右下【加入書籤】...")
                        add_btn = next(
                            (
                                t for t in (ocr_targets or [])
                                if any(k in (getattr(t, "text", "") or "") for k in ("加入書籤", "加入书签", "加入書綫", "加入書線"))
                                and getattr(t, "center_rel", (0, 0))[0] > 0.68
                                and getattr(t, "center_rel", (0, 0))[1] > 0.85
                            ),
                            None,
                        )
                        if add_btn is not None:
                            self.ctx.input.click_target(add_btn, delay_after=1.0, label="【料理书签】点击加入書籤(OCR)")
                        else:
                            self.ctx.input.click_area_rel(0.74, 0.90, 0.95, 0.95, delay_after=1.0, label="【料理书签】点击加入書籤")
                return True

            # 判断右下角【決定】按钮是否已高亮可用（未加入任何料理书签时按钮呈暗棕色 V<140，按 ENTER 无效）
            decide_enabled = False
            if raw_img is not None and raw_img.size > 0:
                ih, iw = raw_img.shape[:2]
                btn_roi = raw_img[int(0.89 * ih):int(0.96 * ih), int(0.80 * iw):int(0.98 * iw)]
                if btn_roi.size > 0:
                    hsv_btn = cv2.cvtColor(btn_roi, cv2.COLOR_BGR2HSV)
                    bright_ratio = float(np.count_nonzero(hsv_btn[:, :, 2] >= 160)) / float(hsv_btn.shape[0] * hsv_btn.shape[1])
                    decide_enabled = bright_ratio >= 0.15
            if decide_enabled:
                logger.info("【新赛季料理书签】右下【決定】已亮起 -> 按 ENTER / 点击【決定】确认关闭...")
                if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【料理书签】ENTER決定"):
                    self.ctx.input.click_area_rel(0.82, 0.89, 0.96, 0.95, delay_after=1.0, label="【料理书签】点击決定")
            else:
                logger.info("【新赛季料理书签】右下【決定】未亮起（需先加入料理书签）-> 点击左侧【+ 書籤】卡片...")
                self.ctx.input.click_area_rel(0.32, 0.35, 0.47, 0.65, delay_after=1.2, label="【料理书签】点击左侧+書籤")
            return True

        # 零号系统通关结算「獲得法典」3选1界面（2026/12/27 实机 13:54:50）：
        # 右侧高倍率法典常含词条「·在安全區域無法休息」，若不在此优先拦截会被 text_lock 误锁为 CAMP_SHOP 连按 1 停机。
        if any(k in text_corpus for k in ("獲得法典", "获得法典")):
            _cols = {0: [], 1: [], 2: []}
            for _t in (ocr_targets or []):
                _cx, _cy = getattr(_t, "center_rel", (0.5, 0.5))
                if 0.22 <= _cy <= 0.82:
                    _ci = 0 if _cx < 0.36 else (1 if _cx < 0.66 else 2)
                    _cols[_ci].append(getattr(_t, "text", "") or "")
            _scores = []
            for _ci, _tie in ((1, 2), (0, 1), (2, 0)):
                _blob = " ".join(_cols[_ci])
                _sc = _tie
                if any(k in _blob for k in ("無法休息", "无法休息")):
                    _sc -= 100
                if any(k in _blob for k in ("減少40%", "减少40%", "減少30%", "减少30%")):
                    _sc -= 80
                if "160pt" in _blob:
                    _sc += 25
                elif "150pt" in _blob:
                    _sc += 20
                elif "140pt" in _blob:
                    _sc += 15
                _scores.append((_sc, _ci))
            _best_ci = max(_scores)[1]
            _card_x = (0.20, 0.50, 0.80)[_best_ci]
            logger.info(f"【零号系统 -> 獲得法典】检测到通关 3选1 法典奖励 -> 避开禁休/减血词条，选定第 {_best_ci + 1} 张法典并点击【確認】 (scores={_scores})...")
            self._record(state, f"safety:obtain_codex_pick_{_best_ci + 1}")
            self.ctx.input.click_rel(_card_x, 0.520, delay_after=0.55, label=f"【獲得法典】选中第{_best_ci + 1}张法典")
            self.ctx.input.click_rel(0.875, 0.915, delay_after=1.4, label="【獲得法典】点击確認")
            return True

        # 02 虛像劇場专属：人格面具卡牌刻印（「為人格面具卡牌賦予新的刻印效果。」）
        if any(k in text_corpus for k in ("人格面具卡牌刻印", "為人格面具卡牌", "为人格面具卡牌", "要刻印人格面具")):
            _now_mi = time.time()
            _prev_mi = float(getattr(self, "_mask_imprint_last_ts", 0.0))
            _tries = (int(getattr(self, "_mask_imprint_tries", 0)) + 1) if (_now_mi - _prev_mi < 12.0) else 1
            self._mask_imprint_last_ts = _now_mi
            self._mask_imprint_tries = _tries
            self._record(state, f"safety:mask_imprint_try_{_tries}")
            if _tries <= 3:
                _order = ((0.080, 0.545, "2号位"), (0.080, 0.695, "3号位"), (0.080, 0.395, "1号位"))
                _hx, _hy, _hname = _order[_tries - 1]
                logger.info(f"【02 虛像劇場 -> 人格面具刻印】尝试选择左侧 {_hname} ({_hx:.3f}, {_hy:.3f}) 并按 ENTER/点击【確認】 (第{_tries}次)...")
                self.ctx.input.click_rel(_hx, _hy, delay_after=0.5, label=f"【面具刻印】选中{_hname}")
                if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【面具刻印】ENTER確認"):
                    self.ctx.input.click_rel(0.895, 0.918, delay_after=1.2, label="【面具刻印】点击確認")
            else:
                logger.warning("【02 虛像劇場 -> 人格面具刻印】尝试 3 位角色均未推进 -> 点击【跳過】(0.715, 0.918)...")
                self._mask_imprint_tries = 0
                self.ctx.input.click_rel(0.715, 0.918, delay_after=1.2, label="【面具刻印】点击跳過")
            return True

        # 新赛季「關於不朽的假說」通关结算【選擇保存材料 (0/1)】界面
        # 2026/12/25 实机取证（20261225-091809_UNKNOWN_stuck7 / 091824_EVENT_stuck10）：
        #   - OCR 常把標題读成「撑保存材料」，底部提示「※未保存的材料會消失。」
        #   - 若有首次教学遮罩（SPACE 气泡位于 ry 0.40~0.72）-> 先按 SPACE 推进教学
        #   - 右下【決定】按钮未选中(0/1)为灰色禁用态，选中后变橙色启用态 (>= 0.72) -> 直接点击【決定】
        #   - 否则点击底部【自動選擇】(0.535, 0.926) 自动填充最优材料；连续 3 次未推进则按 F1 跳过
        if any(
            k in text_corpus for k in (
                "保存材料", "未保存的材料", "已解鎖欄位數", "已解锁栏位数",
            )
        ):
            self._record(state, "safety:season_save_material")
            _sm_space = any(
                "SPACE" in (getattr(t, "text", "") or "").upper()
                and 0.40 <= getattr(t, "center_rel", (0.5, 0.9))[1] <= 0.72
                for t in (ocr_targets or [])
            )
            if _sm_space:
                logger.info("【新赛季保存材料】检测到首次教学遮罩 [SPACE] -> 按 SPACE 推进教学...")
                self.ctx.input.send_key(KEYS["SPACE"], delay_after=0.8, label="【保存材料】SPACE推进教学")
                return True
            _sm_confirm_enabled = False
            if raw_img is not None and raw_img.size > 0:
                _smih, _smiw = raw_img.shape[:2]
                _smbtn = raw_img[int(0.89 * _smih):int(0.96 * _smih), int(0.81 * _smiw):int(0.97 * _smiw)]
                if _smbtn.size > 0:
                    _smhsv = cv2.cvtColor(_smbtn, cv2.COLOR_BGR2HSV)
                    _smorange = int(
                        np.count_nonzero(
                            (_smhsv[:, :, 0] >= 5)
                            & (_smhsv[:, :, 0] <= 28)
                            & (_smhsv[:, :, 1] >= 110)
                            & (_smhsv[:, :, 2] >= 150)
                        )
                    )
                    _sm_confirm_enabled = (float(_smorange) / float(_smbtn.shape[0] * _smbtn.shape[1])) >= 0.72
            if _sm_confirm_enabled:
                self._save_mat_attempt = 0
                logger.info("【新赛季保存材料】检测到右下【決定】已启用(橙色) -> 直接点击确认推进...")
                self.ctx.input.click_area_rel(0.82, 0.895, 0.96, 0.955, delay_after=1.1, label="【保存材料】点击決定")
                return True
            _sm_att = int(getattr(self, "_save_mat_attempt", 0))
            self._save_mat_attempt = _sm_att + 1
            if _sm_att >= 3:
                self._save_mat_attempt = 0
                logger.info("【新赛季保存材料】多次自动选择未推进 -> 点击【F1 跳過】避免卡死...")
                if not self.ctx.input.send_key(KEYS["F1"], delay_after=1.0, label="【保存材料】F1跳過"):
                    self.ctx.input.click_area_rel(0.64, 0.895, 0.78, 0.955, delay_after=1.0, label="【保存材料】点击跳過")
                return True
            logger.info(f"【新赛季保存材料】右下【決定】未启用 -> 点击底部【自動選擇】(0.535, 0.926) (第{_sm_att + 1}次)...")
            self.ctx.input.click_area_rel(0.46, 0.895, 0.60, 0.955, delay_after=0.9, label="【保存材料】点击自動選擇")
            return True

        # 新赛季「關於不朽的假說」战后【採集行動】选卡弹窗（剝取 / 探索周圍 / 廢棄補給箱 + [F1] 跳過 + [ENTER] 確認）
        if any(
            k in text_corpus for k in (
                "採集行動", "采集行动", "探集行動", "探集行动",
                "廢棄補給箱", "废弃补给箱", "魔補给箱", "魔補給箱",
                "可獲得的品項", "可获得的品项",
            )
        ) or (
            any(k in text_corpus for k in ("剝取", "剥取"))
            and any(k in text_corpus for k in ("探索周圍", "探索周围", "確認", "确认", "跳過", "跳过"))
        ):
            self._record(state, "safety:season_gathering_action")
            has_space_hint = any(
                "SPACE" in (getattr(t, "text", "") or "").upper()
                for t in (ocr_targets or [])
            )
            if has_space_hint and not getattr(self, "_gather_space_tried", False):
                self._gather_space_tried = True
                logger.info("【新赛季採集行動】检测到引导气泡 [SPACE] -> 先按 SPACE 推进引导...")
                self.ctx.input.send_key(KEYS["SPACE"], delay_after=0.8, label="【採集行動】SPACE推进引导")
                return True
            self._gather_space_tried = False
            _g_attempt = int(getattr(self, "_gather_attempt", 0))
            self._gather_attempt = _g_attempt + 1
            if _g_attempt >= 3:
                self._gather_attempt = 0
                logger.info("【新赛季採集行動】多次选卡未推进 -> 按 F1 跳过采集避免卡死...")
                if not self.ctx.input.send_key(KEYS["F1"], delay_after=1.0, label="【採集行動】F1跳過"):
                    self.ctx.input.click_area_rel(0.63, 0.90, 0.78, 0.96, delay_after=1.0, label="【採集行動】点击跳過")
                return True
            # 2026/12/25 实机修复：与「派遣支援」同一问题——tap_action("confirm") 返回 True 会屏蔽右下确认点击，
            # 且重复点选同一张卡可能取消选中。改为先看右下【確認】是否已呈橙色启用态：
            #   - 橙色比例 >= 0.35 -> 直接点击右下【確認】按钮
            #   - 灰色禁用态       -> 只选中一次采集卡（优先 OCR 定位，兼容 1/2/3 卡排版），下一帧变橙后再点确认
            _g_confirm_enabled = False
            if raw_img is not None and raw_img.size > 0:
                _gih, _giw = raw_img.shape[:2]
                _gbtn = raw_img[int(0.89 * _gih):int(0.96 * _gih), int(0.81 * _giw):int(0.97 * _giw)]
                if _gbtn.size > 0:
                    _ghsv = cv2.cvtColor(_gbtn, cv2.COLOR_BGR2HSV)
                    _gorange = int(
                        np.count_nonzero(
                            (_ghsv[:, :, 0] >= 5)
                            & (_ghsv[:, :, 0] <= 28)
                            & (_ghsv[:, :, 1] >= 110)
                            & (_ghsv[:, :, 2] >= 150)
                        )
                    )
                    _g_confirm_enabled = (float(_gorange) / float(_gbtn.shape[0] * _gbtn.shape[1])) >= 0.72
            if _g_confirm_enabled:
                logger.info("【新赛季採集行動】检测到右下【確認】已启用(橙色) -> 直接点击确认推进...")
                self.ctx.input.click_area_rel(0.82, 0.895, 0.96, 0.955, delay_after=1.0, label="【採集行動】点击確認")
                return True
            # 优先按 OCR 标签定位第 1 张采集卡（兼容 1/2/3 张卡居中排版差异，绝不硬编码 0.285！）
            _g_card = next(
                (
                    t for t in (ocr_targets or [])
                    if any(k in (getattr(t, "text", "") or "") for k in ("剝取", "剥取", "探索周圍", "探索周围", "探索周", "廢棄補給", "废弃补给"))
                    and 0.15 <= getattr(t, "center_rel", (0, 0))[0] <= 0.85
                    and 0.55 <= getattr(t, "center_rel", (0, 0))[1] <= 0.78
                ),
                None,
            )
            if _g_card is not None:
                gx, gy = getattr(_g_card, "center_rel", (0.39, 0.68))
                logger.info(f"【新赛季採集行動】OCR 锁定采集卡『{_g_card.text}』({gx:.3f}, {gy-0.16:.3f}) -> 选中卡片等待确认按钮启用...")
                self.ctx.input.click_rel(gx, max(0.30, gy - 0.16), delay_after=0.75, label="【採集行動】选中采集卡(OCR)")
            else:
                logger.info("【新赛季採集行動】未读到采集卡标签 -> 点击中左候选位 (0.392, 0.50) 等待确认按钮启用...")
                self.ctx.input.click_area_rel(0.33, 0.36, 0.45, 0.65, delay_after=0.75, label="【採集行動】选中采集卡")
            return True

        # 新赛季首次教学悬浮气泡（中上屏 0.15<=rx<=0.65 且 0.15<=ry<=0.48 出现独立的 SPACE 提示，如「獲得的材料可以在這裡確認喔。」）
        # 严格排除右上角常驻图例「SPACE 確認卡牌資訊」(rx>0.75, ry<0.12) 与选牌界面。
        _upper_space_t = None
        if not any(
            k in text_corpus for k in (
                "確認卡牌", "确懿卡牌", "确认卡牌", "選擇卡牌", "选择卡牌",
                "欲移除", "欲複製", "欲复制", "CAPS",
            )
        ):
            _upper_space_t = next(
                (
                    t for t in (ocr_targets or [])
                    if (getattr(t, "text", "") or "").strip().upper() == "SPACE"
                    and 0.15 <= getattr(t, "center_rel", (0.5, 0.9))[0] <= 0.65
                    and 0.15 <= getattr(t, "center_rel", (0.5, 0.9))[1] <= 0.48
                ),
                None,
            )
        if _upper_space_t is not None:
            self._record(state, "safety:upper_tutorial_space_bubble")
            _ut_step = getattr(self, "_upper_tut_step", 0)
            self._upper_tut_step = (_ut_step + 1) % 3
            if _ut_step == 0:
                logger.info("【教学气泡】检测到上半屏悬浮引导气泡 [SPACE] -> 点击气泡位置推进教学...")
                self.ctx.input.click_target(_upper_space_t, delay_after=0.8, label="【教学气泡】点击SPACE气泡")
            elif _ut_step == 1:
                logger.info("【教学气泡】气泡点击未退出 -> 按 SPACE 推进教学...")
                self.ctx.input.send_key(KEYS["SPACE"], delay_after=0.8, label="【教学气泡】SPACE推进")
            else:
                logger.info("【教学气泡】气泡仍未退出 -> 点击顶部高亮材料栏/画面中央推进教学...")
                self.ctx.input.click_rel(0.58, 0.055, delay_after=0.8, label="【教学气泡】点击顶部高亮栏")
            return True
        self._upper_tut_step = 0

        # 新赛季「派遣支援 / 料理卡牌」多页图文教学弹窗（右侧白色箭头 > 位于 x=0.955, y=0.50；翻到末页点底部白色 [× 確認] 关闭）
        # 严格排除篝火安全区主界面（按钮栏自带「派遣支援」字样）与战斗手牌
        _is_cooking_card_guide = (
            any(k in text_corpus for k in ("最低菜序", "合成為最低", "合成为最低"))
            or ("料理卡牌" in text_corpus and any(k in text_corpus for k in ("放入牌組", "放入牌组", "菜序")))
        )
        _is_dispatch_cards = (
            any(k in text_corpus for k in ("重新探索", "重斯探索"))
            and any(k in text_corpus for k in ("完成獎勵", "完成奖励", "登場怪物", "登场怪物", "討伐", "讨伐", "暗星", "阿比圖姆", "阿比图姆"))
        ) or (
            any(k in text_corpus for k in ("討伐菁英", "讨伐菁英", "討伐阿比", "讨伐阿比"))
        )
        if (any(k in text_corpus for k in ("派遣支援", "派遣任务", "派遣任務")) or _is_cooking_card_guide or _is_dispatch_cards) and not any(
            k in text_corpus for k in (
                "方舟都市", "卡厄思", "戰鬥結束", "战斗结束",
                "德朗商店", "安全區域", "安全区域", "休息", "冥想", "製作料理", "制作料理",
            )
        ):
            self._record(state, "safety:season_dispatch_guide")
            has_right_arrow = False
            if raw_img is not None and raw_img.size > 0:
                ih, iw = raw_img.shape[:2]
                arrow_roi = raw_img[int(0.43 * ih):int(0.57 * ih), int(0.93 * iw):int(0.985 * iw)]
                if arrow_roi.size > 0:
                    hsv_ar = cv2.cvtColor(arrow_roi, cv2.COLOR_BGR2HSV)
                    white_px = int(np.count_nonzero((hsv_ar[:, :, 1] <= 40) & (hsv_ar[:, :, 2] >= 220)))
                    has_right_arrow = white_px >= 35
            if has_right_arrow:
                logger.info("【新赛季派遣支援】检测到多页教学弹窗右箭头 (>) -> 点击翻下一页 (0.955, 0.50)...")
                self.ctx.input.click_rel(0.955, 0.500, delay_after=0.8, label="【派遣支援教学】点击右箭头翻页")
            else:
                # 区分末页教学弹窗（底部居中白色 [× 確認] 按钮 x=0.40..0.60, y=0.87..0.94，不响应 ENTER）
                # 与正式派遣支援选卡页（3张卡 + 右下橙色确认按钮）
                has_center_white_btn = False
                if raw_img is not None and raw_img.size > 0:
                    ih, iw = raw_img.shape[:2]
                    cb_roi = raw_img[int(0.87 * ih):int(0.94 * ih), int(0.41 * iw):int(0.59 * iw)]
                    if cb_roi.size > 0:
                        hsv_cb = cv2.cvtColor(cb_roi, cv2.COLOR_BGR2HSV)
                        white_ratio = float(np.count_nonzero((hsv_cb[:, :, 1] <= 35) & (hsv_cb[:, :, 2] >= 210))) / float(cb_roi.shape[0] * cb_roi.shape[1])
                        has_center_white_btn = white_ratio >= 0.45
                if has_center_white_btn:
                    logger.info("【新赛季派遣支援】教学末页底部居中白色【× 確認】-> 直接点击 (0.50, 0.905) 关闭...")
                    self.ctx.input.click_area_rel(0.43, 0.88, 0.57, 0.93, delay_after=1.0, label="【派遣支援教学】点击底部確認")
                else:
                    # 2026/12/25 实机取证修复：派遣支援卡片点击是「选中/取消」开关！
                    #   旧逻辑每帧先点 (0.50, 0.50) 再按 ENTER，导致奇数帧选中→偶数帧取消选中，
                    #   且 tap_action("confirm") 返回 True 屏蔽了右下确认按钮点击回退，引发 20 步死循环。
                    #   改为直接检测右下【確認】按钮橙色启用态：
                    #     - 橙色比例 >= 0.35（已选中卡片）-> 直接点击右下橙色【確認】按钮
                    #     - 灰色禁用态（未选中卡片）    -> 只点一次中间卡片，下一帧确认变橙后再点确认
                    confirm_enabled = False
                    if raw_img is not None and raw_img.size > 0:
                        ih, iw = raw_img.shape[:2]
                        btn_roi = raw_img[int(0.89 * ih):int(0.96 * ih), int(0.81 * iw):int(0.97 * iw)]
                        if btn_roi.size > 0:
                            hsv_btn = cv2.cvtColor(btn_roi, cv2.COLOR_BGR2HSV)
                            orange_px = int(
                                np.count_nonzero(
                                    (hsv_btn[:, :, 0] >= 5)
                                    & (hsv_btn[:, :, 0] <= 28)
                                    & (hsv_btn[:, :, 1] >= 110)
                                    & (hsv_btn[:, :, 2] >= 150)
                                )
                            )
                            orange_ratio = float(orange_px) / float(btn_roi.shape[0] * btn_roi.shape[1])
                            confirm_enabled = orange_ratio >= 0.72
                    if confirm_enabled:
                        logger.info("【新赛季派遣支援】检测到右下【確認】已启用(橙色) -> 直接点击确认推进...")
                        self.ctx.input.click_area_rel(0.82, 0.895, 0.96, 0.955, delay_after=1.0, label="【派遣支援】点击右下確認")
                    else:
                        logger.info("【新赛季派遣支援】右下【確認】为灰色禁用态 -> 先选中中间派遣卡（避免重复点击取消选中）...")
                        self.ctx.input.click_rel(0.50, 0.25, delay_after=0.9, label="【派遣支援】选中中间派遣卡")
            return True

        # -------------------------------------------------------------
        # 装备详情/属性预览弹窗（2026/12/19 18:48 实机卡死 17+ 轮）
        #   画面：第二手段 攻擎力+82 / 天使之環 防力+31 / 自身强化卡牌發时，持缆1回合… / ENTER 返回 / 蜀特卡牌平均费用
        #   曾被 eval_battle 误判 60 分 → 智能出牌每 ~10 秒空按 10 张牌 + E 连续 17+ 轮。
        #   ENTER = 返回，直接按 ENTER 关闭；失败再 ESC。
        # -------------------------------------------------------------
        try:
            from .evaluators import is_equip_detail_popup as _is_equip_detail
            _equip_detail_hit = _is_equip_detail(text_corpus, ocr_targets or [])
        except Exception:  # noqa: BLE001
            _equip_detail_hit = False
        if _equip_detail_hit:
            self._record(state, "safety:equip_loot_claim")
            # 2026/12/19 20:30 提权探针纠正（关键）：这不是"只读装备详情"，而是**战后战利品
            #   「請選擇裝備。」领取页**。ESC = 底部「返回」→ 退回战利品列表；列表 ENTER → 又回到
            #   本页 → 20:26–20:27 实测 6 轮「结算↔装备选择」无限 ping-pong。
            #   探针实测正确动作：点右下【確認】(0.845, 0.954) → 进入「結算」页 → ENTER 繼續進行。
            #   本页装备全部领取（不点提煉、不花信用點數），绝不按 ESC。
            logger.info("【装备领取】检测到战后战利品『請選擇裝備。』领取页 -> 点击右下【確認】领取并推进（绝不ESC）...")
            _eq_stk = int(getattr(self, "_equip_loot_stuck", 0) or 0)
            self._equip_loot_stuck = _eq_stk + 1
            if _eq_stk >= 3:
                # 2026/12/26 实机 16:30:38：第 1 件装备已勾选但 ENTER 未推进（可能聚焦丢失或需切换选中），先点第 2 件再点【確認】中心
                logger.info("【装备领取】连续多次未推进 -> 改选第 2 件装备后点击【確認】中心 (0.885, 0.922)...")
                self.ctx.input.click_rel(0.450, 0.620, delay_after=0.35, label="【装备领取】切换选中第2件装备")
                self._equip_loot_stuck = 0
            if not self.ctx.input.click_rel(0.885, 0.922, delay_after=1.3, label="【装备领取】点击確認"):
                self.ctx.input.tap_action("confirm", delay_after=1.3, label="【装备领取】ENTER確認")
            return True

        # -------------------------------------------------------------
        # 「卡牌複製完成」双卡面展示弹窗（2026/12/19 20:14 实机卡死 10 轮）
        #   选 1 号位 ENTER 后弹出：顶部居中「卡牌復製完成」+ 两张 劍之共鳴 卡面
        #   （技能 / 生成3張劍穗 / 持續1回合 / 已復製）→ 被误判 BATTLE 100 分 → 盲出牌 10 轮。
        #   底部「點擊畫面可關閉視窗。ENTER」OCR 读不到。提权探针实测：ENTER 一次即关闭，
        #   关掉后回到战后结算奖励画面（復製卡牌 / 裝備 / 信用點數 / ENTER 獲得）。
        # -------------------------------------------------------------
        try:
            from .evaluators import is_copy_complete_popup as _is_copy_done
            _copy_done_hit = _is_copy_done(text_corpus, ocr_targets or [])
        except Exception:  # noqa: BLE001
            _copy_done_hit = False
        if _copy_done_hit:
            self._record(state, "safety:copy_complete_confirm")
            logger.info("【卡牌複製完成】检测到双卡面展示弹窗 -> 按 ENTER 关闭推进...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.1, label="【卡牌複製完成】ENTER关闭"):
                self.ctx.input.click_rel(0.50, 0.50, delay_after=1.1, label="【卡牌複製完成】点击画面关闭")
            return True

        # -------------------------------------------------------------
        # 单卡「獲得卡牌」奖励弹窗（2026/12/19 17:31 实机卡死修复）
        #   事件「甘受污…强制獲得詛咒卡牌」后弹出：顶部中央「獲得卡牌」+ 单张卡面（名稱/消滅/說明文字）。
        #   OCR 常把標題读成「得卡牌」「獲卡牌」；此时 eval 只有 45 分→UNKNOWN 静默卡死。
        #   这是单卡展示确认页（非三选一/非分配），按 ENTER 关闭即可；若 ENTER 无效点中央关闭。
        # -------------------------------------------------------------
        _get_card_title = any(
            any(k in (getattr(t, "text", "") or "") for k in ("獲得卡牌", "获得卡牌", "得卡牌", "獲卡牌"))
            and 0.30 <= getattr(t, "center_rel", (0.5, 0.0))[0] <= 0.70
            and 0.08 <= getattr(t, "center_rel", (0.5, 0.0))[1] <= 0.30
            for t in (ocr_targets or [])
        )
        _is_multi_choice = any(k in text_corpus for k in ("請選擇", "请选择", "3選1", "三選一", "三选一", "欲領取", "欲领取", "欲獲得", "欲获得", "卡牌獎勵", "卡牌奖励", "跳過", "跳过", "F1"))
        if _get_card_title and not _is_multi_choice:
            self._record(state, "safety:card_obtained_popup")
            logger.info("【獲得卡牌】检测到单卡获得弹窗 -> 按 ENTER 确认关闭推进...")
            self.ctx.input.tap_action("confirm", delay_after=1.1, label="【獲得卡牌】ENTER确认")
            return True

        # -------------------------------------------------------------
        # 战后「獲得持續效果 / 獲得道具 / 获得buff」奖励弹窗（2026/12/19 18:11 实机卡死修复）
        #   战斗胜利后获得「結晶化的記憶」等持续效果：顶部「獲得持緯效果」+ 说明文字。
        #   OCR 前只有 45 分→UNKNOWN 空等 8 秒靠卡死守卫 ESC 才退出。此类弹窗无选项、ENTER 即确认关闭。
        # -------------------------------------------------------------
        _get_buff_title = any(
            any(k in (getattr(t, "text", "") or "") for k in (
                "獲得持續效果", "获得持续效果", "獲得持緯效果", "获得持纬效果", "獲得持績效果",
                "獲得持效", "持有持續效果", "持有持续效果", "獲得結晶化的記憶", "获得结晶化的记忆", "結晶化的記憶",
            ))
            for t in (ocr_targets or [])
        )
        if _get_buff_title and not _is_multi_choice:
            self._record(state, "safety:buff_obtained_popup")
            logger.info("【獲得持續效果】检测到战后增益奖励弹窗 -> 按 ENTER 确认关闭推进...")
            self.ctx.input.tap_action("confirm", delay_after=1.1, label="【獲得持續效果】ENTER确认")
            return True

        # -------------------------------------------------------------
        # Single-card「靈光一閃」展示页：仅顶部标题「靈光一閃」+ 中央单卡，无3选1/选人/卡组文案
        # -------------------------------------------------------------
        has_top_epiphany_title = any(
            (getattr(t, "text", "") or "").strip() in ("靈光一閃", "灵光一闪")
            and 0.38 <= t.center_rel[0] <= 0.62
            and 0.06 <= t.center_rel[1] <= 0.16
            and len((getattr(t, "text", "") or "").strip()) <= 8
            for t in (ocr_targets or [])
        )
        epiphany_exclude_kws = (
            "查看內容", "查看内容", "CAPS", "請選擇", "请选择",
            "欲獲得", "欲获得", "欲觸發", "欲触发",
            "戰鬥員", "战斗员", "選擇卡牌", "选择卡牌",
            "欲複製", "欲复制", "欲轉換", "欲转换",
        )
        if has_top_epiphany_title and not any(k in text_corpus for k in epiphany_exclude_kws):
            self._record(state, "safety:epiphany_single_card_confirm")
            logger.info("【灵光展示】检测到单卡「靈光一閃」展示页 -> 按 ENTER 确认推进...")
            if not self.ctx.input.tap_action("confirm", delay_after=0.9, label="【灵光展示】ENTER确认"):
                self.ctx.input.click_rel(0.50, 0.14, delay_after=0.9, label="【灵光展示】点击关闭")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 掷骰检定画面（Tap / 點擊畫面查看骰子結果 / 擲骰影響）
        # 真机证据（主人 2026/10/11 截图 media_1791693902093_ad3a2d11.png）：
        #   画面中央为一个 D20 骰子 (rx: 0.50, ry: 0.46)，提示文案：
        #   `Tap`、`請點擊畫面查看骰子結果`、`ENTER`、`擲骰影響+3`。
        #   OCR 可能会把 骰 读成 般 或 相。
        # 动作：
        #   立即发送 ENTER 确认键（官方快捷键直接掷骰），并辅以点击中央骰子 (0.50, 0.46)，瞬间完成掷骰！
        # -------------------------------------------------------------
        has_dice_kw = any(w in text_corpus for w in [
            "骰子結果", "骰子结果", "般子结果", "相子结果",
            "查看骰子", "查看般子", "查看相子",
            "擲骰影響", "掷骰影响", "般影", "擲骰", "掷骰",
        ]) or (
            any(w in text_corpus for w in ["Tap", "TAP"]) and any(w in text_corpus for w in ["查看", "结果", "結果", "影響", "影响", "影", "骰", "般", "相"])
        ) or (
            any(w in text_corpus for w in ["點擊畫面查看", "點擎書面查看", "点击画面查看"]) and any(w in text_corpus for w in ["結果", "结果"])
        )

        if has_dice_kw:
            tries = int(getattr(self, "_dice_roll_tries", 0)) + 1
            self._dice_roll_tries = tries
            self._record(state, "safety:dice_roll")
            slot = (tries - 1) % 4
            if slot == 0:
                logger.info("【掷骰检定】检测到局内掷骰判定画面 (第%d次) -> 点击中央骰子(0.50, 0.46)并按 ENTER...", tries)
                self.ctx.input.click_rel(0.50, 0.46, delay_after=0.45, label="【掷骰】点击中央骰子")
                self.ctx.input.tap_action("confirm", delay_after=1.1, label="【掷骰】ENTER确认")
            elif slot == 1:
                logger.info("【掷骰检定】检测到局内掷骰判定画面 (第%d次) -> 点击 ENTER 按钮(0.50, 0.77)...", tries)
                self.ctx.input.click_rel(0.50, 0.77, delay_after=1.2, label="【掷骰】点击ENTER按钮")
            elif slot == 2:
                logger.info("【掷骰检定】检测到局内掷骰判定画面 (第%d次) -> 点击 Tap 提示区(0.50, 0.68)...", tries)
                self.ctx.input.click_rel(0.50, 0.68, delay_after=1.2, label="【掷骰】点击Tap提示区")
            else:
                logger.info("【掷骰检定】检测到局内掷骰判定画面 (第%d次) -> 发送 SPACE 并点击中央骰子(0.50, 0.46)...", tries)
                self.ctx.input.send_key(0x20, delay_after=0.45, label="【掷骰】SPACE确认")
                self.ctx.input.click_rel(0.50, 0.46, delay_after=1.1, label="【掷骰】点击中央骰子")
            return True
        if getattr(self, "_dice_roll_tries", 0):
            self._dice_roll_tries = 0

        # -------------------------------------------------------------
        # Universal Safety Check: 移除卡牌事件画面（請選擇1張欲移除的卡牌 / 德朗商店删牌）
        # 真机证据（主人 2026/10/11 截图 media_1791694012716_2a78cac9.png）：
        #   画面显示「請選擇1張欲移除的卡牌。」，卡牌排列展示（左上角为基础攻击牌），
        #   右下角有「F1 跳過」和「ENTER 移除」。
        # ⚠️ 反否决注意：
        #   「卡牌獎勵 / 請選擇欲領取卡牌的戰鬥員」界面（真机 media_1791726996655_dfd87921.png），
        #   卡牌描述正文可能包含「[ 移除 ]」机制说明，右下角带有 [F1 跳過] 与 [ENTER 確認]，
        #   绝不是删牌界面！必须严格反否决，避免误触卡牌而未选战斗员导致卡死。
        # 动作：
        #   根据肉鸽删牌策略（精简牌组删除初始基础攻击牌）：
        #   1. 点击左上角第 1 张基础卡牌（长剑斩击 / 基本攻击）(rx: 0.35, ry: 0.30)
        #   2. 发送 ENTER 键（官方：ENTER 移除）或点击右下角【移除】(0.88, 0.90)
        #   如果配置明确禁用删牌 (shop_auto_delete_card == False)，则按 F1 跳过。
        # -------------------------------------------------------------
        is_card_reward_assign_screen = any(w in text_corpus for w in [
            "卡牌獎勵", "卡牌奖励", "卡牌樊", "卡牌奖",
            "欲領取", "欲领取", "領取卡牌", "领取卡牌", "欲取卡牌",
            "戰鬥員", "战斗员", "載門", "载门"
        ])
        # 2026/12/22 19:10 实机 P0（卡死守卫 A↔B 振荡安全停止）：德朗商店货架画面被误当「請選擇1張欲移除的卡牌」。
        #   货架 OCR corpus = `2840/2840 233 移除卡牌 80 調節時間器 標型防毒面具 RFS-17 施虐性 图技能 特價 96 67 35 96 35 200 F5 ESO 3/3 剩餘次数：2次`
        #   —— 右上 F1 服务 tooltip「移除卡牌 80」被当删牌标题；「剩餘次数」是 繁简混排（剩餘+次数），旧第一组只有 `剩餘次數/剩余次数` 均不命中，
        #   而「離開」被 OCR 读成 `ESO` → is_shop_shelf_screen=False → is_remove_card_screen 命中 → 走上限跳过 F1/ESC 循环。
        #   修：第一组补混排变体（剩餘次数/剩余次数/剩余次數），并允许 F5+特價/已購買過 这类货架强特征直接判为商店货架（不依赖被读残的 離開）。
        is_shop_shelf_screen = (
            any(w in text_corpus for w in ("剩餘次數", "剩余次数", "剩余次數", "剩餘次数", "免费", "免費"))
            and any(w in text_corpus for w in ("離開", "离开", "特價", "特价"))
        ) or (
            "F5" in text_corpus
            and any(w in text_corpus for w in ("特價", "特价", "已購買過", "已购买过", "剩餘次", "剩余次", "售罄", "售馨"))
        )
        is_event_choice_screen = any(
            w in text_corpus for w in ("成功時", "成功时", "[巧手]", "[分析]", "[口才]", "[直覺]", "[直觉]", "般8", "般10", "骰8", "骰10")
        )
        is_remove_card_screen = (not is_card_reward_assign_screen) and (not is_shop_shelf_screen) and (not is_event_choice_screen) and (
            any(w in text_corpus for w in ["欲移除的卡牌", "欲移除", "移除的卡牌", "移除卡牌"]) or (
                ("移除" in text_corpus or "欲移除" in text_corpus)
                and any(w in text_corpus for w in ["F1", "跳過", "跳过"])
                and any(w in (getattr(t, "text", "") or "") for t in (ocr_targets or [])
                        if t.center_rel[0] >= 0.80 and t.center_rel[1] >= 0.85 and "移除" in t.text)
            )
        )

        if is_remove_card_screen:
            now_rm = time.time()
            if now_rm - getattr(self, "_remove_last_time", 0.0) > 20.0:
                self._remove_scroll_count = 0
                self._remove_cap_hits = 0
            self._remove_last_time = now_rm

            def _exit_remove_screen(reason_label: str) -> bool:
                self._remove_scroll_count = 0
                self._remove_cap_hits = 0
                if self.node_engine is not None:
                    self.node_engine._shop_deleted_card = True
                if any(w in text_corpus for w in ("取消", "ESC")):
                    if not self.ctx.input.tap_action("cancel", delay_after=1.2, label=f"{reason_label}(ESC)"):
                        self.ctx.input.click_area_rel(0.65, 0.88, 0.80, 0.96, delay_after=1.2, label=reason_label)
                else:
                    self.ctx.input.send_key(KEYS["F1"], delay_after=1.2, label=f"{reason_label}(F1)")
                return True

            _pp_cfg = self.config.get("path_planning", {}) or {}
            auto_delete = _pp_cfg.get("shop_auto_delete_card", True)
            if not auto_delete:
                logger.info("【卡牌移除】根据配置已禁用自动删牌 -> 安全退出删牌...")
                self._record(state, "safety:card_removal_skip")
                return _exit_remove_screen("【删牌】禁用跳过")
            # 压力风险护栏（2026/12/19）：米卡「不安」使删牌全队压力+4，压力爆表会全队精神崩溃
            # 且存档转损伤资料。读到风险状态后禁止再删；并限制单局自动删牌次数（默认 -1 不限制）。
            if bool(_pp_cfg.get("delete_stress_guard", True)) and getattr(self, "_stress_risk_seen", False):
                logger.warning("【卡牌移除】压力风险状态生效 -> 跳过删牌（避免删牌+压力导致全队崩溃）")
                self._record(state, "safety:card_removal_stress_skip")
                return _exit_remove_screen("【删牌】压力风险跳过")
            try:
                _max_del = int(_pp_cfg.get("max_auto_deletions", -1))
            except Exception:  # noqa: BLE001
                _max_del = -1
            if _max_del >= 0 and getattr(self, "_run_remove_count", 0) >= _max_del:
                logger.info(f"【卡牌移除】已达单局自动删牌上限 {_max_del} -> 跳过删牌，优先保压力与存档")
                self._record(state, "safety:card_removal_cap_skip")
                return _exit_remove_screen("【删牌】上限跳过")

            # FSM 状态 1：检查左侧可见角色的 pt 记忆容量（如 160/140pt）与米卡位置
            top_pt = None
            bot_pt = None
            mika_in_top = False
            mika_in_bot = False
            for t in (ocr_targets or []):
                rx, ry = getattr(t, "center_rel", (0.0, 0.0))
                if not (0.03 <= rx <= 0.30):
                    continue
                txt_l = getattr(t, "text", "") or ""
                if "米卡" in txt_l or "mika" in txt_l.lower():
                    if 0.12 <= ry < 0.54:
                        mika_in_top = True
                    elif 0.54 <= ry <= 0.90:
                        mika_in_bot = True
                m_pt = re.search(r"(\d+)\s*/\s*(\d+)\s*pt", txt_l, re.IGNORECASE)
                if not m_pt:
                    continue
                pair = (int(m_pt.group(1)), int(m_pt.group(2)))
                if 0.12 <= ry < 0.54 and top_pt is None:
                    top_pt = pair
                elif 0.54 <= ry <= 0.90 and bot_pt is None:
                    bot_pt = pair

            top_capped = (top_pt is not None and top_pt[0] >= top_pt[1])
            bot_capped = (bot_pt is not None and bot_pt[0] >= bot_pt[1])
            all_visible_capped = (top_capped and bot_capped) if (top_pt is not None and bot_pt is not None) else (top_capped or bot_capped)
            team_cfg = (self.config.get("build_preferences", {}) or {}).get("team", []) or []
            want_mika_first = any("米卡" in str(n) or "mika" in str(n).lower() for n in team_cfg)

            # FSM Exit：已经滑动查遍全队仍无可用角色，或连续触发记忆上限 >= 2 次 -> 优雅退出并标记本商店已处理
            if self._remove_scroll_count >= 3 or self._remove_cap_hits >= 2:
                logger.warning(
                    f"【卡牌移除 -> 状态机退出】已下滑 {self._remove_scroll_count} 次 / 上限拦截 {self._remove_cap_hits} 次，"
                    f"无可安全删牌角色 ({top_pt}, {bot_pt}) -> 退出删牌返回商店！"
                )
                self._record(state, "safety:card_removal_exit_capped")
                return _exit_remove_screen("【删牌】满pt退出")

            # FSM Scroll：优先下划找米卡删废卡；或当前可见角色全满记忆 -> 下滑切换下一位队友
            if (
                all_visible_capped
                or self._remove_cap_hits >= 1
                or (want_mika_first and not (mika_in_top or mika_in_bot) and self._remove_scroll_count == 0)
            ):
                self._remove_scroll_count += 1
                self._remove_cap_hits = 0
                if want_mika_first and not (mika_in_top or mika_in_bot) and not all_visible_capped:
                    logger.info(
                        f"【卡牌移除 -> 优先米卡】当前画面未见米卡 -> "
                        f"先下滑第 {self._remove_scroll_count}/3 次优先找米卡移除基础废卡..."
                    )
                else:
                    logger.info(
                        f"【卡牌移除 -> 状态机切人】当前角色已满记忆 ({top_pt}, {bot_pt}) -> "
                        f"下滑第 {self._remove_scroll_count}/3 次切换未满上限队友..."
                    )
                self._record(state, "safety:card_removal_scroll")
                self.ctx.input.drag_rel(
                    0.500, 0.780, 0.500, 0.200, steps=18, duration=0.45,
                    label=f"【删牌】跳过满pt角色下滑#{self._remove_scroll_count}",
                )
                return True

            # FSM Pick：若米卡在列且未满记忆上限，优先限定在米卡行删基础废卡；否则选未满记忆行
            if mika_in_top and not top_capped:
                y_lo, y_hi = 0.14, 0.52
            elif mika_in_bot and not bot_capped:
                y_lo, y_hi = 0.54, 0.86
            elif (not top_capped) and (top_pt is not None) and (bot_pt is not None):
                y_lo, y_hi = 0.14, 0.52
            elif top_capped and (bot_pt is not None) and (not bot_capped):
                y_lo, y_hi = 0.54, 0.86
            else:
                y_lo, y_hi = 0.14, 0.82

            junk_kws = (
                "基本技能", "立劍", "立剑", "基本攻擊", "基本攻击",
                "基本防禦", "基本防御", "長劍斬擊", "长剑斩击", "劍擊", "剑击",
                "光之治癒", "水彈", "水箭", "水流", "水之箭", "水球",
            )
            protect_kws = (
                "明滅劍", "明灭剑", "明减劍", "明减創", "明滅", "明灭", "明减",
                "劍之共鳴", "剑之共鸣", "劍之共", "創之共", "创之共", "之共", "共鳴", "共鸣",
                "光之劍路", "劍路", "剑路", "循環之刃", "循環", "循环",
                "成長促進", "神聖香爐", "神聖", "神圣", "氾濫",
                "水之根源", "水之根", "海浪的庇佑", "海浪", "漩渦", "漩涡",
                "水波", "泛濫", "泛滥", "獲得3AP", "獲得2AP", "獲得1AP", "行動點數",
                "爆裂花束", "爆破花束", "花期將至", "花信", "綻放蓄勢",
            )
            junk_target = next(
                (
                    t for t in (ocr_targets or [])
                    if getattr(t, "center_rel", (0, 0))[0] >= 0.27
                    and y_lo <= getattr(t, "center_rel", (0, 0))[1] <= y_hi
                    and any(k in (getattr(t, "text", "") or "") for k in junk_kws)
                    and not any(p in (getattr(t, "text", "") or "") for p in protect_kws)
                ),
                None,
            )
            ui_noise = (
                "移除卡牌", "欲移除", "取消", "跳過", "跳过", "ENTER", "SPACE", "CAPS", "pt", "PT",
                "已復製", "已複製", "已复制", "靈光一閃", "灵光一闪", "專屬", "专属", "保留",
            )
            if junk_target is None:
                junk_target = next(
                    (
                        t for t in (ocr_targets or [])
                        if getattr(t, "center_rel", (0, 0))[0] >= 0.28
                        and y_lo <= getattr(t, "center_rel", (0, 0))[1] <= y_hi
                        and not any(p in (getattr(t, "text", "") or "") for p in protect_kws)
                        and not any(n in (getattr(t, "text", "") or "") for n in ui_noise)
                        and not (getattr(t, "text", "") or "").strip().isdigit()
                        and len((getattr(t, "text", "") or "").strip()) >= 2
                    ),
                    None,
                )
            self._record(state, "safety:card_removal")
            if junk_target is not None:
                logger.info(f"【卡牌移除】锁定未满上限角色卡牌【{junk_target.text}】({junk_target.center_rel[0]:.3f}, {junk_target.center_rel[1]:.3f}) -> 选中移除...")
                self.ctx.input.click_target(junk_target, delay_after=0.5, label=f"【删牌】选中{junk_target.text}")
            else:
                fallback_y = (y_lo + y_hi) * 0.5
                logger.info(f"【卡牌移除】未命中指定词条，选中目标行第 1 张卡牌 (0.355, {fallback_y:.3f})...")
                self.ctx.input.click_rel(0.355, fallback_y, delay_after=0.5, label="【删牌】选中未满行卡牌")
            time.sleep(0.3)
            logger.info("【卡牌移除】按 ENTER 确认移除该卡牌（官方：ENTER 移除）...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.5, label="【删牌】ENTER确认移除"):
                self.ctx.input.click_area_rel(0.84, 0.88, 0.96, 0.94, delay_after=1.5, label="【删牌】点击移除按钮")
            self._run_remove_count = getattr(self, "_run_remove_count", 0) + 1
            return True

        # -------------------------------------------------------------
        # Universal Check: Boss 战后「請選擇要複製卡牌的戰鬥員」界面
        # 真机证据 (20261205-221506_EVENT_局内互动事件_stuck14.png)：
        #   画面为 3 名战斗员竖卡（1/2/3），底部提示「請選擇要複製卡牌的戰鬥員。」(OCR可能读成「暹撑要製卡牌的戟国」)，
        #   右下角为「ENTER 確認」(0.890, 0.880)。默认优先选择 1 号位主 C（如羅斯薇瑟）进行核心卡复制！
        # -------------------------------------------------------------
        # 2026/12/19 19:07 实机：线上 OCR 漏「製」「員」读成「睛摆要複卡牌的国冒」+ ENTER，
        # 旧字面关键词全落空 → 该界面被 eval_battle 判 55 → 战斗护栏拒绝出牌 → 静默卡死。
        # 改用残字容忍判据（底部中央提示句 + ENTER），同时保留旧关键词。
        try:
            from .evaluators import is_copy_card_hero_screen as _is_copy_hero
            is_copy_card_hero = _is_copy_hero(text_corpus, ocr_targets or [])
        except Exception:  # noqa: BLE001
            is_copy_card_hero = any(
                w in text_corpus for w in ["複製卡牌", "复制卡牌", "要複製", "要复制", "要製卡牌", "製卡牌的", "制卡牌的"]
            )
        if not is_copy_card_hero and any(
            w in text_corpus for w in ["複製卡牌", "复制卡牌", "要複製", "要复制", "要製卡牌", "製卡牌的", "制卡牌的"]
        ):
            is_copy_card_hero = True
        if is_copy_card_hero:
            now = time.time()
            if now - self._copy_hero_last_time > 15.0:
                self._copy_hero_attempt = 0
            self._copy_hero_last_time = now
            att = self._copy_hero_attempt
            self._copy_hero_attempt += 1
            # 2026/12/25 实机取证修复（20261225-085748_DIALOG_-.png）：
            # 与「派遣支援」「採集行動」同一根因——选人立绘是选中/取消开关，且右下【確認】未选中时为灰色禁用态
            # （实测橙色像素=0.000，过渡残影=0.647，正式启用=0.903），同时 tap_action("confirm") 返回 True
            # 屏蔽了鼠标点击回退，导致每帧空发 ENTER 连续 10 轮安全停止。
            _ch_enabled = False
            if raw_img is not None and raw_img.size > 0:
                _cih, _ciw = raw_img.shape[:2]
                _cbtn = raw_img[int(0.89 * _cih):int(0.96 * _cih), int(0.81 * _ciw):int(0.97 * _ciw)]
                if _cbtn.size > 0:
                    _chsv = cv2.cvtColor(_cbtn, cv2.COLOR_BGR2HSV)
                    _corange = int(
                        np.count_nonzero(
                            (_chsv[:, :, 0] >= 5)
                            & (_chsv[:, :, 0] <= 28)
                            & (_chsv[:, :, 1] >= 110)
                            & (_chsv[:, :, 2] >= 150)
                        )
                    )
                    _ch_enabled = (float(_corange) / float(_cbtn.shape[0] * _cbtn.shape[1])) >= 0.72
            if _ch_enabled:
                logger.info("【卡牌复制 -> 选人】检测到右下【確認】已启用(橙色) -> 直接点击确认推进...")
                self._record(state, "safety:copy_card_hero")
                self.ctx.input.click_area_rel(0.82, 0.895, 0.96, 0.955, delay_after=1.2, label="【卡牌复制】点击右下確認")
                return True
            slot = att % 3 + 1
            xs = (0.245, 0.500, 0.755)
            logger.info(
                f"【卡牌复制 -> 选人】右下【確認】为灰色禁用态 (第{att + 1}次)，"
                f"点击立绘选 {slot} 号位并等待确认按钮启用..."
            )
            self._record(state, "safety:copy_card_hero")
            self.ctx.input.click_rel(xs[slot - 1], 0.500, delay_after=0.95, label=f"【卡牌复制】点击{slot}号位")
            return True

        # -------------------------------------------------------------
        # Universal Check: 雪上凝結赛季「選擇刻印的記憶」3选1强化界面
        # 真机证据 (17_snow_copy_screen.png)：顶部「選擇刻印的記憶」，三张「記憶：...」卡 + 下方「重新搜索 5/5」，
        # 右下角橙色「ENTER 確認」(0.890, 0.880)。单击选中卡后必须点击橙色【確認】推进。
        # -------------------------------------------------------------
        is_memory_engrave = (
            any(w in text_corpus for w in ["刻印的記憶", "刻印的記", "刻印的记忆", "記憶："])
            and any(w in text_corpus for w in ["重新搜索", "長按卡牌", "长按卡牌", "確認", "确认", "ENTER"])
            and not any(w in text_corpus for w in ["欲領取", "欲领取", "领取卡牌", "領取卡牌", "卡牌獎勵", "卡牌奖励", "pt", "PT", "等級", "等级"])
        )
        if is_memory_engrave:
            from ..logic.target_manager import TargetManager, resolve_build_preferences
            bp = resolve_build_preferences(self.config)
            cols = [(0.10, 0.37), (0.37, 0.63), (0.63, 0.90)]
            col_xs = [0.246, 0.500, 0.755]
            engrave_weights = dict(bp.get("epiphany_keywords", {}))
            engrave_weights.update({"丟棄": 30, "丢弃": 30, "攻擊力": 20, "攻擎力": 20, "暴擊": 25})
            best_idx, best_score, best_hits = TargetManager.pick_best_column(
                ocr_targets or [], cols, engrave_weights, y_range=(0.20, 0.75)
            )
            pick_idx = best_idx if (best_idx is not None and best_score > 0) else 0
            now = time.time()
            if now - self._engrave_last_time > 15.0:
                self._engrave_attempt = 0
            self._engrave_last_time = now
            att = self._engrave_attempt
            self._engrave_attempt += 1

            confirm_lit = False
            if raw_img is not None and raw_img.size > 0:
                ih, iw = raw_img.shape[:2]
                c_crop = raw_img[int(0.89 * ih):int(0.97 * ih), int(0.80 * iw):int(0.97 * iw)]
                if c_crop.size > 0:
                    c_hsv = cv2.cvtColor(c_crop, cv2.COLOR_BGR2HSV)
                    orange_ratio = float(
                        ((c_hsv[:, :, 0] >= 8) & (c_hsv[:, :, 0] <= 28) & (c_hsv[:, :, 1] >= 120) & (c_hsv[:, :, 2] >= 160)).mean()
                    )
                    confirm_lit = orange_ratio >= 0.15

            self._record(state, "safety:memory_engrave")
            if confirm_lit:
                logger.info(
                    f"【刻印记忆】检测到右下【確認】已高亮橙色 (第{att + 1}次) -> 跳过选卡防反选，直接点击确认 (0.890, 0.930)..."
                )
                self.ctx.input.click_rel(0.890, 0.930, delay_after=1.0, label="【刻印记忆】点击確認")
            else:
                logger.info(
                    f"【刻印记忆】检测到「選擇刻印的記憶」(第{att + 1}次) -> 选中第 {pick_idx + 1} 张卡 (命中 {best_hits}, 得分={best_score}) 并点击右下【確認】..."
                )
                if att % 2 == 0:
                    if not self.ctx.input.tap_card(pick_idx + 1, times=1, delay_after=0.55, label=f"【刻印记忆】键{pick_idx + 1}选中"):
                        self.ctx.input.click_rel(col_xs[pick_idx], 0.480, delay_after=0.55, label=f"【刻印记忆】点击第{pick_idx + 1}张卡")
                else:
                    self.ctx.input.click_rel(col_xs[pick_idx], 0.480, delay_after=0.55, label=f"【刻印记忆】点击第{pick_idx + 1}张卡")
                self.ctx.input.click_rel(0.890, 0.930, delay_after=1.0, label="【刻印记忆】点击確認")
            return True

        # -------------------------------------------------------------
        # Universal Check: 記憶雕琢界面（仅执行一次左下橙色「記憶加工 免費」；完成后或无免费按钮即点右下「離開」）
        # 真机证据 (20261205-225046_BATTLE_战斗中_stuck13.png)：
        #   左下橙色按钮「記憶加工 免費」(0.150, 0.766)，右下白色按钮「離開」(0.905, 0.888)。
        #   绝不点右侧付费「記憶雕琢 1」(0.850, 0.766)。
        # -------------------------------------------------------------
        is_memory_carve = any(w in text_corpus for w in ["記憶雕琢", "记忆雕琢", "記憶加工", "记忆加工"]) and any(
            w in text_corpus for w in ["加工", "雕琢", "免費", "免费", "離開", "离开", "能力值"]
        )
        if is_memory_carve:
            # 检测左下「記憶加工 免費」按钮是否仍为亮橙色（未灰置）
            h_mc, w_mc = raw_img.shape[:2]
            btn_crop = raw_img[int(0.73 * h_mc):int(0.80 * h_mc), int(0.03 * w_mc):int(0.27 * w_mc)]
            btn_hsv = cv2.cvtColor(btn_crop, cv2.COLOR_BGR2HSV) if btn_crop.size > 0 else None
            is_free_orange = False
            if btn_hsv is not None:
                orange_px = ((btn_hsv[:, :, 0] >= 10) & (btn_hsv[:, :, 0] <= 28) & (btn_hsv[:, :, 1] >= 120) & (btn_hsv[:, :, 2] >= 150)).mean()
                is_free_orange = float(orange_px) >= 0.15
            has_free_text = any(
                any(k in (getattr(t, "text", "") or "") for k in ("免費", "免费"))
                and getattr(t, "center_rel", (1.0, 0.0))[0] < 0.35
                for t in (ocr_targets or [])
            )
            if (is_free_orange or has_free_text) and not getattr(self, "_memory_carve_used", False):
                self._memory_carve_used = True
                logger.info("【記憶雕琢】检测到左下【記憶加工 免費】可用 -> 执行免费加工（绝不消耗付费雕琢）...")
                self._record(state, "safety:memory_carve_free")
                self.ctx.input.click_rel(0.150, 0.766, delay_after=1.4, label="【記憶雕琢】免費加工")
                self.ctx.input.tap_action("confirm", delay_after=1.0, label="【記憶雕琢】ENTER确认")
                return True
            self._memory_carve_used = False
            if self.node_engine is not None:
                self.node_engine._memory_carve_left_until = time.time() + 45.0
            logger.info("【記憶雕琢】免费加工已用完或不可用 -> 点击右下【離開】(0.905, 0.888)...")
            self._record(state, "safety:memory_carve_leave")
            self.ctx.input.click_rel(0.905, 0.888, delay_after=1.4, label="【記憶雕琢】點擊離開")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 补充战利品认证卡牌弹窗 (0/4 凭证不足进入时的二次确认)
        # 真机证据 (20261011-142934_BATTLE_肉鸽选路.png):
        #   标题: `補充戰利品認證卡牌` (OCR 可能认成 `補充戟利品懿證卡牌`)
        #   正文: `消耗60個埃忒耳，補充1個戰利品認證卡牌`
        #   左键: `取消` (rx: 0.349, ry: 0.762)
        #   右键: `確認` (橙色大按钮, rx: 0.621, ry: 0.762 或 ENTER)
        # 动作:
        #   若配置 use_travel_ticket 为 True (默认)：按 ENTER 确认补充 (或点击 0.621, 0.762)
        #   若为 False：按 ESC 取消 (或点击 0.349, 0.762)
        # -------------------------------------------------------------
        is_voucher_refill = any(w in text_corpus for w in [
            "補充戰利品", "补充战利品", "補充戟利品", "补充戟利品",
            "戰利品認證卡牌", "战利品认证卡牌", "戟利品懿證卡牌", "战利品认证", "戰利品認證",
            "消耗60個埃忒耳", "消耗60个埃忒耳", "埃忒耳"
        ]) and any(w in text_corpus for w in ["補充", "补充", "卡牌", "取消", "確認", "确认", "0/4"])

        if is_voucher_refill:
            # 严禁用体力(60埃忒耳)换战利品认证卡牌：默认强制取消，仅消耗每周免费4张券
            allow_stam_voucher = bool(self.config.get("archive", {}).get("allow_stamina_for_voucher", False))
            if allow_stam_voucher:
                logger.info("【凭证补充】检测到战利品凭证补充弹窗，按显式配置确认补充 (ENTER / 0.621, 0.762)...")
                self._record(state, "safety:voucher_refill_confirm")
                self.ctx.input.tap_action("confirm", delay_after=1.2, label="【凭证】ENTER确认补充")
                self.ctx.input.click_rel(0.621, 0.762, delay_after=1.5, label="【凭证】点击橙色确认")
            else:
                logger.warning("【凭证拦截】检测到「消耗60埃忒耳补充战利品凭证」弹窗（严禁用体力兑换）-> 立即取消！")
                self._record(state, "safety:voucher_refill_cancel")
                self.ctx.input.click_rel(0.349, 0.762, delay_after=0.6, label="【凭证】点击取消")
                self.ctx.input.tap_action("cancel", delay_after=1.2, label="【凭证】ESC取消补充")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 局内战斗卡牌发现/产生/检索选择弹窗
        # 真机证据（主人 2026/10/11 截图 media_1791702494094_2f4759ef.png / stuck4~7 夹具）：
        #   战斗中打出特定卡牌（如定位雷射、生成卡牌等）触发了选牌弹窗：
        #   顶部提示：「請選擇最多1張欲產生的卡牌。」（OCR 可能读成「摆最多1张欲產生的卡牌」或「暹撑最多1张...」）
        #   计数器：「0 / 1」或「0/1」
        #   卡牌排列：中央水平并列 1~5 张卡牌（定位雷射），卡牌费用 0/1
        #   右下角：「ENTER 選擇」（橙色大按钮，rx: 0.891, ry: 0.931）
        #   右上角：「隱藏 [U]」（rx: 0.916, ry: 0.132）
        # 动作：
        #   1. 根据 OCR 目标识别或聚类出第 1 张卡牌（或按最多数量顺次点击），默认点击第 1 张 (rx: 0.12, ry: 0.44)
        #   2. 短暂等待 0.3s 后，按 ENTER 确认（官方：ENTER 選擇），并辅以点击右下角橙色【選擇】按钮 (0.891, 0.931)
        # -------------------------------------------------------------
        # 排除装备重铸、装备/卡牌奖励分配、凭证补充等（绝非局内战斗卡牌发现）
        is_reforge_or_assign = any(w in text_corpus for w in [
            "重鑄", "重铸", "重裝備", "重装备", "重新整理", "欲套用",
            "120pt", "pt", "請選擇裝備", "请选择装备", "選擇裝備", "选择装备",
            "請選擇戰鬥員", "请选择战斗员", "選擇戰鬥員", "选择战斗员",
            "欲領取", "欲领取", "欲取卡牌", "撐欲取", "撑欲取",
            "0/4", "補充", "补充", "凭证", "憑證"
        ])

        is_combat_card_discover = (not is_reforge_or_assign) and (
            any(w in text_corpus for w in [
                "欲產生", "欲产生", "欲生成", "欲保留", "欲檢索", "欲检索",
                "欲丟棄", "欲丢弃", "欲消耗", "欲抽取",
                "產生的卡牌", "产生的卡牌", "生成的卡牌", "保留的卡牌", "檢索的卡牌", "检索的卡牌"
            ]) or (
                any(w in text_corpus for w in ["最多", "最少"]) and any(w in text_corpus for w in ["卡牌", "欲產生", "欲生成", "欲檢索"])
            )
        ) and any(w in text_corpus for w in ["ENTER", "選擇", "选择", "確認", "确认", "隱藏", "隐藏"])

        if is_combat_card_discover:
            logger.info("【战斗选牌】检测到局内卡牌产生/检索选择弹窗（请选择欲产生的卡牌）...")
            self._record(state, "safety:combat_card_discover")

            need_count = 1
            m_count = re.search(r'最多\s*(\d+)\s*[张張]', text_corpus) or re.search(r'0\s*/\s*([1-5])\b', text_corpus)
            if m_count:
                try:
                    need_count = max(1, min(5, int(m_count.group(1))))
                except Exception:
                    need_count = 1

            card_xs = []
            if ocr_targets:
                raw_xs = sorted([t.center_rel[0] for t in ocr_targets if 0.22 <= t.center_rel[1] <= 0.65 and 0.05 <= t.center_rel[0] <= 0.95])
                clusters = []
                for x in raw_xs:
                    if not clusters or abs(x - clusters[-1][-1]) > 0.08:
                        clusters.append([x])
                    else:
                        clusters[-1].append(x)
                card_xs = [float(np.mean(c)) for c in clusters if len(c) >= 1]

            default_5_xs = [0.120, 0.296, 0.475, 0.652, 0.829]
            target_xs = card_xs if len(card_xs) >= need_count else default_5_xs

            for idx in range(min(need_count, len(target_xs))):
                click_x = target_xs[idx]
                click_y = 0.440
                logger.info(f"【战斗选牌】点击选中第 {idx + 1} 张卡牌 (坐标: {click_x:.3f}, {click_y:.3f})...")
                self.ctx.input.click_rel(click_x, click_y, delay_after=0.3, label=f"【战斗选牌】第{idx+1}张卡牌")
                time.sleep(0.2)

            time.sleep(0.3)
            logger.info("【战斗选牌】卡牌已选择，按 ENTER 确认（官方快捷键：ENTER 選擇）...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【战斗选牌】ENTER确认"):
                self.ctx.input.click_area_rel(0.84, 0.89, 0.95, 0.96, delay_after=1.2, label="【战斗选牌】点击選擇按钮")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 命运选择画面（選擇您的命運。 / 3选1命运卡牌）
        # 真机证据（主人 2026/10/11 截图 media_1791697303809_b18d8ceb.png）：
        #   画面显示「選擇您的命運。」，三张大卡牌（1: 勤勞, 2: 共情, 3: 開朗）等距并排展示，
        #   卡牌下方有 1/2/3 编号指示，右下角为【ENTER 確認】和【F1 ▷|】。
        # 动作：
        #   按主人规则：三选一选牌，优先选第 1 张牌（官方编号键 1，或点击 rx: 0.255, ry: 0.50），
        #   短暂等待后按 ENTER 确认（官方：ENTER 確認）推进！
        # -------------------------------------------------------------
        is_fate_select_screen = (
            not any(w in text_corpus for w in ["零號系統", "零号系统", "零号系統", "選擇法典", "选择法典", "撐法典", "撑法典"])
            and (
                any(w in text_corpus for w in ["選擇您的命運", "选择您的命运", "您的命運", "您的命运", "選擇命運", "选择命运", "欲適用的命運", "欲适用的命运"])
                or (any(w in text_corpus for w in ["命運卡牌", "命运卡牌", "命運效果", "命运效果"]) and any(w in text_corpus for w in ["ENTER", "F1", "AP1", "確認", "确认"]))
            )
        )

        if is_fate_select_screen:
            logger.info("【命运选择】检测到「選擇您的命運」3选1界面 -> 优先按快捷键 1 + ENTER 选择第 1 张命运卡牌...")
            self._record(state, "safety:fate_selection")
            if not self.ctx.input.tap_card(1, times=1, delay_after=0.4, label="【命运选择】第1张卡牌(按键1)"):
                self.ctx.input.click_area_rel(0.18, 0.35, 0.33, 0.65, delay_after=0.4, label="【命运选择】点击第1张卡牌")
            time.sleep(0.2)
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【命运选择】ENTER确认"):
                self.ctx.input.click_area_rel(0.84, 0.88, 0.96, 0.95, delay_after=1.2, label="【命运选择】点击确认按钮")
            return True

        # -------------------------------------------------------------
        # Universal Safety Check: 梦境模式 (深层创伤启动 -> 点击【治療中心】)
        # 真机证据（主人 2026/10/11 截图 media_1791713114494_e1bdcd8a.png）：
        #   战局失败后再次进入零号系统，由于战斗员处于「深層創傷」启动了梦境模式，
        #   主人规则："如果战局失败，再次进入刷0号系统的时候出现中显示深层创伤，有治疗中心的字，就先去治疗"
        #   动作：点击左下角【治療中心】进入治疗室，绝不点击右下角【確認】！
        # -------------------------------------------------------------
        is_dream_mode_screen = (
            any(w in text_corpus for w in ["夢境模式", "梦境模式", "啟動夢境模式", "启动梦境模式"])
            or (any(w in text_corpus for w in ["深層創傷", "深层创伤", "深创傷", "深唇創傷"]) and any(w in text_corpus for w in ["治療中心", "治疗中心"]))
        )
        if is_dream_mode_screen:
            logger.info("【梦境模式】检测到深层创伤 / 梦境模式提示 -> 点击左下角【治療中心】进行治疗...")
            self._record(state, "safety:dream_mode")
            if self.story_pusher and self.story_pusher.handle_dream_mode(state, raw_img=raw_img):
                return True

        # -------------------------------------------------------------
        # Universal Safety Check: 治疗中心 (选择受创战斗员并消除记忆)
        # 真机证据（主人 2026/10/11 截图 media_1791713173059_1edd98fe.png）：
        #   主人规则："治疗记得先选角色，然后点消除记忆，因为战局失败的话，其实我们不保存，因为肯定卡片数量不够，不要了"
        # 净化 text_corpus，排除 bot 自身 HUD 徽章文本（防 OCR 自激死循环）
        clean_corpus = " ".join(
            t for t in (text_corpus or "").split(" ")
            if "路由" not in t and not (t.startswith("【") and ("分" in t or "%" in t or "％" in t))
        )

        _is_codex_ctx = any(w in clean_corpus for w in ["法典", "零號系統", "零号系统"])
        is_treatment_screen = (not _is_codex_ctx) and (
            (any(w in clean_corpus for w in ["治療中心", "治疗中心"]) and any(w in clean_corpus for w in ["消除記憶", "消除记忆", "諮商", "咨询", "深層創傷", "深层创伤", "戰鬥員", "战斗员"]))
            or any(w in clean_corpus for w in ["損壞資料", "损坏资料", "即將消滅", "即将消灭", "無法復原", "无法复原", "以解除深層創傷", "以解除深层创伤"])
            or (any(w in clean_corpus for w in ["消除記憶", "消除记忆"]) and any(w in clean_corpus for w in ["諮商", "咨询", "艦長", "舰长", "取消", "費用"]))
        )
        if is_treatment_screen:
            logger.info("【治疗中心】检测到治疗中心界面 -> 进入消除记忆治疗流程...")
            self._record(state, "safety:treatment_center")
            if self.story_pusher and self.story_pusher.handle_treatment_center(state, raw_img=raw_img):
                return True

        # -------------------------------------------------------------
        # 1. Dynamic Pool Classification (YOLO Layout Boxes + OCR L1/Pool)
        # -------------------------------------------------------------
        yolo_boxes = []
        try:
            from ..core.yolo_vision import YOLO_VISION
            if YOLO_VISION.is_det_ready:
                yolo_boxes = YOLO_VISION.detect_ui(raw_img, conf_thres=0.40)
        except Exception:  # noqa: BLE001
            pass
        # L1「文字+框结构锁定」优先：稳定 UI 文字结合 YOLO 版式框直接定案
        locked = text_locked_scene(clean_corpus, yolo_boxes=yolo_boxes)
        _story_target = str((self.config.get("main_story", {}) or {}).get("story_target", "")).strip().lower()
        # 主线/活动故事模式下，若画面含「故事/觀看故事/第N章/#0」等故事选关特征，绝不误锁为银河系灾害难度选择
        # （例外：story_target == "season" 时，银河系灾害主地图本身就是目标入口，保留锁定以点击其【故事】节点）
        if locked is not None and locked[0] == SceneType.GALAXY_DISASTER and (
            self.config.get("mode") == "main_story"
            and _story_target != "season"
            and any(w in clean_corpus for w in ["故事", "觀看故事", "观看故事", "第1章", "第2章", "第3章", "第4章", "#0", "#1"])
        ):
            logger.info(f"【文字锁定豁免】主线/故事模式下忽略银河系灾害误锁 ({locked[1]})，交由打分池判定...")
            locked = None
        if locked is not None and locked[0] == SceneType.STAGE_MAP and "故事选关" in locked[1] and self.config.get("mode") != "main_story":
            logger.info(f"【文字锁定豁免】非主线故事模式 ({self.config.get('mode')}) 下忽略故事选关锁定 ({locked[1]})...")
            locked = None
        if locked is not None:
            res = SceneResult(scene=locked[0], confidence=100.0, second_scene=SceneType.UNKNOWN,
                              second_score=0.0, margin=100.0, all_scores={},
                              details={"text_lock": locked[1]})
            logger.info(f"【文字锁定】{locked[1]} -> 直接判定 [{locked[0].value}]")
        else:
            exclude = OUTER_SCENES if self._phase == "dungeon" else None
            res = self.classifier.classify(
                raw_img, clean_corpus, ocr_targets, exclude_scenes=exclude, yolo_boxes=yolo_boxes
            )
        self._reconcile_screen(state, res)

        if res.scene != SceneType.UNKNOWN:
            self._unknown_streak = 0
            if res.scene in DUNGEON_SCENES and res.confidence >= 60.0:
                self._phase = "dungeon"
                self._gd_tier_probe_lv = None
            elif res.scene in OUTER_SCENES:
                self._phase = "outer"
            if res.scene != SceneType.GALAXY_DISASTER:
                self._gd_tier_probe_lv = None

        logger.info(f"【场景路由执行】-> [{res.scene.value}] (置信度={res.confidence:.1f}, 领先分差={res.margin:.1f})")

        # -------------------------------------------------------------
        # 2. Scene Handler Routing
        # -------------------------------------------------------------
        if res.scene == SceneType.ROGUELIKE_MAP:
            logger.info("【流程进度 -> 肉鸽选路】已到达肉鸽路线选择界面，正在长线规划最优路线...")
            planner = self.path_planner or (self.story_pusher.path_planner if self.story_pusher else None)
            if planner:
                return planner.execute_branch_selection(self.ctx, raw_img)

        elif res.scene == SceneType.EVENT_CHOICE:
            logger.info("【流程进度 -> 局内事件】触发奇遇互动对话框，正在选择事件选项...")
            engine = self.node_engine or (self.story_pusher.node_engine if self.story_pusher else None)
            if engine:
                return engine.handle_event(state, raw_img=raw_img)

        elif res.scene == SceneType.EPIPHANY_HERO:
            engine = self.node_engine or (self.story_pusher.node_engine if self.story_pusher else None)
            if engine:
                logger.info("【流程进度 -> 灵光一闪选人】进入选择灵光一闪战斗员界面，按规则选择第 1 位战斗员并确认...")
                return engine.handle_epiphany_hero_selection(state, raw_img=raw_img)

        elif res.scene == SceneType.EPIPHANY_CARDS:
            engine = self.node_engine or (self.story_pusher.node_engine if self.story_pusher else None)
            if engine:
                logger.info("【流程进度 -> 灵光一闪选牌】进入 3选1 选牌界面，按规则选择推荐卡牌...")
                engine.handle_epiphany_selection(state, raw_img=raw_img)
                return True

        elif res.scene == SceneType.BATTLE:
            logger.info("【流程进度 -> 局内战斗】识别到局内战斗进行中，优先确保原生自动战斗激活...")
            if self.story_pusher:
                return self.story_pusher.handle_battle(state, raw_img=raw_img)
            elif self.battle_mgr:
                return self.battle_mgr.play_round(state, raw_img=raw_img)

        elif res.scene == SceneType.CAMP_SHOP:
            engine = self.node_engine or (self.story_pusher.node_engine if self.story_pusher else None)
            if engine:
                logger.info("【流程进度 -> 营地与商店】进入营地安全区，执行自动免费休息与补给...")
                return engine.handle_camp(state, raw_img=raw_img)

        elif res.scene == SceneType.EQUIP_ASSIGN:
            engine = self.node_engine or (self.story_pusher.node_engine if self.story_pusher else None)
            if engine:
                logger.info("【流程进度 -> 获得装备】触发装备分配，执行战斗员穿戴确认...")
                engine.handle_equip_selection(state, raw_img=raw_img)
                return True

        elif res.scene == SceneType.STAGE_MAP:
            logger.info("【流程进度 -> 关卡大地图】正在扫描可推进的新关卡节点...")
            if self.story_pusher:
                return self.story_pusher.handle_stage_map(state, raw_img=raw_img)

        elif res.scene == SceneType.CUTSCENE_DIALOG:
            if self.story_pusher:
                return self.story_pusher.handle_cutscene_dialog(state, raw_img=raw_img)
            else:
                logger.info("【流程进度 -> 剧情对白】推进对白台词...")
                self.ctx.input.click_rel(0.85, 0.85, delay_after=1.0)
                return True

        elif res.scene == SceneType.SETTLEMENT_LOOT:
            logger.info("【流程进度 -> 战利品结算】关卡/战斗已完成，正在确认领取战利品...")
            if self.story_pusher:
                return self.story_pusher.handle_settlement(state, raw_img=raw_img)
            elif self.battle_mgr:
                return self.battle_mgr.check_battle_ended(state, raw_img=raw_img)

        elif res.scene == SceneType.HOME_LOBBY:
            _story_target = str((self.config.get("main_story", {}) or {}).get("story_target", "")).strip().lower()
            if self.config.get("mode") == "galaxy_disaster" or (
                self.config.get("mode") == "main_story" and _story_target == "season"
            ):
                logger.info("【流程进度 -> 游戏大厅】检测到主界面大厅，点击右下角【银河系灾害】赛季活动横幅...")
                banner_t = next(
                    (
                        t for t in (ocr_targets or [])
                        if any(k in (getattr(t, "text", "") or "") for k in ("關於不朽的假說", "关于不朽的假说", "不朽的假說", "不朽的假说", "假說", "假说", "雪上凝結", "凝結", "約定"))
                        and getattr(t, "center_rel", (0, 0))[0] >= 0.72
                        and getattr(t, "center_rel", (0, 0))[1] >= 0.80
                    ),
                    None,
                )
                if banner_t is not None:
                    self.ctx.input.click_target(banner_t, delay_after=2.5, label="【大厅】点击银河系灾害横幅(OCR)")
                else:
                    self.ctx.input.click_area_rel(0.78, 0.86, 0.95, 0.94, delay_after=2.5, label="【大厅】点击银河系灾害横幅")
                return True
            logger.info("【流程进度 -> 游戏大厅】检测到主界面大厅，优先按快捷键 4 进入卡厄思模式...")
            if not self.ctx.input.send_key(KEYS["4"], delay_after=1.5, label="【大厅】按4进入卡厄思"):
                self.ctx.input.click_area_rel(0.86, 0.40, 0.92, 0.48, delay_after=1.8, label="【大厅】点击卡厄思卡片")
            return True

        elif res.scene == SceneType.CHAOS_SELECT:
            _story_target = str((self.config.get("main_story", {}) or {}).get("story_target", "")).strip().lower()
            if self.config.get("mode") == "main_story" and _story_target == "season":
                logger.info("【流程进度 -> 赛季故事】当前在普通卡厄思分支页 -> 按 ESC 返回大厅再进赛季活动...")
                self.ctx.input.tap_action("cancel", delay_after=1.2, label="【赛季故事】退出卡厄思分支(ESC)")
                return True
            logger.info("【流程进度 -> 卡厄思分支】检测到分支选择界面，点击右侧【零號系統】...")
            zero_target = None
            if ocr_targets:
                zero_target = next((t for t in ocr_targets if any(k in getattr(t, 'text', '') for k in ['零號系統', '零号系统', '零號', '零号']) and getattr(t, 'center_rel', (0, 0))[0] > 0.50), None)
            if zero_target:
                self.ctx.input.click_target(zero_target, delay_after=2.0, label="【卡厄思分支】零號系統(OCR)")
            else:
                self.ctx.input.click_area_rel(0.62, 0.65, 0.76, 0.84, delay_after=2.0, label="【卡厄思分支】点击零號系統卡片")
            return True

        elif res.scene == SceneType.SYSTEM_ZERO_LOBBY:
            _story_target = str((self.config.get("main_story", {}) or {}).get("story_target", "")).strip().lower()
            if self.config.get("mode") == "main_story" and _story_target == "season":
                logger.info("【流程进度 -> 赛季故事】当前在零号系统大厅 -> 按 ESC 返回大厅再进赛季活动...")
                self.ctx.input.tap_action("cancel", delay_after=1.2, label="【赛季故事】退出零号系统(ESC)")
                return True
            logger.info("【流程进度 -> 零号系统大厅】锁定右侧【法典】球形图标，点击进入法典选择...")
            codex_target = None
            if ocr_targets:
                codex_target = next((t for t in ocr_targets if '法典' in getattr(t, 'text', '') and getattr(t, 'center_rel', (0, 0))[0] > 0.70), None)
            if codex_target:
                self.ctx.input.click_target(codex_target, delay_after=2.0, label="【零号系统】法典图标(OCR)")
            else:
                self.ctx.input.click_area_rel(0.80, 0.42, 0.90, 0.52, delay_after=2.0, label="【零号系统】点击法典图标")
            return True

        elif res.scene == SceneType.CODEX_SELECT:
            if any(k in text_corpus for k in ("已使用的法典", "法典將無法復原", "法典将无法复原", "無法復原", "无法复原")):
                logger.info("【零号法典 -> 确认进入】检测到「已使用的法典將無法復原」弹窗 -> 按 ENTER / 点击【確認/進入】...")
                confirm_btn = next(
                    (
                        t for t in (ocr_targets or [])
                        if any(w in (getattr(t, "text", "") or "") for w in ("確認", "确认", "進入", "进入"))
                        and getattr(t, "center_rel", (0, 0))[0] >= 0.50
                        and 0.55 <= getattr(t, "center_rel", (0, 0))[1] <= 0.78
                    ),
                    None,
                )
                if confirm_btn is not None:
                    self.ctx.input.click_target(confirm_btn, delay_after=2.0, label="【法典确认】点击確認進入(OCR)")
                elif not self.ctx.input.tap_action("confirm", delay_after=2.0, label="【法典确认】ENTER進入"):
                    self.ctx.input.click_rel(0.660, 0.632, delay_after=2.0, label="【法典确认】点击確認進入")
                return True
            _story_target = str((self.config.get("main_story", {}) or {}).get("story_target", "")).strip().lower()
            if self.config.get("mode") == "main_story" and _story_target == "season":
                logger.info("【流程进度 -> 赛季故事】当前在零号法典选择页 -> 按 ESC 返回大厅再进赛季活动...")
                self.ctx.input.tap_action("cancel", delay_after=1.2, label="【赛季故事】退出法典选择(ESC)")
                return True
            target_codex = int(self.config.get("system_zero", {}).get("target_codex", 1))
            try:
                import json
                from pathlib import Path
                cfg_path = Path(__file__).resolve().parent.parent / "config.json"
                if cfg_path.exists():
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        disk_cfg = json.load(f)
                    target_codex = int(disk_cfg.get("system_zero", {}).get("target_codex", target_codex))
            except Exception:
                pass
            codex_coords = {
                1: (0.098, 0.373),
                2: (0.098, 0.582),
                3: (0.098, 0.781),
            }
            c_pos = codex_coords.get(target_codex, (0.098, 0.373))
            logger.info(f"【流程进度 -> 法典选择】锁定配置目标: 0{target_codex} 号法典，点击选中 (坐标: {c_pos[0]:.3f}, {c_pos[1]:.3f})...")
            self.ctx.input.click_area_rel(c_pos[0] - 0.025, c_pos[1] - 0.035, c_pos[0] + 0.025, c_pos[1] + 0.035,
                                          delay_after=0.8, label=f"【法典选择】0{target_codex}号法典")
            logger.info(f"【流程进度 -> 发起挑战】已选中 0{target_codex} 号法典，点击右下角【進入】按钮进入关卡...")
            self.ctx.input.click_area_rel(0.86, 0.86, 0.96, 0.94, delay_after=2.5, label="【法典选择】進入")
            return True

        elif res.scene == SceneType.DREAM_MODE:
            logger.info("【流程进度 -> 梦境模式】进入梦境模式处理 -> 点击左下角【治療中心】...")
            if self.story_pusher:
                return self.story_pusher.handle_dream_mode(state, raw_img=raw_img)
            return True

        elif res.scene == SceneType.TREATMENT_CENTER:
            logger.info("【流程进度 -> 治疗中心】进入治疗中心处理 -> 消除受创战斗员记忆...")
            if self.story_pusher:
                return self.story_pusher.handle_treatment_center(state, raw_img=raw_img)
            return True

        elif res.scene == SceneType.GALAXY_DISASTER:
            if self.config.get("mode") == "system_zero":
                logger.info("【模式纠偏 -> 零号系统】当前误在【银河系灾害】赛季页面 -> 按 ESC / 点击左上角返回退出，前往【零號系統】...")
                if not self.ctx.input.tap_action("cancel", delay_after=1.2, label="【模式纠偏】退出银河系灾害(ESC)"):
                    self.ctx.input.click_rel(0.040, 0.055, delay_after=1.2, label="【模式纠偏】点击左上返回")
                return True
            if any(k in text_corpus for k in ["新賽季", "新赛季", "賽季威力", "赛季威力", "賽季限定", "赛季限定", "賽季組成", "赛季组成"]):
                logger.info("【流程进度 -> 银河系灾害】检测到新赛季介绍弹窗，点击底部中央【確認】...")
                confirm_t = next((t for t in (ocr_targets or []) if any(k in getattr(t, "text", "") for k in ["確認", "确认"]) and getattr(t, "center_rel", (0, 0))[1] > 0.80), None)
                if confirm_t is not None:
                    self.ctx.input.click_target(confirm_t, delay_after=2.0, label="【银河系灾害】新赛季確認(OCR)")
                else:
                    self.ctx.input.click_area_rel(0.42, 0.86, 0.58, 0.92, delay_after=2.0, label="【银河系灾害】新赛季確認")
                return True
            if any(k in text_corpus for k in ["是否進入正在進行", "是否进入正在进行", "正在進行的關卡", "正在进行的关卡"]) or (
                any(k in text_corpus for k in ["天上防護", "天上防护", "播種進化", "播种进化"]) and "撤退" in text_corpus
            ):
                logger.info("【流程进度 -> 银河系灾害】检测到进行中的卡厄思弹窗，点击底部紫色【進入】继续探索...")
                enter_btn = next(
                    (
                        t for t in (ocr_targets or [])
                        if getattr(t, "text", "").strip() in ("進入", "进入")
                        and getattr(t, "center_rel", (0, 0))[1] > 0.80
                    ),
                    None,
                )
                if enter_btn is not None:
                    self.ctx.input.click_target(enter_btn, delay_after=2.5, label="【银河系灾害】继续进行中卡厄思(OCR)")
                else:
                    self.ctx.input.click_rel(0.638, 0.868, delay_after=2.5, label="【银河系灾害】继续进行中卡厄思")
                return True
            # 探索度详情子页（无【進入】按钮，只有 未知區域/怪物/裝備/BOSS 统计）-> 按 ESC/点左上返回难度页
            if (
                any(k in text_corpus for k in ["探索度", "未知區域", "未知区域"])
                and any(k in text_corpus for k in ["未知區域", "未知区域", "獎勵資訊", "奖励资讯", "怪物"])
                and not any(k in text_corpus for k in ["進入", "进入"])
            ):
                logger.info("【流程进度 -> 银河系灾害】误入【探索度】详情子页 -> 按 ESC / 点击左上返回...")
                if not self.ctx.input.tap_action("cancel", delay_after=1.0, label="【银河系灾害】退出探索度(ESC)"):
                    self.ctx.input.click_rel(0.040, 0.055, delay_after=1.0, label="【银河系灾害】点击左上返回")
                return True
            if any(k in text_corpus for k in ["難度", "难度", "探索度", "獎勵資訊", "奖励资讯", "再次觀測", "再次观测", "天上防護牆", "天上防护墙", "天上防護", "天上防护"]):
                # 自动探测是否解锁了更高一档难度：每次从局内返回难度页时，先尝试点击当前发光圆圈正下方一格 (y + 0.108)；
                # 若 LV 升高则继续下探，若 LV 未变（下方仍为锁🔒或已达最高档）则立刻点击【進入】开打最新最高等级！
                m_lv = re.search(r"LV\.?\s*(\d+)", text_corpus, re.IGNORECASE)
                cur_lv = int(m_lv.group(1)) if m_lv else -1
                # 难度锁定（config galaxy_disaster.target_level，主人 2026/12/19：先打通 110 级）：
                # 设定后不再自动下探最高难度，而是上下调整到指定难度再進入。
                gd_cfg = (self.config.get("galaxy_disaster", {}) or {})
                target_lv = int(gd_cfg.get("target_level", 0) or 0)
                if target_lv > 0 and cur_lv > 0:
                    if cur_lv != target_lv:
                        # 难度导轨：下方=更高难度，上方=更低难度；每档间距 0.108
                        glow_y0 = 0.620
                        if raw_img is not None and raw_img.size > 0:
                            ih, iw = raw_img.shape[:2]
                            rail = raw_img[int(0.18 * ih):int(0.76 * ih), int(0.04 * iw):int(0.11 * iw)]
                            if rail.size > 0:
                                hsv_r = cv2.cvtColor(rail, cv2.COLOR_BGR2HSV)
                                glow_mask = cv2.inRange(hsv_r, np.array([135, 35, 200]), np.array([179, 255, 255]))
                                ys = np.where(glow_mask > 0)[0]
                                if len(ys) >= 40:
                                    glow_y0 = (float(np.median(ys)) + 0.18 * ih) / float(ih)
                        direction = -1 if cur_lv > target_lv else 1
                        click_y = min(0.745, max(0.18, glow_y0 + direction * 0.108))
                        logger.info(
                            f"【流程进度 -> 银河系灾害】难度锁定目标 LV.{target_lv}（当前 LV.{cur_lv}）-> "
                            f"点击{'上' if direction < 0 else '下'}一档 (0.072, {click_y:.3f}) 调整..."
                        )
                        self.ctx.input.click_rel(0.072, click_y, delay_after=0.9,
                                                 label=f"【银河系灾害】调难度至LV{target_lv}")
                        return True
                    logger.info(f"【流程进度 -> 银河系灾害】已锁定指定难度 LV.{target_lv}，点击右下角【進入】...")
                    try:
                        from ..core.sample_logger import SAMPLE_LOGGER
                        preset_name = str((self.config.get("build_preferences", {}) or {}).get("preset", "rossweisse_flash"))
                        SAMPLE_LOGGER.new_run(mode="galaxy_disaster", level=cur_lv, preset=preset_name)
                        self._stress_risk_seen = False
                        self._run_remove_count = 0
                        if getattr(self, "story_pusher", None) and getattr(self.story_pusher, "node_engine", None):
                            self.story_pusher.node_engine.econ.reset()
                        if getattr(self, "story_pusher", None) is not None and cur_lv > 0:
                            self.story_pusher.current_chaos_level = cur_lv
                    except Exception:  # noqa: BLE001
                        pass
                    enter_t2 = next((t for t in (ocr_targets or []) if getattr(t, "text", "").strip() in ("進入", "进入") and getattr(t, "center_rel", (0, 0))[0] > 0.70 and getattr(t, "center_rel", (0, 0))[1] > 0.75), None)
                    if enter_t2 is not None:
                        self.ctx.input.click_target(enter_t2, delay_after=1.6, label="【银河系灾害】難度進入(OCR)")
                    else:
                        self.ctx.input.click_area_rel(0.72, 0.83, 0.94, 0.91, delay_after=1.6, label="【银河系灾害】難度進入")
                    return True
                if getattr(self, "_gd_tier_probe_lv", None) != cur_lv:
                    self._gd_tier_probe_lv = cur_lv
                    glow_y = 0.620
                    if raw_img is not None and raw_img.size > 0:
                        ih, iw = raw_img.shape[:2]
                        rail = raw_img[int(0.18 * ih):int(0.76 * ih), int(0.04 * iw):int(0.11 * iw)]
                        if rail.size > 0:
                            hsv_r = cv2.cvtColor(rail, cv2.COLOR_BGR2HSV)
                            glow_mask = cv2.inRange(hsv_r, np.array([135, 35, 200]), np.array([179, 255, 255]))
                            ys = np.where(glow_mask > 0)[0]
                            if len(ys) >= 40:
                                glow_y = (float(np.median(ys)) + 0.18 * ih) / float(ih)
                    next_y = min(0.745, glow_y + 0.108)
                    logger.info(
                        f"【流程进度 -> 银河系灾害】当前难度 LV.{cur_lv if cur_lv > 0 else '?'} (发光位 y={glow_y:.3f}) -> "
                        f"先探测下方一档 (0.072, {next_y:.3f}) 确保永远挑战最新最高等级..."
                    )
                    self.ctx.input.click_rel(0.072, next_y, delay_after=0.9, label="【银河系灾害】探测最高难度")
                    return True
                logger.info(
                    f"【流程进度 -> 银河系灾害】已锁定最新最高解锁难度 LV.{cur_lv if cur_lv > 0 else '?'}，点击右下角【進入】..."
                )
                try:
                    from ..core.sample_logger import SAMPLE_LOGGER
                    preset_name = str((self.config.get("build_preferences", {}) or {}).get("preset", "rossweisse_flash"))
                    SAMPLE_LOGGER.new_run(mode="galaxy_disaster", level=cur_lv, preset=preset_name)
                    self._stress_risk_seen = False
                    self._run_remove_count = 0
                    if getattr(self, "story_pusher", None) and getattr(self.story_pusher, "node_engine", None):
                        self.story_pusher.node_engine.econ.reset()
                    if getattr(self, "story_pusher", None) is not None and cur_lv > 0:
                        self.story_pusher.current_chaos_level = cur_lv
                except Exception:  # noqa: BLE001
                    pass
                enter_t = next((t for t in (ocr_targets or []) if getattr(t, "text", "").strip() in ("進入", "进入") and getattr(t, "center_rel", (0, 0))[0] > 0.70 and getattr(t, "center_rel", (0, 0))[1] > 0.75), None)
                if enter_t is not None:
                    self.ctx.input.click_target(enter_t, delay_after=1.6, label="【银河系灾害】難度進入(OCR)")
                else:
                    self.ctx.input.click_area_rel(0.72, 0.83, 0.94, 0.91, delay_after=1.6, label="【银河系灾害】難度進入")
                return True
            if any(k in text_corpus for k in ["賽季資訊", "赛季资讯", "星雲扭曲", "星云扭曲", "銀河徽章", "银河徽章", "環境變數", "环境变量", "大龜裂", "大龟裂"]):
                _story_target = str((self.config.get("main_story", {}) or {}).get("story_target", "")).strip().lower()
                if self.config.get("mode") == "main_story" and _story_target == "season":
                    logger.info("【流程进度 -> 赛季故事】检测到银河系灾害主地图，点击右上【故事】节点...")
                    story_t = next(
                        (
                            t for t in (ocr_targets or [])
                            if "故事" in (getattr(t, "text", "") or "")
                            and 0.50 <= getattr(t, "center_rel", (0, 0))[0] <= 0.78
                            and 0.20 <= getattr(t, "center_rel", (0, 0))[1] <= 0.42
                        ),
                        None,
                    )
                    if story_t is not None:
                        sx, sy = getattr(story_t, "center_rel", (0.623, 0.286))
                        self.ctx.input.click_rel(min(0.74, sx + 0.075), min(0.38, sy + 0.030), delay_after=2.0, label="【赛季卡厄思】点击故事节点")
                    else:
                        self.ctx.input.click_rel(0.700, 0.315, delay_after=2.0, label="【赛季卡厄思】点击故事节点")
                    return True
                logger.info("【流程进度 -> 银河系灾害】检测到银河系灾害主地图，点击【卡厄思】入口...")
                chaos_t = next(
                    (
                        t for t in (ocr_targets or [])
                        if any(k in getattr(t, "text", "") for k in ["卡厄思", "每週進度", "每周进度", "每迥進度"])
                        and 0.04 <= getattr(t, "center_rel", (0, 0))[0] <= 0.40
                        and 0.45 <= getattr(t, "center_rel", (0, 0))[1] <= 0.94
                    ),
                    None,
                )
                if chaos_t is not None:
                    self.ctx.input.click_target(chaos_t, delay_after=2.0, label="【银河系灾害】卡厄思(OCR)")
                elif any(k in text_corpus for k in ["雪上凝結", "雪上凝结", "雪凝"]):
                    self.ctx.input.click_area_rel(0.26, 0.51, 0.34, 0.60, delay_after=2.0, label="【银河系灾害】点击卡厄思(雪上凝結)")
                else:
                    # 新赛季「關於不朽的假說」卡厄思入口位于左下角 (x≈0.06..0.20, y≈0.78..0.89)
                    self.ctx.input.click_area_rel(0.06, 0.78, 0.20, 0.89, delay_after=2.0, label="【银河系灾害】点击卡厄思(左下)")
                return True
            if (
                any(k in text_corpus for k in ("銀河系災害", "银河系灾害", "銀河系害"))
                and not any(
                    k in text_corpus for k in (
                        "前往銀河系", "前往银河系", "前往銀河", "前往银河",
                        "推薦活動", "推荐活动", "定期活動", "定期活动",
                        "活動說明", "活动说明", "雪上凝結", "雪上凝结",
                        "關於不朽的假說", "关于不朽的假说", "不朽的假說", "不朽的假说", "播種進化", "播种进化",
                    )
                )
            ):
                logger.info("【流程进度 -> 银河系灾害】检测到银河系灾害主地图加载动画，等待 1.2s UI 淡入...")
                time.sleep(1.2)
                return True
            logger.info("【流程进度 -> 银河系灾害】检测到活动入口页，准备进入【银河系灾害】新赛季...")
            right_snow = None
            left_snow = None
            go_btn = None
            if ocr_targets:
                for t in ocr_targets:
                    txt = getattr(t, "text", "")
                    rx, ry = getattr(t, "center_rel", (0.0, 0.0))
                    if any(k in txt for k in ["關於不朽的假說", "关于不朽的假说", "不朽的假說", "不朽的假说", "播種進化", "播种进化", "雪上凝結", "雪上凝结", "雪凝結", "雪凝结"]):
                        if rx > 0.50:
                            right_snow = t
                        elif rx < 0.30:
                            left_snow = t
                    if ("前往" in txt and rx > 0.65 and ry > 0.75) or any(k in txt for k in ["前往銀河系", "前往银河系"]):
                        go_btn = t
            if right_snow is None and left_snow is not None:
                self.ctx.input.click_target(left_snow, delay_after=0.8, label="【银河系灾害】选中赛季活动标签")
            if go_btn is not None:
                self.ctx.input.click_target(go_btn, delay_after=2.0, label="【银河系灾害】前往銀河系災害(OCR)")
            else:
                self.ctx.input.click_area_rel(0.75, 0.84, 0.96, 0.92, delay_after=2.0, label="【银河系灾害】前往銀河系災害")
            return True

        # -------------------------------------------------------------
        # 3. Fallback for UNKNOWN / Interstitial Transition
        # -------------------------------------------------------------
        # Full-Map Overview unstuck: 全屏小地图视角 (M 键全图) 未自动退出导致落入 UNKNOWN
        if raw_img is not None:
            try:
                from ..logic.full_map_dag import is_full_map_screen
                if is_full_map_screen(raw_img):
                    self._record(state, "safety:full_map_overview_close")
                    logger.info("【全图视角脱离】检测到全屏小地图视角 (M) 滞留 -> 发送 M 键关闭全图返回肉鸽选路...")
                    if not self.ctx.input.send_key(0x4D, delay_after=0.9, label="【全图】按M关闭全屏地图"):
                        self.ctx.input.tap_action("cancel", delay_after=0.9, label="【全图】ESC关闭全屏地图")
                    return True
            except Exception:  # noqa: BLE001
                pass

        # Check if orange leave / obtain button is present
        engine = self.node_engine or (self.story_pusher.node_engine if self.story_pusher else None)
        if engine and engine.check_and_click_leave_button(raw_img):
            return True

        # 零号系统自愈仅在外层非局内大厅菜单（如误点入图鉴、纪录室等）时才返回首页；
        # 严禁在局内/战斗中按 ESC 或点左上角返回（主人明确要求：局内绝不擅自退出）
        is_lobby_submenu = any(w in text_corpus for w in ["紀錄室", "记录室", "備援", "备援", "圖鑑", "图鉴", "郵件", "邮件", "任務", "任务"])
        in_dungeon_signs = any(w in text_corpus for w in ["EP", "回合", "TURN", "連鎖", "连锁", "生命值", "卡牌", "裝備", "遺物", "傷害", "護盾", "骰", "Tap", "移除", "探索", "事件", "休息", "商店", "安全區", "戰鬥", "BOSS", "首領"])

        if self.config.get("mode") == "system_zero" and is_lobby_submenu and not in_dungeon_signs:
            logger.info("【零号系统大厅自愈】当前处于大厅次级菜单，执行退回首页（ESC / 点击左上角[<]）...")
            self.ctx.input.click_area_rel(0.03, 0.03, 0.065, 0.07, delay_after=0.8, label="【自愈】左上角返回[<]")
            self.ctx.input.tap_action("cancel", delay_after=1.2, label="【自愈】返回首页(ESC)")
            return True

        self._unknown_streak += 1
        if self._unknown_streak <= 2:
            logger.info(f"【过渡静默等待】画面置信度不足 (连续第 {self._unknown_streak}/2 帧)，静默等待稳定，不盲点...")
            time.sleep(0.25)
            return True

        # 2026/12/19 P0 路由门控（vision-router-audit 建议）：**UNKNOWN 零点击**。
        # 原逻辑：画面连续 3 帧未知就盲点右下角 (0.85,0.85)"安全区推进"。
        # 一天里这个盲点先后点到过信息面板 End/撤退（提前结束整局）、点进过局外菜单、
        # 在名册误判时乱按。未知画面 = 我们不知道它是什么 → 任何点击/按键都是赌。
        # 现在：保持静默等待（间隔拉长到 0.8s 降低空转），只记录一次告警；不点击、不按键、不 ESC。
        # 有明确证据的自愈动作（全图视角 M 键、橙色离开/获得按钮）已在上方分支处理，不受影响。
        # 2026/12/27 零号系统 01 实机修复（_last_unknown_tie.png）：
        # 短句气泡对白在亮色背景上时 RapidOCR 会彻底漏读极小的 SPACE 图标，
        # 导致 MAP_NAVIGATION(65) vs DIALOG(55) 低分差死锁在 UNKNOWN。
        # 这里只在该精确证据组合（顶二严格为 {MAP_NAVIGATION, DIALOG} + 顶栏有 HP 比值与 CTRL + 无 ENTER/选项/确认/撤退）
        # 且连续 3 帧未知时补发一次 SPACE（纯键盘、零鼠标点击、绝不误触撤退/菜单）。
        _all_scores = getattr(res, "all_scores", None) or {}
        _top2 = sorted(_all_scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
        _top2_scenes = {k for k, v in _top2 if v >= 45.0}
        _has_hp_ratio = bool(re.search(r"\d{2,5}\s*/\s*\d{2,5}", text_corpus or "")) or (
            "CTRL" in (text_corpus or "").upper() and bool(re.search(r"\b\d{6,9}\b", text_corpus or ""))
        )
        _no_action_words = not any(
            w in (text_corpus or "").upper()
            for w in (
                "ENTER", "選項", "选项", "選擇", "选择", "撤退", "確認", "确认",
                "離開", "离开", "獲得", "获得", "結束回合", "结束回合", "點數", "点数", "手牌",
            )
        )
        _has_space_like = any(
            tok in (text_corpus or "").upper()
            for tok in ("SPACE", "SFACE", "5PACE", "SPACF", "SPAGE", "SRACE", "EPACE", "CSPACE")
        )
        _has_narration_punct = any(p in (text_corpus or "") for p in ("。", "！", "？", "…", "......", "，", "；", "："))
        _has_ctrl = "CTRL" in (text_corpus or "").upper()
        _has_ctrl_or_punct = _has_ctrl or _has_narration_punct
        _is_map_dialog_tie = _top2_scenes == {SceneType.ROGUELIKE_MAP.value, SceneType.CUTSCENE_DIALOG.value}
        _is_dialog_top_narration = (
            bool(_top2)
            and _top2[0][0] == SceneType.CUTSCENE_DIALOG.value
            and _top2[0][1] >= 45.0
            and (_has_narration_punct or _has_space_like)
        )
        _is_inroom_bubble_narration = (
            _has_hp_ratio
            and _has_ctrl
            and (_has_narration_punct or _has_space_like)
            and _no_action_words
            and (not _top2 or _top2[0][1] < 60.0)
        )
        if ((_is_map_dialog_tie or _is_dialog_top_narration) and _has_hp_ratio and _has_ctrl_or_punct and _no_action_words) or _is_inroom_bubble_narration:
            self._unknown_streak = 0
            logger.info("【低分差自救】检测到气泡/旁白对白（顶栏有 HP、无 ENTER/选项，OCR 漏读 SPACE/CTRL）-> 补发 SPACE 推进...")
            self._record(state, "safety:map_dialog_tie_space")
            if not self.ctx.input.tap_action("advance_dialogue", delay_after=0.65, label="【对白自救】补发SPACE"):
                self.ctx.input.send_key(0x20, delay_after=0.65, label="【对白自救】补发SPACE直发")
            return True

        self._unknown_streak = 0
        _unk_n = getattr(self, "_unknown_silent_count", 0) + 1
        self._unknown_silent_count = _unk_n
        if _unk_n == 1 or _unk_n % 10 == 0:
            logger.warning(f"【未知画面】连续 3 帧无法确定场景（第 {_unk_n} 次）-> 零点击静默等待画面变化（绝不盲点）")
            if raw_img is not None and getattr(raw_img, "size", 0) > 0:
                try:
                    import os as _os
                    _out = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "fixtures_auto", "_last_unknown_tie.png")
                    cv2.imencode(".png", raw_img)[1].tofile(_out)
                except Exception:  # noqa: BLE001
                    pass
        self._record(state, "safety:unknown_zero_click_wait")
        time.sleep(0.8)
        return True
