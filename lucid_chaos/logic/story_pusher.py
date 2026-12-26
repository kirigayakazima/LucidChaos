"""
Main Story Campaign Auto-Pusher (主线剧情与自动战斗推图引擎) - Accurate Top-Right Icon Model
Implements user-specified rules:
1. Top-Right Icon Detection:
   - Slot 1 (rx: 0.77 ~ 0.83): Diode Skip Icon (▷|)
   - Slot 2 (rx: 0.85 ~ 0.91): Middle Icon (Auto Play ⏩ in story, or AUTO ⚔️ in battle)
   - Slot 3 (rx: 0.93 ~ 0.98): Menu Icon (三)
2. Story Dialogue:
   - When Slot 1 Skip Icon is present (3 icons): Click Skip (rx=0.805, ry=0.052), confirms popups.
3. Battle vs Boss:
   - In battle, if only 2 icons (Boss fight): Skip dialog if any, do NOT take over card play (manual mode).
   - In battle, if 3 icons (Normal fight): Ensure native AUTO is on (rx=0.88, ry=0.05).
4. Stage Map & Drawer:
   - Locks onto uncompleted stage with [▶/N] badge.
   - Clicks [進入] on side drawer and team prep screen.
5. Settlement:
   - Clicks purple [確認] button at bottom-right (rx=0.88, ry=0.91).
"""

import time
import logging
import re
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import cv2

from ..fsm.engine import FSMContext
from ..state.screen_state import GameState, ScreenState
from ..core.stage_detector import StageMapDetector

logger = logging.getLogger("StoryPusher")

class StoryPusher:
    def __init__(self, ctx: FSMContext, config: Dict[str, Any]):
        self.ctx = ctx
        self.config = config
        story_cfg = config.get("main_story", {})
        self.boss_action = story_cfg.get("boss_action", "pause")
        # 战斗出牌模式（主人 2026/12/19 调优，LV130 连续精神崩溃）：
        #   native_auto —— 原生 AUTO 托管（旧行为，默认）
        #   smart      —— 脚本按战术序列接管出牌（回AP→叠劍穗/凝聚→清手牌合体→明滅劍斩杀）
        self.battle_action = str(story_cfg.get("battle_action", "native_auto")).strip().lower()
        self.smart_min_level = int(story_cfg.get("smart_min_level", 0) or 0)
        self.current_chaos_level = int((config.get("galaxy_disaster", {}) or {}).get("target_level", 0) or 0)
        self.auto_speed = story_cfg.get("auto_speed", True)
        self.map_swipe_count = 0
        from .path_planner import PathPlanner
        from .battle_manager import BattleManager
        from .node_engine import NodeDecisionEngine
        from .target_manager import TargetManager
        from ..router.router import SceneRouter
        mode = config.get("mode", "main_story")
        sz_cfg = config.get("system_zero", {})
        reroll_cfg = config.get("reroll", {})
        event_only = (mode == "system_zero" and sz_cfg.get("event_only", True))
        pref = "event_only" if event_only else config.get("path_planning", {}).get("preference", "adaptive")
        self.path_planner = PathPlanner(preference=pref, event_only=event_only)
        self.battle_mgr = BattleManager(self.ctx)
        self.node_engine = NodeDecisionEngine(
            self.ctx,
            TargetManager(
                target_cards=reroll_cfg.get("target_cards", []),
                target_equipments=reroll_cfg.get("target_equipments", []),
            ),
            config,
        )
        self.router = SceneRouter(
            self.ctx, config,
            story_pusher=self,
            node_engine=self.node_engine,
            path_planner=self.path_planner,
            battle_mgr=self.battle_mgr
        )

    _tpl_skip_cache = None
    _tpl_arrow_cache = None

    @classmethod
    def _get_skip_template(cls) -> Optional[np.ndarray]:
        from ..core.template_bank import BANK
        return BANK.get("skip_btn.png")

    @classmethod
    def _get_arrow_template(cls) -> Optional[np.ndarray]:
        from ..core.template_bank import BANK
        return BANK.get("next_chapter_arrow.png")

    @classmethod
    def _get_search_bubble_template(cls) -> Optional[np.ndarray]:
        from ..core.template_bank import BANK
        return BANK.get("explore_search_bubble.png")

    @classmethod
    def inspect_top_right_icons(cls, img_bgr: np.ndarray) -> Tuple[int, bool, bool, bool, bool]:
        """
        Inspect the top-right control capsule using template/feature matching:
        Slot 1 (rx: 0.77 ~ 0.83): Skip Icon (▷|) - verified via template match (>= 0.75)
        Slot 2 (rx: 0.85 ~ 0.91): Middle Icon (⏩ Speed or AUTO)
        Slot 3 (rx: 0.93 ~ 0.98): Menu Icon (三)
        Returns (icon_count, has_skip, has_mid, has_menu, is_mid_active).
        where is_mid_active indicates if Slot 2 is golden/highlighted (2x speed or AUTO active).
        """
        if img_bgr is None or img_bgr.size == 0:
            return 0, False, False, False, False

        h, w = img_bgr.shape[:2]
        scale = h / 576.0

        # 1. Feature verification of Skip Icon (▷|)
        has_slot1 = False
        tpl_skip = cls._get_skip_template()
        if tpl_skip is not None:
            roi_skip = img_bgr[:int(0.12 * h), int(0.72 * w):int(0.86 * w)]
            if roi_skip.size > 0:
                for s in [0.90, 1.0, 1.10]:
                    ts = cv2.resize(tpl_skip, (0, 0), fx=scale * s, fy=scale * s)
                    if roi_skip.shape[0] >= ts.shape[0] and roi_skip.shape[1] >= ts.shape[1]:
                        res = cv2.matchTemplate(roi_skip, ts, cv2.TM_CCOEFF_NORMED)
                        _, max_v, _, _ = cv2.minMaxLoc(res)
                        if max_v >= 0.75:
                            has_slot1 = True
                            break

        # 2. Contour check for slots 2 and 3 (Auto/Speed and Menu)
        x1, x2 = int(0.84 * w), int(0.98 * w)
        y1, y2 = int(0.02 * h), int(0.09 * h)
        crop = img_bgr[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        has_slot2 = False
        has_slot3 = False
        for c in contours:
            area = cv2.contourArea(c)
            if 10 < area < 600:
                bx, by, bw, bh = cv2.boundingRect(c)
                if bw < 50 and bh < 45:
                    rx = (x1 + bx + bw / 2) / w
                    if 0.85 <= rx <= 0.91:
                        has_slot2 = True
                    elif 0.93 <= rx <= 0.98:
                        has_slot3 = True

        # 3. Check if Slot 2 is golden/highlighted (2x fast-forward or AUTO enabled)
        is_mid_active = False
        if has_slot2:
            crop2 = img_bgr[int(0.025 * h):int(0.08 * h), int(0.855 * w):int(0.910 * w)]
            hsv2 = cv2.cvtColor(crop2, cv2.COLOR_BGR2HSV)
            lower_gold = np.array([10, 80, 110])
            upper_gold = np.array([35, 255, 255])
            gold_count = np.count_nonzero(cv2.inRange(hsv2, lower_gold, upper_gold))
            if gold_count > 30:
                is_mid_active = True

        icon_count = sum([has_slot1, has_slot2, has_slot3])
        return icon_count, has_slot1, has_slot2, has_slot3, is_mid_active

    def ensure_speed_2x(self, img_bgr: np.ndarray) -> bool:
        """
        局内常驻 2X 加速：右上角 ⏩/AUTO 按钮没点亮就点亮它（主人要求："局内应该帮我激活"）。

        判据复用 `inspect_top_right_icons`（形状+金色像素，不是文字）：
          - `has_mid`  ：slot2（rx 0.85~0.91）有图标
          - `is_mid_active`：该区域金色像素 > 30（已点亮）
        实测 6 张夹具里只有「局内事件」和「对白」两张有这个按钮且未点亮，
        肉鸽选路 / 结算 / 选牌 / 选关 都不检测到 -> 不会误点顶部菜单。

        ⚠️ 只应由"自己不处理加速的画面"调用：对白界面由 `handle_cutscene_dialog` 自己点，
        战斗界面由 BattleManager 管 AUTO —— 重复点同一个开关会把它**关掉**，
        所以调用方必须先过 `should_activate_speed(scene)`。
        """
        if img_bgr is None or img_bgr.size == 0:
            return False
        count, _skip, has_mid, _menu, is_active = self.inspect_top_right_icons(img_bgr)
        if has_mid and not is_active:
            logger.info("【常驻加速】右上角 ⏩/AUTO 图标未点亮，点击激活（局内常驻 2X）...")
            self.ctx.input.click_area_rel(0.865, 0.035, 0.895, 0.068, delay_after=0.35,
                                          label="【常驻加速】2X")
            return True
        return False

    def _find_settlement_confirm_button(self, img_bgr: np.ndarray) -> Optional[tuple]:
        """Detect the bright purple [確認] button on the settlement screen."""
        if img_bgr is None:
            return None
        h, w = img_bgr.shape[:2]
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lower_purple = np.array([125, 90, 120])
        upper_purple = np.array([165, 255, 255])
        mask = cv2.inRange(hsv, lower_purple, upper_purple)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            # Settlement confirm button is wide (>60px), area > 500, aspect ratio bw/bh >= 1.6
            # Avoid matching square reward item icons (e.g. 40x40 crystals)
            if area > 500:
                x, y, bw, bh = cv2.boundingRect(c)
                if bh > 0 and (bw / bh) >= 1.5:
                    cx, cy = x + bw // 2, y + bh // 2
                    rx, ry = cx / w, cy / h
                    if rx > 0.70 and ry > 0.80:
                        return (cx, cy, (rx, ry))
        return None

    @classmethod
    def _find_next_chapter_entry(cls, img_bgr: np.ndarray, ocr_targets: Optional[List[Any]] = None) -> Optional[Tuple[int, int, Tuple[float, float], str]]:
        """
        Locate next chapter entrance when current chapter stages are all completed:
        1. Feature template match for next chapter arrow [>] at right edge (rx: 0.88~0.99, ry: 0.40~0.60)
        2. OCR check on right chapter timeline card (e.g. '02', '03', or chapter title)
        3. OCR check on top navigation bar for next chapter (e.g. '第2章', '第3章'...) at rx: 0.52~0.70, ry < 0.08
        """
        if img_bgr is None or img_bgr.size == 0:
            return None
        h, w = img_bgr.shape[:2]
        scale = h / 576.0

        # 1. Feature template match for right chevron [>]
        tpl_arrow = cls._get_arrow_template()
        if tpl_arrow is not None:
            roi_arrow = img_bgr[int(0.40 * h):int(0.60 * h), int(0.88 * w):int(0.99 * w)]
            if roi_arrow.size > 0:
                for s in [0.90, 1.0, 1.10]:
                    ts = cv2.resize(tpl_arrow, (0, 0), fx=scale * s, fy=scale * s)
                    if roi_arrow.shape[0] >= ts.shape[0] and roi_arrow.shape[1] >= ts.shape[1]:
                        res = cv2.matchTemplate(roi_arrow, ts, cv2.TM_CCOEFF_NORMED)
                        _, max_v, _, max_l = cv2.minMaxLoc(res)
                        if max_v >= 0.75:
                            cx = int(0.88 * w + max_l[0] + ts.shape[1] // 2)
                            cy = int(0.40 * h + max_l[1] + ts.shape[0] // 2)
                            return (cx, cy, (cx / w, cy / h), f"右侧章节大箭头 [>] (置信度={max_v:.2f})")

        # Convert OCR targets to uniform format
        targets = []
        if ocr_targets:
            for t in ocr_targets:
                if hasattr(t, 'text'):
                    targets.append((t.text.strip(), t.center, t.center_rel))
                elif isinstance(t, dict):
                    targets.append((t.get('text', '').strip(), t.get('center_client', (0, 0)), t.get('center_rel', (0.0, 0.0))))

        # 2. OCR check on right chapter card (02, 03, 04... or Chapter Title)
        for text, center, (rx, ry) in targets:
            if 0.76 <= rx <= 0.98 and 0.38 <= ry <= 0.62:
                if re.match(r'^0[2-9]$|^1[0-9]$', text):
                    return (center[0], center[1], (rx, ry), f"右侧章节标号 [{text}]")
                if any(w in text for w in ["封印", "禁忌", "進化", "进化", "催化", "催化劑", "章", "節"]):
                    return (center[0], center[1], (rx, ry), f"右侧章节标题 [{text}]")

        # 3. Top navigation next chapter (rx: 0.52 ~ 0.70, ry < 0.08)
        for text, center, (rx, ry) in targets:
            if 0.52 <= rx <= 0.70 and ry < 0.08:
                if re.match(r'第[2-9一二三四五六七八九十]+章', text) or ("章" in text and any(d in text for d in "23456789")):
                    return (center[0], center[1], (rx, ry), f"顶部导航下一章 [{text}]")

        return None

    def _find_story_dialogue_choices(self, raw_img: np.ndarray, ocr_targets: Optional[List[Any]] = None) -> List[Any]:
        """
        Locate floating choice banners in the center of the screen during main story dialogues.
        Geometry:
        - Horizontally centered: 0.30 <= rx <= 0.70
        - Vertically upper-middle: 0.25 <= ry <= 0.68
        Per user instruction: "主线出现选项的时候，其实应该是随便点一个的"
        """
        if ocr_targets is None or len(ocr_targets) == 0:
            if hasattr(self.ctx, 'vision') and raw_img is not None:
                ocr_targets = self.ctx.vision.locate_all_texts(raw_img, min_score=0.4)
            else:
                return []

        combat_noise_kws = {
            "WEAK", "BREAK", "CRIT", "MISS", "BLOCK", "IMMUNE",
            "AUTO", "CTRL", "ENTER", "ESC", "SPACE", "AP", "EP", "HP", "LV", "TURN",
        }
        choices = []
        for t in ocr_targets:
            rx, ry = t.center_rel
            txt = (getattr(t, "text", "") or "").strip()
            if len(txt) < 2:
                continue
            if re.fullmatch(r"[\d,.\+\-%/\s]+", txt):
                continue
            if txt.upper() in combat_noise_kws:
                continue
            # Exclude stage badges and chapter titles
            if any(k in txt for k in ["#0", "#1", "#2", "第", "章", "節", "關", "关"]):
                continue
            # Exclude top bar (ry < 0.22) and bottom subtitles (ry > 0.70)
            if 0.30 <= rx <= 0.70 and 0.25 <= ry <= 0.68:
                choices.append(t)

        choices.sort(key=lambda c: c.center_rel[1])
        return choices

    def _execute_battle_turn(self, raw_img: np.ndarray, text_corpus: str) -> bool:
        """
        Execute an automated battle turn according to user rules:
        1. Left Character Skills:
           - Check 1, 2, 3 hero slots on the left (rx: 0.10, ry: 0.725 / 0.815 / 0.905).
           - Detect golden glowing border (HSV gold > 150).
           - Sequentially trigger: 1号位 -> 2号位 -> 3号位.
        2. Hand Card Drag Play:
           - Hand cards MUST be dragged upwards to the battlefield (drag from rx, 0.84 to rx, 0.42).
           - Cost rule: Total 3 AP spent per turn.
           - 0-cost cards must be played completely first!
           - Priority: 0-cost (200) > ATTACK [攻擊] (100) > SKILL [技能] (60) > ENHANCE [強化] (30, max 1 per turn).
        3. Turn End:
           - When cards are played to 0 AP / exhausted, click the bottom-right Turn End button (✓ at rx: 0.89, ry: 0.86).
        """
        h, w = raw_img.shape[:2]

        # 1. Left Character Skills Rotation
        hero_slots = [
            (1, 0.100, 0.725, 0.68, 0.77),
            (2, 0.100, 0.815, 0.77, 0.86),
            (3, 0.100, 0.905, 0.86, 0.95),
        ]
        lit_heroes = []
        for slot_num, cx_rel, cy_rel, ry1, ry2 in hero_slots:
            crop = raw_img[int(ry1 * h):int(ry2 * h), int(0.05 * w):int(0.14 * w)]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([12, 100, 150]), np.array([32, 255, 255]))
            if np.count_nonzero(mask) > 150:
                lit_heroes.append((slot_num, cx_rel, cy_rel))

        # Check sequential rotation
        if lit_heroes:
            for offset in range(3):
                cand_slot = (self.hero_rot_idx + offset) % 3 + 1
                match = next((m for m in lit_heroes if m[0] == cand_slot), None)
                if match:
                    slot_num, cx_rel, cy_rel = match
                    logger.info(f"【战斗技能】触发 {slot_num} 号位角色技能/绝招 (按 1->2->3 轮转)...")
                    self.ctx.input.click_rel(cx_rel, cy_rel, delay_after=0.4)
                    self.hero_rot_idx = slot_num % 3
                    break

        # 2. Hand Card Layout & Identification
        crop_hand = raw_img[int(0.70 * h):int(0.96 * h), int(0.18 * w):int(0.82 * w)]
        hand_ocr = self.ctx.vision.locate_all_texts(crop_hand, min_score=0.4)

        # Detect hand count (e.g. '05/10', '07/10')
        hand_count = 5
        for t in hand_ocr:
            m = re.search(r'0([3-9])/10', t.text)
            if m:
                hand_count = int(m.group(1))
                break

        # Calculate horizontal positions of hand cards
        card_positions = []
        for i in range(hand_count):
            rx = 0.23 + i * (0.76 - 0.23) / max(1, hand_count - 1)
            card_positions.append({
                'index': i + 1,
                'rx': rx,
                'type': 'SKILL',
                'priority': 50,
                'cost': 1,
                'title': ''
            })

        # Match OCR items to cards
        for t in hand_ocr:
            text = t.text
            cx_abs = (int(0.18 * w) + t.center[0]) / w
            closest = min(card_positions, key=lambda c: abs(c['rx'] - cx_abs))

            # Check 0-cost
            if "0" in text and ("0/" not in text) and ("05" not in text) and ("07" not in text):
                closest['cost'] = 0
                closest['priority'] = 200

            if any(k in text for k in ['攻擊', '攻击', '子彈', '子弹', '破碎', '閃光', '闪光']):
                closest['type'] = 'ATTACK'
                if closest['priority'] < 100:
                    closest['priority'] = 100
                closest['title'] = text
            elif any(k in text for k in ['强化', '強化', '回聲', '回声', '成對', '成对']):
                closest['type'] = 'ENHANCE'
                if closest['priority'] < 100:
                    closest['priority'] = 30
                closest['title'] = text
            elif any(k in text for k in ['技能', '命運', '命运', '鬥志', '斗志', '永凍', '永冻', '凝聚']):
                if closest['priority'] < 100:
                    closest['priority'] = 60
                closest['title'] = text

        # Sort cards by priority: 0-cost (200) > ATTACK (100) > SKILL (60) > ENHANCE (30)
        sorted_cards = sorted(card_positions, key=lambda c: c['priority'], reverse=True)

        # Plan play queue: All 0-cost cards, max 1 Enhance card, up to 4 cards total (spending 3 AP to 0)
        play_queue = []
        used_enhance = False
        for c in sorted_cards:
            if c['type'] == 'ENHANCE':
                if used_enhance:
                    continue
                used_enhance = True
            play_queue.append(c)
            if len(play_queue) >= 4:
                break

        # 3. Execute Upward Drag for each card
        for c in play_queue:
            rx = c['rx']
            c_desc = f"#{c['index']} [{c['type']}:{c['title'] or '手牌'}] (费用={c['cost']})"
            logger.info(f"【自动出牌】长按并上滑打出 {c_desc} (rx: {rx:.3f} -> 战场中轴)...")
            self.ctx.input.drag_rel(rx, 0.84, rx, 0.42, steps=15, duration=0.25)
            time.sleep(0.5)

        # 4. End Turn: Click the bottom-right turn end button (✓ at rx: 0.89, ry: 0.86)
        logger.info("【回合结束】本轮手牌出牌完毕 (费用清零)，点击右下角【回合结束 ✓】(rx: 0.89, ry: 0.86)...")
        self.ctx.input.click_area_rel(0.87, 0.83, 0.91, 0.89, delay_after=1.5)
        return True

    def handle_stage_map(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """Handle outer chapter/stage map navigation, drawer, and team prep."""
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
            if raw_img is None:
                return False

        h, w = raw_img.shape[:2]
        text_corpus = " ".join(state.raw_texts)

        # 加载/连接过渡防连点（如 B09 配置队伍点击【進入】后的「連接中......」全屏遮罩）
        if any(k in text_corpus for k in ("連接中", "连接中", "載入中", "载入中", "連線中", "连线中")):
            logger.info("【外层选关】检测到「連接中/載入中」过渡遮罩 -> 静默等待加载完成...")
            time.sleep(0.8)
            return True

        # 1. Check [進入] / [觀看故事] Buttons: Full-Screen Stage, Side Drawer, OR Team Prep (配置隊伍)
        # Find 【進入】 button.
        # ⚠️ 真机踩坑：抽屉里有正文 `和阿黛海特一起進入夢中的世界` 含「進入」，
        # 旧写法 `locate_text("進入")` 会命中**正文行**（rx .742 / ry .335），
        # 位置校验 ry>0.75 失败 -> 跳过本分支 -> 反复点节点 -> 抽屉反复打开，**永远进不去**。
        # 现在：① 只在"按钮该在的区域"里做模糊匹配（文字+位置校验）
        #       ② 若 OCR 没读到，用**形状兜底**：右下角那条紫色/橙色宽按钮（实测质心 (2357,1338) 就是【進入】）
        target_list = list(getattr(state, "targets", None) or [])
        BTN_REGION = (0.55, 0.80, 1.00, 1.00)
        enter_btn = None
        if target_list:
            for kw in ("進入", "进入", "觀看故事", "观看故事"):
                enter_btn = self.ctx.vision.pick_text(target_list, kw, min_score=0.4, region=BTN_REGION)
                if enter_btn is not None:
                    break
        enter_pos = None
        if enter_btn is not None and enter_btn.center_rel[0] > 0.65 and enter_btn.center_rel[1] > 0.75:
            enter_pos = (enter_btn.center_rel[0], enter_btn.center_rel[1], f"OCR『{enter_btn.text}』")
        elif "撤退" not in text_corpus:
            from ..core.features import find_button as _find_button
            btn = _find_button(raw_img, region=(0.55, 0.84, 1.00, 0.99),
                               colors=("purple", "orange"), min_pixels=4000)
            if btn is not None:
                enter_pos = (btn['cx'] / w, btn['cy'] / h, f"形状/右下宽按钮({btn['color']})")
        if enter_pos is not None:
            rx, ry, how = enter_pos
            if any(w2 in text_corpus for w2 in ["配置", "隊伍", "队伍", "无法配置", "無法配置"]):
                logger.info(f"【配置隊伍】预设配队就绪，点击右下角【進入】(坐标: {rx:.3f}, {ry:.3f}｜{how})...")
                self.ctx.input.click_area_rel(rx - 0.02, ry - 0.02, rx + 0.02, ry + 0.02,
                                              delay_after=2.0, label="【配置隊伍】進入")
            else:
                logger.info(f"【关卡详情】关卡就绪（抽屉节点），点击右下角【進入】(坐标: {rx:.3f}, {ry:.3f}｜{how})...")
                self.ctx.input.click_area_rel(rx - 0.02, ry - 0.02, rx + 0.02, ry + 0.02,
                                              delay_after=2.0, label="【关卡详情】進入")
            return True

        # Check if an already-cleared stage drawer was opened by mistake
        is_cleared_drawer = any(w in text_corpus for w in ["重新觀看", "重新观看", "重新挑戰", "重新挑战", "再次觀看", "再次观看"])
        if is_cleared_drawer:
            logger.warning("【关卡抽屉】检测到已通关关卡详情（显示【重新觀看/重新挑戰】而非【進入】），判定为误触！")
            self.ctx.input.click_area_rel(0.950, 0.070, 0.980, 0.105, delay_after=0.5, label="【已通关抽屉】点击[X]")
            self.ctx.input.click_rel(0.25, 0.50, delay_after=0.5, label="【已通关抽屉】点击空白关闭")
            if getattr(self, "_next_chap_blocked", False):
                logger.info("【关卡抽屉】回扫模式 -> 关闭抽屉并向右拖动地图继续向左寻找未通关 B 任务...")
                self.ctx.input.drag_rel(0.22, 0.50, 0.82, 0.50, steps=24, duration=0.42)
            else:
                logger.info("【关卡抽屉】点击右上角 [X] 关闭抽屉并向左拖动地图以展现右侧未通关节点...")
                self.ctx.input.drag_rel(0.80, 0.50, 0.25, 0.50, steps=25, duration=0.45)
            time.sleep(0.8)
            self.map_swipe_count = getattr(self, "map_swipe_count", 0) + 1
            return True

        # Find active stage button
        # 用不去重的完整 targets（elements 按 text 去重，重名关卡名会丢）
        ocr_targets = list(getattr(state, "targets", None) or [])
        if not ocr_targets:
            ocr_targets = list(state.elements.values()) if state.elements else self.ctx.vision.locate_all_texts(raw_img)
        active_node = StageMapDetector.find_active_stage_button(raw_img, ocr_targets=ocr_targets)
        if active_node:
            self.map_swipe_count = 0
            cx, cy, (rx, ry) = active_node
            if rx < 0.06:
                logger.info(f"【外层选关】可推进关卡被裁剪在左侧边缘 (rx={rx:.3f}, ry={ry:.3f}) -> 向右拖动地图拉回视野...")
                self.ctx.input.drag_rel(0.28, 0.50, 0.75, 0.50, steps=20, duration=0.35)
                time.sleep(0.8)
                return True
            if rx > 0.94:
                logger.info(f"【外层选关】可推进关卡被裁剪在右侧边缘 (rx={rx:.3f}, ry={ry:.3f}) -> 向左拖动地图拉回视野...")
                self.ctx.input.drag_rel(0.75, 0.50, 0.28, 0.50, steps=20, duration=0.35)
                time.sleep(0.8)
                return True
            logger.info(f"【外层选关】锁定可推进新关卡 (坐标: {rx:.3f}, {ry:.3f})，点击展开详情...")
            self.ctx.input.click_client(cx, cy, delay_after=1.5, jitter=8, label="【外层选关】可推进关卡")
            return True

        # Check next chapter entry (跳过限时未开放章节，如「剩餘18天22小時」/ 连续点击2次未切章 -> 回扫本章剩余 B 战斗任务)
        next_chap_locked_toast = bool(re.search(r"剩[餘余]\s*\d+\s*[天日]", text_corpus)) or any(
            k in text_corpus for k in ("尚未開放", "尚未开放", "未開放", "未开放", "小時後開放", "小时后开放")
        )
        if next_chap_locked_toast:
            self._next_chap_blocked = True
            logger.info("【章节切换】检测到下一章限时未开放（剩餘天数提示）-> 改为向左回扫本章未通关战斗任务(B01~B09)...")
        if not getattr(self, "_next_chap_blocked", False):
            next_chap = self._find_next_chapter_entry(raw_img, ocr_targets=ocr_targets)
            if next_chap:
                self._next_chap_tries = getattr(self, "_next_chap_tries", 0) + 1
                if self._next_chap_tries <= 2:
                    cx, cy, (rx, ry), desc = next_chap
                    logger.info(f"【章节切换】当前章节已通关！锁定下一章节入口 ({desc}, 坐标: {rx:.3f}, {ry:.3f})，点击进入下一章 (第 {self._next_chap_tries} 次)...")
                    self.ctx.input.click_client(cx, cy, delay_after=2.5, jitter=6, label="【章节切换】下一章节入口")
                    self.map_swipe_count = 0
                    return True
                self._next_chap_blocked = True
                logger.info("【章节切换】下一章入口连续 2 次点击无变化（疑似未解锁）-> 改为向左回扫本章剩余关卡/战斗任务...")

        # Swipe to reveal subsequent stages (next_chap 已确认锁定时，改为向右拖地图回到左侧扫 B 战斗任务)
        if getattr(self, "_next_chap_blocked", False):
            self.map_swipe_count = getattr(self, "map_swipe_count", 0) + 1
            if self.map_swipe_count <= 6:
                logger.info(f"【外层选关】下一章未解锁，向右拖动地图回扫左侧未通关战斗任务/支线 (第 {self.map_swipe_count}/6 次)...")
                self.ctx.input.drag_rel(0.22, 0.50, 0.82, 0.50, steps=24, duration=0.42)
                time.sleep(1.0)
                return True
            logger.info("【外层选关】已回扫到左侧尽头，重新向右扫视一次确认无遗漏...")
            self._next_chap_blocked = False
            self._next_chap_tries = 0
            self.map_swipe_count = 0
            self.ctx.input.drag_rel(0.80, 0.50, 0.25, 0.50, steps=24, duration=0.42)
            time.sleep(1.0)
            return True

        self.map_swipe_count = getattr(self, "map_swipe_count", 0) + 1
        if self.map_swipe_count <= 4:
            logger.info(f"【外层选关】当前视图未见未通关高亮关卡(均为已通关✓)，向左长按拖动地图展现右侧后续关卡/章节 (第 {self.map_swipe_count} 次)...")
            self.ctx.input.drag_rel(0.80, 0.50, 0.25, 0.50, steps=25, duration=0.45)
            time.sleep(1.0)
            return True
        else:
            logger.info("【外层选关】多次向右滚动仍未发现新关卡，向右拖回起始位置重新定位...")
            self.ctx.input.drag_rel(0.25, 0.50, 0.80, 0.50, steps=20, duration=0.35)
            time.sleep(1.0)
            self.map_swipe_count = 0
            return True

    def _save_run_evidence(self, tag: str, text_corpus: str, raw_img) -> None:
        """P3 遥测：结算/失败点自动存整帧截图 + OCR 文本，事后可精确定位死因。"""
        try:
            import time as _time
            from pathlib import Path as _Path
            ev_dir = _Path(__file__).resolve().parent.parent.parent / "runs" / "failures"
            ev_dir.mkdir(parents=True, exist_ok=True)
            ts = _time.strftime("%Y%m%d-%H%M%S")
            if raw_img is not None and getattr(raw_img, "size", 0):
                cv2.imencode(".png", raw_img)[1].tofile(str(ev_dir / f"{tag}_{ts}.png"))
            (ev_dir / f"{tag}_{ts}.txt").write_text(text_corpus[:4000], encoding="utf-8")
            logger.info(f"【遥测】已保存结算证据 -> runs/failures/{tag}_{ts}.png/.txt")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"【遥测】保存结算证据失败（忽略）: {e}")

    def handle_settlement(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """Handle victory and reward settlement screens."""
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
            if raw_img is None:
                return False

        h, w = raw_img.shape[:2]
        text_corpus = " ".join(state.raw_texts)

        # 加载/连接过渡防连点（如 B09 配置队伍点击【進入】后的「連接中......」全屏遮罩）
        if any(k in text_corpus for k in ("連接中", "连接中", "載入中", "载入中", "連線中", "连线中")):
            logger.info("【外层选关】检测到「連接中/載入中」过渡遮罩 -> 静默等待加载完成...")
            time.sleep(0.8)
            return True if state else ""

        # P3 遥测（主人 2026/12/19）：整局结算/探索结果自动存整帧证据 + 记录胜负，
        # 下次跑完直接看图定位死因（本局 09:58 结算画面没留证据，只能靠日志猜）。
        if any(w in text_corpus for w in ("探索結果", "探索结果", "信號消失", "信号消失",
                                          "存檔資料收集完成", "存档资料收集完成")):
            self._save_run_evidence("settlement", text_corpus, raw_img)
            try:
                from ..core.sample_logger import SAMPLE_LOGGER
                is_defeat = any(w in text_corpus for w in (
                    "信號消失", "信号消失", "戰鬥失敗", "战斗失败", "全滅", "全灭", "崩潰", "崩溃",
                    "失敗", "失败", "信媒消失", "信舰消失", "信能消失"))
                SAMPLE_LOGGER.log("run_end", outcome="defeat" if is_defeat else "victory")
            except Exception:  # noqa: BLE001
                pass

        # 0. 优先检测右下角橙色【ENTER 獲得】按钮（肉鸽战后战利品/结算页最常见）
        crop_orange = raw_img[int(0.85 * h):int(0.96 * h), int(0.75 * w):int(0.98 * w)]
        hsv_o = cv2.cvtColor(crop_orange, cv2.COLOR_BGR2HSV) if crop_orange.size > 0 else None
        has_orange_loot = (np.count_nonzero(cv2.inRange(hsv_o, np.array([8, 120, 120]), np.array([25, 255, 255]))) >= 2000) if hsv_o is not None else False
        has_loot_kw = any(w in text_corpus for w in [
            "獲得", "获得", "結算", "结算", "未顯現的靈光一閃", "未显现的灵光一闪", "未无現",
            "信用點數", "信用点数", "信用點数", "復製卡牌", "複製卡牌", "戰鬥結束", "战斗结束",
        ])

        if has_orange_loot or (has_loot_kw and ("ENTER" in text_corpus or "F1" in text_corpus)):
            logger.info("【关卡结算】检测到战后战利品【ENTER 獲得】画面 -> 键盘优先按 ENTER 极速领取并推进...")
            self.ctx.input.tap_action("confirm", delay_after=0.6, label="【战后结算】ENTER獲得")
            self.ctx.input.click_area_rel(0.84, 0.88, 0.94, 0.95, delay_after=0.8, label="【战后结算】橙色獲得")
            return True

        purple_btn = self._find_settlement_confirm_button(raw_img)
        if purple_btn:
            cx, cy, (rx, ry) = purple_btn
            logger.info(f"【关卡结算】锁定紫色【確認】按钮 (坐标: {rx:.3f}, {ry:.3f})，"
                        f"键盘优先按 ENTER（官方：確認 = ENTER）...")
            if not self.ctx.input.tap_action("confirm", delay_after=0.8, label="【关卡结算】確認(ENTER)"):
                self.ctx.input.click_client(cx, cy, delay_after=0.8, label="【关卡结算】紫色確認")
            return True

        if self.battle_mgr.check_battle_ended(state, raw_img=raw_img):
            return True

        # 与"点進入"同类的坑：正文里也可能出现「確認/完成/關閉」，
        # 所以必须 **区域限定**（结算按钮在右下 y>0.60）+ 只在已 OCR 结果里挑，不重新 OCR。
        target_list = list(getattr(state, "targets", None) or [])
        confirm_ocr = None
        if target_list:
            confirm_ocr = self.ctx.vision.pick_texts(
                target_list, ("確認", "确认", "確定", "完成", "關閉", "关闭"),
                min_score=0.4, region=(0.55, 0.85, 1.00, 1.00))
        if confirm_ocr and confirm_ocr.center_rel[1] > 0.60:
            logger.info(f"【关卡结算】OCR 锁定确认/完成按钮 [{confirm_ocr.text}]，点击退回外层...")
            self.ctx.input.click_target(confirm_ocr, delay_after=0.8, label="【关卡结算】确认按钮")
            return True

        logger.info("【关卡结算】点击结算确认区域 (rx: 0.83~0.93, ry: 0.88~0.94)...")
        self.ctx.input.click_area_rel(0.83, 0.88, 0.93, 0.94, delay_after=0.8)
        return True

    def handle_dream_mode(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Handle Dream Mode (夢境模式) triggered by characters with Deep Trauma (深層創傷).
        主人 2026/10/11 规则：
        "如果战局失败，再次进入刷0号系统的时候出现中显示深层创伤，有治疗中心的字，就先去治疗，
         治疗记得先选角色，然后点消除记忆，因为战局失败的话，其实我们不保存，因为肯定卡片数量不够，不要了"
        - 界面：中央显示「夢境模式」4张卡牌，左下角为浅绿色药丸按钮【< 治療中心】(rx: 0.088, ry: 0.917)
        - 动作：点击左下角【治療中心】进入治疗室，绝不点击右下角【確認】(进入梦境模式)！
        """
        logger.info("【梦境模式】检测到战斗员处于「深层创伤」，已显示梦境模式 -> 点击左下角【治療中心】进行治疗...")
        # 优先通过 OCR 定位「治療中心」按钮
        targets = getattr(state, "targets", None) or []
        corpus = " ".join(getattr(t, "text", "") or "" for t in targets)
        for t in targets:
            txt = getattr(t, "text", "") or ""
            if any(w in txt for w in ["治療中心", "治疗中心", "治療", "治疗"]):
                rx, ry = getattr(t, "center_rel", (0.088, 0.917))
                if ry >= 0.80 and rx <= 0.30:
                    logger.info(f"【梦境模式】OCR 定位到【治療中心】按钮 (坐标: {rx:.3f}, {ry:.3f})，点击进入...")
                    self.ctx.input.click_rel(rx, ry, delay_after=1.5, label="【梦境模式】点击治療中心")
                    return True

        # 若无治療中心（例如「透過按鍵可啟用夢境模式 / 一週內不再顯示 / 確認」弹窗），点击右下角【確認】
        if any(
            w in corpus for w in [
                "一週內不再顯示", "一周内不再显示", "不再顯示", "不再显示", "不再示", "不再无示",
                "遇内", "调内", "透過", "透遏", "啟用夢境模式", "启用梦境模式",
                "存檔資料價值", "存檔资料價值", "崩潰加", "崩溃加",
            ]
        ) and not any(w in corpus for w in ["治療中心", "治疗中心"]):
            logger.info("【梦境模式】检测到常规梦境模式确认弹窗（无深层创伤治疗入口），勾选不再显示并点击右下角【確認】...")
            self.ctx.input.click_rel(0.650, 0.876, delay_after=0.35, label="【梦境模式】勾选一周内不再显示")
            self.ctx.input.click_area_rel(0.80, 0.84, 0.96, 0.92, delay_after=1.2, label="【梦境模式】確認")
            self.ctx.input.tap_action("confirm", delay_after=0.8, label="【梦境模式】ENTER確認")
            return True

        # 视觉/固定坐标兜底：左下角浅绿色胶囊框 (0.088, 0.917)
        self.ctx.input.click_area_rel(0.05, 0.89, 0.16, 0.94, delay_after=1.5, label="【梦境模式】点击治療中心")
        return True

    def handle_treatment_center(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Handle Treatment Center (治療中心) memory wipe routine.
        主人 2026/10/11 规则：
        "先选角色，然后点消除记忆，因为战局失败的话，其实我们不保存，因为肯定卡片数量不够，不要了"
        - 步骤：
          1. 若出现确认弹窗（"確定" / "確認" / "是否消除記憶"），按 ENTER 确认。
          2. 使用紫光创伤徽章检测当前界面上处于深层创伤的角色（区域: ry 0.44~0.53, rx 0.25~0.85）。
          3. 若检测到受创角色徽章：
             - 点击该徽章上方的角色舱体选中角色 (rx: badge_rx + 0.08, ry: 0.360)。
             - 等待 0.4s。
             - 点击底部【消除記憶】按钮 (rx: 0.550, ry: 0.925)。
             - 等待 0.5s。
             - 按 ENTER (或点击確認) 完成二次确认。
          4. 若未检测到任何受创角色徽章（所有角色记忆均已消除完毕）：
             - 点击左上角【<】返回按钮 (0.040, 0.045) 或按 ESC 退出治疗中心，返回配队/外层界面！
        """
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
            if raw_img is None:
                return False

        h, w = raw_img.shape[:2]
        text_corpus = " ".join(state.raw_texts)

        # 加载/连接过渡防连点（如 B09 配置队伍点击【進入】后的「連接中......」全屏遮罩）
        if any(k in text_corpus for k in ("連接中", "连接中", "載入中", "载入中", "連線中", "连线中")):
            logger.info("【外层选关】检测到「連接中/載入中」过渡遮罩 -> 静默等待加载完成...")
            time.sleep(0.8)
            return True if state else ""

        # 1. 优先检测与处理「消除記憶」二次确认弹窗（真机截图 media_1791714616227_d1e35cca.png）
        # 弹窗特征：文案含「損壞資料」「消滅」「已消滅的損壞資料將無法復原」「即將消滅的損壞資料」「以解除深層創傷」或
        # 弹窗包含「取消」与 橙色「[⦿] 消除記憶 30,000」(rx: 0.66, ry: 0.70)。
        targets = getattr(state, "targets", None) or []
        is_confirm_modal = any(k in text_corpus for k in [
            "損壞資料", "损坏资料", "即將消滅", "即将消灭", "無法復原", "无法复原",
            "消除戰鬥員的記憶", "消除战斗员的记忆", "解除深層創傷", "解除深层创伤",
            "是否消除", "確定消除", "确认消除", "消滅", "消灭"
        ]) or (
            "取消" in text_corpus and any("消除" in getattr(t, "text", "") and 0.65 <= getattr(t, "center_rel", (0, 0))[1] <= 0.76 for t in targets)
        )
        if is_confirm_modal:
            logger.info("【治疗中心】检测到「消除記憶」二次确认弹窗 -> 正在点击右侧橙色【消除記憶】确认按钮...")
            # 优先通过 OCR 定位弹窗中右侧的「消除記憶」或「30,000」按钮 (rx: 0.50~0.85, ry: 0.64~0.76)
            modal_btn_target = next((
                t for t in targets
                if (any(w in (getattr(t, "text", "") or "") for w in ["消除記憶", "消除记忆", "30,000", "30000", "000"])
                    and 0.50 <= getattr(t, "center_rel", (0, 0))[0] <= 0.85
                    and 0.64 <= getattr(t, "center_rel", (0, 0))[1] <= 0.76)
            ), None)
            if modal_btn_target:
                mx, my = modal_btn_target.center_rel
                logger.info(f"【治疗中心】OCR 定位到弹窗橙色确认按钮 (坐标: {mx:.3f}, {my:.3f})，点击确认消除...")
                self.ctx.input.click_rel(mx, my, delay_after=0.8, label="【治疗中心】点击弹窗消除記憶")
            else:
                logger.info("【治疗中心】点击弹窗右侧橙色确认按钮区域 (坐标: 0.660, 0.701)...")
                self.ctx.input.click_rel(0.660, 0.701, delay_after=0.8, label="【治疗中心】点击弹窗消除記憶")

            # 辅以 ENTER 键盘按键（官方快捷键）
            self.ctx.input.tap_action("confirm", delay_after=1.2, label="【治疗中心】ENTER确认消除")
            return True

        # 2. 检测紫色深层创伤徽章（HSV: 125~165, S>=80, V>=80）
        # 2026/12/19 15:05 实锤：徽章实际在 y≈0.53~0.58（患者卡底部），原写死 0.44~0.53 恰好切掉 → 永远判定"无受创角色"。
        # 放宽到 y 0.38~0.64, x 0.15~0.90，并排除顶部/底部 UI 条。
        _by1, _by2 = int(0.38 * h), int(0.64 * h)
        _bx1, _bx2 = int(0.15 * w), int(0.90 * w)
        crop = raw_img[_by1:_by2, _bx1:_bx2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([125, 80, 80]), np.array([165, 255, 255]))
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        badges = []
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 100:
                bw = stats[i, cv2.CC_STAT_WIDTH]
                bh = stats[i, cv2.CC_STAT_HEIGHT]
                # 创伤徽章是紧凑小方块（宽高 < 0.12 画布），排除横贯整行/超大的背景紫光条
                if bw / w > 0.12 or bh / h > 0.14:
                    continue
                cx = _bx1 + centroids[i][0]
                cy = _by1 + centroids[i][1]
                badges.append((cx / w, cy / h, area))

        # 按从左到右排序
        badges.sort(key=lambda b: b[0])

        if badges:
            bx, by, area = badges[0]
            # 2026/12/19 15:05 实锤：徽章在患者卡底部(≈y0.56)，角色头像卡在徽章上方；
            # 原 (bx+0.08, 0.360) 点到了卡片上方空白。改为指向徽章正上方的头像区域。
            pod_rx = min(0.85, max(0.20, bx + 0.02))
            pod_ry = max(0.25, min(0.62, by - 0.10))
            self._therapy_empty_ticks = 0
            # 2026/12/19 15:13 实锤：选中患者后底部会出现「消除記憶 30,000」费用（可点）且卡片变亮；
            # 原逻辑每帧都先点卡片再点消除記憶，把已选中的状态反复重置，永远等不到确认弹窗。
            # 现在：检测底部是否已显示费用数字 → 已选中就直接点消除記憶；未选中才去点卡片。
            _cost_t = next(
                (
                    t for t in (targets or [])
                    if re.search(r"[1-9]\d{0,2},?\d{3}", getattr(t, "text", "") or "")
                    and 0.45 <= getattr(t, "center_rel", (0, 0))[0] <= 0.80
                    and getattr(t, "center_rel", (0, 0))[1] >= 0.90
                ),
                None,
            )
            if _cost_t is not None:
                logger.info(f"【治疗中心】已选中受创角色（费用 {getattr(_cost_t, 'text', '')} 已亮）-> 直接点击底部【消除記憶】...")
                self.ctx.input.click_rel(0.550, 0.925, delay_after=0.9, label="【治疗中心】点击消除記憶")
                return True
            logger.info(f"【治疗中心】检测到 {len(badges)} 位待治疗角色，选中第 1 位受创角色 (坐标: {pod_rx:.3f}, {pod_ry:.3f})...")
            self.ctx.input.click_rel(pod_rx, pod_ry, delay_after=0.5, label="【治疗中心】选中受创角色")
            return True

        # 3. 如果没有检测到任何受创角色徽章：
        # 先确认画面是否确实仍处于治疗中心界面（有标题「治療中心」/「治療」或底部「消除記憶」/「諮商」）
        clean_corpus = " ".join(
            t for t in (text_corpus or "").split(" ")
            if "路由" not in t and not (t.startswith("【") and ("分" in t or "%" in t or "％" in t))
        )
        is_in_treatment = (
            any(w in clean_corpus for w in ["治療中心", "治疗中心", "治療", "治疗"])
            or any(w in clean_corpus for w in ["消除記憶", "消除记忆", "諮商", "咨询"])
        )
        if not is_in_treatment:
            logger.info("【治疗中心】当前画面已不处于治疗中心界面，跳过退出动作。")
            return False

        # 2026/12/19 14:55 实锤死循环：刚点进治疗中心的第一帧画面尚未加载完（徽章还没渲染出来），
        # 原逻辑立刻判定"未检测到受创角色"退出 → 回到崩溃画面 → 又被点进治疗中心 → 无限循环 20 次。
        # 修复：连续多帧（且隔 0.8s 重截）都检测不到徽章才判定真空，否则等待/重试。
        self._therapy_empty_ticks = getattr(self, "_therapy_empty_ticks", 0) + 1
        if self._therapy_empty_ticks < 4:
            logger.info(f"【治疗中心】未检测到受创角色徽章（第 {self._therapy_empty_ticks}/4 帧，可能画面仍在加载）-> 等待后重试...")
            time.sleep(0.8)
            return True
        self._therapy_empty_ticks = 0
        logger.info("【治疗中心】连续 4 帧未检测到受创角色，确认记忆已消除完毕 -> 点击左上角【<】退出治疗中心...")
        self.ctx.input.click_area_rel(0.02, 0.02, 0.06, 0.07, delay_after=1.2, label="【治疗中心】退出返回")
        return True

    def handle_cutscene_dialog(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """Handle cutscenes, story dialogue choices, and skip buttons."""
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
            if raw_img is None:
                return False

        text_corpus = " ".join(getattr(state, "raw_texts", None) or [])
        auto_skip = bool((self.config.get("main_story", {}) or {}).get("auto_skip_dialog", True))

        # 0. 若已在「確定要跳過當前對話嗎？」弹窗 -> 先按 CTRL 勾选下次不再提示，再按 ENTER 极速确认跳过！
        if any(w in text_corpus for w in ("跳過當前", "跳过当前", "跳過当前", "跳過這個故事", "跳过这个故事", "確定要跳過", "确定要跳過", "确定要跳过")):
            if any(w in text_corpus for w in ("下次登入前", "不再顯示", "不再显示", "不再示")):
                self.ctx.input.tap_action("toggle_speed", delay_after=0.25, label="【剧情跳过】CTRL勾选不再提示")
            logger.info("【剧情跳过】检测到跳过确认弹窗 -> 按 ENTER 极速跳过整段剧情...")
            self.ctx.input.tap_action("confirm", delay_after=1.0, label="【剧情跳过】ENTER确认跳过")
            return True

        # 0.5 若误开了剧情右上角菜单栏（End + ESC）-> 先按 ESC 关闭菜单
        if "End" in text_corpus and "ESC" in text_corpus and "SPACE" in text_corpus:
            logger.info("【剧情菜单】检测到剧情右上角菜单栏展开 -> 按 ESC 关闭...")
            self.ctx.input.tap_action("cancel", delay_after=0.4, label="【剧情】关闭菜单(ESC)")
            return True

        icon_count, has_skip, has_mid, has_menu, is_mid_active = self.inspect_top_right_icons(raw_img)

        # 1. Permanent Fast-Forward (⏩) —— 带 15s 冷却，绝不能因为 16:10 图标偏移每帧反复按 CTRL 把倍速来回开关！
        now_ts = time.time()
        if (
            has_mid
            and not is_mid_active
            and (now_ts - getattr(self, "_last_dialog_ctrl_ts", 0.0)) >= 15.0
            and (now_ts - float(getattr(self.ctx, "_last_speed_2x_ts", 0.0) or 0.0)) >= 8.0
        ):
            self._last_dialog_ctrl_ts = now_ts
            self.ctx._last_speed_2x_ts = now_ts
            logger.info("【剧情加速】右上角 ⏩ 未点亮 -> 按 CTRL 切换倍速（15s 冷却防来回开关）...")
            self.ctx.input.tap_action("toggle_speed", delay_after=0.35, label="【常驻加速】2X(CTRL键)")

        # 2. Skip Button —— 键盘优先：Z = 跳過；
        #    注意：普通可跳过剧情右上角同样有 `▷| Z / R / >> CTRL / ≡ Q`，不能把 `CTRL + R/Q` 当成不可跳过！
        #    改为带 6s 冷却尝试按 Z（若当前有跳过键则一秒整段跳过；若是战中不可跳过过场，冷却期间自动用 SPACE 推进，绝不原地死按 Z）
        z_just_tried = (now_ts - getattr(self, "_last_z_try_ts", 0.0)) < 6.0
        has_top_right_z = any(
            getattr(t, "text", "").strip().upper() == "Z"
            and getattr(t, "center_rel", (0, 0))[0] >= 0.70
            and getattr(t, "center_rel", (0, 0))[1] <= 0.18
            for t in (getattr(state, "targets", None) or [])
        )
        if (has_skip or has_top_right_z or (auto_skip and self.config.get("mode") == "main_story" and "SPACE" in text_corpus)) and not z_just_tried:
            self._last_z_try_ts = now_ts
            logger.info(f"【剧情跳过】尝试极速跳过当前剧情 (has_skip={has_skip}, ocr_z={has_top_right_z}) -> 按 Z 跳过...")
            self.ctx.input.tap_action("skip_cutscene", delay_after=0.6, label="【剧情】跳过(Z键)")
            return True

        # 3. Skip Modal popup check
        skip_modal_words = ["跳过", "跳過", "确定", "確定", "确认", "是否跳過", "是否跳过"]
        modal_btn = next((t for t in state.elements.values() 
                          if any(w in t.text for w in skip_modal_words) and 0.30 < t.center_rel[1] < 0.80), None)
        if modal_btn:
            logger.info(f"【跳过弹窗】锁定确认跳过按钮 [{modal_btn.text}]，点击确认...")
            self.ctx.input.click_target(modal_btn, delay_after=1.0)
            return True

        # 4. Check Dialogue Choices (用户明确要求：出现选项时，随便选一个推进)
        ocr_targets = list(state.elements.values()) if state.elements else self.ctx.vision.locate_all_texts(raw_img)
        story_choices = self._find_story_dialogue_choices(raw_img, ocr_targets=ocr_targets)
        if story_choices:
            chosen = story_choices[0]
            logger.info(f"【剧情选项】检测到居中对白选项 [{chosen.text}]，按指令任选一项推进剧情...")
            self.ctx.input.click_target(chosen, delay_after=1.2)
            return True

        # 5. Advance Dialogue —— 键盘优先：SPACE = 對話（官方快捷键）
        logger.info("【主线剧情】推进剧情台词与演出（按 SPACE）...")
        self.ctx.input.tap_action("advance_dialogue", delay_after=0.5, label="【主线剧情】推进台词(SPACE)")
        return True

    def handle_battle(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """Handle battle execution (Boss detection and round play)."""
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
            if raw_img is None:
                return False

        text_corpus = " ".join(state.raw_texts)
        auto_status = self.battle_mgr.inspect_auto_battle_status(raw_img)
        is_locked = (auto_status == 'LOCKED')

        # 2026/12/19 19:07 实机：Boss 战后「請選擇要複製卡牌的戰鬥員」界面（OCR 残字
        #   `睛摆要複卡牌的国冒`+ENTER）被误判成战斗中 → 无战斗证据静默 10 轮后安全停止。
        #   必须放在「战斗证据护栏」之前（该界面文本不含 HP/回合/手牌等任何战斗证据）。
        if self.battle_mgr.is_copy_card_hero_screen(raw_img, state):
            logger.info("【卡牌复制 -> 选人】战斗中检测到『請選擇要複製卡牌的戰鬥員』界面 -> 选 1 号位并 ENTER 确认...")
            self.ctx.input.tap_card(1, times=1, delay_after=0.45, label="【卡牌复制】选1号位(键1)")
            self.ctx.input.tap_action("confirm", delay_after=1.2, label="【卡牌复制】ENTER确认")
            return True
        # 2026/12/19 20:14 实机：选人确认后弹出「卡牌復製完成」双卡展示弹窗（顶部居中标题+两张卡面
        #   技能/生成3張劍穗/持續1回合/已復製）→ eval_battle 100 分 → 智能出牌盲按 10 轮。
        #   实测 ENTER 一次即关闭回到战后结算奖励界面。
        if self.battle_mgr.is_copy_complete_popup(raw_img, state):
            logger.info("【卡牌複製完成】战斗中检测到双卡面展示弹窗 -> 按 ENTER 关闭推进（绝不出牌）...")
            self.ctx.input.tap_action("confirm", delay_after=1.1, label="【卡牌複製完成】ENTER关闭")
            return True
        # 2026/12/19 21:16 实机：「記憶加工」记忆强化三选一（三张記憶：贪婪 0费 强化 + 底部 ENTER 免費）
        #   被卡面「進行全體攻擊3次時」骗成战斗 100 分 → 盲出牌 10 轮。
        if self.battle_mgr.is_memory_process_screen(raw_img, state):
            logger.info("【記憶加工】战斗中检测到记忆强化三选一 -> 选 1 号位并 ENTER 確認（绝不出牌）...")
            self.ctx.input.tap_card(1, times=1, delay_after=0.4, label="【記憶加工】选1号位(键1)")
            self.ctx.input.tap_action("confirm", delay_after=1.2, label="【記憶加工】ENTER確認")
            return True

        # 0a. 剧情对白演出浮层护栏（主人 2026/12/19，LV110 局实锤）：
        #     战斗中会插入剧情旁白演出（台词遮住手牌/EP，OCR 全读不到），
        #     此时盲按 1~10 出牌与 E 全部无效，会无限空转 -> 按 SPACE 推进剧情。
        #     有手牌/出牌界面证据时绝不误触发（真实战斗屏不会走这里）。
        #     2026/12/19 20:56 实机卡死 10 轮：Boss 战前旁白演出（底部「隊伍挑選水流的邊緣，
        #     小心翼翼地舀取樣本…」+ 右下 SPACE 提示），旧判据的 `\d{1,2}/\d{1,2}` 把顶部
        #     HP 数字 `3042/3042` 里的 `42/30` 当成手牌计数 → has_battle_ui=True → 旁白护栏被跳过
        #     → 一路盲按 1~10 与 E 十轮。修正：HP 条数字（三位以上/带斜杠的 HP 形式）不算战斗 UI，
        #     且明确的 SPACE 推进提示优先于数字证据。
        _has_space_hint = "SPACE" in text_corpus.upper() or any(
            (getattr(t, "text", "") or "").strip().upper() == "SPACE" for t in (state.targets or [])
        )
        # 底部居中的整句旁白（≥8 字、rx 0.25~0.75、ry≥0.84）= 演出标志；排除回合/费用/确认类 UI 文案。
        _narration_line = any(
            0.25 <= getattr(t, "center_rel", (0.5, 0.0))[0] <= 0.75
            and getattr(t, "center_rel", (0.5, 0.0))[1] >= 0.84
            and len(re.sub(r"\s+", "", getattr(t, "text", "") or "")) >= 8
            and not any(k in (getattr(t, "text", "") or "")
                        for k in ("結束回合", "结束回合", "費用", "费用", "AP", "ENTER", "確認", "确认"))
            for t in (state.targets or [])
        )
        has_battle_ui = bool(re.search(r"(?<!\d)\d{1,2}\s*/\s*10(?!\d)", text_corpus)) or any(
            w in text_corpus for w in ("攻擊", "攻击", "技能", "強化", "强化", "片鱗", "片鳞",
                                       "明滅", "明灭", "結束回合", "结束回合", "點數不足", "点数不足")
        )
        # ⚠️ 2026/12/19 21:10 实机反例：真实战斗中选中卡牌后，卡面详情会在底部显示大段描述
        #   （「對隨機敵人造成219%的傷害 生成1張劍穗…」）→ 若 _narration_line 独立成立就会误按
        #   SPACE 并卡住。因此「底部整句旁白」只在**无手牌计数 N/10** 时才作为演出证据；
        #   明确的 SPACE 提示（右下角按键提示）仍然优先。
        if _has_space_hint or (not has_battle_ui and (_narration_line or state.screen == ScreenState.DIALOG)):
            logger.info("【战斗护栏】画面是剧情旁白演出（SPACE 提示 / 底部整句旁白 / 无手牌计数）-> 按 SPACE 推进剧情...")
            self.ctx.input.tap_action("advance_dialogue", delay_after=0.6, label="【战斗】推进剧情(SPACE)")
            return True

        boss_kws = (
            "BOSS", "首领", "首領", "領主", "首脑",
            "審判的使者", "审判的使者", "判的使者",
            "瓦爾特勞特", "瓦爾特劳特", "瓦尔特劳特",
            "被壓迫的僕人", "被压迫的仆人", "維亞迪烏斯", "维亚迪乌斯", "塞拉菲翁", "賽拉菲翁",
        )
        is_boss = (is_locked or any(w in text_corpus for w in boss_kws))

        # 0. Check Epiphany selection during combat
        if state.screen == ScreenState.EPIPHANY_SELECTION or self.battle_mgr.is_epiphany_screen(raw_img, state):
            return self.battle_mgr.handle_epiphany_selection(raw_img, state)

        # 0b. Check if In-Combat Card Discover/Generation Modal is visible
        if self.battle_mgr.is_card_discover_screen(raw_img, state):
            return self.battle_mgr.handle_card_discover_selection(raw_img, state)

        # 0c. Check if In-Combat Attack ENTER Button (⚔ 攻擊 / ENTER) is visible
        # 主人 2026/10/11 规则与真机特征：
        # "有时候进入战斗了已经是激活的R的状态，但是应该要点一下屏幕的，上面有一个攻击按钮，是enter按键，看看把这个适配一下"
        if self.battle_mgr.is_attack_enter_screen(raw_img, state):
            return self.battle_mgr.handle_attack_enter(raw_img, state)

        # BOSS 战策略（`main_story.boss_action`）：
        #   pause —— 不接管，交主人手动（老行为，默认）
        #   auto  —— **接管出牌**（主人 2026/10/6 要求："boss战我希望还是搞一下自动，因为现在我们有打牌了"）
        #            BOSS 战游戏会**锁掉原生 AUTO**，所以只能用我们自己的编号键出牌逻辑。
        if is_boss and self.boss_action == "pause":
            logger.warning("=" * 55)
            logger.warning("【BOSS战】检测到当前为首领战 (AUTO带锁/首领特征)！")
            logger.warning("【BOSS战】脚本不接管打牌与技能，全权交由主人手动操作！"
                           "（想让它自动打就把 config.json 的 boss_action 改成 \"auto\"）")
            logger.warning("=" * 55)
            time.sleep(3.0)
            return True

        # BOSS 战参谋长模式 (`boss_action == "advisor"`)：不触碰鼠标/键盘/原生AUTO，仅实时刷新屏幕战术浮窗建议
        if is_boss and self.boss_action == "advisor":
            self.battle_mgr.advise_round(state, raw_img=raw_img, native_auto_active=(auto_status == 'ACTIVE'))
            time.sleep(1.0)
            return True

        # 智能出牌（config main_story.battle_action == "smart"）：
        # 2026/12/25 提速优化（主人确认）：低于 smart_min_level（默认 110）且原生 AUTO 未被锁时，
        # 直接走游戏原生 AUTO 托管观战（零出牌 OCR，战斗提速 3~5x）；
        # 达到 >= smart_min_level 或 AUTO 带锁（Boss/特殊战斗）才由脚本按战术序列接管出牌。
        _eff_lv = int(getattr(self, "current_chaos_level", 0) or 0)
        _below_smart_min = (self.smart_min_level > 0 and 0 < _eff_lv < self.smart_min_level)
        use_smart = (
            self.battle_action == "smart"
            and (not is_boss or self.boss_action == "auto")
            and (is_locked or not _below_smart_min)
        )
        if use_smart:
            # 战斗证据护栏（2026/12/19 13:47 实锤）：戰鬥員列表被误判成战斗后，
            # 智能出牌把角色名当手牌盲按 82 轮。没有战斗证据就绝不出牌。
            _roster_hit = any(k in text_corpus for k in ("戰鬥員列表", "战斗员列表", "戟闺眞列表", "戟闺真列表")) or (
                "列表" in text_corpus and any(k in text_corpus for k in ("等級", "等级", "培育", "同步", "全部"))
            )
            if _roster_hit:
                logger.warning("【战斗护栏】检测到戰鬥員列表界面（非战斗误路由）-> 拒绝出牌，按 ESC 返回...")
                self.ctx.input.tap_action("cancel", delay_after=1.2, label="【战斗员列表】返回(ESC)")
                return True
            _has_hand_hud = bool(re.search(r"(?<!\d)\d{1,2}\s*/\s*10(?!\d)", text_corpus))
            _has_hp_and_hud = bool(re.search(r"\b\d{3,5}\s*/\s*\d{3,5}\b", text_corpus)) and any(
                h in text_corpus.upper() for h in ("EP", "F1", "F2", "F3", "CTRL")
            )
            _battle_evidence = _has_hand_hud or _has_hp_and_hud or (
                "SPACE" not in text_corpus.upper()
                and any(k in text_corpus for k in (
                    "回合", "結束", "结束", "手牌", "費用", "费用", "點數", "点数",
                    "攻擊", "攻击", "技能", "強化", "强化", "EP", "連鎖", "连锁", "自動", "自动",
                    "片鱗", "片鳞", "明滅", "明灭", "水護盾", "水护盾", "盛放", "泛濫", "泛滥",
                    "綻放", "绽放", "傷口", "伤口", "凱爾肯", "劍穗", "剑穗",
                ))
            )
            if not _battle_evidence:
                _no_ev = int(getattr(self, "_no_ev_streak", 0)) + 1
                self._no_ev_streak = _no_ev
                logger.warning(f"【战斗护栏】画面缺少战斗证据（无 HP/手牌计数/回合文本，连续 {_no_ev} 帧）-> 拒绝出牌，等待下一帧...")
                if _no_ev == 3 and raw_img is not None and raw_img.size > 0:
                    try:
                        import os as _os
                        _out = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "fixtures_auto", "_last_battle_no_ev.png")
                        cv2.imencode(".png", raw_img)[1].tofile(_out)
                    except Exception:  # noqa: BLE001
                        pass
                if _no_ev >= 5:
                    self._no_ev_streak = 0
                    logger.warning("【战斗护栏】连续 5 帧无战斗证据 -> 交回外层安全/卡死守卫处理，避免死等...")
                    return False
                time.sleep(0.6)
                return True
            self._no_ev_streak = 0
            # 2026/12/19 P0：结束回合确认框优先处理（上一帧按 E 后弹出，下一帧可能晚于 0.5s 才渲染出来）
            if self.battle_mgr.is_end_turn_confirm(raw_img, state):
                logger.info("【回合结束】检测到『是否要在不使用它們的情況下結束這回合？』确认框 -> 按 ENTER 确认结束回合...")
                self.ctx.input.tap_action("confirm", delay_after=1.2, label="【战斗】ENTER确认结束回合")
                return True
            # 2026/12/19 18:15 实机卡死：灵光强化卡单卡展示弹窗（顶部「靈光一罔」+「技能」「持1回合」描述，
            # 线上 OCR 读不到底部关闭提示）曾被当战斗 → 盲按 1~10/E 20 轮全被弹窗吃掉。这里先按 ENTER 关闭。
            if self.battle_mgr.is_epiphany_reveal_popup(raw_img, state):
                logger.info("【灵光展示】战斗中检测到强化卡单卡展示弹窗（无手牌计数/HP）-> 按 ENTER 关闭推进...")
                self.ctx.input.tap_action("confirm", delay_after=1.1, label="【灵光展示】ENTER关闭")
                return True
            # 2026/12/19 18:48 实机卡死 17+ 轮：装备详情弹窗（第二手段/天使之環 + 攻擎力/防力 + ENTER 返回）
            # 被描述文字骗成战斗 → 每 10 秒空按 10 张牌+E。误进战斗处理也先按 ENTER 返回。
            if self.battle_mgr.is_equip_detail_popup(raw_img, state):
                # 2026/12/19 20:30 探针纠正：这是战后战利品「請選擇裝備。」领取页，ESC=返回会与结算页
                #   形成无限 ping-pong。正确动作：点右下【確認】领取并推进。
                logger.info("【装备领取】战斗中检测到战利品『請選擇裝備。』领取页 -> 点击【確認】推进（绝不ESC/不出牌）...")
                self.ctx.input.click_rel(0.845, 0.954, delay_after=1.3, label="【装备领取】点击確認")
                return True
            if auto_status == 'ACTIVE':
                tries = getattr(self, "_smart_auto_off_tries", 0)
                if tries < 2:
                    self._smart_auto_off_tries = tries + 1
                    logger.info("【战斗托管】智能出牌模式 -> 先关闭原生【自动战斗】(R键)，由脚本接管出牌...")
                    self.ctx.input.tap_action("auto_battle", delay_after=0.8, label="【战斗】关闭AUTO(R键)")
                    return True
                logger.warning("【战斗托管】原生AUTO关闭未生效 -> 仍按智能出牌接管...")
            self._smart_auto_off_tries = 0
            return self.battle_mgr.play_round(state, raw_img=raw_img, allow_enhance=True, force_manual=True)

        # 普通战斗：如果原生 AUTO 已经开启，直接观战！
        if auto_status == 'ACTIVE' and not is_boss:
            logger.info("【战斗托管】原生【自动战斗】运行中 (金色高亮)，脚本处于观战状态...")
            time.sleep(0.55)
            return True

        # 普通战斗：若原生 AUTO 未开启，依次尝试 点击 / 按 R 激活，绝不手动出牌
        if auto_status == 'INACTIVE' and not is_boss:
            logger.info("【战斗状态】检测到右上角 AUTO 图标未激活，正在激活原生【自动战斗】...")
            # 1. 优先点击右上角 AUTO 按钮 (rx: 0.879, ry: 0.052)
            self.ctx.input.click_rel(0.879, 0.052, delay_after=0.6, label="【战斗】激活AUTO(点击)")
            recheck_img = self.ctx.capture.capture()
            if recheck_img is not None and self.battle_mgr.inspect_auto_battle_status(recheck_img) == 'ACTIVE':
                logger.info("【战斗托管】成功激活原生【自动战斗】！由游戏原生托管出牌，脚本进入观战状态...")
                time.sleep(1.5)
                return True

            # 2. 若点击后仍未高亮，尝试快捷键 R
            self.ctx.input.tap_action("auto_battle", delay_after=0.6, label="【战斗】激活AUTO(R键)")
            recheck_img = self.ctx.capture.capture()
            if recheck_img is not None and self.battle_mgr.inspect_auto_battle_status(recheck_img) == 'ACTIVE':
                logger.info("【战斗托管】成功激活原生【自动战斗】(R键)！由游戏原生托管出牌，脚本进入观战状态...")
                time.sleep(1.5)
                return True

            # 3. 游戏刚入场可能有出牌/开场动画导致点击暂未生效，耐心等待并进入下一轮重试，绝不能擅自出牌！
            logger.info("【战斗托管】原生【自动战斗】正在启动中 (等待开场动画就绪)...")
            time.sleep(1.0)
            return True

        # 首领战 (BOSS / LOCKED)：仅在确认是 BOSS 战且配置允许时接管出牌
        if is_boss:
            if self.boss_action == "auto":
                # 110级/高难 BOSS 战允许打出達莉亞/羅斯薇瑟关键强化 Buff 卡（如綻放蓄勢/凝聚/凱爾肯）
                allow_enh = True
                logger.info(f"【BOSS战】首领战 -> 按 boss_action=auto **接管出牌** (allow_enhance={allow_enh})...")
                return self.battle_mgr.play_round(state, raw_img=raw_img, allow_enhance=allow_enh)
            else:
                logger.warning("【BOSS战】检测到当前为首领战且 boss_action!=auto，脚本等待玩家手动操作...")
                time.sleep(2.0)
                return True

        # 兜底：非 boss 战一律不手动出牌，保持观战重试
        logger.info("【战斗托管】等待战斗自动推进中...")
        time.sleep(1.2)
        return True

    def _check_search_bubble(self, raw_img: np.ndarray) -> bool:
        """Check interactive in-scene search bubble [🔍]."""
        tpl_bubble = self._get_search_bubble_template()
        if tpl_bubble is None or raw_img is None:
            return False

        h, w = raw_img.shape[:2]
        scale = h / 576.0
        best_score = 0.0
        best_loc = None
        for s in [0.85, 0.95, 1.0, 1.05, 1.15, 1.25]:
            tw = int(tpl_bubble.shape[1] * scale * s)
            th = int(tpl_bubble.shape[0] * scale * s)
            if tw <= 0 or th <= 0 or tw >= w or th >= h:
                continue
            ts = cv2.resize(tpl_bubble, (tw, th))
            res = cv2.matchTemplate(raw_img, ts, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best_score:
                best_score = mv
                best_loc = (ml[0] + tw // 2, ml[1] + th // 2)

        if best_score >= 0.70 and best_loc:
            rx, ry = best_loc[0] / w, best_loc[1] / h
            if 0.10 < ry < 0.90:
                logger.info(f"【局内探索】锁定场景内搜索交互图标 [🔍] (置信度={best_score:.2f}, 坐标: {rx:.3f}, {ry:.3f})，点击执行调查...")
                if getattr(self.ctx, "overlay", None):
                    bw = int(36 * (h / 576.0))
                    self.ctx.overlay.show_boxes([{
                        'bbox': (best_loc[0] - bw, best_loc[1] - bw, bw * 2, bw * 2),
                        'label': f"【调查】搜索图标 [🔍] ({best_score:.2f})",
                        'click': best_loc,
                        'color': '#00FFFF'
                    }], duration=1.2)
                self.ctx.input.click_client(best_loc[0], best_loc[1], delay_after=1.5, jitter=6)
                return True
        return False

    def step(self, state: GameState) -> bool:
        """Process one loop of main story automation via dynamic scene router."""
        # 优先复用本帧已经抓好的图（orchestrator 每帧只截一次屏），
        # 这样 router 与 observer 看的是**同一帧**，也省掉一次全屏截取。
        frame = getattr(state, "frame", None)
        if frame is not None and getattr(frame, "valid", False):
            return self.router.dispatch_frame(frame, state)
        raw_img = self.ctx.capture.capture()
        if raw_img is None:
            return False
        return self.router.dispatch(raw_img, state)
