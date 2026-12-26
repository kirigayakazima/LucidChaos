"""
Phase 11: BattleManager
Automates combat execution, card playing, and victory/defeat detection.
Fully aligned with user combat rules:
1. Native AUTO Battle status check:
   - If present & ACTIVE (golden glowing ring): DO NOT take over, let game native auto fight!
   - If present & INACTIVE: tap once (0.880, 0.055) to attempt activation.
   - If LOCKED (padlock icon / special scene): switch to our automated card-play logic.
2. Automated card-play logic (for locked / manual combat):
   - Left hero skills rotation (1 -> 2 -> 3) upon glowing golden border
   - Hand cards upward drag (drag from rx, 0.84 -> rx, 0.42) to battle arena
   - Priority: 0-cost (exhausted first) > Attack [攻擊] > Skill [技能] > Enhance [強化] (max 1/turn)
   - Spend AP to 0 then click Turn End checkmark [✓] (rx: 0.89, ry: 0.86)
3. Post-battle Loot Screen (战后战利品/结算):
   - If no choices required, automatically click orange [獲得] button (rx: 0.890, ry: 0.915)
   - If choice cards exist, select the optimal card then click [獲得]
"""

import os
import re
import cv2
import time
import logging
import numpy as np
from typing import Optional, Tuple
from ..fsm.engine import FSMContext
from ..state.screen_state import GameState, ScreenState

logger = logging.getLogger("BattleManager")

def load_image_unicode(file_path: str) -> Optional[np.ndarray]:
    """Load image from path supporting Chinese / unicode characters."""
    if not os.path.exists(file_path):
        return None
    try:
        return cv2.imdecode(np.fromfile(file_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        logger.error(f"Failed to load image from {file_path}: {e}")
        return None

class BattleManager:
    _tpl_lock_cache: Optional[np.ndarray] = None

    # 手牌上限（游戏里 1~10 张；第 10 张对应键盘 `0`）
    MAX_HAND = 10
    # 一轮最多打出几张（手牌数最多 10）
    MAX_PLAY_PER_TURN = 10
    # 读不到技能费用时的保守门槛：技能一般是 4~5 点自我意識
    SKILL_MIN_EP = 4
    _NON_BATTLE_TOKENS = (
        "休息", "体息", "安全區域", "安全区", "冥想", "訓練", "訓鍊",
        "無法使用", "无法使用", "德朗商店", "提煉", "提炼", "提烦",
        "獨特卡牌平均", "独特卡牌平均", "使用商店", "信用點數", "信用点数",
    )

    def _analyze_hand_cards(
        self, state: GameState, raw_img: np.ndarray, allow_enhance: bool = True, log_steps: bool = True
    ) -> Tuple[list, bool, Optional[float], list, str]:
        """
        Inspect hand cards via OCR (with 1.5x upscaled fallback), 0-cost template check,
        and <1ms tactical combo ordering.
        Returns (sorted_cards, hand_known, hp_ratio, tac_notes, status) where status is
        'ok' | 'dealing' | 'aborted'.
        """
        from types import SimpleNamespace
        from .combat_planner import optimize_hand_order, parse_team_hp_ratio

        h, w = raw_img.shape[:2]
        crop_hand = raw_img[int(0.70 * h):int(0.96 * h), int(0.18 * w):int(0.82 * w)]
        hand_ocr = list(self.ctx.vision.locate_all_texts(crop_hand, min_score=0.35) or [])
        hand_corpus = " ".join((t.text or "") for t in hand_ocr)
        _clean_hand = re.sub(r"提[煉炼烦練]匣", "", hand_corpus)
        _has_hand_counter = bool(re.search(r"\b\d{1,2}\s*/\s*10\b", hand_corpus))
        if not _has_hand_counter and any(k in _clean_hand for k in self._NON_BATTLE_TOKENS):
            if log_steps:
                logger.warning(f"【战斗护栏】底栏扫描到非战斗词条 ({hand_corpus[:40]}) -> 中止出牌！")
            return [], False, None, [], "aborted"

        hand_count = None
        for t in hand_ocr:
            # 2026/12/20 20:39 实机 P0（手牌 07/10 却整场 00/10 等待 30+ 轮直到失败）：
            #   卡面描述里也有数字比 `+0/6`（叠层计数），旧代码对手牌带**任何** N/M 文本都信：
            #   `+0/6` 命中「first==0 → 还在发牌」→ 直接 return "dealing" → 永远不出牌；
            #   同理 `1/3` 等描述数字会被当「手牌数 = 1」→ 只出 1 张（19:23:23/19:23:37 的「手牌数=1」实为误读）。
            #   真手牌计数只在**底部正中** (rx 0.38~0.62, ry>=0.93，即 07/10 那一行)。按位置过滤。
            _rx = (int(0.18 * w) + t.center[0]) / float(w)
            _ry = (int(0.70 * h) + t.center[1]) / float(h)
            if not (0.38 <= _rx <= 0.62 and _ry >= 0.93):
                continue
            m = re.search(r'(\d{1,2})\s*/\s*(\d{1,2})', t.text or "")
            if m:
                first, second = int(m.group(1)), int(m.group(2))
                if first == 0 and 1 <= second <= 12:
                    return [], False, None, [], "dealing"
                if 1 <= first <= 10 and second <= 12:
                    hand_count = first
                    break
        # 2026/12/19 P0（combat-audit 实锤）：手牌计数不在上面 0.70~0.96 的裁切里，
        # 实际底栏计数在 ry≈0.972（例如 06/10）。裁上字范围到 0.985 单独读计数。
        if hand_count is None:
            try:
                cnt_crop = raw_img[int(0.94 * h):int(0.995 * h), int(0.38 * w):int(0.62 * w)]
                if cnt_crop.size > 0:
                    cnt_ocr = self.ctx.vision.locate_all_texts(cnt_crop, min_score=0.25) or []
                    for t in cnt_ocr:
                        m = re.search(r'(\d{1,2})\s*/\s*(\d{1,2})', t.text or "")
                        if not m:
                            continue
                        first, second = int(m.group(1)), int(m.group(2))
                        if first == 0 and 1 <= second <= 12:
                            return [], False, None, [], "dealing"
                        if 1 <= first <= 10 and second <= 12:
                            hand_count = first
                            break
            except Exception:  # noqa: BLE001
                pass
        hand_known = hand_count is not None
        if not hand_known:
            hand_count = self.MAX_HAND

        # Upscaled 1.5x OCR fallback on fanned card titles when initial pass misses titles
        title_hits = [
            t for t in hand_ocr
            if (getattr(t, "text", "") or "").strip()
            and not re.fullmatch(r'[\d/\s]+', (getattr(t, "text", "") or "").strip())
        ]
        # 2026/12/19 Boss 战实锤：原版只在 title_hits<2 时做 1.5x/min_score0.35 兜底，
        # 而 Boss 战手牌标题普遍 OCR 置信度 0.30~0.38（放大 2x 后「片鳞：明/凱爾肯的使徒」全可读），
        # 导致整场盲打「1~10 全 SKILL」。改为：始终做 2x 放大 OCR（min_score=0.30），
        # 合并去重结果（位置换算回原图坐标）。宁可多花一次 OCR，也不能在 Boss 战盲出牌。
        _zoom_scale = 2.0
        zoom_crop = raw_img[int(0.68 * h):int(0.94 * h), int(0.15 * w):int(0.85 * w)]
        if zoom_crop is not None and zoom_crop.size > 0:
            zoomed = cv2.resize(zoom_crop, None, fx=_zoom_scale, fy=_zoom_scale, interpolation=cv2.INTER_CUBIC)
            # 2x 放大图必须走原分辨率识别（_ocr_cached 已修：宽高比 >2.2 的放大 ROI 不再降回 1280）。
            # 同时仅对这遍识别下传较低的 text_score/box_thresh，召回手牌标题残字（引擎内部默认 0.5 会直接丢框）。
            zoom_ocr = self.ctx.vision.locate_all_texts(
                zoomed, min_score=0.15, ocr_kwargs={"text_score": 0.30, "box_thresh": 0.30}
            ) or []
            x_shift = int(0.15 * w) - int(0.18 * w)
            _seen_titles = {(getattr(t, "text", "") or "").strip() for t in hand_ocr}
            for zt in zoom_ocr:
                ztxt = (getattr(zt, "text", "") or "").strip()
                if not ztxt or re.fullmatch(r'[\d/\s]+', ztxt):
                    continue
                if ztxt in _seen_titles:
                    continue
                _seen_titles.add(ztxt)
                hand_ocr.append(SimpleNamespace(
                    text=ztxt,
                    center=(zt.center[0] / _zoom_scale + x_shift, zt.center[1] / _zoom_scale),
                ))

        if log_steps:
            logger.info(
                f"【自动出牌】手牌数 = {hand_count}"
                f"{'（OCR 读到）' if hand_known else '（读不到指示器 -> 按满 10 个编号兜底，空位无副作用）'}"
                f"，每个编号按 {getattr(self.ctx.input, 'DIGIT_PRESS_TIMES', 2)} 下"
            )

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

        for t in hand_ocr:
            text = t.text
            cx_abs = (int(0.18 * w) + t.center[0]) / w
            closest = min(card_positions, key=lambda c: abs(c['rx'] - cx_abs))

            if any(k in text for k in ['攻擊', '攻击', '攻擎', '攻整', '子彈', '子弹', '破碎', '閃光', '闪光',
                                       '承諾', '承诺', '片鱗', '片鳞', '爆破', '爆裂', '明滅', '明灭', '循環之刃', '循环之刃']):
                closest['type'] = 'ATTACK'
                closest['priority'] = 130
                closest['title'] = text
            elif any(k in text for k in ['强化', '強化', '回聲', '回声', '成對', '成对', '火焰之觸', '共鳴的火花', '凱爾肯', '花期', '綻放蓄勢']):
                closest['type'] = 'ENHANCE'
                closest['priority'] = 115 if allow_enhance else 10
                closest['title'] = text
            elif any(k in text for k in ['技能', '命運', '命运', '鬥志', '斗志', '永凍', '永冻', '凝聚', '花信', '護盾']):
                closest['type'] = 'SKILL'
                closest['priority'] = 60
                closest['title'] = text

        zero_idx = self.detect_zero_cost_cards(raw_img, card_positions)
        for i in zero_idx:
            c = next((x for x in card_positions if x['index'] == i), None)
            if c is not None:
                c['cost'] = 0
                c['priority'] = 250 if c['type'] == 'ENHANCE' else 240
                if log_steps:
                    logger.info(f"【自动出牌】#{i} 识别为 **0 费** -> 排到最前面优先使用")

        hp_ratio = self._track_hp_for_tactics(parse_team_hp_ratio(getattr(state, "targets", None)), raw_img)
        tac_notes = []
        try:
            card_positions, tac_notes = optimize_hand_order(
                card_positions, hand_ocr, w, hp_ratio=hp_ratio, allow_enhance=allow_enhance
            )
            if tac_notes and log_steps:
                hp_str = f"{int(hp_ratio * 100)}%" if hp_ratio is not None else "未知"
                logger.info(f"【战术序列优化】HP={hp_str} | 命中连携: {', '.join(tac_notes)}")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"【战术序列优化】跳过（忽略）: {e}")

        sorted_cards = sorted(card_positions, key=lambda c: c['priority'], reverse=True)
        return sorted_cards, hand_known, hp_ratio, tac_notes, "ok"

    def advise_round(self, state: GameState, raw_img: Optional[np.ndarray] = None, native_auto_active: bool = False) -> dict:
        """
        Read-only Boss Advisor Mode (参谋长模式): analyzes hand, HP, and Boss mechanism
        and updates overlay/console advice with ZERO clicks or keystrokes.
        """
        from .combat_planner import detect_boss_mechanic_advice, format_advisor_plan, parse_team_hp_ratio

        if raw_img is None:
            raw_img = self.ctx.capture.capture()
        if raw_img is None:
            return {}

        text_corpus = " ".join(getattr(state, "raw_texts", None) or [])
        sorted_cards, hand_known, hp_ratio, _, status = self._analyze_hand_cards(
            state, raw_img, allow_enhance=True, log_steps=False
        )
        if status == "aborted":
            return {}
        if hp_ratio is None:
            hp_ratio = parse_team_hp_ratio(getattr(state, "targets", None))

        ranked_cards = [
            c for c in sorted_cards
            if hand_known or c.get("tactical_tag") or c.get("title") or c.get("cost") == 0
        ]
        boss_name, boss_tips = detect_boss_mechanic_advice(text_corpus, hp_ratio)
        plan = format_advisor_plan(
            ranked_cards, hp_ratio, boss_name, boss_tips, hand_known=hand_known, native_auto_active=native_auto_active
        )

        now = time.time()
        last_sig = getattr(self, "_last_advisor_sig", "")
        last_ts = getattr(self, "_last_advisor_ts", 0.0)
        if plan["signature"] != last_sig or (now - last_ts) >= 6.0:
            self._last_advisor_sig = plan["signature"]
            self._last_advisor_ts = now
            logger.info(f"【参谋长模式】{plan['title']}")
            for ln in plan["summary_lines"]:
                logger.info(f"【参谋长建议】  {ln}")

        overlay = getattr(self.ctx, "overlay", None)
        if overlay is not None and hasattr(overlay, "show_advisor_panel"):
            overlay.show_advisor_panel(plan["title"], plan["summary_lines"], plan["card_markers"], duration=3.0)
        return plan

    # -------------------------------------------------------------
    # 自我意識點數（EP）
    # -------------------------------------------------------------
    @staticmethod
    def parse_ep(targets) -> Optional[int]:
        """
        从 OCR 结果里读**当前自我意識點數（EP）**。

        真机证据（主人 2026/10/6 截图）：左侧竖排显示 `EP 3` / `EP 7`。
        ⚠️ 为什么要读它：EP 不够时按编号键，游戏会弹出
        `自我意識點數不足。` 的选择界面（ENTER 使用卡牌 / ESC 取消選擇）-> 脚本卡死。
        所以**出牌前先看 EP**，买不起就不按。
        """
        ep_label_pos = None
        for t in (targets or []):
            text = (getattr(t, "text", "") or "").upper().replace(" ", "")
            if "EP" not in text:
                continue
            m = re.search(r'EP[^0-9]{0,3}(\d{1,2})', text)
            if m:
                try:
                    return int(m.group(1))
                except Exception:  # noqa: BLE001
                    continue
            m2 = re.search(r'EP(\d{1,2})$', text)
            if m2:
                return int(m2.group(1))
            if text == "EP":
                ep_label_pos = getattr(t, "center_rel", None)
        # 真机里 `EP` 和下方数字（如 `4`）常分属两个独立 OCR 框（左侧竖排 rx < 0.055）
        if ep_label_pos is not None:
            ex, ey = ep_label_pos
            best = None
            for t in (targets or []):
                tx, ty = getattr(t, "center_rel", (None, None))
                txt = (getattr(t, "text", "") or "").strip()
                if tx is None or abs(tx - ex) > 0.04 or not (0.0 <= (ty - ey) <= 0.075):
                    continue
                if re.fullmatch(r'\d{1,2}', txt):
                    dist = abs(tx - ex) + abs(ty - ey)
                    if best is None or dist < best[0]:
                        best = (dist, int(txt))
            if best is not None:
                return best[1]
        return None

    @classmethod
    def parse_skill_costs(cls, targets) -> dict:
        """
        读左侧 F1/F2/F3 技能头像左上角点数（例如 6/5/2，位于 rx 0.048~0.095，按 y 区间精确映射到 1/2/3 号位）。
        排除最左侧 rx < 0.048 的 EP 当前值数字，避免把当前 EP 误当成 1 号位技能费用。
        """
        costs = {}
        for t in (targets or []):
            rx, ry = getattr(t, "center_rel", (None, None))
            text = (getattr(t, "text", "") or "").strip()
            if rx is None or not (0.048 <= rx <= 0.105) or not (0.64 <= ry <= 0.96):
                continue
            m = re.fullmatch(r'(\d)', text)
            if not m:
                continue
            val = int(m.group(1))
            if 0.64 <= ry < 0.75:
                costs[1] = val
            elif 0.75 <= ry < 0.845:
                costs[2] = val
            elif 0.845 <= ry <= 0.96:
                costs[3] = val
        return costs

    @staticmethod
    def ep_budget_for_skills(ep: Optional[int]) -> int:
        """技能预算：读到 EP 就用读数；读不到（None）时返回 0 —— 绝不再用 99 盲放 F 技能。"""
        if ep is None:
            return 0
        try:
            return max(0, int(ep))
        except Exception:  # noqa: BLE001
            return 0

    @staticmethod
    def should_try_hero_skill(ep_budget: Optional[int], cost: Optional[int],
                              min_ep: Optional[int] = None) -> Tuple[bool, str]:
        """是否允许对某号位按 F 技能。c=读到费用；c 未知用保守门槛 4 点；EP 未知 (None) 一律不按。"""
        if ep_budget is None:
            return False, "EP 未知 -> 不盲放"
        need = cost if isinstance(cost, int) else (min_ep if isinstance(min_ep, int) else BattleManager.SKILL_MIN_EP)
        if ep_budget < need:
            return False, f"EP={ep_budget} < 需要 {need} -> 跳过"
        return True, f"EP={ep_budget} >= 需要 {need}"

    def read_left_hud_targets(self, raw_img: np.ndarray) -> list:
        """2026/12/20 19:24 LV130 实机 P0：整屏 OCR 读不到左下「EP / 当前值」和 F1~F3 费用。

        实机根因：EP 与数字是装饰字体（竖排「EP」下面是当前值，三个技能费用是带小数点阵的小字），
        1280×720 整屏 OCR 只认出 `12`（其实是在 EP 上方）、`F2/F3` 标签，**EP 值 2 与费用 3/5/6 全部丢读**。
        18:00 与 19:24 的 LV130 实机共 10 轮全部走「没读到 EP -> 技能不做预算限制，EP=99」→ 每轮盲按
        F2/F1，19:24:15 F1 放空、事后才点 × 取消。整屏 OCR 已在下采样后的检测结果里没有这些小字。
        提权实机裁图验证：把左侧 HUD 竖条 (rx 0~0.125, ry 0.66~0.97) 放大 2 倍、text_score/box_thresh=0.2
        后 RapidOCR 能完整读出 `EP / 2 / 3 / 5 / 6`（三个技能费），battle_hand_row / battle_auto_off /
        battle_live_1800_misroute 三张真机夹具均验证。返回的 target 已换算为整屏相对坐标，可直接喂给
        parse_ep / parse_skill_costs。只在整屏读不到时才调用（多一次小图 OCR，约百毫秒）。
        """
        try:
            h, w = raw_img.shape[:2]
            x1, x2 = 0, int(0.125 * w)
            y1, y2 = int(0.66 * h), int(0.97 * h)
            strip = raw_img[y1:y2, x1:x2]
            if strip is None or strip.size == 0:
                return []
            scale = 2.0
            zoom = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            ocr = self.ctx.vision.locate_all_texts(
                zoom, min_score=0.2, ocr_kwargs={"text_score": 0.2, "box_thresh": 0.2}
            ) or []
            out = []
            for t in ocr:
                txt = (getattr(t, "text", "") or "").strip()
                if not txt:
                    continue
                cx = x1 + t.center[0] / scale
                cy = y1 + t.center[1] / scale
                bbox = getattr(t, "bbox", (0, 0, 1, 1))
                from ..core.vision_service import VisionTarget
                out.append(VisionTarget(
                    text=txt, confidence=float(getattr(t, "confidence", 0.0) or 0.0),
                    bbox=(int(x1 + bbox[0] / scale), int(y1 + bbox[1] / scale),
                          max(1, int(bbox[2] / scale)), max(1, int(bbox[3] / scale))),
                    center=(int(cx), int(cy)), center_rel=(cx / float(w), cy / float(h)),
                    source="ocr_left_hud_x2",
                ))
            return out
        except Exception:  # noqa: BLE001
            return []

    def detect_zero_cost_cards(self, img_bgr: np.ndarray, card_positions: list) -> list:
        """
        识别"**0 费**"的手牌，返回它们的编号列表（1-based）。

        背景（主人 2026/10/6 规则）："如果有0费的牌，优先使用，这个很重要"。
        但卡牌费用数字是**装饰性字体**：OCR 读不到（实测连放大 4 倍后单独 OCR 也读不到），
        所以只能用**模板匹配**认 0 费徽章（卡牌左上角那个白色圆角方块里的数字）。

        该模板需要从真机截图里裁准 → 放在 `templates/battle/cost_0.png`。
        **模板不存在时直接返回 []**（不影响其它逻辑：0 费牌就不享受"优先"待遇，
        其余按 攻击 > 技能 + EP 预算 出牌）。
        """
        from pathlib import Path as _P
        tpl_path = _P(__file__).resolve().parent.parent / "templates" / "battle" / "cost_0.png"
        if not tpl_path.exists():
            if not getattr(self, "_zero_tpl_warned", False):
                logger.info("【自动出牌】0 费徽章模板尚未标定（templates/battle/cost_0.png 不存在）-> "
                            "本轮不做 0 费优先，仅按 攻击/技能 + EP 预算 出牌")
                self._zero_tpl_warned = True
            return []
        try:
            tpl = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:  # noqa: BLE001
            return []
        if tpl is None or img_bgr is None or img_bgr.size == 0:
            return []
        h, w = img_bgr.shape[:2]
        content_h = int(round(w * 9.0 / 16.0))
        y_off = max(0, (h - content_h) // 2) if h > content_h + 4 else 0
        if y_off == 0:
            content_h = h

        # 只查手牌带上半部（费用徽章所在），灰度 + 多尺度全匹配 + X 轴 NMS
        x1, x2 = int(0.18 * w), int(0.82 * w)
        y1, y2 = max(0, y_off + int(0.66 * content_h)), min(h, y_off + int(0.86 * content_h))
        band_gray = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        tpl_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        base_scale = content_h / 1440.0
        candidates = []
        for s in (0.90, 1.0, 1.10):
            ts = cv2.resize(tpl_gray, (0, 0), fx=base_scale * s, fy=base_scale * s)
            if ts.shape[0] < 6 or ts.shape[1] < 6:
                continue
            if band_gray.shape[0] < ts.shape[0] or band_gray.shape[1] < ts.shape[1]:
                continue
            res = cv2.matchTemplate(band_gray, ts, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= 0.76)
            for yy, xx in zip(ys, xs):
                cx_rel = (x1 + xx + ts.shape[1] // 2) / w
                candidates.append((float(res[yy, xx]), cx_rel))
        candidates.sort(reverse=True)
        hits_rx = []
        for _score, cx_rel in candidates:
            if all(abs(cx_rel - krx) > 0.04 for krx in hits_rx):
                hits_rx.append(cx_rel)
        out = []
        for cx_rel in hits_rx:
            nearest = min(card_positions, key=lambda c: abs(c["rx"] - cx_rel))
            if nearest["index"] not in out:
                out.append(nearest["index"])
        return out

    def __init__(self, ctx: FSMContext):
        self.ctx = ctx
        self.round_count = 0
        self.hero_rot_idx = 0
        self._auto_try_fails = 0
        self._auto_was_active = False
        self._speed_2x_cooldown = 0
        # 2026/12/21 19:35 战败复盘：本场最后一次读到血量是 19:34:42 的 HP=62%，之后多轮 HP=未知。
        self._last_hp_ratio: Optional[float] = None
        self._last_hp_ts: float = 0.0
        self._load_lock_template()

    @staticmethod
    def read_hp_ratio_zoom(raw_img: Optional[np.ndarray], vision) -> Optional[float]:
        """读左上血条数字 cur/max（如 1278 / 1589）→ cur/max 比例；读不到返回 None。

        2026/12/21 19:32–19:35 LV130 战败复盘（本场只在 19:34:42 读到一次 HP=62%，其余 6 轮 HP=未知）：
          * 实机 1280x720 下血条数字是带描边的艺术字，整屏 OCR 偶发只读成 `XPYEPT` / `2382/2382` 漏字；
          * 2x 放大左上血条数字带（rx .10~.38, ry 0~.085）能稳定读回：本场帧 2382/2382(OCR 漏成 XPYEPT 时)、
            fixture battle_hand_counter_plus06 → 1278/1589=0.804（实机真实血量）、battle_live_1800_misroute → 2657/2657 等；
          * 1x OCR 的 residue 会把 `/` 读成 `7`（1269 71380 / 1708 / 1708）→ 这里只接受数字/斜杠形式，且 cur<=max*1.01；
          * 低血(<60%) 时战术排序才会把「海浪的庇佑」等保命牌提前；以前未知时按健康处理 → 保命牌被压后，战败前最后几轮
            可能读到了低血但没被用上。本方法纯读图，不乱按任何键；读不到返回 None（绝不默认健康）。
        """
        if raw_img is None or getattr(raw_img, "size", 0) == 0 or vision is None:
            return None
        try:
            h, w = raw_img.shape[:2]
            band = raw_img[0:int(0.085 * h), int(0.10 * w):int(0.38 * w)]
            if band is None or band.size == 0:
                return None
            for fac in (1.5, 2.0, 2.5, 3.0):
                zoom = cv2.resize(band, None, fx=fac, fy=fac, interpolation=cv2.INTER_CUBIC)
                ocr = vision.locate_all_texts(
                    zoom, min_score=0.2, ocr_kwargs={"text_score": 0.2, "box_thresh": 0.2}
                ) or []
                for t in ocr:
                    txt = (getattr(t, "text", "") or "").strip()
                    conf = float(getattr(t, "confidence", 0.0) or 0.0)
                    compact = re.sub(r"\s+", "", txt).rstrip("@")
                    # 只认「血条那串大数字」：必须是 4 位左右数字 + 斜杠/7 + 数字，且该文本框要够宽
                    # （实机检测框宽 ≈ 血条宽 40%+；噪点/零碎片段如 '238270'(0.32w) 宽度不够、置信度也低 → 丢弃）。
                    # OCR 真实形态：'1278 / 1589'、'1278 71589'（斜杠读成7）、'1269 71380'。
                    m = re.fullmatch(r"(\d{3,5})(?:[/／]|7)(\d{3,5})", compact)
                    if not m:
                        continue
                    # 必须原本带空白或斜杠：纯数字紧贴（无空格无斜杠）是 OCR 断字产物，不可靠
                    if not re.search(r"\s|[/／]", txt):
                        continue
                    if conf < 0.5:
                        continue
                    cur, mx = int(m.group(1)), int(m.group(2))
                    if mx > 0 and 50 <= mx <= 99999 and 1 <= cur <= mx * 1.01:
                        return float(max(0.0, min(1.0, cur / float(mx))))
        except Exception:  # noqa: BLE001
            return None
        return None

    def _track_hp_for_tactics(self, hp_ratio: Optional[float], raw_img: Optional[np.ndarray] = None) -> Optional[float]:
        """把本帧可信 HP 写入状态，并在某一轮 OCR 未知时沿用最近一次读数（仅用于战术排序，不用于宣称健康）。"""
        now = time.time()
        if hp_ratio is not None:
            self._last_hp_ratio = hp_ratio
            self._last_hp_ts = now
            return hp_ratio
        if raw_img is not None and getattr(self.ctx, "vision", None) is not None:
            z = self.read_hp_ratio_zoom(raw_img, self.ctx.vision)
            if z is not None:
                self._last_hp_ratio = z
                self._last_hp_ts = now
                return z
        last = getattr(self, "_last_hp_ratio", None)
        # 只在「上一次已确认是低血」时沿用（保守偏防御）；上一次是健康值时绝不拿旧读数冒充健康，
        # 否则血量掉到 60% 以下而这一轮 OCR 又失败时，会被过期的高血量读数误导。
        if last is not None and last < 0.60 and (now - getattr(self, "_last_hp_ts", 0.0)) <= 45.0:
            return last
        return None

    def ensure_battle_speed_2x(self, raw_img: np.ndarray, state: Optional[GameState] = None) -> bool:
        """
        确保战斗内右上角 ⏩ (CTRL) 2X 倍速开启。
        仅在 state.targets 的右上角识别到 `CTRL` 字样且其上方图标未呈金色高亮时才按 CTRL（切换型按键，带冷却防误关）。
        """
        if raw_img is None or raw_img.size == 0:
            return False
        if self._speed_2x_cooldown > 0:
            self._speed_2x_cooldown -= 1
            return False

        ctrl_pos = None
        for t in (getattr(state, "targets", None) or []):
            text = (getattr(t, "text", "") or "").upper()
            if "CTRL" not in text:
                continue
            rx, ry = getattr(t, "center_rel", (None, None))
            if rx is not None and ry is not None and rx >= 0.78 and ry <= 0.16:
                ctrl_pos = (rx, ry)
                break
        if ctrl_pos is None:
            return False

        h, w = raw_img.shape[:2]
        content_h = int(round(w * 9.0 / 16.0))
        if h <= content_h + 4:
            content_h = h

        cx_px = int(ctrl_pos[0] * w)
        cy_px = int(ctrl_pos[1] * h)
        r_x1 = max(0, cx_px - int(0.025 * w))
        r_x2 = min(w, cx_px + int(0.025 * w))
        r_y1 = max(0, cy_px - int(0.060 * content_h))
        r_y2 = min(h, cy_px + int(0.015 * content_h))
        crop = raw_img[r_y1:r_y2, r_x1:r_x2]
        if crop.size == 0:
            return False

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # 2026/12/25 实机实测 (105408)：半透明灰底叠加粉色背景墙时 S=60 会把未点亮白圈误判成 gold=82(ACTIVE)！
        # 提高饱和度到 S>=80：未点亮白圈=0，点亮金色图标=183，彻底消除误判观战。
        mask_gold = cv2.inRange(hsv, np.array([12, 80, 120]), np.array([32, 255, 255]))
        gold_count = int(np.count_nonzero(mask_gold))
        if gold_count >= 40:
            return False

        # 与 orchestrator._ensure_speed_2x 共享冷却时间戳，防止同几秒双发 CTRL 互相开关 2X！
        _now_ts = time.time()
        if _now_ts - float(getattr(self.ctx, "_last_speed_2x_ts", 0.0) or 0.0) < 8.0:
            return False
        self.ctx._last_speed_2x_ts = _now_ts
        logger.info("【战斗加速】检测到右上角 ⏩(CTRL) 未开启2X，按 CTRL 激活倍速...")
        self.ctx.input.tap_action("toggle_speed", delay_after=0.35, label="【战斗加速】2X(CTRL键)")
        self._speed_2x_cooldown = 4
        return True

    @classmethod
    def _load_lock_template(cls):
        if cls._tpl_lock_cache is not None:
            return
        # 统一走全项目共用的模板库（原来这里是唯一一个「每次调用都读盘」的加载器）
        from ..core.template_bank import BANK
        cls._tpl_lock_cache = BANK.get("auto_locked.png")

    @staticmethod
    def _locate_auto_roi(raw_img: np.ndarray) -> Tuple[int, int, int, int, float, int]:
        """
        Return (x1, y1, x2, y2, rx_center, ry_center_px) for the native AUTO (⚔ R) button.
        Supports both 3-button HUD (⚔ R @0.830, ⏩ CTRL @0.894, ≡ Q @0.958) and
        legacy 2-button HUD (⚔ R @0.879, ≡ Q @0.958), with 16:10 letterbox adjustment.
        """
        h, w = raw_img.shape[:2]
        content_h = int(round(w * 9.0 / 16.0))
        y_off = max(0, (h - content_h) // 2) if h > content_h + 4 else 0
        if y_off == 0:
            content_h = h
        y1_a = y_off + int(0.020 * content_h)
        y2_a = y_off + int(0.088 * content_h)
        ry_auto = (y_off + 0.052 * content_h) / h

        # Probe rx 0.805..0.855: occupied only when 3-button layout shifts ⚔ R left of ⏩ CTRL
        left_slot = raw_img[y1_a:y2_a, int(0.805 * w):int(0.855 * w)]
        if left_slot.size > 0:
            gray_l = cv2.cvtColor(left_slot, cv2.COLOR_BGR2GRAY)
            hsv_l = cv2.cvtColor(left_slot, cv2.COLOR_BGR2HSV)
            gold_l = cv2.inRange(hsv_l, np.array([12, 60, 120]), np.array([32, 255, 255]))
            occupied = np.count_nonzero((gray_l > 180) | (gold_l > 0)) / float(left_slot.shape[0] * left_slot.shape[1])
            if occupied >= 0.015:
                return int(0.805 * w), y1_a, int(0.855 * w), y2_a, 0.830, ry_auto

        return int(0.855 * w), y1_a, int(0.905 * w), y2_a, 0.879, ry_auto

    @staticmethod
    def is_end_turn_confirm(raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """识别『是否要在不使用它們的情況下結束這回合？』确认框（2026/12/19 P0）。

        特征（真机夹具 battle_endturn_confirm.png OCR 实测）：
          目前遺有可用的卡牌在手牌中 / 是否要在不使用它們的情況下結束這回合？
          ENTER(确认) / 取消(ESC)。
        只读 state.raw_texts（全屏 OCR 已有），不额外做 OCR。
        """
        corpus = " ".join(getattr(state, "raw_texts", None) or []) if state is not None else ""
        if not corpus:
            return False
        return any(w in corpus for w in (
            "結束這回合", "结束这回合", "不使用它們", "不使用它们", "不使用他们",
            "目前還有可用", "目前还有可用", "目前遗有可用", "目前還有可用的卡牌",
        ))

    @staticmethod
    def is_epiphany_reveal_popup(raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """『灵光一閃』强化卡单卡展示弹窗（2026/12/19 18:15 实机卡死）。

        线上 OCR 只读到顶部「靈光一罔」+ 卡面「技能 / 持1回合，友軍治瘾量 +50%」，读不到底部关闭提示，
        曾被误判成战斗 → 盲按 1~10/E 20 轮。判据见 evaluators.is_epiphany_reveal_popup。
        """
        if state is None:
            return False
        try:
            from ..router.evaluators import is_epiphany_reveal_popup as _is_reveal
            return bool(_is_reveal(" ".join(getattr(state, "raw_texts", None) or []), getattr(state, "targets", None) or []))
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def is_equip_detail_popup(raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """装备详情/属性预览弹窗（ENTER 返回）——2026/12/19 18:48 实机卡死 17+ 轮。

        曾因「攻擎力/防力/持缆1回合」等描述被 eval_battle 误判 60 分 → 每 10 秒空按 10 张牌+E。
        """
        if state is None:
            return False
        try:
            from ..router.evaluators import is_equip_detail_popup as _is_equip_detail
            return bool(_is_equip_detail(" ".join(getattr(state, "raw_texts", None) or []), getattr(state, "targets", None) or []))
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def is_copy_card_hero_screen(raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """Boss 战后「請選擇要複製卡牌的戰鬥員」界面（OCR 残字容忍）——2026/12/19 19:07 实机卡死。

        线上 OCR 把提示句读成 `睛摆要複卡牌的国冒`（漏「製」「員」），旧字面关键词全部落空，
        被 eval_battle 判 55 分 → handle_battle 无战斗证据拒绝出牌 → 10 轮静默安全停止。
        """
        if state is None:
            return False
        try:
            from ..router.evaluators import is_copy_card_hero_screen as _is_copy_hero
            return bool(_is_copy_hero(" ".join(getattr(state, "raw_texts", None) or []), getattr(state, "targets", None) or []))
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def is_copy_complete_popup(raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """「卡牌複製完成」双卡面展示弹窗——2026/12/19 20:14 实机卡死 10 轮。

        顶部居中「卡牌復製完成」+ 两张卡面文字（技能/生成3張劍穗/持續1回合/已復製）让 eval_battle
        误打 100 分 → 盲按 1~10/E。实测 ENTER 一次即关闭。
        """
        if state is None:
            return False
        try:
            from ..router.evaluators import is_copy_complete_popup as _is_copy_done
            return bool(_is_copy_done(" ".join(getattr(state, "raw_texts", None) or []), getattr(state, "targets", None) or []))
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def is_memory_process_screen(raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """「記憶加工」记忆强化三选一界面——2026/12/19 21:16 实机卡死 10 轮。

        卡面「以攻擊卡牌進行全體攻擊3次時…」让 eval_battle 打 100 分；底部「免費」被误认
        「繼續進行」→ 空按 ENTER 10 次。判据见 evaluators.is_memory_process_screen。
        """
        if state is None:
            return False
        try:
            from ..router.evaluators import is_memory_process_screen as _is_mem_proc
            return bool(_is_mem_proc(" ".join(getattr(state, "raw_texts", None) or []), getattr(state, "targets", None) or []))
        except Exception:  # noqa: BLE001
            return False

    def inspect_auto_battle_status(self, raw_img: np.ndarray) -> str:
        """
        判断右上角【自动战斗(AUTO)】按钮的状态（区域 rx 0.855~0.905, ry 0.025~0.085）。

        ⚠️ 2026/10/6 真机修正（主人："不对啊，没自动战斗啊，没高亮"）：
          对比 5 张真机截图的图标后发现：
            - 圆圈 + **锁🔒** + 回转箭头 = **被锁**（BOSS 战，游戏禁止 AUTO）
            - 圆圈 + **交叉双剑⚔** + `R`  = **可用但未开启**（应去按 R 开启）
            - 开启时是同一个⚔图标但**高亮**（金色光圈）
          旧代码判据是 `金色像素>=40 **或** S均值>=38` —— 第二个条件太松，
          实测"未开启"那张图 S 均值 156.8，于是被误判成 ACTIVE -> 脚本"观战"什么都不做 ✗
          （表现就是主人看到的"没自动战斗"）。现在：
            **只认"强金色高亮"**（金色像素数门槛大幅提高），不再看整体饱和度。
        """
        if raw_img is None or raw_img.size == 0:
            return 'UNKNOWN'

        h, w = raw_img.shape[:2]
        # 16:10 / taller aspect windows render a 16:9 viewport vertically centered with letterboxing bars.
        content_h = int(round(w * 9.0 / 16.0))
        y_off = max(0, (h - content_h) // 2) if h > content_h + 4 else 0
        if y_off == 0:
            content_h = h

        # 1. 被锁？(auto_locked.png 模板; 虚拟战术模拟等场景右上角图标会左移到 0.80~0.915)
        self._load_lock_template()
        if self._tpl_lock_cache is not None:
            y1_l = y_off + int(0.015 * content_h)
            y2_l = y_off + int(0.105 * content_h)
            crop_lock = raw_img[y1_l:y2_l, int(0.800 * w):int(0.915 * w)]
            scale = content_h / 576.0
            ts_lock = cv2.resize(self._tpl_lock_cache, (0, 0), fx=scale, fy=scale)
            if crop_lock.size > 0 and crop_lock.shape[0] >= ts_lock.shape[0] and crop_lock.shape[1] >= ts_lock.shape[1]:
                res_lock = cv2.matchTemplate(crop_lock, ts_lock, cv2.TM_CCOEFF_NORMED)
                _, mv_lock, _, _ = cv2.minMaxLoc(res_lock)
                if mv_lock >= 0.70:
                    return 'LOCKED'

        # 2. 已开启？仅检测真实 ⚔ R (AUTO) 按钮区域，绝不与旁边的 ⏩(CTRL) 混淆
        x1_a, y1_a, x2_a, y2_a, _rx_auto, _ry_auto = self._locate_auto_roi(raw_img)
        crop = raw_img[y1_a:y2_a, x1_a:x2_a]
        if crop.size == 0:
            return 'UNKNOWN'

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # 2026/12/25 实机实测 (105408)：半透明灰底叠加粉色背景墙时 S=60 会把未点亮白圈误判成 gold=82(ACTIVE)！
        # 提高饱和度到 S>=80：未点亮白圈=0，点亮金色图标=183，彻底消除误判观战。
        mask_gold = cv2.inRange(hsv, np.array([12, 80, 120]), np.array([32, 255, 255]))
        gold_count = int(np.count_nonzero(mask_gold))
        # 实测真机：未开启 = 0~25；真正激活时高亮金圈 68~200+。
        # 阈值取 40，安全稳定区分。
        if gold_count >= 40:
            return 'ACTIVE'

        # 3. 其余情况（⚔ 白圈 + R）= 可用但未开启 -> 可以按 R 打开
        return 'INACTIVE'

    @classmethod
    def is_epiphany_hero_screen(cls, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """Check if current screen is Epiphany Combatant Selection (選擇欲獲得【靈光一閃】的戰鬥員)."""
        text_corpus = " ".join(state.raw_texts) if state else ""
        if any(k in text_corpus for k in ["零號系統", "零号系统", "零号系統", "選擇法典", "选择法典"]):
            return False
        has_epiphany = any(k in text_corpus for k in ["靈光一閃", "灵光一闪", "靈光", "灵光", "一閃", "一闪", "【靈光一】", "靈光一", "光一閣", "光一阁", "【光一", "光一", "雾光一", "霧光一"])
        # 2026/12/19 17:53 实机残字变体：請選擇欲獲得【靈光一閃】的戰鬥員 → 撰摆欲得 【光一閣】的冒 / 【雾光一閣】E 的闺冒
        has_hero = any(k in text_corpus for k in ["戰鬥員", "战斗员", "戰鬥", "战斗", "隊員", "队员", "欲獲得", "欲获得", "請選擇", "请选择", "撐欲瘦得", "撑欲瘦得", "門眞", "门真", "的門眞", "的门真", "的眞", "的真", "摆欲得", "摆欲", "欲得", "欲獲", "的冒", "的闺冒", "的閨冒", "的闺", "的閨", "的戟闺", "的戟問", "的戳闺", "戟闺冒", "戟闺"])
        return has_epiphany and has_hero

    @classmethod
    def is_epiphany_screen(cls, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """Check if current screen is the Epiphany effect card selection screen."""
        if cls.is_epiphany_hero_screen(raw_img, state):
            return True
        text_corpus = " ".join(state.raw_texts) if state else ""
        if any(k in text_corpus for k in ["零號系統", "零号系统", "零号系統", "選擇法典", "选择法典", "撐法典", "撑法典"]):
            return False
        if ((any(k in text_corpus for k in ["靈光", "灵光", "一閃", "一闪"]) and any(k in text_corpus for k in ["選擇", "选择", "選", "选", "效果", "查看内容", "查看內容", "CAPS"])) or
            (("查看內容" in text_corpus or "查看内容" in text_corpus) and ("長按卡牌" in text_corpus or "长按卡牌" in text_corpus or "CAPS" in text_corpus)) or
            any(k in text_corpus for k in ["選擇您的命運", "选择您的命运", "您的命運", "您的命运", "你的命運", "你的命运", "選摆你的命", "选摆你的命", "撰摆你的命", "選擇命運", "选择命运", "欲適用的命運", "欲适用的命运"]) or
            (any(k in text_corpus for k in ["命運卡牌", "命运卡牌", "命運效果", "命运效果"]) and any(k in text_corpus for k in ["ENTER", "F1", "AP1", "確認", "确认"]))):
            return True
        return False

    def _epiphany_scene_same(self, img_bgr: np.ndarray) -> bool:
        """更新灵光一闪卡死计数器：如果同一画面未推进，stuck 计数自增。"""
        det = getattr(self, "_stuck_det", None)
        if det is None:
            from .action_runner import StuckDetector
            det = self._stuck_det = StuckDetector()
        same, stuck = det.update(img_bgr)
        self._epiphany_stuck = stuck
        return same

    def handle_epiphany_selection(self, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """
        Handle Epiphany (靈光一閃) combatant / card selection:
        主人 2026/10/11 核心规则与真机教训：
        - 默认优先选 1 号位（角色或卡牌）；
        - 若 1 号位点击后【確認】置灰/画面未推进，绝不能原地死点 5 次！
          必须智能轮换阶梯：1 号位不行立即切换 2 号位，依此类推到 3 号位！
        - 3 个槽位分布（水平排列）：
          1 号位 (左): rx 0.245 (区域 0.18~0.31, 0.35~0.65), 快捷键 1
          2 号位 (中): rx 0.500 (区域 0.43~0.57, 0.35~0.65), 快捷键 2
          3 号位 (右): rx 0.755 (区域 0.68~0.82, 0.35~0.65), 快捷键 3
        """
        if raw_img is None:
            raw_img = self.ctx.capture.capture()

        if raw_img is not None and getattr(raw_img, "size", 0) > 0:
            self._epiphany_scene_same(raw_img)
        stuck = getattr(self, "_epiphany_stuck", 0)

        hero_coords = [
            (1, (0.18, 0.35, 0.31, 0.65), 0.245, 0.500),
            (2, (0.43, 0.35, 0.57, 0.65), 0.500, 0.500),
            (3, (0.68, 0.35, 0.82, 0.65), 0.755, 0.500),
        ]

        slot_idx = stuck % len(hero_coords)
        slot_num, area, cx, cy = hero_coords[slot_idx]
        is_hero_screen = self.is_epiphany_hero_screen(raw_img, state)
        kind_label = "选人" if is_hero_screen else "选牌"

        # 如果是选牌界面且未发生卡死，优先检测并选择「神闪」强化卡牌；其次按配队构建词条优选
        if not is_hero_screen and stuck == 0 and raw_img is not None:
            from ..core.features import detect_god_epiphany_card
            god_slot, god_det = detect_god_epiphany_card(raw_img)
            if god_slot is not None:
                slot_num = god_slot
                slot_idx = god_slot - 1
                _, area, cx, cy = hero_coords[slot_idx]
                logger.info(
                    f"【灵光一闪·神闪】发现场景存在「神闪」专属强化卡牌！"
                    f"卡牌 #{god_slot} 带有金色专属包边 (得分={god_det['gold']:.0f}) -> "
                    f"最高优先级选定第 {god_slot} 张神闪卡牌 (键盘 {god_slot} 号键)..."
                )
                try:
                    from ..core.sample_logger import SAMPLE_LOGGER
                    SAMPLE_LOGGER.log("epiphany_pick", slot=god_slot, god_flash=True, score=round(float(god_det.get("gold", 0)), 1))
                except Exception:  # noqa: BLE001
                    pass
            elif state is not None:
                cfg = getattr(self.ctx, "config", None) or {}
                from .target_manager import TargetManager, resolve_build_preferences
                bp = resolve_build_preferences(cfg)
                if bp.get("enabled", True) and cfg.get("mode") == "galaxy_disaster":
                    card_cols = [(0.10, 0.37), (0.37, 0.63), (0.63, 0.90)]
                    best_idx, best_score, best_hits = TargetManager.pick_best_column(
                        getattr(state, "targets", None) or [],
                        card_cols,
                        bp.get("epiphany_keywords", {}) or {},
                        y_range=(0.15, 0.86),
                    )
                    if best_idx is not None and best_score > 0:
                        slot_idx = best_idx
                        slot_num, area, cx, cy = hero_coords[slot_idx]
                        logger.info(
                            f"【灵光一闪·智能配卡】第 {slot_num} 张卡命中配队构建词条 {best_hits} (得分={best_score}) -> 优先选定第 {slot_num} 号位！"
                        )
                        try:
                            from ..core.sample_logger import SAMPLE_LOGGER
                            SAMPLE_LOGGER.log("epiphany_pick", slot=slot_num, god_flash=False, score=best_score, hits=best_hits)
                        except Exception:  # noqa: BLE001
                            pass

        if stuck > 0:
            logger.warning(
                f"【灵光一闪{kind_label}】上一位目标未成功推进 (stuck={stuck}) -> "
                f"智能轮换切换至第 {slot_num} 号位 (坐标: {cx:.3f}, {cy:.3f})..."
            )
        else:
            logger.info(
                f"【灵光一闪{kind_label}】默认选择第 {slot_num} 号位 (坐标: {cx:.3f}, {cy:.3f})..."
            )

        # 1. 优先发送官方编号快捷键 (键 1/2/3)，仅在卡住 >= 1 轮时补点槽位
        self.ctx.input.tap_card(slot_num, times=1, delay_after=0.35, label=f"【灵光一闪】按键{slot_num}")
        if stuck >= 1:
            self.ctx.input.click_area_rel(area[0], area[1], area[2], area[3], delay_after=0.45, label=f"【灵光一闪】第{slot_num}槽位")
        time.sleep(0.3)

        # 2. 按 ENTER 完成选择（仅在快捷键投递失败时回退鼠标）
        logger.info(f"【灵光一闪{kind_label}】已选中第 {slot_num} 号位，按 ENTER 完成选择...")
        if not self.ctx.input.tap_action("confirm", delay_after=1.2, label=f"【灵光一闪{kind_label}】确认(ENTER)"):
            self.ctx.input.click_area_rel(0.83, 0.88, 0.95, 0.96, delay_after=1.2, label=f"【灵光一闪{kind_label}】确认")
        return True

    @classmethod
    def is_attack_enter_screen(cls, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """
        Check if in-combat '⚔ 攻擊 / [ENTER]' attack initiation button is visible.
        主人 2026/10/11 规则与真机特征：
        "有时候进入战斗了已经是激活的R的状态，但是应该要点一下屏幕的，上面有一个攻击按钮，是enter按键，看看把这个适配一下"
        - 画面手牌上方中央显示「⚔ 攻擊」胶囊框，底部带有「ENTER」按钮指示 (rx: 0.500, ry: 0.858)。
        - 处于该状态时，无论原生 AUTO(R) 是否激活，游戏均暂停等待玩家发起攻击！
        """
        targets = (getattr(state, "targets", None) or []) if state is not None else []
        for t in targets:
            txt = (getattr(t, "text", "") or "").strip().upper()
            rx, ry = getattr(t, "center_rel", (0, 0))
            if 0.42 <= rx <= 0.58 and 0.81 <= ry <= 0.90:
                if any(w in txt for w in ["ENTER", "ENTE", "NTER"]):
                    return True
            if 0.40 <= rx <= 0.60 and 0.77 <= ry <= 0.86:
                if any(w in getattr(t, "text", "") for w in ["攻擊", "攻击"]):
                    corpus = " ".join(getattr(x, "text", "") for x in targets)
                    if "ENTER" in corpus.upper():
                        return True

        if raw_img is not None and raw_img.size > 0:
            from ..core.template_bank import BANK
            tpl = BANK.get("battle_attack_enter.png")
            if tpl is not None:
                h, w = raw_img.shape[:2]
                band = raw_img[int(0.80 * h):int(0.92 * h), int(0.40 * w):int(0.60 * w)]
                if band.shape[0] >= tpl.shape[0] and band.shape[1] >= tpl.shape[1]:
                    scale = h / 576.0
                    for s in (0.90, 1.0, 1.10):
                        ts = cv2.resize(tpl, (0, 0), fx=scale * s, fy=scale * s)
                        if band.shape[0] >= ts.shape[0] and band.shape[1] >= ts.shape[1]:
                            res = cv2.matchTemplate(band, ts, cv2.TM_CCOEFF_NORMED)
                            _, mv, _, _ = cv2.minMaxLoc(res)
                            if mv >= 0.72:
                                return True

        return False

    def handle_attack_enter(self, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """
        Handle in-combat '⚔ 攻擊 / [ENTER]' attack initiation:
        1. Send ENTER key to initiate attack sequence (官方快捷键：ENTER 攻擊).
        2. Click center attack button (0.500, 0.825).
        """
        logger.info("【战斗攻击】检测到屏幕中央「⚔ 攻擊 / [ENTER]」攻击确认按钮 -> 优先发送 ENTER 发起攻击...")
        if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【战斗】ENTER攻击"):
            self.ctx.input.click_rel(0.500, 0.825, delay_after=1.0, label="【战斗】点击攻擊按钮")
        return True

    @classmethod
    def is_card_discover_screen(cls, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """Check if in-combat card discovery / generation or hand-row discard selection modal is visible."""
        text_corpus = " ".join(state.raw_texts) if state else ""
        if any(w in text_corpus for w in ["卡牌獎勵", "卡牌奖励", "卡牌奖", "140pt", "無法獲得", "無法得"]):
            return False
        # 注意：手牌丢弃/选择弹窗（「選擇1張想要丟棄的卡牌 / 0/1 / 隱藏」）左侧同样可能带「ESC 取消選擇 / ENTER 使用卡牌」，
        # 绝不能因此一刀切 veto！仅在不含丢弃/选择提示时才因「取消選擇/使用卡牌」排除。
        _m_prog = re.search(r'\b([0-4])\s*/\s*([1-5])\b', text_corpus)
        _has_partial_prog = bool(_m_prog and int(_m_prog.group(1)) < int(_m_prog.group(2)))
        has_explicit_select_prompt = any(w in text_corpus for w in [
            "想要丟", "想要丢", "丟棄", "丢弃", "丟葉", "丢葉", "欲產生", "欲产生", "欲生成", "欲保留", "欲檢索", "欲检索",
            "消滅", "消灭", "消减", "消減", "想要消", "想消",
            "0/1", "0 / 1", "0/2", "0 / 2", "0/3", "0 / 3",
            "1/2", "1 / 2", "1/3", "1 / 3", "2/3", "2 / 3",
        ])
        if not has_explicit_select_prompt and any(w in text_corpus for w in ["取消選擇", "取消選", "取消撑", "取消选择", "使用卡牌"]):
            return False
        targets = getattr(state, "targets", None) or []
        has_hide_btn = any(
            (getattr(t, "text", "") or "").strip() in ("隱藏", "隐藏")
            and getattr(t, "center_rel", (0.0, 1.0))[1] < 0.30
            for t in targets
        )
        has_prompt_marker = (
            any(w in text_corpus for w in [
                "欲產生", "欲产生", "欲生成", "欲保留", "欲檢索", "欲检索",
                "欲丟棄", "欲丢弃", "欲消耗", "欲抽取",
                "丟棄", "丢弃", "丟葉", "丢葉", "想要丟", "想要丢",
                "消滅", "消灭", "消减", "消減", "想要消", "想消",
                "產生的卡牌", "产生的卡牌", "生成的卡牌", "保留的卡牌", "檢索的卡牌", "检索的卡牌"
            ]) or (
                any(w in text_corpus for w in ["最多", "最少"]) and any(w in text_corpus for w in ["卡牌", "卡", "牌"])
            ) or (
                _has_partial_prog
                and (has_hide_btn or any(w in text_corpus for w in ["全選", "全选", "請選擇", "请选择", "選撑", "选撑"]))
                and not any(w in text_corpus for w in ["0/4", "補充", "凭证", "憑證"])
            )
        )
        has_action_btn = has_hide_btn or any(w in text_corpus for w in ["ENTER", "選擇", "选择", "確認", "确认"])
        return has_prompt_marker and has_action_btn

    def handle_card_discover_selection(self, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """Handle in-combat card discovery / generation or hand-row discard/select modal."""
        text_corpus = " ".join(state.raw_texts) if state else ""
        ocr_targets = getattr(state, "targets", None) or []

        need_count = 1
        m_count = (
            re.search(r'最多\s*(\d+)\s*[张張]', text_corpus)
            or re.search(r'[請请]選[擇择]\s*(\d+)\s*[张張]', text_corpus)
            or re.search(r'[0-4]\s*/\s*([1-5])\b', text_corpus)
        )
        if m_count:
            try:
                need_count = max(1, min(5, int(m_count.group(1))))
            except Exception:
                need_count = 1

        is_hand_select = (
            any(w in text_corpus for w in [
                "丟棄", "丢弃", "丟葉", "丢葉", "想要丟", "想要丢", "棄牌", "弃牌", "全選", "全选",
                "消滅", "消灭", "消减", "消減", "想要消", "想消", "想要消滅", "想要消灭", "想消滅", "想消灭", "消耗", "捨棄", "舍弃",
            ])
            or bool(re.search(r'\d{1,2}\s*/\s*10', text_corpus))
        )

        if is_hand_select:
            # 2026/12/25 实机取证（20261225-095510_BATTLE_stuck5）：
            # 当界面处于 1/2 等半选状态时，再点 #1 会把已选的卡取消选中！
            # 若存在左上角【全選】(0.098, 0.145) 且需要多选，直接点【全選】-> 右下【✓ ENTER】一次搞定。
            if need_count >= 2 and any(w in text_corpus for w in ("全選", "全选")):
                logger.info(f"【战斗选牌·手牌】检测到【全選】按钮（需选 {need_count} 张）-> 点击左上【全選】+ 右下【✓ ENTER】确认...")
                self.ctx.input.click_rel(0.098, 0.145, delay_after=0.35, label="【战斗选牌·手牌】点击全選")
                if not self.ctx.input.tap_action("confirm", delay_after=0.45, label="【战斗选牌·手牌】ENTER确认"):
                    self.ctx.input.click_rel(0.916, 0.862, delay_after=0.9, label="【战斗选牌·手牌】点击確認")
                else:
                    self.ctx.input.click_rel(0.916, 0.862, delay_after=0.9, label="【战斗选牌·手牌】点击確認")
                return True
            logger.info(f"【战斗选牌·手牌】检测到手牌选择弹窗（需选 {need_count} 张），从底部手牌区选牌...")
            card_xs = []
            if ocr_targets:
                raw_xs = sorted([
                    t.center_rel[0] for t in ocr_targets
                    if 0.68 <= t.center_rel[1] <= 0.90 and 0.20 <= t.center_rel[0] <= 0.80
                ])
                clusters = []
                for x in raw_xs:
                    if not clusters or abs(x - clusters[-1][-1]) > 0.065:
                        clusters.append([x])
                    else:
                        clusters[-1].append(x)
                card_xs = [float(np.mean(c)) for c in clusters if len(c) >= 1]
            default_hand_xs = [0.250, 0.340, 0.430, 0.520, 0.610, 0.700]
            target_xs = card_xs if len(card_xs) >= need_count else default_hand_xs
            for idx in range(min(need_count, len(target_xs))):
                click_x = target_xs[idx]
                click_y = 0.810
                logger.info(f"【战斗选牌·手牌】点击选中第 {idx + 1} 张 (坐标: {click_x:.3f}, {click_y:.3f})...")
                self.ctx.input.click_rel(click_x, click_y, delay_after=0.35, label=f"【战斗选牌·手牌】第{idx+1}张")
                time.sleep(0.2)
            time.sleep(0.3)
            logger.info("【战斗选牌·手牌】手牌已选择，点击右下【✓ ENTER】确认...")
            if not self.ctx.input.tap_action("confirm", delay_after=0.45, label="【战斗选牌·手牌】ENTER确认"):
                self.ctx.input.click_rel(0.916, 0.862, delay_after=1.0, label="【战斗选牌·手牌】点击確認")
            else:
                self.ctx.input.click_rel(0.916, 0.862, delay_after=0.9, label="【战斗选牌·手牌】点击確認")
            return True

        logger.info("【战斗选牌】检测到局内卡牌产生/检索选择弹窗（请选择欲产生的卡牌）...")
        card_xs = []
        if ocr_targets:
            raw_xs = sorted([t.center_rel[0] for t in ocr_targets if 0.22 <= t.center_rel[1] <= 0.65 and 0.18 <= t.center_rel[0] <= 0.85])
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

    @classmethod
    def is_trial_guide_modal(cls, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """
        识别虚拟战术模拟等体验关卡开局/切换角色弹出的「角色指南 / 战斗员说明」全屏弹窗（右上角有 [X] 关闭按钮）。
        """
        text_corpus = " ".join(getattr(state, "raw_texts", None) or [])
        if not text_corpus or "EP" in text_corpus or "/10" in text_corpus:
            return False
        if any(k in text_corpus for k in ["推薦活動", "推荐活动", "虛擬戰術模擬", "虚拟战术模拟", "開始體驗", "开始体验", "前往救援", "MVP", "勝利", "胜利", "獲得道具", "获得道具"]):
            return False
        if any(k in text_corpus for k in ["卡牌費用反應", "卡牌费用反应", "疊加上限增加", "叠加上限增加"]):
            return True
        markers = [
            "心靈術士", "心灵术士", "決鬥家", "决斗家", "先鋒", "先锋",
            "控場師", "控场师", "遊俠", "游侠", "輔助", "辅助",
            "攻擊型", "攻擎型", "攻击型", "強化型", "强化型", "防禦型", "防御型", "輔助型", "辅助型", "平衡型",
            "額外打擊", "额外打击", "熱情", "热情", "冷靜", "冷静", "本能", "正義", "正义", "秩序", "虛空", "虚空",
            "高費用", "高费用", "疊加上限", "叠加上限", "戰鬥員", "战斗员", "說明", "说明", "獲取", "获取",
        ]
        hits = sum(1 for m in markers if m in text_corpus)
        return hits >= 2

    def close_trial_guide_modal(self, raw_img: Optional[np.ndarray] = None) -> bool:
        """关闭体验关卡「角色指南」弹窗（点击右上角 [X]，兼容 16:10 黑边窗口）。"""
        img = raw_img if raw_img is not None else (self.ctx.capture.capture() if getattr(self.ctx, "capture", None) else None)
        if img is not None and getattr(img, "size", 0) > 0:
            h, w = img.shape[:2]
            content_h = int(round(w * 9.0 / 16.0))
            y_off = max(0, (h - content_h) // 2) if h > content_h + 4 else 0
            if y_off == 0:
                content_h = h
            ry_close = (y_off + 0.048 * content_h) / h
        else:
            ry_close = 0.095
        logger.info(f"【体验关】检测到角色指南弹窗，点击右上角 [X] (0.958, {ry_close:.3f}) 关闭...")
        self.ctx.input.click_rel(0.958, ry_close, delay_after=1.2, label="【体验关】关闭角色指南[X]")
        return True

    def play_round(self, state: GameState, raw_img: Optional[np.ndarray] = None,
                   force_manual: bool = False, allow_enhance: bool = False) -> bool:
        """
        Execute one complete combat turn:
        1. Checks Auto Battle button:
           - If ACTIVE: DO NOT take over, let game native auto fight!
           - If INACTIVE: Click to activate.
           - If LOCKED (or force_manual / consecutive failures): Execute manual intelligent card play.
        """
        self.round_count += 1
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
        if raw_img is None or raw_img.size == 0:
            return False

        h, w = raw_img.shape[:2]
        text_corpus = " ".join(state.raw_texts)

        # 2026/12/25 实机取证（20261225-095933_BATTLE_stuck4）：
        # 误点敌人会展开左半屏「敌人详情面板」（弱點/行動次數/健康/此怪物受擊時），
        # 期间 1~10 与 E 全被吞掉，且战斗内 StuckGuard 不发 ESC，会永久空转。
        if (
            any(k in text_corpus for k in ("行動次數", "行动次数", "行動次数", "行动次數", "此怪物", "變異體", "变异体"))
            and any(k in text_corpus for k in ("弱點", "弱点", "健康", "虛弱", "虚弱", "瀕死", "濒死"))
        ):
            logger.info("【战斗自救】检测到左侧「敌人详情面板」遮挡出牌 -> 按 ESC 关闭并返回战斗...")
            self.ctx.input.tap_action("cancel", delay_after=0.6, label="【战斗】关闭敌人详情(ESC)")
            return True

        # 2026/12/19 P0：结束回合确认框「是否要在不使用它們的情況下結束這回合？」(ENTER 确认 / ESC 取消)。
        # 每回合首次进入 play_round 时先识别一次：若画面正停在该确认框（上一帧按 E 后 0.5s 内未及确认/慢帧），
        # 直接按 ENTER 确认，绝不把确认框当战斗画面再出一轮牌。
        if self.is_end_turn_confirm(raw_img, state):
            logger.info("【回合结束】检测到『是否要在不使用它們的情況下結束這回合？』确认框 -> 按 ENTER 确认结束回合...")
            self.ctx.input.tap_action("confirm", delay_after=1.2, label="【战斗】ENTER确认结束回合")
            return True
        # 2026/12/19 18:15 实机：强化卡「单卡展示弹窗」曾被当战斗盲按 20 轮 -> 一旦误进也先按 ENTER 关闭推进
        if self.is_epiphany_reveal_popup(raw_img, state):
            logger.info("【灵光展示】play_round 检测到强化卡展示弹窗 -> 按 ENTER 关闭推进（绝不出牌）...")
            self.ctx.input.tap_action("confirm", delay_after=1.1, label="【灵光展示】ENTER关闭")
            return True
        if self.is_equip_detail_popup(raw_img, state):
            # 2026/12/19 20:30 探针纠正：战后战利品「請選擇裝備。」领取页，ESC=返回会与结算页无限 ping-pong。
            #   正确动作：点右下【確認】(0.845, 0.954) 领取并推进。
            logger.info("【装备领取】play_round 检测到战利品『請選擇裝備。』领取页 -> 点击【確認】推进（绝不出牌）...")
            self.ctx.input.click_rel(0.845, 0.954, delay_after=1.3, label="【装备领取】点击確認")
            return True
        if self.is_copy_card_hero_screen(raw_img, state):
            # 2026/12/19 19:07 实机：Boss 战后「請選擇要複製卡牌的戰鬥員」被误判战斗中 → 静默 10 轮安全停止
            logger.info("【卡牌复制 -> 选人】play_round 检测到『請選擇要複製卡牌的戰鬥員』-> 选 1 号位并 ENTER 确认...")
            self.ctx.input.tap_card(1, times=1, delay_after=0.45, label="【卡牌复制】选1号位(键1)")
            self.ctx.input.tap_action("confirm", delay_after=1.2, label="【卡牌复制】ENTER确认")
            return True
        if self.is_copy_complete_popup(raw_img, state):
            # 2026/12/19 20:14 实机：卡牌復製完成双卡展示弹窗被误判战斗 100 分 → 盲出牌 10 轮
            logger.info("【卡牌複製完成】play_round 检测到双卡面展示弹窗 -> 按 ENTER 关闭推进（绝不出牌）...")
            self.ctx.input.tap_action("confirm", delay_after=1.1, label="【卡牌複製完成】ENTER关闭")
            return True
        if self.is_memory_process_screen(raw_img, state):
            # 2026/12/19 21:16 实机：「記憶加工」记忆强化三选一被误判战斗 100 分 → 盲出牌 10 轮
            logger.info("【記憶加工】play_round 检测到记忆强化三选一 -> 选 1 号位并 ENTER 確認（绝不出牌）...")
            self.ctx.input.tap_card(1, times=1, delay_after=0.4, label="【記憶加工】选1号位(键1)")
            self.ctx.input.tap_action("confirm", delay_after=1.2, label="【記憶加工】ENTER確認")
            return True
        # 单场战斗熔断：round_count 只在结算界面重置；若同一场战斗连续执行 >200 轮（正常 3-8 轮）
        # 说明画面卡在战斗态空转（既未胜也未败）→ 记录告警并停止智能出牌，交由看门狗/主人处理。
        if self.round_count > 200:
            if not getattr(self, "_round_limit_warned", False):
                self._round_limit_warned = True
                logger.error(f"【战斗熔断】同一场战斗已执行 {self.round_count} 轮仍未结束 -> 停止智能出牌，等待看门狗处理...")
            time.sleep(1.0)
            return True
        self._round_limit_warned = False

        # -------------------------------------------------------------
        # 0. Check if Epiphany (靈光一閃) is visible during combat
        # -------------------------------------------------------------
        if state.screen == ScreenState.EPIPHANY_SELECTION or self.is_epiphany_screen(raw_img, state):
            return self.handle_epiphany_selection(raw_img, state)

        # -------------------------------------------------------------
        # 0b. Check if In-Combat Card Discover/Generation Modal is visible
        # -------------------------------------------------------------
        if self.is_card_discover_screen(raw_img, state):
            return self.handle_card_discover_selection(raw_img, state)

        # -------------------------------------------------------------
        # 0c. Check if In-Combat Attack ENTER Button (⚔ 攻擊 / ENTER) is visible
        # -------------------------------------------------------------
        if self.is_attack_enter_screen(raw_img, state):
            return self.handle_attack_enter(raw_img, state)

        # -------------------------------------------------------------
        # 0d. Ensure 2X Battle Speed (CTRL) if visible and inactive
        # -------------------------------------------------------------
        self.ensure_battle_speed_2x(raw_img, state)

        # -------------------------------------------------------------
        # 0e. Recover if a previous action left an ENTER / ESC cancel confirmation modal open
        # -------------------------------------------------------------
        if "ESC" in text_corpus and any(w in text_corpus for w in ("取消選擇", "取消選", "取消撑", "取消选择")):
            # 若同时显示「ENTER 使用卡牌」，说明大招/卡牌已选中目标就绪！先按 ENTER 释放，避免把 900% 大招直接取消掉！
            has_use_card = any(w in text_corpus for w in ("使用卡牌", "使用卡"))
            if has_use_card and not getattr(self, "_just_tried_use_card", False):
                self._just_tried_use_card = True
                logger.info("【战斗自救】检测到「ENTER 使用卡牌」已就绪（大招/卡牌已锁定目标）-> 按 ENTER 立即释放！")
                self.ctx.input.tap_action("confirm", delay_after=0.9, label="【战斗】ENTER释放已选大招/卡牌")
                return True
            self._just_tried_use_card = False
            logger.warning("【战斗自救】检测到未取消的选牌/大招预览（ESC 取消選擇，可能 EP 不足）-> 仅点击【× 取消】退出（不补 ESC 防误开關卡資訊）")
            self.ctx.input.click_rel(0.105, 0.705, delay_after=0.45, label="【战斗自救】点击×取消")
            return True
        self._just_tried_use_card = False

        # -------------------------------------------------------------
        # 0f. Recover if Enemy/Unit Info Panel is open on left half (blocks 1..9 card play & E!)
        # -------------------------------------------------------------
        if any(w in text_corpus for w in ("剩餘行動", "剩余行动", "此怪物受擊", "此怪物受击", "所受傷害量", "所受伤害量", "傷害量增加", "伤害量增加", "審判的試煉", "审判的试炼")) and not any(w in text_corpus for w in ("配置隊伍", "配置队伍")):
            logger.warning("【战斗自救】检测到左侧「敌人详情面板」展开（会拦截 1~9 出牌与 E 结束回合）-> 点击空白区关闭...")
            self.ctx.input.click_rel(0.58, 0.16, delay_after=0.4, label="【战斗自救】点击空白关闭敌人详情")
            return True

        # -------------------------------------------------------------
        # 1. Check Native Auto Battle Status
        # -------------------------------------------------------------
        if force_manual:
            auto_status = 'LOCKED'
        else:
            auto_status = self.inspect_auto_battle_status(raw_img)

        if auto_status == 'ACTIVE':
            self._auto_try_fails = 0
            self._auto_was_active = True
            logger.info("【战斗托管】原生【自动战斗】运行中 (金色高亮)，脚本处于观战状态...")
            time.sleep(0.55)
            return True

        if auto_status == 'INACTIVE':
            # 防动画闪烁误切换：若上一帧还是 ACTIVE，先等 0.6s 复检一次，避免单帧暗掉时把 AUTO 关掉
            if self._auto_was_active:
                time.sleep(0.6)
                recheck = self.ctx.capture.capture()
                if recheck is not None:
                    st2 = self.inspect_auto_battle_status(recheck)
                    if st2 == 'ACTIVE':
                        self._auto_try_fails = 0
                        logger.info("【战斗托管】原生【自动战斗】运行中 (复检恢复高亮)...")
                        time.sleep(1.0)
                        return True
                    if st2 == 'LOCKED':
                        auto_status = 'LOCKED'
                    raw_img = recheck

        if auto_status == 'INACTIVE':
            logger.info("【战斗状态】检测到原生【自动战斗】未激活，正在激活 AUTO...")
            _x1, _y1, _x2, _y2, rx_auto, ry_auto = self._locate_auto_roi(raw_img)

            # 1. 优先点击真实的 ⚔ AUTO 图标（绝不点到旁边的 ⏩ CTRL）
            self.ctx.input.click_rel(rx_auto, ry_auto, delay_after=0.6, label="【战斗】激活AUTO(点击)")
            recheck_img = self.ctx.capture.capture()
            if recheck_img is not None:
                st_after_click = self.inspect_auto_battle_status(recheck_img)
                if st_after_click == 'ACTIVE':
                    self._auto_try_fails = 0
                    self._auto_was_active = True
                    logger.info("【战斗托管】成功激活原生【自动战斗】！由游戏原生托管出牌，脚本处于观战状态...")
                    time.sleep(1.5)
                    return True
                if st_after_click == 'LOCKED':
                    auto_status = 'LOCKED'

            # 2. 若点击未生效，尝试 R 快捷键
            if auto_status != 'LOCKED':
                self.ctx.input.tap_action("auto_battle", delay_after=0.6, label="【战斗】激活AUTO(R键)")
                recheck_img = self.ctx.capture.capture()
                if recheck_img is not None:
                    new_status = self.inspect_auto_battle_status(recheck_img)
                    if new_status == 'ACTIVE':
                        self._auto_try_fails = 0
                        self._auto_was_active = True
                        logger.info("【战斗托管】成功激活原生【自动战斗】(R键)！由游戏原生托管出牌，脚本处于观战状态...")
                        time.sleep(1.5)
                        return True
                    elif new_status == 'LOCKED':
                        auto_status = 'LOCKED'
                    else:
                        self._auto_try_fails += 1
                        if self._auto_try_fails >= 2:
                            logger.warning("【自动战斗】连续两次无法开启原生AUTO，判定为禁止自动战斗场景，转入智能手动出牌")
                            auto_status = 'LOCKED'

        if auto_status == 'LOCKED':
            self._auto_try_fails = 0
            self._auto_was_active = False

        # 普通战斗绝不手动出牌！只有被锁（LOCKED）才允许进入智能出牌
        if auto_status != 'LOCKED':
            logger.info("【战斗托管】原生【自动战斗】正在启动中 (等待开场动画就绪)...")
            time.sleep(1.0)
            return True

        logger.info("【特殊战斗】检测到【自动战斗】带锁 (特殊/Boss场景，禁止原生Auto)！转入全自动智能出牌逻辑...")
        non_battle_tokens = (
            "休息", "体息", "安全區域", "安全区", "冥想", "訓練", "訓鍊",
            "無法使用", "无法使用", "德朗商店", "提煉", "提炼", "提烦",
            "獨特卡牌平均", "独特卡牌平均", "使用商店", "信用點數", "信用点数",
            "靈光一閃卡牌", "灵光一闪卡牌", "點擊畫面", "点击画面",
            "繼續進行", "继续进行", "保存材料", "採集行動", "采集行动",
            "派遣支援", "探索結果", "探索结果", "存檔資料", "存档资料",
        )
        state_corpus = " ".join(getattr(state, "raw_texts", None) or [])
        _guard_corpus = re.sub(r"提[煉炼烦練]匣", "", state_corpus)
        _has_hand_hud = bool(re.search(r"\b\d{1,2}\s*/\s*10\b", state_corpus))
        if not _has_hand_hud and any(k in _guard_corpus for k in non_battle_tokens):
            logger.warning(f"【战斗护栏】检测到非战斗词条 -> 立即中止手动出牌，交回场景路由！")
            return False
        logger.info(f"【智能出牌】执行出牌回合 (第 {self.round_count} 轮)...")

        # -------------------------------------------------------------
        # 1.5 先读「自我意識點數（EP）」——决定这一轮能出什么
        # 主人 2026/10/6：EP 不够时按卡/技能会弹出「自我意識點數不足」并卡死，
        # 所以这里先算清预算：技能/卡牌只在**买得起**时才按。
        # -------------------------------------------------------------
        _ep_targets = getattr(state, "targets", None)
        ep = self.parse_ep(_ep_targets)
        skill_costs = self.parse_skill_costs(_ep_targets)
        # 2026/12/20 LV130 实机：整屏 OCR 读不到装饰字体的 EP 当前值 / F1~F3 费用。
        # 仅在这两项缺失时补一次「左侧 HUD 条 2x 放大 OCR」（提权实机裁图实证可读 EP 2 / 费 3,5,6）。
        if ep is None or len(skill_costs) < 3:
            _zoom_targets = self.read_left_hud_targets(raw_img)
            _ep_zoom = self.parse_ep(_zoom_targets)
            _costs_zoom = self.parse_skill_costs(_zoom_targets)
            if _ep_zoom is not None:
                ep = _ep_zoom
            if _costs_zoom:
                skill_costs = {**skill_costs, **_costs_zoom}
            if _ep_zoom is not None or _costs_zoom:
                logger.info(f"【智能出牌】左侧HUD 2x放大OCR补读: EP={_ep_zoom} 费用={_costs_zoom}")
        if ep is None:
            # 2026/12/20 P0：旧逻辑 EP 读不到时按 99 放行 → 19:23:29~19:24:02 连续 5 轮在 EP 明显不足时盲按 F2/F1，
            # F1 放空只能事后点 × 取消（19:24:16）。读不到点数时**不盲放 F 技能**，只打手牌（卡牌行动值另有试探）。
            ep_budget = self.ep_budget_for_skills(ep)
            logger.warning("【智能出牌】没读到 EP（自我意識點數，含2x补读）-> 本轮**不按 F 技能**（不盲放），只按手牌试探出牌")
        else:
            ep_budget = ep
            logger.info(f"【智能出牌】当前 EP（自我意識點數）= {ep}；技能费用读取: {skill_costs or '未读到(用保守门槛)'}")

        # 出牌预算：**卡牌用的是"行动值"（画面中间那个大数字），不是左侧 EP**。
        # 主人 2026/10/6 说明：左侧 EP 随时间变化(最大 7)供技能用；中间数字(如 3)是卡牌行动值。
        # ⚠️ 这两个大数字都是装饰字体，OCR 读不出来 -> 卡牌预算走"**试探**"：
        #    逐张打，打到游戏提示「點數不足」就 ESC 收手，**能打的都打完**（修掉"牌没打完就退出"）。
        card_budget = 99
        card_budget_known = False

        # -------------------------------------------------------------
        # 2. Left Character Skills Rotation (1 -> 2 -> 3)——只在 EP 够时按
        # -------------------------------------------------------------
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

        if lit_heroes:
            # 按已知费用从低到高排序（优先放 2~3 费小大招，避免先撞 6 费大招浪费时间）
            ordered_slots = sorted(
                range(3),
                key=lambda off: (skill_costs.get((self.hero_rot_idx + off) % 3 + 1, self.SKILL_MIN_EP), off),
            )
            for offset in ordered_slots:
                cand_slot = (self.hero_rot_idx + offset) % 3 + 1
                match = next((m for m in lit_heroes if m[0] == cand_slot), None)
                if match:
                    slot_num, cx_rel, cy_rel = match
                    need = skill_costs.get(slot_num, self.SKILL_MIN_EP)
                    _ok_skill, _why = self.should_try_hero_skill(ep if ep is not None else None, skill_costs.get(slot_num))
                    if not _ok_skill:
                        logger.info(f"【战斗技能】{slot_num} 号位技能 ({_why}) -> **跳过不按**（避免空放/点数不足卡死）")
                        continue
                    logger.info(f"【战斗技能】触发 {slot_num} 号位角色技能（键盘优先：F{slot_num}，"
                                f"需 {need} 点，剩余 EP={ep_budget}，按 1->2->3 轮转）...")
                    if not self.ctx.input.tap_hero_skill(slot_num, delay_after=0.45):
                        self.ctx.input.click_rel(cx_rel, cy_rel, delay_after=0.4)
                    # 单体自我意识技能（如白夜明滅）按 F1/F2/F3 后会进入目标锁定态（ENTER 使用卡牌 / ESC 取消選擇），
                    # 先按 ENTER 尝试释放；若 EP 不足导致释放失败，必须立刻点【× 取消】退出锁定态，
                    # 否则大招预览框会一直卡住，导致本回合所有 1~10 手牌与 E 结束回合全部失效！
                    self.ctx.input.tap_action("confirm", delay_after=0.6, label=f"【战斗技能】ENTER确认释放F{slot_num}")
                    post_skill_img = self.ctx.capture.capture()
                    if post_skill_img is not None:
                        left_crop = post_skill_img[int(0.18 * h):int(0.76 * h), int(0.02 * w):int(0.18 * w)]
                        left_txts = " ".join(t.text for t in self.ctx.vision.locate_all_texts(left_crop, min_score=0.4))
                        if any(k in left_txts for k in ("取消選擇", "取消选择", "取消", "使用卡牌")):
                            logger.warning(f"【战斗技能】F{slot_num} 释放未生效（EP 不足或目标无效）-> 仅点【× 取消】退回出牌态（不补 ESC）！")
                            self.ctx.input.click_rel(0.105, 0.705, delay_after=0.45, label="【战斗技能】EP不足点×取消")
                    ep_budget = max(0, ep_budget - need)
                    self.hero_rot_idx = slot_num % 3
                    break

        # -------------------------------------------------------------
        # 3. Hand Card Layout & Identification
        # -------------------------------------------------------------
        sorted_cards, hand_known, _, _, status = self._analyze_hand_cards(
            state, raw_img, allow_enhance=allow_enhance, log_steps=True
        )
        if status == "aborted":
            return False
        if status == "dealing":
            logger.info("【智能出牌】当前手牌 00/10（开场动画/发牌中或敌方回合），等待手牌就绪...")
            time.sleep(0.8)
            return True

        play_queue = []
        for c in sorted_cards:
            # 主人 2026/10/6 的出牌规则：
            #   ① **0 费牌优先**（含 0 费核心强化，最重要）② 然后 1 费攻击/技能 ③ 没有 1 费再找 2 费
            #   ④ 默认不打非 0 费强化牌；若 allow_enhance=True（如剧情试玩/Boss机制），允许打出强化牌
            # 2026/12/19 P0：片鱗：明/暗 是合体素材，无明滅劍在手时保留不单独打出（combat-audit 实锤）
            if c.get("hold") or c.get("tactical_tag") == "SPLIT_MATERIAL":
                logger.info(f"【自动出牌】#{c['index']} 是片鱗合体素材 -> 保留等合体明滅劍，不单独打出")
                continue
            if c['type'] == 'ENHANCE' and not allow_enhance and c.get('cost') != 0:
                logger.info(f"【自动出牌】#{c['index']} 是强化牌 -> 按规则**跳过**（不打强化）")
                continue
            # 类型优先级：攻击 > 技能 (> 强化 when allow_enhance or 0-cost)
            allowed_types = ('ATTACK', 'SKILL', 'ENHANCE') if (allow_enhance or c.get('cost') == 0) else ('ATTACK', 'SKILL')
            if c['type'] not in allowed_types:
                continue
            # 行动值预算：读不到（装饰字体 OCR 认不出）时按 99 放行，靠下面的"试探 + ESC 收手"兜住
            need = c['cost'] if isinstance(c.get('cost'), int) else 1
            if need > card_budget:
                logger.info(f"【自动出牌】#{c['index']} 需要 {need} 点行动值，剩余 {card_budget} -> 跳过")
                continue
            play_queue.append(c)
            card_budget -= max(0, need)
            if len(play_queue) >= self.MAX_PLAY_PER_TURN:      # 最多 10 张（游戏手牌上限）
                break
        if play_queue:
            logger.info("【自动出牌】本轮出牌顺序: " + " -> ".join(
                f"#{c['index']}({c['type']},{c['cost']}费)" for c in play_queue))
        logger.info(f"【自动出牌】本轮计划打出 {len(play_queue)} 张")

        # -------------------------------------------------------------
        # 4. 按编号出牌（键盘优先）+ **试探**：打到点数不足就 ESC 收手
        # 主人 2026/10/6 确认键盘更准：每张手牌上方圆圈标着位次，官方快捷键「使用N號卡牌 = 1~9、0(=10號)」，
        # 且**要按两下**（选中+确认）。
        # ⚠️ 卡牌的行动值/EP 都是装饰字体、OCR 读不出来 -> 逐张试探：
        #    打完一张就复查画面，若出现「點數不足」就按 ESC 取消并结束本轮出牌。
        #    这样"能打的牌一定都打完"（修掉之前"牌没打完就退出"的 bug）。
        # -------------------------------------------------------------
        played = 0
        # 主人 2026/12/19 修：hand_count 是幽灵变量（_analyze_hand_cards 并不返回它），
        # 之前 hand_known=False 时条件短路侥幸不炸；OCR 一读到手牌数就 NameError 崩掉整局。
        # sorted_cards 即全部手牌位（未过滤），len() 就是本轮手牌数。
        cur_hand_count = len(sorted_cards) if hand_known else None
        # 2026/12/19 P0：行动值/EP 读不到时 card_budget_known=False，原代码只在「點數不足」时才复查，
        # 且手牌左移补偿被 `if not card_budget_known` + 旧 ROI(0.87~0.96 读不到 ry≈0.972 的计数) 双重挡住 →
        # 打出一张后后续编号整体偏一位，连按错牌。现在：始终复查计数(独立底栏 ROI 0.94~0.995)，
        # 只要计数减少就按差值左移队列；若该牌完全没生效（计数不变且无弹窗）最多重试 1 次。
        _probe_fail_streak = 0
        _stuck_cards = 0
        from ..core.timing import wait_until_changed as _wait_changed
        for q_i, c in enumerate(play_queue):
            play_idx = max(1, min(self.MAX_HAND, int(c['index'])))
            c_desc = f"#{play_idx} [{c['type']}:{c['title'] or '手牌'}] (费用={c['cost']})"
            logger.info(f"【自动出牌】按编号打出 {c_desc}（键盘 {play_idx} 号键，按两下）...")
            self.ctx.input.tap_card(play_idx, delay_after=(0.22 if hand_known else 0.16),
                                    label=f"【战斗】出牌 {c_desc} (键 {play_idx})")
            played += 1

            # OK-script 风格：短轮询等画面变化（一变立刻下一步），替代盲目固定 sleep(0.3)
            _cap = getattr(self.ctx, "capture", None)
            probe = None
            if _cap is not None:
                if type(self.ctx.input).__name__ == "RecordingInput":
                    probe = _cap.capture()
                else:
                    _, probe = _wait_changed(_cap, raw_img, timeout=0.35, interval=0.06, threshold=2.0)
            if probe is not None and getattr(probe, "size", 0):
                ph, pw = probe.shape[:2]
                # 1) 先只读底部独立手牌计数 ROI（0.94~0.995，极小图 <35ms）：
                #    只要手牌数干净地减少了，说明牌已成功离手打出，直接跳过顶部弹窗 OCR（省 50%+ OCR！）
                new_cnt = None
                try:
                    cnt_crop = probe[int(0.94 * ph):int(0.995 * ph), int(0.38 * pw):int(0.62 * pw)]
                    cnt_txts = self.ctx.vision.locate_all_texts(cnt_crop, min_score=0.25)
                    for ct in cnt_txts:
                        mc = re.search(r'(\d{1,2})\s*/\s*(\d{1,2})', ct.text or "")
                        if mc and int(mc.group(2)) <= 12:
                            new_cnt = int(mc.group(1))
                            break
                except Exception:  # noqa: BLE001
                    new_cnt = None
                if new_cnt is not None and cur_hand_count is not None and new_cnt < cur_hand_count:
                    shift = cur_hand_count - new_cnt
                    cur_hand_count = new_cnt
                    _probe_fail_streak = 0
                    for rem in play_queue[q_i + 1:]:
                        if rem['index'] > play_idx:
                            rem['index'] = max(1, rem['index'] - shift)
                    if new_cnt == 0:
                        logger.info("【自动出牌】手牌已全部打空 (0/10)，提前结束本轮出牌！")
                        break
                    continue

                # 2) 手牌数没减少（或读不到）时，再检查顶部是否弹出了「點數不足 / 选牌 / 丢牌」弹窗
                try:
                    region = probe[int(0.12 * ph):int(0.34 * ph), int(0.22 * pw):int(0.78 * pw)]
                    pt = self.ctx.vision.locate_all_texts(region, min_score=0.4)
                    pc = " ".join(getattr(t, "text", "") or "" for t in pt)
                except Exception:  # noqa: BLE001
                    pc = ""
                if any(w in pc for w in ("點數不足", "点数不足")):
                    logger.warning(f"【自动出牌】第 {played} 张出不起（游戏提示『點數不足』）-> "
                                   f"按 ESC 取消，本轮不再出牌（已出 {played - 1} 张）")
                    self.ctx.input.tap_action("cancel", delay_after=0.5, label="【战斗】取消選擇(ESC)")
                    break
                if any(w in pc for w in ("想要丟", "想要丢", "丟棄", "丢弃", "欲產生", "欲产生", "欲生成", "欲檢索", "欲检索", "0/1", "0/2", "0/3", "隱藏", "隐藏")):
                    logger.info("【自动出牌】检测到出牌触发了选牌/丢牌弹窗 -> 暂停本轮出牌交由选牌处理器完成（绝不误按 E 结束回合）！")
                    return True
                if new_cnt is not None and cur_hand_count is not None and new_cnt == cur_hand_count and not pc.strip():
                    _stuck_cards += 1
                    # 牌没有离手：可能是动画未完成/第一下被吃掉，重试一次同编号（最多连续 1 次）
                    if _probe_fail_streak < 1 and played < self.MAX_PLAY_PER_TURN:
                        _probe_fail_streak += 1
                        time.sleep(0.18)
                        logger.warning(f"【自动出牌】{c_desc} 按下后手牌数仍为 {new_cnt}/{cur_hand_count}（未生效）-> 重试一次...")
                        self.ctx.input.tap_card(play_idx, delay_after=0.22,
                                                label=f"【战斗】重试出牌 {c_desc} (键 {play_idx})")
                    else:
                        logger.warning(f"【自动出牌】{c_desc} 重试后仍未生效 -> 跳过该牌不推进编号...")
                else:
                    _probe_fail_streak = 0

        # -------------------------------------------------------------
        # 5. 同手牌连卡自救 + 结束回合（键盘 E）
        # -------------------------------------------------------------
        # 实机发现 (2026/12/26 LV.110 崩潰态)：同一手牌连续多轮无变化时，
        # 可能卡在某张牌悬停瞄准/选牌预览，或 keyboard E 被忽略 -> 逐级用 ENTER / ESC / 点击右下 ✓(E) 脱困。
        _hand_sig = (
            cur_hand_count,
            tuple((c.get("index"), (c.get("title") or "")[:6]) for c in (sorted_cards or [])),
        )
        # 2026/12/26 实机 16:45-16:47 & 17:32（turn 63->70 连卡 8+ 轮）：
        # 1) OCR 噪声（状熊/状燕/状您）导致精确 _hand_sig 每轮清零；
        # 2) 当底部计数读不到或顶部区域有任意杂字(pc.strip())时，_stuck_cards 也为 0，导致 _mostly_stuck 也不触发。
        # 现在叠加 _same_cnt_streak：只要手牌数与出牌顺序(play_queue indices)连续 >=3 轮完全相同，同样触发脱困阶梯。
        _last_cnt = getattr(self, "_last_hand_cnt", None)
        _play_order = tuple(int(c.get("index", 0)) for c in (play_queue or []))
        _last_play_order = getattr(self, "_last_play_order", None)
        if cur_hand_count is not None and _last_cnt == cur_hand_count and _last_play_order == _play_order and played > 0:
            self._same_cnt_streak = int(getattr(self, "_same_cnt_streak", 0) or 0) + 1
        else:
            self._same_cnt_streak = 0
        self._last_play_order = _play_order
        _mostly_stuck = (
            cur_hand_count is not None
            and _last_cnt == cur_hand_count
            and played >= 2
            and _stuck_cards >= max(1, played - 1)
        )
        if (getattr(self, "_last_hand_sig", None) == _hand_sig and played > 0) or _mostly_stuck:
            self._same_hand_streak = int(getattr(self, "_same_hand_streak", 0) or 0) + 1
        else:
            self._last_hand_sig = _hand_sig
            self._same_hand_streak = 0
        self._last_hand_cnt = cur_hand_count
        _sc_streak = int(getattr(self, "_same_cnt_streak", 0) or 0)
        _sh_streak = int(getattr(self, "_same_hand_streak", 0) or 0)
        if _sc_streak >= 3:
            _sh_streak = max(_sh_streak, _sc_streak - 1)
        if _sh_streak >= 2:
            logger.warning(f"【战斗自救】相同手牌已连续 {_sh_streak} 轮无变化 (cnt_streak={_sc_streak}, stuck_cards={_stuck_cards}) -> 执行脱困动作...")
            if _sh_streak == 2:
                self.ctx.input.tap_action("confirm", delay_after=0.35, label="【战斗自救】ENTER释放悬停牌")
                self.ctx.input.click_rel(0.903, 0.870, delay_after=0.5, label="【战斗自救】点击右下✓结束回合")
            elif _sh_streak == 3:
                self.ctx.input.tap_action("cancel", delay_after=0.3, label="【战斗自救】ESC取消选牌/悬停")
                self.ctx.input.click_rel(0.903, 0.870, delay_after=0.5, label="【战斗自救】点击右下✓结束回合")
            else:
                # 尝试打出被保留的 #1/#5（片鱗素材或崩潰解除卡）并直接点右下 ✓
                for _c in (sorted_cards or []):
                    _idx = max(1, min(self.MAX_HAND, int(_c.get("index", 1))))
                    self.ctx.input.tap_card(_idx, delay_after=0.22, label=f"【战斗自救】尝试打出 #{_idx}")
                    self.ctx.input.tap_action("confirm", delay_after=0.18, label="【战斗自救】ENTER确认")
                self.ctx.input.click_rel(0.903, 0.870, delay_after=0.55, label="【战斗自救】点击右下✓结束回合")
                return True

        logger.info(f"【回合结束】本轮已出 {played} 张 -> 按 E 键结束回合（官方快捷键：結束回合）...")
        self.ctx.input.tap_action("end_turn", delay_after=0.45, label="【战斗】结束回合(E键)")
        # 2026/12/19 P0：手里还有牌时按 E 会弹确认框「是否要在不使用它們的情況下結束這回合？」(ENTER 确认 / ESC 取消)。
        # 这里用 wait_until_changed 等待确认框或敌方回合画面出现，响应更快。
        try:
            _cap = getattr(self.ctx, "capture", None)
            if _cap is not None and type(self.ctx.input).__name__ != "RecordingInput":
                _, confirm_img = _wait_changed(_cap, raw_img, timeout=0.65, interval=0.08, threshold=2.0)
            else:
                confirm_img = _cap.capture() if _cap is not None else None
            if confirm_img is not None and getattr(confirm_img, "size", 0):
                ch, cw = confirm_img.shape[:2]
                mid = confirm_img[int(0.25 * ch):int(0.62 * ch), int(0.22 * cw):int(0.78 * cw)]
                cts = self.ctx.vision.locate_all_texts(mid, min_score=0.4) or []
                ccorpus = " ".join((getattr(t, "text", "") or "") for t in cts)
                if any(w in ccorpus for w in ("結束這回合", "结束这回合", "不使用它們", "不使用它们", "不使用他们", "目前還有可用", "目前还有可用", "目前遗有可用")) or (
                    "ENTER" in ccorpus.upper() and "取消" in ccorpus
                ):
                    logger.info("【回合结束】检测到『是否要在不使用它們的情況下結束這回合？』确认框 -> 按 ENTER 确认结束回合...")
                    self.ctx.input.tap_action("confirm", delay_after=0.7, label="【战斗】ENTER确认结束回合")
        except Exception:  # noqa: BLE001
            pass
        return True

    def check_battle_ended(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Check if combat has concluded (Victory settlement, loot acquisition, or clear).
        If post-battle loot screen has no choices, automatically click orange [獲得] button.
        """
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
        if raw_img is None or raw_img.size == 0:
            return False

        h, w = raw_img.shape[:2]
        text_corpus = " ".join(state.raw_texts)

        # 0. Check if Epiphany (靈光一閃) is visible in post-battle settlement
        if state.screen == ScreenState.EPIPHANY_SELECTION or self.is_epiphany_screen(raw_img, state):
            logger.info("【结算灵光一闪】战后结算触发靈光一閃！按规则直接选择第 1 张牌 (坐标: 0.245, 0.500)...")
            self.handle_epiphany_selection(raw_img, state)
            return True

        # 1. Check for bright orange [獲得] button at bottom-right (rx: 0.78~0.98, ry: 0.86~0.96)
        crop_btn = raw_img[int(0.85 * h):int(0.96 * h), int(0.75 * w):int(0.98 * w)]
        hsv = cv2.cvtColor(crop_btn, cv2.COLOR_BGR2HSV)
        mask_orange = cv2.inRange(hsv, np.array([8, 120, 120]), np.array([25, 255, 255]))
        has_orange_btn = np.count_nonzero(mask_orange) >= 2000

        is_loot_screen = has_orange_btn or any(w in text_corpus for w in ["戰鬥結束", "战斗结束", "信用點", "信用点", "獲得", "获得"])

        if is_loot_screen:
            logger.info("【战斗结算】检测到战后战利品/结算画面...")

            # Check if there are cards/relics choices to pick in center (ry: 0.35~0.75, rx: 0.20~0.80)
            choice_words = ["选择", "選擇", "三选一", "替換", "替换"]
            has_choices = any(w in text_corpus for w in choice_words)

            if has_choices:
                logger.info("【战斗结算】检测到待选卡牌/遗物，默认选择第 1 项...")
                self.ctx.input.click_area_rel(0.26, 0.40, 0.40, 0.60, delay_after=0.8, label="【结算】选择第1项")

            # "如果没有选择的内容，那么就点获取"
            logger.info("【战斗结算】按 ENTER / 点击右下角橙色【獲得】按钮领取所有奖励...")
            self.ctx.input.tap_action("confirm", delay_after=0.6, label="【结算】ENTER獲得")
            self.ctx.input.click_area_rel(0.84, 0.88, 0.94, 0.95, delay_after=0.8, label="【结算】獲得奖励")
            self.round_count = 0
            return True

        # 2. Check standard victory settlement screen
        if state.screen == ScreenState.VICTORY_SETTLEMENT or any(w in text_corpus for w in ["獲得分數", "获得分数", "胜利", "VICTORY"]):
            logger.info("【战斗结算】检测到关卡胜利结算，点击确认退回外层...")
            confirm_btn = (state.get_element("確認") or state.get_element("确认") or 
                           state.get_element("確定") or state.get_element("完成"))
            if confirm_btn:
                self.ctx.input.click_target(confirm_btn, delay_after=1.8)
            else:
                self.ctx.input.click_area_rel(0.83, 0.88, 0.93, 0.94, delay_after=2.0, label="【结算】确认完成")
            self.round_count = 0
            return True

        return False
