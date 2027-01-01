"""
Phase 10: NodeDecisionEngine
Implements business handling for Event, Shop, and Camp/Safe Area.
Fully aligned with user rules:
1. Camp/Bonfire:
   - Must choose Free Rest [休息 (免費)] at (rx: 0.334, ry: 0.735)
   - Click [確認] confirmation button at (rx: 0.660, ry: 0.670)
   - Click orange [▷ 離開] exit button at (rx: 0.885, ry: 0.915) to leave
2. In-room Exit:
   - Any combat, camp, or event screen showing the orange arrow button [▷ 離開 / 獲得] is automatically clicked to leave.
"""

import time
import logging
import cv2
import re
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
from ..fsm.engine import FSMContext
from ..state.screen_state import GameState, ScreenState
from ..router.scene_types import SceneType
from .target_manager import TargetManager, resolve_build_preferences
from .action_runner import ActionLadder, Attempt, StuckDetector
from ..rl.run_state import LIVE_RUN_STATE
from ..core.keys import KEYS

logger = logging.getLogger("NodeEngine")

class NodeDecisionEngine:
    _tpl_recommend_badge_cache = None

    # 探索/交互的「升级阶梯」：先换目标，再换手段。
    # 目的：任何一步只要画面真的变了就回到第 1 步；若整条阶梯都点不动，
    # 也不会像以前那样同一坐标空点到 Watchdog STOP。
    #
    # ⚠️ 2026/10/6 主人定的规则（有游戏截图证据）：
    #   - **探索交互点 = F1/F2/F3**（场景里的放大镜图标旁边就标着 `F1`；"有几个就是 F 几"）
    #   - **事件选项框 = 1/2/3**（框上有编号）
    #   - **确认/下一步 = ENTER**
    # 这几条同时解决了"世界空间交互点不动"的老大难：**根本不用点它，按键就行**。
    _EVT_LADDER = (
        ("按 F1 触发 1 号交互点（键盘优先）", "key", "F1"),
        ("按 F2 触发 2 号交互点", "key", "F2"),
        ("按 F3 触发 3 号交互点", "key", "F3"),
        ("改用鼠标点击第 1 个搜索气泡 [🔍]（回退）", "bubble", 0),
        ("改用 SPACE 推进对白/演出", "key", "SPACE"),
        ("点击气泡正下方地面发光物", "ground", 0),
        ("按 Z 跳过剧情（官方快捷键）", "key", "Z"),
    )
    _EVT_KEY_LABELS = {"F1": "【探索】交互点 1 (F1)",
                       "F2": "【探索】交互点 2 (F2)",
                       "F3": "【探索】交互点 3 (F3)",
                       "SPACE": "【剧情】推进台词 (SPACE)",
                       "Z": "【剧情】跳过 (Z)"}

    # 64x36 灰度小图当画面指纹；实测同一幕的雾/呼吸动画漂移约 1.2~1.7，故阈值取 4.0
    _EVT_SIG_W = 64
    _EVT_SIG_H = 36
    _EVT_SAME_SCENE_TOL = 4.0

    # 【仅局内搜索图标专用】点击参数（其它所有点击仍走 input.py 的默认值，行为不变）
    # 不动真实光标、不抢前台，只发窗口消息。
    _BUBBLE_CLICK_PRESS_MS = 80       # 每次按下 -> 抬起的时长（≈人点 50~120ms）
    # ⚠️ 真机观察：主人发现"把真实鼠标移到问号上，那几下点击才生效；不移过去没反应"。
    # 说明场景里的问号是**世界空间**交互（可能靠 hover 状态/射线拾取），比界面按钮更挑。
    # 因此这里把前置时间从 120ms 提到 300ms，并让 input.click_client 走「人手式靠近」
    # （先发一个偏离几十像素的中间点，再发目标点，最后按下）——**依然不移动真实光标**。
    # 若这样仍不生效，下一步需要主人决定是否允许"临时移动真实光标再复位"。
    _BUBBLE_CLICK_MOVE_GAP_MS = 300   # 移动 -> 第一次按下（含两段 move + 更多帧时间）
    _BUBBLE_CLICK_COUNT = 3           # 在同一个点上快速连点几次
    _BUBBLE_CLICK_GAP_MS = 110        # 连点之间的间隔（≈人手双击节奏）

    def __init__(self, ctx: FSMContext, target_mgr: TargetManager, config: Dict[str, Any]):
        self.ctx = ctx
        self.target_mgr = target_mgr
        self.config = config
        # 「是否还停在同一幕」的检测状态（见 _event_scene_same）
        self._stuck_det = StuckDetector(tol=self._EVT_SAME_SCENE_TOL)
        self._evt_sig: Optional[np.ndarray] = None
        self._evt_stuck: int = 0
        self._camp_shop_visited: bool = False
        self._shop_visit_ticks: int = 0
        self._shop_deleted_card: bool = False
        self._shop_clicked_epiphany: bool = False
        self._last_snap_ts: float = 0.0
        # 动态边际效用经济状态（随节点推进与剩余商店数动态计算删牌保留金与购装效用）
        from .economy_planner import RunEconomyState
        self.econ = RunEconomyState()

    def _save_camp_shop_snap(self, raw_img: Optional[np.ndarray], tag: str) -> None:
        """进营地/商店时各留存一张高清原图到 data/camp_snaps/（最多保留 20 张），便于精准标定角色头顶灵光一闪图标。"""
        if raw_img is None or getattr(raw_img, "size", 0) == 0:
            return
        now = time.time()
        if now - getattr(self, "_last_snap_ts", 0.0) < 6.0:
            return
        self._last_snap_ts = now
        try:
            from pathlib import Path as _P
            snap_dir = _P(__file__).resolve().parent.parent / "data" / "camp_snaps"
            snap_dir.mkdir(parents=True, exist_ok=True)
            fname = f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}.png"
            ok, buf = cv2.imencode(".png", raw_img)
            if ok:
                (snap_dir / fname).write_bytes(buf.tobytes())
            # 最多保留最近 20 张，防占磁盘
            snaps = sorted(snap_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)
            for old in snaps[:-20]:
                old.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass

    @classmethod
    def _get_recommend_badge_template(cls) -> Optional[np.ndarray]:
        from ..core.template_bank import BANK
        return BANK.get("rogue/recommend_badge.png")

    @classmethod
    def _get_close_x_template(cls) -> Optional[np.ndarray]:
        from ..core.template_bank import BANK
        return BANK.get("btn_close_x.png")

    @classmethod
    def _get_search_bubble_template(cls) -> Optional[np.ndarray]:
        from ..core.template_bank import BANK
        return BANK.get("explore_search_bubble.png")

    def detect_search_bubbles(self, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """Detect interactive exploration search cards/bubbles [🔍] in scene."""
        from ..core.template_bank import BANK
        tpl = self._get_search_bubble_template()
        if tpl is None or img_bgr is None or img_bgr.size == 0:
            return []

        ih, iw = img_bgr.shape[:2]
        scale = ih / 576.0
        th, tw = tpl.shape[:2]

        # 性能：5 档全图 matchTemplate 实测 **3083ms**（每档约 600ms）。
        # 先对**同样的 5 档**在 1/4 缩略图上各粗筛一次（合计约 85ms，比全分辨率便宜 ~35 倍）：
        # 连粗筛都够不到 0.55（真实阈值 0.70）时，说明这一帧根本没有搜索气泡，直接返回。
        # ⚠️ 必须把 5 档都探一遍：只探 0.85 那档时，真实气泡落在 1.15 档的夹具会被漏掉
        #   （回归用例 narration_with_markers 当场抓到过这个问题）。
        coarse_max = 0.0
        try:
            small = cv2.resize(img_bgr, (max(1, iw // 4), max(1, ih // 4)), interpolation=cv2.INTER_AREA)
            for s in [0.85, 0.95, 1.0, 1.05, 1.15]:
                cw0 = max(1, int(tw * scale * s) // 4)
                ch0 = max(1, int(th * scale * s) // 4)
                if small.shape[0] < ch0 or small.shape[1] < cw0:
                    continue
                ts0 = cv2.resize(tpl, (cw0, ch0))
                res0 = cv2.matchTemplate(small, ts0, cv2.TM_CCOEFF_NORMED)
                _, mv0, _, _ = cv2.minMaxLoc(res0)
                coarse_max = max(coarse_max, float(mv0))
        except Exception:  # noqa: BLE001
            coarse_max = 1.0          # 快筛本身出错就别省
        if coarse_max < 0.55:
            return []

        bubbles = []
        for s in [0.85, 0.95, 1.0, 1.05, 1.15]:
            cw = int(tw * scale * s)
            ch = int(th * scale * s)
            if cw <= 0 or ch <= 0 or cw >= iw or ch >= ih:
                continue
            ts = BANK.scaled_to("explore_search_bubble.png", cw, ch)   # 同一份缩放缓存
            if ts is None:
                continue
            res = cv2.matchTemplate(img_bgr, ts, cv2.TM_CCOEFF_NORMED)
            locs = np.where(res >= 0.70)
            for y, x in zip(*locs):
                cx = x + cw // 2
                cy = y + ch // 2
                bubbles.append({
                    'cx': cx,
                    'cy': cy,
                    'rx': cx / iw,
                    'ry': cy / ih,
                    'score': float(res[y, x]),
                    'bbox': (x, y, cw, ch)
                })

        clusters = []
        for b in sorted(bubbles, key=lambda it: -it['score']):
            if not any(abs(b['cx'] - c['cx']) < 30 * scale and abs(b['cy'] - c['cy']) < 30 * scale for c in clusters):
                clusters.append(b)

        clusters.sort(key=lambda it: it['cx'])
        return clusters

    def reset_stuck_state(self) -> None:
        """清空"卡在同一幕"的计数与阶梯状态（全局卡死守卫升级时调用，让下一轮重新评估）。"""
        try:
            self._stuck_det.reset()
        except Exception:  # noqa: BLE001
            pass
        self._evt_sig = None
        self._evt_stuck = 0

    def _event_scene_sig(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """画面指纹：缩到 64x36 灰度，用来判断「是不是还停在同一幕」。"""
        return self._stuck_det.signature(img_bgr)

    def _event_scene_same(self, img_bgr: np.ndarray) -> bool:
        """
        更新「卡在同一幕」计数：画面内容变了 -> 归零；还是同一幕 -> +1。
        返回值仅表示“和上一轮是同一幕”。

        实现在 `logic/action_runner.StuckDetector`（全项目共用），
        这里只把结果镜像回 `_evt_sig` / `_evt_stuck`（其它代码与测试仍在读这两个属性）。
        """
        det = getattr(self, "_stuck_det", None)
        if det is None:          # 兼容用 object.__new__ 构造的诊断脚本
            det = self._stuck_det = StuckDetector(tol=self._EVT_SAME_SCENE_TOL)
        same, stuck = det.update(img_bgr)
        self._evt_sig = self._stuck_det.sig
        self._evt_stuck = stuck
        return same

    def is_equip_screen(self, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """Check if current screen is the equipment acquisition / assignment screen."""
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
        if raw_img is None or raw_img.size == 0:
            return False

        h, w = raw_img.shape[:2]
        crop_red = raw_img[int(0.88 * h):int(0.97 * h), int(0.55 * w):int(0.75 * w)]
        hsv_red = cv2.cvtColor(crop_red, cv2.COLOR_BGR2HSV) if crop_red.size > 0 else None
        m1 = cv2.inRange(hsv_red, np.array([0, 100, 100]), np.array([10, 255, 255])) if hsv_red is not None else None
        m2 = cv2.inRange(hsv_red, np.array([170, 100, 100]), np.array([180, 255, 255])) if hsv_red is not None else None
        has_red = (np.count_nonzero(m1 | m2) >= 1500) if (m1 is not None and m2 is not None) else False

        crop_orange = raw_img[int(0.88 * h):int(0.97 * h), int(0.78 * w):int(0.98 * w)]
        hsv_orange = cv2.cvtColor(crop_orange, cv2.COLOR_BGR2HSV) if crop_orange.size > 0 else None
        has_orange = (np.count_nonzero(cv2.inRange(hsv_orange, np.array([8, 120, 120]), np.array([25, 255, 255]))) >= 2000) if hsv_orange is not None else False

        text_corpus = " ".join(state.raw_texts) if state else ""
        # Veto: 局内事件选项界面（含选项气泡且非装备穿戴）绝非装备界面
        if any(w in text_corpus for w in ["詢問", "询问", "競技場", "竞技场", "【競技場", "【竞技场"]) or (
            any(w in text_corpus for w in ["獲得獎勵", "获得奖励"]) and any(w in text_corpus for w in ["資訊", "资讯", "事件"])
        ):
            return False

        has_equip_kw = any(w in text_corpus for w in [
            "選擇戰鬥員", "选择战斗员", "請選擇戰鬥員", "请选择战斗员", "提煉", "提炼",
            "重鑄裝備", "重装备", "重装備", "神之錘", "神之锤", "神之鈺", "神之槌", "欲套用"
        ]) or (any(w in text_corpus for w in ["裝備", "装备", "装備"]) and has_red)
        return (has_red and has_orange) or has_equip_kw

    def parse_hero_pt_caps(
        self,
        targets,
        row_bounds: tuple = ((0.18, 0.40), (0.40, 0.62), (0.62, 0.84)),
        x_min: float = 0.35,
        x_max: float = 1.0,
    ) -> Dict[int, tuple]:
        """
        解析界面中各战斗员的模糊记忆点数上限 (`cur_pt / max_pt`，如 `140/140pt`)，
        同步更新 `self.econ.hero_pts` 与 `self.econ.pt_cap`。
        """
        caps: Dict[int, tuple] = {}
        for t in (targets or []):
            txt = getattr(t, "text", "") or ""
            loc = getattr(t, "center_rel", None)
            if loc is None or not (x_min <= loc[0] <= x_max):
                continue
            m = re.search(r"(\d+)\s*/\s*(\d+)\s*pt", txt, re.IGNORECASE)
            if not m:
                continue
            cur_p, max_p = int(m.group(1)), int(m.group(2))
            for idx, (y1, y2) in enumerate(row_bounds):
                if y1 <= loc[1] <= y2:
                    h_num = idx + 1
                    caps[h_num] = (cur_p, max_p)
                    if getattr(self, "econ", None) is not None and 1 <= h_num <= 3:
                        self.econ.hero_pts[h_num - 1] = cur_p
                        self.econ.pt_cap = max_p
                    break
        if caps and getattr(self, "econ", None) is not None:
            LIVE_RUN_STATE.sync_vitals(hero_pts=self.econ.hero_pts, pt_cap=self.econ.pt_cap)
        return caps

    def handle_equip_selection(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Handle Equipment Choice (二选一装备挑选) & Equipment Assignment (分配给战斗员).
        主人 2026/10/11 规则与真机适配：
        1. 阶段一：装备二选一（提示「請選擇裝備。」/ 画面中间上下两件装备）
           - 点击第 1 件装备（坐标: 0.460, 0.350）
           - 短暂等待后按 ENTER 或点击右下角【確認】(0.890, 0.925) 进入角色分配
        2. 阶段二：角色分配（提示「請選擇戰鬥員。」/ 右侧三名战斗员）
           - 核心原则：如果某些角色已有该类装备，必须分配给另外没有该装备的角色！
           - 通过装备槽位发光高亮（outline / glow）定位目标装备槽位（槽位1=武器, 槽位2=防具, 槽位3=饰品）
           - 检查 3 名战斗员在该发光槽位是否已装备（未穿戴槽位背景暗，已穿戴槽位高亮且有星级/装备图）
           - 优先分配给该栏位为空的战斗员！若均为空或均满，则优先参考系统推荐，无推荐选第 1 人
           - 选中目标战斗员后，按 ENTER 或点击右下角橙色【確認】(0.890, 0.925) 完成装备分配！
        """
        logger.info("【获得装备】正在处理装备分配逻辑...")
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
        if raw_img is None or raw_img.size == 0:
            return False

        h, w = raw_img.shape[:2]
        text_corpus = " ".join(state.raw_texts) if state else ""

        # -------------------------------------------------------------
        # 最优前置门禁：商店购买预览页（購買卡牌 / 購買裝備 / 取消 + 購買）
        # 必须在卡牌奖励分配之前拦截！否则商店買卡预览中的「跳過/欲領取」坐标 (0.700, 0.930) 正好踩中橙色【購買】按钮！
        # -------------------------------------------------------------
        # OCR 变体（2026-12-13 取证）：「購買卡牌」被读成「購貿卡牌」，精确子串会漏判门禁
        is_shop_buy_preview = any(
            k in text_corpus for k in ("購買卡牌", "购买卡牌", "購卡牌", "购卡牌", "購貿卡牌", "貿卡牌", "購買裝備", "购买装备", "購買", "购买", "購置")
        ) or ("取消" in text_corpus and not any(k in text_corpus for k in ("提煉", "提炼", "提烦")))
        if is_shop_buy_preview:
            path_cfg_prev = (self.config or {}).get("path_planning", {}) or {}
            allow_shop_cards = bool(path_cfg_prev.get("shop_allow_buy_cards", False))
            is_explicit_buy_card = any(k in text_corpus for k in ("購買卡牌", "购买卡牌", "購卡牌", "购卡牌", "購貿卡牌", "貿卡牌", "購買裝備", "购买装备"))
            has_equip_stat = any(
                k in text_corpus for k in ("長按穿戴中", "长按穿戴中")
            ) or bool(re.search(
                r"(攻擊力|攻击力|攻擎力|防禦力|防御力|防微力|HP)\s*\+\s*\d+|\+\s*\d+\s*(攻擊力|攻击力|攻擎力|防禦力|防御力|HP)",
                text_corpus,
                re.IGNORECASE,
            ))
            is_card_preview = is_explicit_buy_card or (
                any(k in text_corpus for k in ("技能", "攻擊", "攻擎", "強化", "强化", "中立", "卡牌", "卡片", "消滅", "保留", "無法獲得", "欲領取", "欲领取"))
                and not has_equip_stat
            )
            if (not allow_shop_cards) and is_card_preview:
                logger.warning("【商店买卡门禁】拦截到商店卡牌购买预览 -> 严禁购买商店卡片，立刻点击【取消】+ ESC 退出！")
                self.ctx.input.click_rel(0.360, 0.925, delay_after=0.8, label="【商店门禁】取消买卡")
                self.ctx.input.tap_action("cancel", delay_after=0.8, label="【商店门禁】ESC取消买卡")
                return True
            if raw_img is not None and raw_img.size > 0:
                buy_crop = raw_img[int(0.88 * h):int(0.97 * h), int(0.51 * w):int(0.76 * w)]
                hsv_buy = cv2.cvtColor(buy_crop, cv2.COLOR_BGR2HSV) if buy_crop.size > 0 else None
                buy_is_orange = (
                    hsv_buy is not None
                    and np.count_nonzero(cv2.inRange(hsv_buy, np.array([8, 120, 140]), np.array([25, 255, 255]))) >= 1500
                )
                if not buy_is_orange:
                    logger.warning("【商店购买拦截】检测到商店装备购买预览且金币不足（購買按钮灰置）-> 立刻按 ESC / 点击【取消】退出！")
                    self.ctx.input.click_rel(0.360, 0.925, delay_after=0.8, label="【商店】取消购买(金币不足)")
                    self.ctx.input.tap_action("cancel", delay_after=0.8, label="【商店】ESC取消购买")
                    return True

        # 跟踪获得装备/卡牌奖励分配同一幕停留轮数（必须在分支 1 卡牌领奖之前更新，防止上一幕残留 _evt_stuck>=2 误跳过新界面）
        self._event_scene_same(raw_img)

        # -------------------------------------------------------------
        # 分支 1：卡牌奖励战斗员分配（「請選擇欲領取卡牌的戰鬥員」）
        # 特征：出现「欲領取卡牌」/「卡牌獎勵」/「欲領取」/「卡牌樊」等
        # 主人规则：遇到中立卡片奖励时，若某些角色显示「無法獲得」，必须智能过滤并选择可用角色！
        # -------------------------------------------------------------
        is_card_reward_assign = any(k in text_corpus for k in [
            "欲領取", "欲领取", "欲取卡牌", "撑欲取", "撐欲取", "領取卡牌", "领取卡牌",
            "卡牌獎勵", "卡牌奖励", "卡牌樊", "卡牌奖"
        ]) and not any(k in text_corpus for k in ["請選擇裝備", "请选择装备", "選擇裝備", "选择装备", "请摆装備", "請擺裝備"])

        if is_card_reward_assign:
            logger.info("【卡牌领奖分配】检测到卡牌奖励分配界面（請選擇欲領取卡牌的戰鬥員）...")
            skip_neutral = self.config.get("card_reward", {}).get("skip_neutral_cards", True)
            stuck_cnt = getattr(self, "_evt_stuck", 0)

            targets = self._ocr_targets(raw_img, state)

            # 主人 2026/10/11 核心规则："凡是中立卡的我们跳过，不要保存到角色里面，这个很重要，我们不需要中立卡"
            # 判据：只有当确实为中立卡牌（含有「中立」字样，或某些角色出现「無法獲得」等职业限制）时才跳过；
            # 普通卡牌奖励（角色专属或全员可用）必须选择战斗员并确认领取！
            is_neutral_card = (
                any(k in text_corpus for k in ["中立卡牌", "中立卡", "中立"]) or
                any(any(k in getattr(t, "text", "") for k in ["無法獲得", "无法获得", "無法得", "无法得", "無法瘦得", "无法瘦得"])
                    for t in targets if t.center_rel[0] >= 0.35)
            )

            # 官方快捷键：[F1] 跳過 (0.700, 0.930) / [ENTER] 確認 (0.890, 0.925)
            if skip_neutral and is_neutral_card and stuck_cnt < 3:
                logger.info("【中立卡跳过】检测到中立卡牌分配，按主人规则跳过不存入战斗员（官方快捷键: [F1] 跳過）...")
                self.ctx.input.send_key(KEYS["F1"], delay_after=1.0, label="【中立卡跳过】跳过(F1)")
                if stuck_cnt >= 1 and not is_shop_buy_preview:
                    self.ctx.input.click_rel(0.700, 0.930, delay_after=1.5, label="【中立卡跳过】点击跳过")
                return True

            row_bounds = [(0.20, 0.40), (0.41, 0.61), (0.62, 0.82)]
            hero_click_ys = [0.290, 0.510, 0.730]
            confirm_fallback_box = None
            try:
                from ..core.yolo_vision import YOLO_VISION
                if YOLO_VISION.is_det_ready and raw_img is not None:
                    det_boxes = YOLO_VISION.detect_ui(raw_img, conf_thres=0.45)
                    yolo_rows = sorted([b for b in det_boxes if b.cls_name == "hero_assign_row"], key=lambda b: b.cy)
                    if len(yolo_rows) == 3:
                        hero_click_ys = [float(b.cy) for b in yolo_rows]
                    conf_cands = [b for b in det_boxes if b.cls_name == "confirm_btn"]
                    if conf_cands:
                        confirm_fallback_box = conf_cands[0]
            except Exception:  # noqa: BLE001
                pass
            hero_pts = self.parse_hero_pt_caps(targets, row_bounds=row_bounds, x_min=0.35, x_max=1.0)

            available_heroes = []
            recommended_heroes = []

            for idx, (y1, y2) in enumerate(row_bounds):
                hero_num = idx + 1
                row_tgts = [t for t in targets if t.center_rel[0] >= 0.35 and y1 <= t.center_rel[1] <= y2]
                row_texts = [getattr(t, "text", "") for t in row_tgts]

                # 检测是否被禁用（中立卡职业限制：如「無法獲得獵人」、「無法獲得心靈術士」）或已达记忆上限 (X/140pt)
                is_disabled = any(
                    any(k in txt for k in ["無法獲得", "无法获得", "無法", "无法", "瘦得", "無法得", "无法得", "記憶上限", "记忆上限"])
                    for txt in row_texts
                )
                pt_info = hero_pts.get(hero_num)
                is_pt_capped = (pt_info is not None and pt_info[0] >= pt_info[1])

                if is_disabled or is_pt_capped:
                    why = f"记忆已满 {pt_info[0]}/{pt_info[1]}pt" if is_pt_capped else f"无法获得标签 {row_texts}"
                    logger.info(f"【卡牌领奖分配】战斗员 {hero_num} 不可用 ({why})，跳过...")
                else:
                    available_heroes.append(hero_num)
                    if any(any(k in txt for k in ["推薦", "推荐"]) for txt in row_texts):
                        recommended_heroes.append(hero_num)

            # 若全部角色都受限/达到记忆上限，或卡住 >= 2 轮，直接按 F1 跳过，绝不死磕！
            if not available_heroes or stuck_cnt >= 2:
                logger.warning(f"【卡牌领奖分配】无可用未满记忆角色 (available={available_heroes}, stuck={stuck_cnt}) -> 按 F1 跳过！")
                self.ctx.input.send_key(KEYS["F1"], delay_after=1.0, label="【卡牌领奖】记忆上限跳过(F1)")
                if stuck_cnt >= 2:
                    self.ctx.input.click_rel(0.700, 0.930, delay_after=1.2, label="【卡牌领奖】点击跳过")
                return True

            # 雪上凝結赛季/记忆卡片（如 記憶：約定 / 記憶：怨魁 / [記憶／幕] 等）：
            # 绝不能塞给 1 号位主C（羅斯薇瑟，会污染片鱗合體明滅劍卡组且占存档 pt）！
            # 优选 3 号位（奧爾萊亞）承接，其次 2 号位（米卡），保留主C与回AP辅助卡组极度精简。
            is_season_memory_card = any(
                k in text_corpus for k in [
                    "記憶：", "记忆：", "記憶/", "記憶／", "记忆/", "记忆／",
                    "雪上", "凝結", "賽季", "赛季", "禁忌", "誓約", "誓约",
                ]
            )
            if is_season_memory_card:
                preferred_order = [h for h in (3, 2, 1) if h in available_heroes]
                if preferred_order:
                    available_heroes = preferred_order
                recommended_heroes = [h for h in recommended_heroes if h != 1]

            ladder_idx = ActionLadder.index_for(getattr(self, "_evt_stuck", 0), len(available_heroes))
            if recommended_heroes and ladder_idx == 0:
                chosen_hero = recommended_heroes[0]
                logger.info(f"【卡牌领奖分配】采纳系统推荐战斗员 {chosen_hero}...")
            else:
                chosen_hero = available_heroes[ladder_idx]
                if is_season_memory_card:
                    logger.info(
                        f"【卡牌领奖分配 -> 赛季卡保护主C】检测到雪上赛季/记忆卡，避开 1 号位羅斯薇瑟 -> "
                        f"分配给第 {chosen_hero} 号位辅助 (可用顺序: {available_heroes})..."
                    )
                else:
                    logger.info(f"【卡牌领奖分配】选择可用战斗员 {chosen_hero} (可用列表: {available_heroes}, 尝试序号: {ladder_idx + 1})...")

            target_ry = hero_click_ys[chosen_hero - 1]
            self.ctx.input.click_rel(0.600, target_ry, delay_after=0.6, label=f"【卡牌领奖】选择第{chosen_hero}战斗员")
            time.sleep(0.4)
            logger.info(f"【卡牌领奖分配】已选中第 {chosen_hero} 战斗员，按 ENTER 确认领取...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.5, label="【卡牌领奖】确认(ENTER)"):
                if confirm_fallback_box is not None:
                    self.ctx.input.click_area_rel(
                        confirm_fallback_box.x1, confirm_fallback_box.y1,
                        confirm_fallback_box.x2, confirm_fallback_box.y2,
                        delay_after=1.5, label="【卡牌领奖】确认(YOLO)",
                    )
                else:
                    self.ctx.input.click_area_rel(0.84, 0.88, 0.95, 0.95, delay_after=1.5, label="【卡牌领奖】确认")
            return True

        # -------------------------------------------------------------
        # 分支 2：二选一装备挑选界面（提示「請選擇裝備。」/ 画面中间上下两件装备）
        # 特征：出现「請選擇裝備」或其OCR错字，或底栏含「返回」+「提煉/獨特卡牌平均」，且无右侧3名战斗员分配UI
        # -------------------------------------------------------------
        has_hero_assign_ui = any(
            k in text_corpus for k in ("0/120pt", "120pt", "長按穿戴中", "长按穿戴中", "請選擇戰鬥員", "请选择战斗员", "選擇戰鬥員", "选择战斗员", "等級", "等级")
        ) or bool(re.search(r"\d+\s*/\s*\d+\s*pt", text_corpus, re.IGNORECASE))
        has_refine_hint = any(k in text_corpus for k in ("提煉", "提炼", "提烦", "提練", "獨特卡牌平均", "独特卡牌平均"))
        is_equip_pick = (
            any(k in text_corpus for k in ("請選擇裝備", "请选择装备", "選擇裝備", "选择装备", "请摆装備", "請擺裝備", "请撑装備", "請撐裝備"))
            or ("返回" in text_corpus and has_refine_hint)
        ) and not has_hero_assign_ui

        if is_equip_pick:
            bp = resolve_build_preferences(self.config)
            eq_weights = bp.get("equipment_keywords", {}) if bp.get("enabled", True) else {}
            targets_pick = self._ocr_targets(raw_img, state)
            row_texts = ["", ""]
            for t in targets_pick:
                txt = getattr(t, "text", "") or ""
                rx, ry = getattr(t, "center_rel", (1.0, 1.0))
                if rx <= 0.68:
                    if 0.18 <= ry <= 0.51:
                        row_texts[0] += " " + txt
                    elif 0.52 <= ry <= 0.85:
                        row_texts[1] += " " + txt
            s0, h0 = TargetManager.score_text_keywords(row_texts[0], eq_weights)
            s1, h1 = TargetManager.score_text_keywords(row_texts[1], eq_weights)
            if s1 > s0 and s1 > 0:
                logger.info(
                    f"【获得装备 -> 智能优选】第 2 件装备命中配装词条 {h1} (得分={s1}>{s0}) -> 选中第 2 件装备..."
                )
                self.ctx.input.click_area_rel(0.35, 0.60, 0.58, 0.78, delay_after=0.4, label="【装备挑选】优选第2件装备")
            else:
                if s0 > 0:
                    logger.info(
                        f"【获得装备 -> 智能优选】第 1 件装备命中配装词条 {h0} (得分={s0}>={s1}) -> 选中第 1 件装备..."
                    )
                else:
                    logger.info("【获得装备 -> 装备挑选】检测到二选一装备界面（請選擇裝備），点击选中第 1 件装备 (坐标: 0.460, 0.350)...")
                self.ctx.input.click_area_rel(0.35, 0.26, 0.58, 0.44, delay_after=0.4, label="【装备挑选】选中第1件装备")
            time.sleep(0.3)
            logger.info("【获得装备 -> 确认挑选】按 ENTER 确认挑选，进入战斗员分配界面...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【装备挑选】ENTER确认"):
                self.ctx.input.click_area_rel(0.84, 0.88, 0.95, 0.95, delay_after=1.2, label="【装备挑选】点击確認")
            return True

        # -------------------------------------------------------------
        # 分支 3：神之锤强化效果对比 / 二次确认界面（「決定」/「跳過」）
        # 特征：出现「神之」/「神之錘」/「神之锤」/「神之鈺」/「重鑄」等，且底部包含「決定」/「决定」按钮
        # 主人 2026/10/11 规则与真机特征：
        #   "确认后，会二次确认，依旧确认"
        # 动作：
        #   按 ENTER 确认（官方快捷键），辅以点击右侧橙色【決定】按钮 (0.637, 0.927)，完成最终强化确认！
        # -------------------------------------------------------------
        is_god_hammer_confirm = (
            any(k in text_corpus for k in ["神之錘", "神之锤", "神之鈺", "神之槌", "重鑄", "重铸", "重裝備", "重装备"])
            and any(k in text_corpus for k in ["決定", "决定", "跳過", "跳过"])
            and not any(k in text_corpus for k in ["請選擇欲使用", "请选择欲使用", "請選擇", "请选择"])
        ) or (
            any(k in text_corpus for k in ["決定", "决定"])
            and any(0.50 <= getattr(t, "center_rel", (0, 0))[0] <= 0.75 and getattr(t, "center_rel", (0, 0))[1] >= 0.85 and any(w in getattr(t, "text", "") for w in ["決定", "决定"]) for t in (getattr(state, "targets", None) or []))
            and any(k in text_corpus for k in ["神之", "重鑄", "重铸", "裝備", "装备", "強化", "强化"])
        )

        if is_god_hammer_confirm:
            logger.info("【神之锤强化 -> 二次确认】检测到重铸强化效果对比二次确认界面（[決定] / [跳過]），按主人规则执行确认...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【神之锤】二次确认(ENTER)"):
                self.ctx.input.click_area_rel(0.54, 0.89, 0.74, 0.96, delay_after=1.2, label="【神之锤】点击決定按钮")
            time.sleep(0.2)
            return True

        # -------------------------------------------------------------
        # 分支 3.5：神之锤强化重铸装备界面（「神之錘」/「請選擇欲使用神之錘的重鑄裝備」）
        # 特征：出现「神之錘」/「神之锤」/「神之鈺」/「神之」/「使用神之」/「只能持有1個使用」
        # 主人 2026/10/11 规则与真机特征：
        #   "可以看到亮起的装备就是可以被重铸的，因此需要点击亮起的装备然后确认"
        #   该界面左侧无词条选项，仅有铁砧说明；右侧只有被重铸过、亮起发光(含橙金图标/高亮)的装备可被选中！
        # 动作：
        #   1. 遍历 3 名战斗员的 3 个装备槽（共 9 个槽位）
        #   2. 计算各槽位的亮起/重铸特征分（均值亮度 + 高亮像素数 > 200 + 橙金重铸角标/光效），精准筛选出「亮起的可重铸装备」
        #   3. 点击该亮起装备槽位激活（默认首选最高分槽位，若停留未推进按 ladder 选下一候选项）
        #   4. 按 ENTER 确认（或点击右下角橙色【確認】0.890, 0.925）
        #   5. 若未检测到亮起装备（异常兜底），按 F1 跳过 (0.700, 0.930)
        # -------------------------------------------------------------
        is_god_hammer = any(k in text_corpus for k in [
            "神之錘", "神之锤", "神之鈺", "神之", "使用神之", "欲使用神之",
            "只能持有1個使用", "只能持有1个使用", "只能持有1個", "只能持有1个"
        ]) and any(k in text_corpus for k in [
            "重鑄", "重铸", "重裝備", "重装备", "重装備", "裝備", "装备", "装備", "強力效果", "强力效果", "強化的裝備", "强化的装备"
        ])

        if is_god_hammer:
            logger.info("【神之锤强化】检测到「請選擇欲使用神之錘的重鑄裝備」界面...")
            slot_xs = [(0.735, 0.785), (0.805, 0.855), (0.875, 0.925)]
            row_ys = [(0.260, 0.380), (0.470, 0.590), (0.690, 0.810)]
            slot_names = {1: "武器", 2: "防具", 3: "饰品"}

            glowing_slots = []
            for r in range(3):
                for s in range(3):
                    x1, x2 = int(slot_xs[s][0] * w), int(slot_xs[s][1] * w)
                    y1, y2 = int(row_ys[r][0] * h), int(row_ys[r][1] * h)
                    crop = raw_img[y1:y2, x1:x2]
                    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                    badge_mask = cv2.inRange(hsv, np.array([10, 120, 120]), np.array([25, 255, 255]))
                    badge_cnt = int(np.count_nonzero(badge_mask))
                    bright_cnt = int(np.count_nonzero(crop > 200))
                    mean_val = float(crop.mean())
                    score = mean_val + (bright_cnt / 5.0) + (badge_cnt * 1.5)
                    cx = (slot_xs[s][0] + slot_xs[s][1]) / 2
                    cy = (row_ys[r][0] + row_ys[r][1]) / 2
                    if score > 150.0 or (mean_val > 80.0 and (badge_cnt > 30 or bright_cnt > 100)):
                        glowing_slots.append({
                            'hero': r + 1, 'slot': s + 1, 'slot_name': slot_names[s + 1],
                            'cx': cx, 'cy': cy, 'score': score, 'mean': mean_val,
                            'badge': badge_cnt, 'bright': bright_cnt
                        })

            glowing_slots.sort(key=lambda x: x['score'], reverse=True)

            if glowing_slots:
                stuck_cnt = getattr(self, "_evt_stuck", 0)
                ladder_idx = ActionLadder.index_for(stuck_cnt, len(glowing_slots))
                target_item = glowing_slots[ladder_idx]
                logger.info(f"【神之锤强化】发现 {len(glowing_slots)} 个亮起的可重铸装备，选择第 {ladder_idx + 1} 个：战斗员 {target_item['hero']} 的 {target_item['slot_name']} "
                            f"(坐标: {target_item['cx']:.3f}, {target_item['cy']:.3f}, 分数: {target_item['score']:.1f})...")
                self.ctx.input.click_rel(target_item['cx'], target_item['cy'], delay_after=0.5,
                                         label=f"【神之锤强化】选择战斗员{target_item['hero']}的{target_item['slot_name']}")
                time.sleep(0.4)

                logger.info("【神之锤强化】已选中亮起装备，按 ENTER 完成强化...")
                if not self.ctx.input.tap_action("confirm", delay_after=1.5, label="【神之锤强化】确认(ENTER)"):
                    self.ctx.input.click_area_rel(0.84, 0.88, 0.95, 0.95, delay_after=1.5, label="【神之锤强化】点击確認")

                # 主人 2026/10/11 规则："确认后，会二次确认，依旧确认"
                # 检查是否立即弹出二次确认界面（若弹出直接按 ENTER 确认）
                time.sleep(0.6)
                if hasattr(self.ctx, "capture") and self.ctx.capture is not None:
                    after_img = self.ctx.capture.capture()
                    if after_img is not None and after_img.size > 0:
                        h_a, w_a = after_img.shape[:2]
                        strip_a = after_img[int(0.88 * h_a):int(0.97 * h_a), int(0.50 * w_a):int(0.80 * w_a)]
                        hsv_a = cv2.cvtColor(strip_a, cv2.COLOR_BGR2HSV)
                        mask_a = cv2.inRange(hsv_a, np.array([8, 120, 120]), np.array([25, 255, 255]))
                        if np.count_nonzero(mask_a) >= 5000:
                            logger.info("【神之锤强化】检测到已触发二次确认界面，按 ENTER 确认【決定】...")
                            if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【神之锤】二次确认(ENTER)"):
                                self.ctx.input.click_area_rel(0.54, 0.89, 0.74, 0.96, delay_after=1.2, label="【神之锤】点击決定按钮")
                return True
            else:
                logger.warning("【神之锤强化】未检测到任何亮起的可重铸装备，按 F1 跳过...")
                if not self.ctx.input.send_key(KEYS["F1"], delay_after=1.2, label="【神之锤强化】跳过(F1)"):
                    self.ctx.input.click_rel(0.700, 0.930, delay_after=1.2, label="【神之锤强化】点击跳过")
                return True

        # -------------------------------------------------------------
        # 分支 4：装备重铸界面（「重鑄裝備」/「請選擇欲套用重鑄效果的裝備」）
        # 特征：出现「重鑄」/「重铸」/「重裝備」/「重新整理」等
        # 动作：
        #   1. 选定重铸效果（默认点击第 2 项/攻击效果或第 1 项）
        #   2. 扫描右侧 3 位战斗员的已穿戴装备槽（寻找 mean > 70 的槽位）
        #   3. 优先选择武器（槽位 1），其次饰品/防具；点击该已穿戴装备槽位激活确认
        #   4. 按 ENTER（或点击确认）完成重铸；若无任何已穿戴装备，点击 F1 跳过
        # -------------------------------------------------------------
        is_equip_reforge = any(k in text_corpus for k in [
            "重鑄", "重铸", "重鑄裝備", "重铸装备", "重裝備", "重装备", "重装備",
            "欲套用", "重鑄效果", "重铸效果", "重新整理"
        ])

        if is_equip_reforge:
            logger.info("【装备重铸】检测到装备重铸界面（重鑄裝備 / 請選擇欲套用重鑄效果的裝備）...")

            # 1. 点击选择左侧重铸效果（选项 1/2/3 竖排坐标：y=0.356, 0.523, 0.690）
            option_ys = [0.356, 0.523, 0.690]
            ladder_opt = ActionLadder.index_for(getattr(self, "_evt_stuck", 0), 3)
            opt_idx = 1 if ladder_opt == 0 else (0 if ladder_opt == 1 else 2)
            opt_y = option_ys[opt_idx]
            logger.info(f"【装备重铸】选择第 {opt_idx + 1} 个重铸词条效果 (坐标: 0.280, {opt_y:.3f})...")
            self.ctx.input.click_area_rel(0.12, opt_y - 0.05, 0.45, opt_y + 0.05, delay_after=0.4, label="【装备重铸】选择重铸效果")
            time.sleep(0.3)

            # 2. 扫描右侧 3 名战斗员的已穿戴装备槽
            # 槽位定义：槽位1=武器 (rx: 0.735~0.785), 槽位2=防具 (rx: 0.805~0.855), 槽位3=饰品 (rx: 0.875~0.925)
            # 战斗员行：行1=(0.26~0.38), 行2=(0.47~0.59), 行3=(0.69~0.81)
            slot_xs = [(0.735, 0.785), (0.805, 0.855), (0.875, 0.925)]
            row_ys = [(0.260, 0.380), (0.470, 0.590), (0.690, 0.810)]

            equipped_items = []
            for r in range(3):
                for s in range(3):
                    x1, x2 = int(slot_xs[s][0] * w), int(slot_xs[s][1] * w)
                    y1, y2 = int(row_ys[r][0] * h), int(row_ys[r][1] * h)
                    crop = raw_img[y1:y2, x1:x2]
                    # 空槽位均值通常在 30~45，已穿戴装备均值在 70~120
                    if crop.mean() > 70:
                        cx = (slot_xs[s][0] + slot_xs[s][1]) / 2
                        cy = (row_ys[r][0] + row_ys[r][1]) / 2
                        equipped_items.append({'hero': r + 1, 'slot': s + 1, 'cx': cx, 'cy': cy, 'mean': crop.mean()})

            if equipped_items:
                weapons = [it for it in equipped_items if it['slot'] == 1]
                accessories = [it for it in equipped_items if it['slot'] == 3]
                target_item = weapons[0] if weapons else (accessories[0] if accessories else equipped_items[0])

                slot_names = {1: "武器", 2: "防具", 3: "饰品"}
                logger.info(f"【装备重铸】已锁定目标装备：战斗员 {target_item['hero']} 的 {slot_names.get(target_item['slot'], '装备')} "
                            f"(坐标: {target_item['cx']:.3f}, {target_item['cy']:.3f})，点击选中...")
                self.ctx.input.click_rel(target_item['cx'], target_item['cy'], delay_after=0.5,
                                         label=f"【装备重铸】选择战斗员{target_item['hero']}的{slot_names.get(target_item['slot'], '装备')}")
                time.sleep(0.4)

                logger.info("【装备重铸】已选定装备，按 ENTER 确认重铸...")
                if not self.ctx.input.tap_action("confirm", delay_after=1.5, label="【装备重铸】确认(ENTER)"):
                    self.ctx.input.click_area_rel(0.84, 0.88, 0.95, 0.95, delay_after=1.5, label="【装备重铸】点击確認")
                return True
            else:
                logger.warning("【装备重铸】未检测到任何战斗员拥有已穿戴装备，点击跳过(F1)...")
                if not self.ctx.input.send_key(112, delay_after=1.2, label="【装备重铸】跳过(F1)"):
                    self.ctx.input.click_rel(0.700, 0.930, delay_after=1.2, label="【装备重铸】点击跳过")
                return True

        # -------------------------------------------------------------
        # 阶段四：战斗员分配界面（請選擇戰鬥員）
        # -------------------------------------------------------------
        # 过场动画防抢跑护栏：如「萬全準備 LV.1」刚弹出装备卡、右侧 3 名战斗员列表尚未渲染（无 請選擇戰鬥員 / pt / 提煉）时，静默等待半秒，绝不盲点 1 号位！
        has_hero_list_ui = any(
            k in text_corpus for k in ("請選擇戰鬥員", "请选择战斗员", "選擇戰鬥員", "选择战斗员", "提煉", "提炼", "長按穿戴中", "长按穿戴中", "取消", "購買", "购买")
        ) or bool(re.search(r"\d+\s*/\s*\d+\s*pt", text_corpus, re.IGNORECASE))
        if not has_hero_list_ui and any(k in text_corpus for k in ("萬全準備", "万全准备", "LV.", "Lv.")):
            logger.info("【获得装备 -> 动画防抢跑】右侧战斗员列表尚未弹出 -> 静默等待 0.5s，不盲点 1 号位...")
            time.sleep(0.5)
            return True

        # 已在函数入口通过 _event_scene_same(raw_img) 更新停留轮数
        eq_stuck = getattr(self, "_evt_stuck", 0)
        refine_crop = raw_img[int(0.88 * h):int(0.95 * h), int(0.58 * w):int(0.77 * w)]
        refine_hsv = cv2.cvtColor(refine_crop, cv2.COLOR_BGR2HSV) if refine_crop.size > 0 else None
        has_refine_btn = any(k in text_corpus for k in ("提煉", "提炼", "提烦", "提練")) or (
            refine_hsv is not None
            and np.count_nonzero(
                cv2.inRange(refine_hsv, np.array([150, 80, 100]), np.array([180, 255, 255]))
                | cv2.inRange(refine_hsv, np.array([0, 80, 100]), np.array([15, 255, 255]))
            ) >= 5000
        )
        # 三名战斗员与三个装备槽的坐标定义（含外框用于发光检测，内框用于空/满亮度检测）：
        # 槽位1=武器 (rx: 0.74~0.785), 槽位2=防具 (rx: 0.81~0.855), 槽位3=饰品 (rx: 0.88~0.925)
        # 战斗员行：行1=(0.26~0.36), 行2=(0.47~0.57), 行3=(0.68~0.78)
        slot_xs = [(0.740, 0.785), (0.810, 0.855), (0.880, 0.925)]
        slot_frame_xs = [(0.724, 0.792), (0.794, 0.862), (0.864, 0.932)]
        row_ys = [(0.260, 0.360), (0.470, 0.570), (0.680, 0.780)]
        hero_click_ys = [0.290, 0.510, 0.730]
        slot_names = ["武器(槽位1)", "防具(槽位2)", "饰品(槽位3)"]

        # 1. 精准锁定目标装备槽位：
        #    第一优先：左侧装备卡属性主词条（武器固定「攻擊力」、防具固定「防禦力」、饰品固定「HP」），100% 确定，绝不因暗色图标误判成武器！
        #    第二兜底：检测外框发光像素（slot_frame_xs 含边框，修复旧版仅裁内部导致 glow=[0,0,0] 默认武器的问题）
        targets_eq = self._ocr_targets(raw_img, state)
        left_card_texts = " ".join(
            (getattr(t, "text", "") or "")
            for t in targets_eq
            if getattr(t, "center_rel", (1.0, 1.0))[0] <= 0.55 and 0.35 <= getattr(t, "center_rel", (0.0, 0.0))[1] <= 0.65
        )
        ocr_slot_idx = None
        if any(k in left_card_texts for k in ("攻擊力", "攻击力", "攻擎力", "ATK")):
            ocr_slot_idx = 0
        elif any(k in left_card_texts for k in ("防禦力", "防御力", "防微力", "防备力", "DEF")):
            ocr_slot_idx = 1
        elif re.search(r"\bHP\b|生命", left_card_texts, re.IGNORECASE):
            ocr_slot_idx = 2

        glow_scores = [0, 0, 0]
        for s in range(3):
            for r in range(3):
                x1, x2 = int(slot_frame_xs[s][0] * w), int(slot_frame_xs[s][1] * w)
                y1, y2 = int(row_ys[r][0] * h), int(row_ys[r][1] * h)
                crop_slot = raw_img[y1:y2, x1:x2]
                if crop_slot.mean() < 75:
                    glow_scores[s] += int(np.count_nonzero(crop_slot > 165))

        if ocr_slot_idx is not None:
            target_slot_idx = ocr_slot_idx
            logger.info(f"【获得装备 -> 槽位分析】主词条锁定({left_card_texts[:24].strip()}) | 发光={glow_scores} -> 锁定目标装备类型: {slot_names[target_slot_idx]}")
        else:
            target_slot_idx = int(np.argmax(glow_scores))
            logger.info(f"【获得装备 -> 槽位分析】发光特征分析: {glow_scores} -> 锁定目标装备类型: {slot_names[target_slot_idx]}")

        # 2. 分析各战斗员在 target_slot_idx 上的装备状态（均值 < 70 判定为未穿戴/空）
        empty_heroes = []
        for r in range(3):
            x1, x2 = int(slot_xs[target_slot_idx][0] * w), int(slot_xs[target_slot_idx][1] * w)
            y1, y2 = int(row_ys[r][0] * h), int(row_ys[r][1] * h)
            slot_mean = raw_img[y1:y2, x1:x2].mean()
            if slot_mean < 70:
                empty_heroes.append(r + 1)
            else:
                logger.info(f"【获得装备 -> 状态检测】战斗员 {r + 1} 的 {slot_names[target_slot_idx]} 已有装备 (亮度={slot_mean:.1f})，跳过该角色")

        # 3. 决定目标战斗员（严格三层清晰规则）：
        #    第一层（绝对优先）：只要有战斗员该槽位为空 -> 必须补齐空槽的人，绝不覆盖已有装备的人！
        #      - 若系统【推薦】指向的正好是空槽角色 -> 直接选推荐角色；
        #      - 否则在空槽角色中优先 RL 推荐或按定位匹配（辅助装优先 2/3 号位，输出装优先 1 号位）。
        #    第二层（全员该槽位均已穿戴）：
        #      - 若有系统【推薦】 -> 采纳系统推荐；
        #      - 否则仅当新装备命中 T0 毕业词条 (>=45) 才替换 1 号位主C，普通装备给 3 号位护住主C毕业装。
        bp = resolve_build_preferences(self.config)
        is_support_gear = (
            bp.get("enabled", True)
            and target_slot_idx != 0
            and any(k in text_corpus for k in bp.get("support_equip_keywords", []))
            and not any(k in text_corpus for k in bp.get("dps_equip_keywords", []))
        )
        preferred_order = [2, 3, 1] if is_support_gear else [1, 2, 3]

        hero_pts = self.parse_hero_pt_caps(targets_eq, row_bounds=[(0.18, 0.40), (0.40, 0.62), (0.62, 0.84)], x_min=0.50, x_max=1.0)
        capped_heroes = {h for h, (cur_p, max_p) in hero_pts.items() if cur_p >= max_p}
        if capped_heroes:
            logger.info(f"【获得装备 -> 记忆上限过滤】角色 {sorted(capped_heroes)} 已达记忆上限 ({ {h: hero_pts[h] for h in sorted(capped_heroes)} })，优先避开...")

        # 若轮换尝试后仍卡住 >= 3 轮（例如「每位戰鬥員只能穿戴1個神話級別裝備」或记忆上限导致全員確認灰置），立即点【提煉】或【取消】脱困！
        if eq_stuck >= 3:
            if is_shop_buy_preview:
                logger.warning(f"【商店装备 -> 购买未推进脱困】连续确认无效 (stuck={eq_stuck}) -> 点击【取消】+ ESC 退出...")
                self.ctx.input.click_rel(0.360, 0.925, delay_after=0.8, label="【商店装备】取消退出")
                self.ctx.input.tap_action("cancel", delay_after=0.8, label="【商店装备】ESC退出")
                return True
            if has_refine_btn:
                logger.warning(f"【获得装备 -> 无法穿戴脱困】连续确认无效 (stuck={eq_stuck}) -> 点击底部红色【提煉】转化为金币！")
                self.ctx.input.click_rel(0.675, 0.915, delay_after=1.2, label="【装备】提炼脱困")
                return True
            logger.warning(f"【获得装备 -> 无法穿戴脱困】连续确认无效 (stuck={eq_stuck}) -> 按 ESC 返回！")
            self.ctx.input.tap_action("cancel", delay_after=1.0, label="【装备】ESC返回")
            return True

        rec_hero = None
        for t in targets_eq:
            txt = getattr(t, "text", "") or (t.get("text", "") if isinstance(t, dict) else "")
            loc = t.center_rel if hasattr(t, "center_rel") else None
            if loc is not None and loc[0] >= 0.52 and any(k in txt for k in ("推薦", "推荐", "推属", "推篤", "薦")):
                # 实测 👍 推薦 胶囊位于各角色卡上边框：1号≈0.22 / 2号≈0.42 / 3号≈0.625 -> 阈值 <0.36 / <0.56 / >=0.56 绝不压线误判
                rec_hero = 1 if loc[1] < 0.36 else (2 if loc[1] < 0.56 else 3)
                break

        # 同步扫描 3x3 装备覆盖矩阵供 AlphaChaos PPO (<0.3ms) 评估边际收益
        gear_tiers = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        for rr in range(3):
            for ss in range(3):
                gx1, gx2 = int(slot_xs[ss][0] * w), int(slot_xs[ss][1] * w)
                gy1, gy2 = int(row_ys[rr][0] * h), int(row_ys[rr][1] * h)
                gear_tiers[rr][ss] = 2 if raw_img[gy1:gy2, gx1:gx2].mean() >= 75 else 0

        eq_kws = bp.get("equipment_keywords", {}) if bp.get("enabled", True) else {}
        item_score, item_hits = TargetManager.score_text_keywords(text_corpus, eq_kws)
        est_item_tier = 4 if item_score >= 60 else (3 if item_score >= 45 else 2)
        econ = getattr(self, "econ_state", None) or getattr(self, "econ", None)
        prog_ratio = econ.progress_ratio if econ is not None else 0.5
        LIVE_RUN_STATE.sync_gear_matrix(gear_tiers)
        LIVE_RUN_STATE.sync_vitals(layer=int(round(prog_ratio * LIVE_RUN_STATE.total_layers)))

        rl_equip_hero = None
        rl_equip_note = ""
        try:
            from ..rl.macro_advisor import RL_MACRO_ADVISOR
            rl_eq = RL_MACRO_ADVISOR.advise_equip_hero(
                gear_tiers=gear_tiers,
                item_slot=target_slot_idx,
                item_tier=est_item_tier,
                rec_hero=(rec_hero - 1) if rec_hero is not None else -1,
                progress_ratio=prog_ratio,
            )
            if rl_eq is not None:
                rl_equip_hero = rl_eq[0] + 1
                rl_equip_note = rl_eq[2]
        except Exception:  # noqa: BLE001
            pass

        uncapped_empty = [h_id for h_id in empty_heroes if h_id not in capped_heroes]
        cand_empty = uncapped_empty or empty_heroes
        if cand_empty:
            if rec_hero is not None and rec_hero in cand_empty:
                chosen_hero = rec_hero
                logger.info(
                    f"【获得装备 -> 补齐空槽+推荐】优先补齐空槽 {cand_empty} 且命中系统【推薦】战斗员 {chosen_hero}！"
                )
            elif rl_equip_hero is not None and rl_equip_hero in cand_empty:
                chosen_hero = rl_equip_hero
                logger.info(f"【获得装备 -> 补齐空槽+RL】空槽 {cand_empty} | {rl_equip_note}")
            else:
                chosen_hero = next((h_id for h_id in preferred_order if h_id in cand_empty), cand_empty[0])
                role_note = "辅助向装备->优先2/3号位" if is_support_gear else "输出/通用装->优先1号主C"
                logger.info(
                    f"【获得装备 -> 补齐空槽】优先补齐空槽 {cand_empty}（绝不覆盖已装备角色；{role_note}）-> 分配给战斗员 {chosen_hero}！"
                )
        elif rec_hero is not None and rec_hero not in capped_heroes:
            chosen_hero = rec_hero
            logger.info(f"【获得装备 -> 全满采纳推荐】三名角色均已穿戴 {slot_names[target_slot_idx]}，采纳系统【推薦】替换战斗员 {chosen_hero}...")
        else:
            uncapped_all = [h_id for h_id in (3, 2, 1) if h_id not in capped_heroes]
            if rl_equip_hero is not None and rl_equip_hero not in capped_heroes and not (rl_equip_hero == 1 and item_score < 45):
                chosen_hero = rl_equip_hero
                logger.info(f"【获得装备 -> 全满RL】{rl_equip_note} (词条分={item_score})")
            elif item_score >= 45 and 1 not in capped_heroes:
                chosen_hero = 1
                logger.info(f"【获得装备 -> 毕业替换】全员满槽且新装命中高分词条 {item_hits} (得分={item_score}) -> 替换给 1 号位主C！")
            else:
                chosen_hero = uncapped_all[0] if uncapped_all else 3
                logger.info(f"【获得装备 -> 主C护装】全员满槽且新装得分={item_score}<45，避免顶掉 1 号位毕业装 -> 分配给 {chosen_hero} 号位...")

        try:
            from ..core.sample_logger import SAMPLE_LOGGER
            SAMPLE_LOGGER.log(
                "rl_equip_decision",
                slot=target_slot_idx,
                empty_heroes=empty_heroes,
                rec_hero=rec_hero,
                rl_hero=rl_equip_hero,
                chosen_hero=chosen_hero,
                item_score=item_score,
                hits=item_hits,
            )
        except Exception:  # noqa: BLE001
            pass

        # 卡住 1~2 轮时轮换其余战斗员（例如「每位戰鬥員只能穿戴1個神話級別裝備」导致目标角色不可穿戴）
        if 1 <= eq_stuck <= 2:
            alt_heroes = [hid for hid in (1, 2, 3) if hid != chosen_hero]
            prev_hero = chosen_hero
            chosen_hero = alt_heroes[(eq_stuck - 1) % len(alt_heroes)]
            logger.warning(
                f"【获得装备 -> 轮换试穿】第 {prev_hero} 号位未推进 (stuck={eq_stuck}，可能受神话限制/记忆上限) -> 改试第 {chosen_hero} 号位..."
            )

        # 4. 点击选择目标战斗员
        target_ry = hero_click_ys[chosen_hero - 1]
        logger.info(f"【获得装备】点击选中战斗员 {chosen_hero} (坐标: 0.700, {target_ry:.3f})...")
        self.ctx.input.click_area_rel(0.65, target_ry - 0.05, 0.78, target_ry + 0.05, delay_after=0.4, label=f"【装备】选择第{chosen_hero}战斗员")
        time.sleep(0.3)

        # 5. 点击右下角橙色【確認】按钮 (0.890, 0.925 / ENTER)
        LIVE_RUN_STATE.record_equip(
            chosen_hero - 1,
            target_slot_idx,
            est_item_tier,
            item_name=",".join(item_hits[:2]) if item_hits else slot_names[target_slot_idx],
            rec_match=(rec_hero == chosen_hero),
        )
        logger.info(f"【获得装备】已选择目标战斗员，按 ENTER 完成装备分配 | 【状态机更新】{LIVE_RUN_STATE.summary_str()}")
        if is_shop_buy_preview:
            self.ctx.input.click_area_rel(0.55, 0.90, 0.73, 0.95, delay_after=1.5, label="【商店装备】点击購買")
        elif eq_stuck >= 2 or not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【装备】ENTER确认分配"):
            self.ctx.input.click_area_rel(0.84, 0.88, 0.95, 0.95, delay_after=1.5, label="【装备】确认分配")
        return True

    def is_epiphany_hero_screen(self, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """Check if current screen is Epiphany Combatant Selection (選擇欲獲得【靈光一閃】的戰鬥員)."""
        text_corpus = " ".join(state.raw_texts) if state else ""
        if any(k in text_corpus for k in ["零號系統", "零号系统", "零号系統", "選擇法典", "选择法典"]):
            return False
        # 绝不能劫持任何卡牌选择 / 3选1灵光效果 / 触发灵光一闪选牌界面
        card_disqualifiers = (
            "卡牌", "卡片", "效果", "長按", "长按", "查看內容", "查看内容",
            "CAPS", "SPACE", "SPACP", "欲觸發", "欲触发", "欲發靈光", "欲发灵光",
            "欲複製", "欲复制", "欲轉換", "欲转换", "140pt", "120pt", "技能", "攻擊", "強化",
        )
        if any(k in text_corpus for k in card_disqualifiers):
            return False
        try:
            from ..core.yolo_vision import YOLO_VISION
            if YOLO_VISION.is_det_ready and raw_img is not None:
                if any(b.cls_name == "card_choice" and b.conf >= 0.50 for b in YOLO_VISION.detect_ui(raw_img, conf_thres=0.45)):
                    return False
        except Exception:  # noqa: BLE001
            pass
        has_epiphany = any(k in text_corpus for k in ["靈光一閃", "灵光一闪", "靈光", "灵光", "一閃", "一闪", "【靈光一】", "靈光一", "光一閣", "光一阁", "【光一", "光一", "雾光一", "霧光一"])
        has_hero = any(k in text_corpus for k in [
            "戰鬥員", "战斗员", "隊員", "队员", "欲獲得", "欲获得",
            "撐欲瘦得", "撑欲瘦得", "門眞", "门真", "的門眞", "的门真",
            "的眞", "的真", "的圍", "的戟問", "的戰",
            "摆欲得", "摆欲", "欲得", "欲獲",
            # 2026/12/19 17:53 实机残字变体（請選擇欲獲得【靈光一閃】的戰鬥員 → 撰摆欲得 【光一閣】的冒）
            "的冒", "的闺冒", "的閨冒", "的闺", "的閨", "的戟闺", "的戟問", "的戳闺", "的戳閨", "戟闺冒", "戟闺",
        ])
        return has_epiphany and has_hero

    def is_epiphany_screen(self, raw_img: Optional[np.ndarray] = None, state: Optional[GameState] = None) -> bool:
        """Check if current screen is the Epiphany effect card selection screen."""
        if self.is_epiphany_hero_screen(raw_img, state):
            return True
        text_corpus = " ".join(state.raw_texts) if state else ""
        is_event_choice_text = any(k in text_corpus for k in ["分享資訊", "分享资讯", "所選戰鬥員", "所选战斗员", "1次", "一次"])
        if is_event_choice_text:
            return False
        # 零号系统与法典界面绝非局内灵光一闪
        if any(k in text_corpus for k in ["零號系統", "零号系统", "零号系統", "零號系统", "選擇法典", "选择法典", "撐法典", "撑法典", "選撑法典"]):
            return False
        return (
            ("長按卡牌" in text_corpus or "长按卡牌" in text_corpus) or
            (any(k in text_corpus for k in ["靈光一閃", "灵光一闪", "靈光一", "灵光一", "靈光", "灵光"]) and
             any(k in text_corpus for k in ["查看內容", "查看内容", "CAPS", "效果選擇", "效果选择"])) or
            any(k in text_corpus for k in ["選擇您的命運", "选择您的命运", "您的命運", "您的命运", "你的命運", "你的命运", "選摆你的命", "选摆你的命", "選擇命運", "选择命运", "欲適用的命運", "欲适用的命运"]) or
            (any(k in text_corpus for k in ["命運卡牌", "命运卡牌", "命運效果", "命运效果"]) and any(k in text_corpus for k in ["ENTER", "F1", "AP1", "確認", "确认"]))
        )

    # 选牌界面（灵光一闪 3选1 / 卡牌獎勵 3选1）：三张卡各自的 x 范围，统一 y 0.35~0.65
    _CARD_COLUMNS = ((0.19, 0.38), (0.39, 0.58), (0.63, 0.82))
    _CARD_Y = (0.35, 0.65)
    _CARD_CONFIRM = (0.84, 0.88, 0.94, 0.95)   # 右下角【確認】
    _CARD_CHOICE_MAX = 3                        # 最多试 3 张

    # 「选择战斗员领奖」类界面（卡牌奖励 / 装备奖励）：每行左侧有一个「等級」标签，
    # 点它右边一点就是那一行的战斗员
    _ASSIGN_ROW_LABEL_KW = ("等級", "等级", "等摄", "等", "レベル", "LV", "Lv")
    _ASSIGN_ROW_CLICK_DX = 0.09
    _ASSIGN_ROW_MIN_RX = 0.35
    _ASSIGN_ROW_MAX = 3

    def _ocr_targets(self, raw_img: np.ndarray, state: Optional[GameState] = None) -> List[Any]:
        """取 OCR 命中项。优先用 state.targets（不去重的完整列表），否则退回 OCR。
        注意不要用 state.elements —— 它按 text 去重，重名元素（例如三个「等級」标签）会丢。"""
        targets = list(getattr(state, "targets", None) or []) if state is not None else []
        if targets:
            return targets
        return self.ctx.vision.locate_all_texts(raw_img)

    def find_assign_rows(self, raw_img: np.ndarray, state: Optional[GameState] = None) -> List[Dict[str, Any]]:
        """找「選擇欲領取卡牌的戰鬥員 / 获得装备分配」这类界面的战斗员行（按 y 从上到下）。"""
        if raw_img is None or raw_img.size == 0:
            return []
        rows = []
        for t in self._ocr_targets(raw_img, state):
            rx, ry = t.center_rel
            if rx < self._ASSIGN_ROW_MIN_RX:
                continue
            if any(k in t.text for k in self._ASSIGN_ROW_LABEL_KW):
                rows.append({'rx': min(0.95, rx + self._ASSIGN_ROW_CLICK_DX), 'ry': ry, 'text': t.text})
        rows.sort(key=lambda r: r['ry'])
        # 同一行的「等級 / 50」两行标签会挨得很近，去重
        dedup: List[Dict[str, Any]] = []
        for r in rows:
            if not dedup or abs(r['ry'] - dedup[-1]['ry']) > 0.03:
                dedup.append(r)
        if len(dedup) < 2:
            try:
                from ..core.yolo_vision import YOLO_VISION
                if YOLO_VISION.is_det_ready:
                    y_rows = sorted(
                        [b for b in YOLO_VISION.detect_ui(raw_img, conf_thres=0.40) if b.cls_name == "hero_assign_row"],
                        key=lambda b: b.cy,
                    )
                    if len(y_rows) >= 2:
                        dedup = [
                            {"rx": min(0.92, float(b.cx)), "ry": float(b.cy), "text": f"YOLO:{b.conf:.2f}"}
                            for b in y_rows
                        ]
            except Exception:  # noqa: BLE001
                pass
        return dedup[: self._ASSIGN_ROW_MAX]

    def _click_assign_row_then_confirm(self, rows: List[Dict[str, Any]], confirm_rect, tag: str) -> bool:
        """主人规则：点第 k 个战斗员 -> 点【確認】；画面没变就换下一个，最多 3 个。"""
        n = min(len(rows), self._ASSIGN_ROW_MAX)
        idx = ActionLadder.index_for(getattr(self, "_evt_stuck", 0), n)   # 共用「卡住就换下一个」规则
        row = rows[idx]
        if idx > 0:
            logger.warning(f"【{tag}】同一画面已停留 {idx} 轮，前 {idx} 个战斗员点了没反应 -> "
                           f"改点第 {idx + 1}/{n} 个战斗员 (坐标: {row['rx']:.3f}, {row['ry']:.3f})...")
        else:
            logger.info(f"【{tag}】按规则选择第 1 个战斗员 (坐标: {row['rx']:.3f}, {row['ry']:.3f})...")
        self.ctx.input.click_rel(row['rx'], row['ry'], delay_after=0.6, label=f"【{tag}】第{idx + 1}个战斗员")
        time.sleep(0.4)
        c1, c2, c3, c4 = confirm_rect
        # 键盘优先（主人 2026/10/6）：装备/卡牌奖励这类界面底部都标着 `ENTER 確認`，
        # 所以"确认"这一步改按 ENTER，选人/选牌仍然是鼠标点（那些行上没有编号键）。
        logger.info(f"【{tag}】已选第 {idx + 1} 个战斗员 -> 按 ENTER 确认（官方：確認 = ENTER）...")
        if not self.ctx.input.tap_action("confirm", delay_after=1.5, label=f"【{tag}】确认(ENTER)"):
            self.ctx.input.click_area_rel(c1, c2, c3, c4, delay_after=1.5, label=f"【{tag}】确认")
        return True

    def _skip_convert_card(self, raw_img: Optional[np.ndarray]) -> bool:
        """转换卡牌界面跳过：若中央「跳過後將無法獲得獎勵。確定要跳過嗎？」弹窗已出现（OCR 可能漏读），改按 ENTER / 点击橙色【確認】，不再连按 F1。"""
        modal_open = False
        if raw_img is not None and getattr(raw_img, "size", 0) > 0:
            h, w = raw_img.shape[:2]
            band = raw_img[int(h * 0.30):int(h * 0.54), int(w * 0.15):int(w * 0.85)]
            btn = raw_img[int(h * 0.59):int(h * 0.67), int(w * 0.51):int(w * 0.83)]
            if band.size > 0 and btn.size > 0:
                dark_ratio = float(np.mean(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY) < 40))
                hsv = cv2.cvtColor(btn, cv2.COLOR_BGR2HSV)
                orange_px = int(np.count_nonzero((hsv[:, :, 0] >= 8) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 160)))
                orange_ratio = orange_px / max(1, btn.shape[0] * btn.shape[1])
                modal_open = (dark_ratio >= 0.70 and orange_ratio >= 0.35)
        if modal_open:
            logger.warning("【转换卡牌】检测到中央跳过确认弹窗（深色遮罩+橙色【確認】按钮） -> 按 ENTER 確認跳过，不再重按 F1...")
            self._convert_f1_streak = 0
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【转换卡牌】确认跳过(ENTER)"):
                self.ctx.input.click_rel(0.660, 0.632, delay_after=1.2, label="【转换卡牌】点击確認跳过")
            return True
        streak = int(getattr(self, "_convert_f1_streak", 0))
        if streak >= 2:
            logger.warning(f"【转换卡牌】已连续按 F1 {streak} 次仍未关闭 -> 兜底按 ENTER 確認跳过...")
            self._convert_f1_streak = 0
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【转换卡牌】兜底确认(ENTER)"):
                self.ctx.input.click_rel(0.660, 0.632, delay_after=1.2, label="【转换卡牌】兜底点击確認")
            return True
        self._convert_f1_streak = streak + 1
        logger.info("【转换卡牌】检测到「請選擇1張欲轉換的卡牌」界面 -> 按规则按 F1 跳过，不污染卡组...")
        self.ctx.input.send_key(0x70, delay_after=1.2, label="【转换卡牌】跳过(F1)")
        return True

    def handle_epiphany_selection(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        选牌界面（灵光一闪 3选1 / 卡牌獎勵「請選擇1張欲獲得的卡牌」）:
        主人规则 —— 点第 1 张牌，再点右下角【確認】；如果点了没反应（画面不变），
        就改点第 2 张 -> 【確認】，依此类推，最多试 3 张。
        """
        if raw_img is None:
            raw_img = self.ctx.capture.capture()

        # 针对选择欲获得灵光一闪战斗员界面，直接交由 handle_epiphany_hero_selection
        if self.is_epiphany_hero_screen(raw_img, state):
            return self.handle_epiphany_hero_selection(state, raw_img=raw_img)

        # 更新「是否还停在同一幕」计数：卡住轮数 = 已经试过几张牌
        self._event_scene_same(raw_img)
        stuck_cnt = getattr(self, "_evt_stuck", 0)
        text_corpus_ep = " ".join(state.raw_texts) if state is not None else ""

        # 0. 卡组转换（「請選擇1張欲轉換的卡牌」）：必须早于神闪颜色检测，防止卡组中的金框卡牌触发误选！
        if any(k in text_corpus_ep for k in ("欲轉換的卡牌", "欲转换的卡牌", "欲轉換", "欲转换")):
            return self._skip_convert_card(raw_img)

        is_deck_grid_pick = any(
            k in text_corpus_ep
            for k in (
                "欲複製的卡牌", "欲复制的卡牌", "欲複製", "欲复制", "欲復製的卡牌", "欲復製",
                "欲觸發靈光一閃", "欲触发灵光一闪", "觸發靈光一閃", "触发灵光一闪", "欲發靈光", "欲发灵光",
                "選擇您的命運", "选择您的命运", "您的命運", "您的命运", "你的命運", "你的命运", "選摆你的命", "选摆你的命", "欲適用的命運",
                "卡牌獎勵", "卡牌奖励", "欲獲得的卡牌", "欲获得的卡牌",
            )
        )

        if getattr(self, "_memory_cap_skip_until", 0.0) > time.time() and is_deck_grid_pick:
            logger.warning("【记忆上限 -> 安全跳过】刚触发记忆上限弹窗，按 F1 跳过本次复制/选牌，避免超越上限反复弹窗...")
            if not self.ctx.input.send_key(KEYS["F1"], delay_after=1.2, label="【记忆上限】跳过选牌(F1)"):
                self.ctx.input.click_rel(0.880, 0.920, delay_after=1.2, label="【记忆上限】点击跳過")
            return True

        # -------------------------------------------------------------
        # 1. 优先检查是否存在「神闪」（金色包边专属卡牌，仅限灵光一闪 3选1）！
        # -------------------------------------------------------------
        from ..core.features import detect_god_epiphany_card
        god_slot, god_det = (None, {}) if is_deck_grid_pick else detect_god_epiphany_card(raw_img)
        if god_slot is not None and stuck_cnt == 0:
            logger.info(
                f"【灵光一闪·神闪】发现场景中存在「神闪」专属强化卡牌！"
                f"卡牌 #{god_slot} 带有金色专属包边 (金色得分={god_det['gold']:.0f}, 其余卡均分={god_det.get('other_avg', 0):.0f}) -> "
                f"最高优先级选定第 {god_slot} 张神闪卡牌 (键盘 {god_slot} 号键 + ENTER)..."
            )
            self.ctx.input.tap_card(god_slot, times=1, delay_after=0.25, label=f"【选牌·神闪】按键{god_slot}")
            self.ctx.input.tap_action("confirm", delay_after=0.6, label="【选牌·神闪】确认(ENTER)")
            LIVE_RUN_STATE.record_epiphany(is_god=True, card_name=f"slot{god_slot}")
            return True

        idx = ActionLadder.index_for(stuck_cnt,
                                     min(self._CARD_CHOICE_MAX, len(self._CARD_COLUMNS)))
        if stuck_cnt == 0 and state is not None:
            tc_ep = " ".join(state.raw_texts or [])
            card_cols = [(0.10, 0.37), (0.37, 0.63), (0.63, 0.90)]
            targets_ep = getattr(state, "targets", None) or []

            # A. 开局命运 3 选 1（選擇您的命運）：优先选「移除卡牌 / 刪除 / 忘卻」(+100)，并交由 AlphaChaos v5 PPO 评估
            is_opening_destiny = any(w in tc_ep for w in ("選擇您的命運", "选择您的命运", "您的命運", "您的命运", "你的命運", "你的命运", "選摆你的命", "选摆你的命", "欲適用的命運", "您的命", "命谨", "命謹", "撰摆您的命", "撰摆"))
            if is_opening_destiny:
                destiny_kws = {"移除": 100, "刪除": 95, "删除": 95, "忘卻": 95, "忘却": 95, "靈光一閃": 70, "灵光一闪": 70, "裝備": 55, "装备": 55, "金幣": 40, "金币": 40}
                opts_vec = []
                col_scores = []
                for x1, x2 in card_cols:
                    col_txt = " ".join((getattr(t, "text", "") or "") for t in targets_ep if x1 <= getattr(t, "center_rel", (0, 0))[0] <= x2 and 0.15 <= getattr(t, "center_rel", (0, 0))[1] <= 0.86)
                    sc, _ = TargetManager.score_text_keywords(col_txt, destiny_kws)
                    is_rem = any(w in col_txt for w in ("移除", "刪除", "删除", "忘卻", "忘却"))
                    is_risk = any(w in col_txt for w in ("HP", "壓力", "压力", "減少", "减少"))
                    opts_vec.append((is_rem, float(sc), is_risk))
                    col_scores.append(sc)
                best_d = int(np.argmax(col_scores))
                try:
                    from ..rl.macro_advisor import RL_MACRO_ADVISOR
                    adv = RL_MACRO_ADVISOR.advise_event_option(opts_vec, hp_ratio=getattr(state, "hp_ratio", None), progress_ratio=0.0)
                    if adv is not None:
                        best_d = adv[0]
                        logger.info(f"【开局命运 -> PPO】{adv[2]} (得分={col_scores})")
                except Exception:
                    pass
                idx = best_d
            else:
                # B. 3 选 1 中立卡奖励（卡牌獎勵 + F1 跳過）：结合 PPO 与主人规则，全是中立卡直接按 F1 跳过不污染卡组！
                is_card_reward_3 = any(w in tc_ep for w in ("卡牌獎勵", "卡牌奖励", "欲獲得的卡牌", "欲获得的卡牌")) and any(w in tc_ep for w in ("F1", "跳過", "跳过"))
                bp = resolve_build_preferences(self.config)
                epi_kws = bp.get("epiphany_keywords", {}) if bp.get("enabled", True) else {}
                cards_vec = []
                col_scores = []
                for x1, x2 in card_cols:
                    col_txt = " ".join((getattr(t, "text", "") or "") for t in targets_ep if x1 <= getattr(t, "center_rel", (0, 0))[0] <= x2 and 0.15 <= getattr(t, "center_rel", (0, 0))[1] <= 0.86)
                    sc, _ = TargetManager.score_text_keywords(col_txt, epi_kws)
                    cards_vec.append((False, float(sc), is_card_reward_3))
                    col_scores.append(sc)
                if is_card_reward_3 and self.config.get("card_reward", {}).get("skip_neutral_cards", True):
                    logger.info("【卡牌奖励3选1 -> 中立卡跳过】检测到 3 选 1 中立卡奖励界面 -> 直接按 F1 跳过，避免污染卡组！")
                    self.ctx.input.send_key(0x70, delay_after=1.0, label="【中立卡3选1】跳过(F1)")
                    return True
                best_score_idx = int(np.argmax(col_scores))
                sorted_scores = sorted(col_scores, reverse=True)
                score_lead = sorted_scores[0] - (sorted_scores[1] if len(sorted_scores) > 1 else 0)
                if max(col_scores) > 0 and score_lead >= 15:
                    idx = best_score_idx
                    logger.info(
                        f"【灵光一闪 -> 毕业词条锁定】第 {idx + 1} 张卡大幅领先 (分={col_scores}, 领跑={score_lead}) -> 禁止PPO覆盖，直接选定！"
                    )
                else:
                    try:
                        from ..rl.macro_advisor import RL_MACRO_ADVISOR
                        adv = RL_MACRO_ADVISOR.advise_card_3choose(cards_vec, can_skip=False, progress_ratio=self.econ.progress_ratio)
                        if adv is not None and adv[0] is not None and max(col_scores) > 0:
                            if col_scores[adv[0]] >= max(col_scores) - 15:
                                idx = adv[0]
                                logger.info(f"【灵光一闪 -> PPO+毕业词条】{adv[2]} (列分={col_scores})")
                            else:
                                logger.info(f"【灵光一闪 -> 拦截PPO偏置】{adv[2]} 被高分毕业词条拦截 (列分={col_scores})")
                    except Exception:
                        pass
                    if max(col_scores) > 0 and col_scores[idx] < max(col_scores):
                        idx = best_score_idx
                        logger.info(f"【灵光一闪 -> 智能配卡】第 {idx + 1} 张卡命中最高毕业词条分 ({col_scores[idx]}) -> 优先选定！")
        rx1, rx2 = self._CARD_COLUMNS[idx]

        if idx > 0:
            logger.warning(f"【选牌】同一画面已停留 {idx} 轮，前 {idx} 张牌没反应 -> "
                           f"改选第 {idx + 1}/{self._CARD_CHOICE_MAX} 张卡牌（键盘 {idx + 1} 号键）...")
        else:
            logger.info(f"【选牌】检测到卡牌选择界面，按规则选第 1 张卡牌（键盘 1 号键）...")

        # 键盘优先（主人 2026/10/6 确认）：灵光一闪选牌界面上，三张牌**自己标着 1/2/3**，
        # 官方快捷键表也写着「使用N號卡牌 / 選擇N號 = 1~9」。按数字键比点列坐标稳得多。
        # 若按键不可用（返回 False）再回退到点击列中心。
        y1, y2 = self._CARD_Y
        det_card_boxes = []
        det_confirm_box = None
        try:
            from ..core.yolo_vision import YOLO_VISION
            if YOLO_VISION.is_det_ready and raw_img is not None:
                d_boxes = YOLO_VISION.detect_ui(raw_img, conf_thres=0.45)
                det_card_boxes = sorted([b for b in d_boxes if b.cls_name == "card_choice"], key=lambda b: b.cx)
                c_boxes = [b for b in d_boxes if b.cls_name == "confirm_btn"]
                if c_boxes:
                    det_confirm_box = c_boxes[0]
        except Exception:  # noqa: BLE001
            pass
        if len(det_card_boxes) == 3 and idx < 3:
            b = det_card_boxes[idx]
            rx1, rx2 = float(b.x1), float(b.x2)
            y1, y2 = float(b.y1), float(b.y2)

        text_corpus = " ".join(state.raw_texts) if state is not None else ""

        # -------------------------------------------------------------
        # 针对「請選擇1張欲觸發靈光一閃的卡牌。」/ 竖排列表选卡牌触发灵光一闪：
        # 特征：出现「欲觸發靈光一閃」/「欲發靈光一」/ 顶部有「選擇卡牌 SPACE/SPACP」
        # 主人规则：当前可看到2行卡，支持滑动浏览；单点选中卡牌后按 ENTER 确认（切忌点击后再发 SPACE 反选！）
        # -------------------------------------------------------------
        is_convert_card = any(k in text_corpus for k in [
            "欲轉換的卡牌", "欲转换的卡牌", "欲轉換", "欲转换",
            "欲搏換", "欲搏换", "搏換的卡牌", "搏换的卡牌",
            "欲轉换", "轉換的卡牌", "转换的卡牌", "張欲搏", "张欲搏",
        ])
        is_copy_card = any(k in text_corpus for k in ["欲複製的卡牌", "欲复制的卡牌", "欲複製", "欲复制"])
        is_trigger_epiphany_card = is_convert_card or is_copy_card or any(k in text_corpus for k in [
            "欲觸發靈光一閃", "欲触发灵光一闪", "觸發靈光一閃", "触发灵光一闪",
            "欲發靈光", "欲发灵光", "欲發靈光一", "欲觸發", "欲触发",
        ]) or (
            any(k in text_corpus for k in ["選擇卡牌", "选择卡牌", "遥摆卡牌", "遙擺卡牌"])
            and any(k in text_corpus for k in ["SPACE", "SPACP", "CAPS", "靈光一閃", "灵光一闪", "靈光一罔", "靈光一"])
        )

        if is_convert_card:
            return self._skip_convert_card(raw_img)

        if is_trigger_epiphany_card:
            kind_cn = "复制卡牌" if is_copy_card else "触发灵光一闪选牌"
            logger.info(f"【{kind_cn}】检测到卡组列表选牌界面...")
            if is_copy_card:
                targets_cp = self._ocr_targets(raw_img, state)
                hero_pts = self.parse_hero_pt_caps(targets_cp, row_bounds=[(0.15, 0.50), (0.50, 0.88)], x_min=0.05, x_max=0.32)
                top_pt = hero_pts.get(1)
                bot_pt = hero_pts.get(2)
                top_capped = (top_pt is not None and top_pt[0] >= top_pt[1])
                bot_capped = (bot_pt is not None and bot_pt[0] >= bot_pt[1])
                if stuck_cnt >= 4:
                    logger.warning(f"【复制卡牌】多轮尝试未推进 (stuck={stuck_cnt}) -> 按 F1 跳过！")
                    self.ctx.input.send_key(0x70, delay_after=1.2, label="【复制卡牌】卡住跳过(F1)")
                    return True
                # FSM 硬掩码筛选合法队员，再交由 AlphaChaos RL 在合法解中选择最优队员或跳过
                legal_rows = [r for r, capped in ((0, top_capped), (1, bot_capped)) if not capped]
                if not legal_rows:
                    logger.info(f"【复制卡牌】当前两行均满记忆 ({top_pt}, {bot_pt}) -> 下滑查找第 3 位队员...")
                    self.ctx.input.drag_rel(0.500, 0.740, 0.500, 0.260, delay_after=0.7, label="【复制卡牌】下滑切换队员")
                    return True
                econ = getattr(self, "econ", None)
                rl_choice = None
                try:
                    from ..rl.macro_advisor import RL_MACRO_ADVISOR
                    pts_list = list(econ.hero_pts) if econ is not None else [top_pt[0] if top_pt else 0, bot_pt[0] if bot_pt else 0, 0]
                    adv = RL_MACRO_ADVISOR.advise_card_hero(
                        op_type="copy",
                        legal_heroes=legal_rows,
                        hero_pts=pts_list,
                        pt_cap=(econ.pt_cap if econ is not None else 140),
                        progress_ratio=(econ.progress_ratio if econ is not None else 0.5),
                        cards_removed=(econ.cards_removed if econ is not None else 0),
                        cards_copied=(econ.cards_copied if econ is not None else 0),
                    )
                    if adv is not None:
                        rl_choice = adv[0]
                        logger.info(f"【复制卡牌 -> 状态机+RL决策】合法行={legal_rows} | {adv[2]}")
                except Exception:
                    pass
                if rl_choice is None and stuck_cnt == 0 and len(legal_rows) == 0:
                    self.ctx.input.send_key(0x70, delay_after=1.2, label="【复制卡牌】RL跳过(F1)")
                    return True
                pick_row = rl_choice if (rl_choice in legal_rows) else legal_rows[stuck_cnt % len(legal_rows)]
                pick_y = 0.715 if pick_row == 1 else 0.340
                if econ is not None:
                    econ.cards_copied += 1
                LIVE_RUN_STATE.record_card_copy(pick_row, f"row{pick_row + 1}")
                # 单击选中卡牌即可（绝不点完再按 SPACE 反选！）
                self.ctx.input.click_rel(0.355, pick_y, delay_after=0.45, label=f"【复制卡牌】第{pick_row + 1}行卡牌")
                if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【复制卡牌】确认(ENTER)"):
                    if det_confirm_box is not None:
                        self.ctx.input.click_area_rel(det_confirm_box.x1, det_confirm_box.y1, det_confirm_box.x2, det_confirm_box.y2, delay_after=1.2, label="【复制卡牌】点击确认")
                return True

            # 结合 OCR 卡面文字定位第 1/2 行卡牌中心，优先挑第 1 行主C卡牌，若卡住尝试第 2 行或下划
            targets_tr = self._ocr_targets(raw_img, state)
            row1_pts = [t.center_rel for t in targets_tr if 0.28 <= t.center_rel[0] <= 0.86 and 0.14 <= t.center_rel[1] < 0.50]
            row2_pts = [t.center_rel for t in targets_tr if 0.28 <= t.center_rel[0] <= 0.86 and 0.54 <= t.center_rel[1] <= 0.88]
            row1_center = (float(np.median([p[0] for p in row1_pts])), float(np.median([p[1] for p in row1_pts]))) if row1_pts else (0.355, 0.310)
            row2_center = (float(np.median([p[0] for p in row2_pts])), float(np.median([p[1] for p in row2_pts]))) if row2_pts else (0.355, 0.700)
            cand_pts = [row1_center, row2_center]

            if stuck_cnt >= 3:
                logger.warning(f"【{kind_cn}】多轮选牌未推进 (stuck={stuck_cnt}) -> 下滑查找其它卡牌...")
                self.ctx.input.drag_rel(0.450, 0.750, 0.450, 0.250, delay_after=0.6, label=f"【{kind_cn}】向上拖拽浏览")
                time.sleep(0.3)
                ladder_idx = 0
            else:
                ladder_idx = ActionLadder.index_for(stuck_cnt, len(cand_pts))

            click_x, click_y = cand_pts[ladder_idx]
            logger.info(f"【{kind_cn}】单点选中第 {ladder_idx + 1} 行候选卡牌 (坐标: {click_x:.3f}, {click_y:.3f}) -> 按 ENTER 确认（不按SPACE防反选）...")
            self.ctx.input.click_rel(click_x, click_y, delay_after=0.45, label=f"【{kind_cn}】第{ladder_idx + 1}张卡牌")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label=f"【{kind_cn}】确认(ENTER)"):
                if det_confirm_box is not None:
                    self.ctx.input.click_area_rel(det_confirm_box.x1, det_confirm_box.y1, det_confirm_box.x2, det_confirm_box.y2, delay_after=1.2, label=f"【{kind_cn}】点击确认")
                else:
                    self.ctx.input.click_area_rel(0.82, 0.85, 0.98, 0.94, delay_after=1.2, label=f"【{kind_cn}】点击确认")
            return True

        is_epiphany_3cards = any(k in text_corpus for k in [
            "靈光一閃效果", "灵光一闪效果", "請選擇靈光一閃", "请选择灵光一闪"
        ]) or (
            any(k in text_corpus for k in ["靈光一閃", "灵光一闪", "靈光一", "灵光一", "靈光", "灵光"]) and
            any(k in text_corpus for k in ["查看內容", "查看内容", "CAPS", "效果選擇", "效果选择"])
        ) or (
            state is not None and getattr(state, "route", None) == SceneType.EPIPHANY_CARDS
        )

        if is_epiphany_3cards:
            # 针对 3选1 灵光一闪效果 / 卡牌奖励界面（卡片下方标有 ①/②/③ 官方快捷键）：
            # 2026/12/26 实机修复 (070048)：若按键已选中（右下【確認】已亮橙），直接确认绝不再点卡面反选！
            # stuck_cnt>=1 时改为直接点击卡牌区（不再先按键后点击互相抵消）。
            if raw_img is not None and self._is_epiphany_confirm_orange(raw_img):
                logger.info("【灵光一闪选牌】右下角【確認】已亮橙 -> 直接按 ENTER / 点击确认...")
                if not self.ctx.input.tap_action("confirm", delay_after=0.6, label="【选牌】确认(ENTER)"):
                    c1, c2, c3, c4 = self._CARD_CONFIRM
                    self.ctx.input.click_area_rel(c1, c2, c3, c4, delay_after=0.6, label="【选牌】确认选择")
                LIVE_RUN_STATE.record_epiphany(is_god=False, card_name=f"choice{idx + 1}")
                return True
            logger.info(f"【灵光一闪选牌】检测到 3选1 效果界面 -> 优先按快捷键 {idx + 1} + ENTER 极速选定...")
            if stuck_cnt >= 1:
                self.ctx.input.click_area_rel(rx1, y1, rx2, y2, delay_after=0.35, label=f"【选牌】第{idx + 1}张卡牌")
            else:
                self.ctx.input.tap_card(idx + 1, times=1, delay_after=0.30, label=f"【选牌】按键{idx + 1}")
            self.ctx.input.tap_action("confirm", delay_after=0.6, label="【选牌】确认(ENTER)")
            LIVE_RUN_STATE.record_epiphany(is_god=False, card_name=f"choice{idx + 1}")
            return True

        # 普通卡牌奖励选择（卡牌奖励界面，右下角有【確認】按钮）：
        self.ctx.input.click_area_rel(rx1, y1, rx2, y2, delay_after=0.4, label=f"【选牌】第{idx + 1}张卡牌")
        logger.info(f"【选牌】已点第 {idx + 1} 张牌 -> 按 ENTER 确认（官方：確認 = ENTER）...")
        c1, c2, c3, c4 = self._CARD_CONFIRM
        if not self.ctx.input.tap_action("confirm", delay_after=0.8, label="【选牌】确认(ENTER)"):
            self.ctx.input.click_area_rel(c1, c2, c3, c4, delay_after=0.8, label="【选牌】确认选择")
        return True

    def _is_epiphany_confirm_orange(self, raw_img: Optional[np.ndarray]) -> bool:
        """检查右下角 [ENTER 確認] 按钮是否已亮橙（说明已选中战斗员，切勿再按1/2/3或点卡面反选）。"""
        if raw_img is None or raw_img.size == 0:
            return False
        h, w = raw_img.shape[:2]
        roi = raw_img[int(0.88 * h):int(0.96 * h), int(0.82 * w):int(0.97 * w)]
        if roi.size == 0:
            return False
        mean_bgr = roi.mean(axis=(0, 1))
        return float(mean_bgr[2] - mean_bgr[0]) >= 50.0 and float(mean_bgr[2]) >= 160.0

    def handle_epiphany_hero_selection(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Handle Epiphany Combatant Selection (選擇欲獲得【靈光一閃】的戰鬥員):
        主人 2026/10/11 核心规则与真机教训：
        - 默认优先选 1 号位战斗员；
        - 若某位战斗员没有可灵光一闪的卡牌或达到上限，无法被选中，确认按钮置灰/无法推进时，
          绝不能死死在 1 号位原地盲点！必须智能轮换：1 号位不行立即去 2 号位，依次类推到 3 号位！
        - ⚠️ 2026/12/08 实机教训：按键 1/2/3 与鼠标点击卡面均会触发选中，且在已选中状态下再次点击同一卡面会**反选置灰**；
          禁止“按键后紧跟补点卡面”，且若右下角確認已亮橙则直接确认、绝不重选。
        - 3 位战斗员卡牌水平分布：
          1 号位 (左): rx 0.245 (区域 0.18~0.31, 0.35~0.65), 快捷键 1
          2 号位 (中): rx 0.500 (区域 0.43~0.57, 0.35~0.65), 快捷键 2
          3 号位 (右): rx 0.755 (区域 0.68~0.82, 0.35~0.65), 快捷键 3
        """
        logger.info("【灵光一闪选人】处理选择灵光一闪战斗员...")
        if raw_img is None:
            raw_img = self.ctx.capture.capture()

        # 跟踪同一幕停留轮数
        self._event_scene_same(raw_img)
        stuck = getattr(self, "_evt_stuck", 0)

        if self._is_epiphany_confirm_orange(raw_img):
            logger.info(f"【灵光一闪选人】確認按钮已亮橙 (stuck={stuck})，直接确认避免反选...")
            if stuck < 2 and self.ctx.input.tap_action("confirm", delay_after=1.2, label="【灵光一闪】确认战斗员(ENTER)"):
                return True
            self.ctx.input.click_area_rel(0.83, 0.88, 0.95, 0.96, delay_after=1.2, label="【灵光一闪】确认战斗员")
            return True

        hero_coords = [
            (1, (0.18, 0.35, 0.31, 0.65), 0.245, 0.500),
            (2, (0.43, 0.35, 0.57, 0.65), 0.500, 0.500),
            (3, (0.68, 0.35, 0.82, 0.65), 0.755, 0.500),
        ]

        # 动态优先级：优先给未成型米卡(如记忆<80pt)补灵光；已近/满140pt角色自动降权后置
        hero_order = [1, 2, 3]
        team_cfg = (self.config.get("build_preferences", {}) or {}).get("team", []) or []
        mika_slot = next(
            (i + 1 for i, name in enumerate(team_cfg[:3]) if "米卡" in str(name) or "mika" in str(name).lower()),
            None,
        )
        raw_mem = list(getattr(getattr(self, "econ", None), "hero_memory", [0, 0, 0]) or [0, 0, 0])
        mem = [int(raw_mem[i]) if i < len(raw_mem) else 0 for i in range(3)]
        if mika_slot is not None and mem[mika_slot - 1] < 80:
            hero_order = [mika_slot] + [s for s in hero_order if s != mika_slot]
        hero_order = sorted(hero_order, key=lambda s: 1 if mem[s - 1] >= 120 else 0)

        # 战斗员轮换阶梯
        slot_num = hero_order[stuck % len(hero_order)]
        _, area, cx, cy = hero_coords[slot_num - 1]

        if stuck > 0:
            logger.warning(
                f"【灵光一闪选人】上一位战斗员未成功推进 (stuck={stuck}) -> "
                f"智能轮换切换至第 {slot_num} 号位战斗员 (顺序={hero_order}, 坐标: {cx:.3f}, {cy:.3f})..."
            )
        else:
            prio_tag = "米卡回费优先" if (mika_slot == slot_num and mem[slot_num - 1] < 80) else "默认"
            logger.info(
                f"【灵光一闪选人】({prio_tag}) 选择第 {slot_num} 号位战斗员 (记忆={mem}, 坐标: {cx:.3f}, {cy:.3f})..."
            )

        if stuck < 3:
            # 1. 前三轮（依次试 1/2/3 号位）：纯键盘，禁止同一轮按键后再补点卡面导致反选置灰
            self.ctx.input.tap_card(slot_num, times=1, delay_after=0.35, label=f"【灵光一闪】按键{slot_num}")
            time.sleep(0.3)
            logger.info(f"【灵光一闪选人】已选中第 {slot_num} 号位战斗员，按 ENTER 完成选择...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【灵光一闪】确认战斗员(ENTER)"):
                self.ctx.input.click_area_rel(0.83, 0.88, 0.95, 0.96, delay_after=1.2, label="【灵光一闪】确认战斗员")
        else:
            # 2. 三轮快捷键均未推进时：切换纯鼠标点选 + 点击右下確認，绝不混用按键与点击
            self.ctx.input.click_area_rel(area[0], area[1], area[2], area[3], delay_after=0.45, label=f"【灵光一闪】第{slot_num}槽位")
            time.sleep(0.3)
            logger.info(f"【灵光一闪选人】已鼠标点选第 {slot_num} 号位战斗员，点击確認完成选择...")
            self.ctx.input.click_area_rel(0.83, 0.88, 0.95, 0.96, delay_after=1.2, label="【灵光一闪】确认战斗员")
        return True

    def _draw_bubble_overlay(self, bubbles: List[Dict[str, Any]]) -> None:
        """把全部搜索气泡画到 overlay 上（第 1 个青色、其余黄色）。"""
        if not getattr(self.ctx, "overlay", None):
            return
        overlay_boxes = []
        for i, b in enumerate(bubbles):
            overlay_boxes.append({
                'bbox': b['bbox'],
                'label': f"【搜索】[🔍] ({b['score']:.2f})",
                'click': (b['cx'], b['cy']),
                'color': '#00FFFF' if i == 0 else '#FFFF00'
            })
        self.ctx.overlay.show_boxes(overlay_boxes, duration=1.2)

    def _build_bubble_ladder(self, bubbles: List[Dict[str, Any]], h: int, w: int) -> ActionLadder:
        """
        把 `_EVT_LADDER` 的三类动作编成执行阶梯（统一由 ActionLadder 选级/封顶）：
          - `bubble`：点第 N 个搜索气泡（同点快速连点）
          - `ground`：点气泡正下方的地面发光物（物体本体）
          - `rel`   ：相对坐标点击（剧情推进 / 右上角跳过），保持默认点击时序
        """
        steps: List[Attempt] = []

        def _make(kind: str, payload, label: str):
            def _run() -> None:
                if kind == "key":
                    # 键盘优先：探索交互点 = F1/F2/F3；推进 = SPACE；跳过 = Z
                    from ..core.keys import resolve, KEYS
                    vk = resolve(payload)
                    if vk is None:
                        raise ValueError(f"未知按键 {payload}")
                    nice = self._EVT_KEY_LABELS.get(str(payload).upper(), f"【按键】{payload}")
                    self.ctx.input.send_key(vk, delay_after=1.2, label=nice)
                elif kind == "bubble":
                    i = min(payload, len(bubbles) - 1)
                    b = bubbles[i]
                    self.ctx.input.click_client(b['cx'], b['cy'], delay_after=1.5, jitter=4,
                                                label=f"【搜索】气泡#{i} x{self._BUBBLE_CLICK_COUNT}",
                                                press_ms=self._BUBBLE_CLICK_PRESS_MS,
                                                move_gap_ms=self._BUBBLE_CLICK_MOVE_GAP_MS,
                                                clicks=self._BUBBLE_CLICK_COUNT,
                                                click_gap_ms=self._BUBBLE_CLICK_GAP_MS)
                elif kind == "ground":
                    i = min(payload, len(bubbles) - 1)
                    b = bubbles[i]
                    gy = min(h - 2, b['cy'] + int(0.13 * h))
                    logger.info(f"【局内探索】改点气泡正下方的地面发光物体 (坐标: {b['cx'] / w:.3f}, {gy / h:.3f})...")
                    self.ctx.input.click_client(int(b['cx']), int(gy), delay_after=1.5, jitter=6,
                                                label=f"【搜索】地面物体 x{self._BUBBLE_CLICK_COUNT}",
                                                press_ms=self._BUBBLE_CLICK_PRESS_MS,
                                                move_gap_ms=self._BUBBLE_CLICK_MOVE_GAP_MS,
                                                clicks=self._BUBBLE_CLICK_COUNT,
                                                click_gap_ms=self._BUBBLE_CLICK_GAP_MS)
                else:  # "rel"
                    rx, ry = payload
                    self.ctx.input.click_rel(rx, ry, delay_after=1.5, label=label)
            return _run

        for label, kind, payload in self._EVT_LADDER:
            steps.append(Attempt(label, _make(kind, payload, label)))
        return ActionLadder(self.ctx, steps, tag="局内探索")

    def get_event_choices(self, raw_img: np.ndarray, state: Optional[GameState] = None) -> List[Dict[str, Any]]:
        """
        Extract and prioritize multi-choice dialog boxes:
        Priority rule:
        1. 灵光一闪 (Priority 1: score = 100)
        2. 装备 (Priority 2: score = 50)
        3. 其他 (Priority 3: score = 10)
        """
        if raw_img is None or raw_img.size == 0:
            return []

        h, w = raw_img.shape[:2]
        # Get OCR targets（用不去重的完整列表：底部可能有多个同名文本块）
        targets = self._ocr_targets(raw_img, state)

        choice_items = []
        for t in targets:
            rx, ry = t.center_rel
            if 0.65 <= ry <= 0.95 and 0.10 <= rx <= 0.90:
                choice_items.append({'text': t.text, 'rx': rx, 'ry': ry, 'cx': t.center[0], 'cy': t.center[1]})

        if not choice_items:
            return []

        # Horizontal clustering into option cards
        choice_items.sort(key=lambda item: item['cx'])
        clusters = []
        for item in choice_items:
            if not clusters or (item['cx'] - clusters[-1]['items'][-1]['cx'] > int(100 * (w / 1024.0))):
                clusters.append({'items': [item]})
            else:
                clusters[-1]['items'].append(item)

        options = []
        for c in clusters:
            all_text = " ".join(item['text'] for item in c['items'])
            mean_rx = float(np.mean([item['rx'] for item in c['items']]))
            mean_ry = float(np.mean([item['ry'] for item in c['items']]))

            # If text consists only of numbers/symbols (e.g. item counts "20 13", "30", "84,000")
            cleaned_letters = re.sub(r'[\d\s,./+%\-–]+', '', all_text).strip()
            if not cleaned_letters:
                priority = -1
                tag = "数值/物品数量"
            elif any(k in all_text for k in ["取消", "離開", "离开", "返回"]):
                priority = -1000
                tag = "取消"
            elif any(k in all_text for k in ["擲骰", "掷骰", "骰子", "般子", "相子", "般影"]):
                priority = -1
                tag = "掷骰提示"
            elif any(k in all_text for k in ["確認", "确认", "確定", "确定"]):
                priority = 200
                tag = "确认"
            elif any(k in all_text for k in ["靈光一閃", "灵光一闪", "靈光", "灵光", "一閃", "一闪"]):
                priority = 100
                tag = "灵光一闪"
                if any(k in all_text for k in ["神之靈", "神之灵", "神閃", "神闪"]):
                    priority = 105
                    tag = "神之灵光一闪"
            elif any(k in all_text for k in ["移除1", "移除卡牌", "移除卡片", "忘卻", "忘却", "刪除", "删除"]):
                priority = 75
                tag = "移除精简卡组"
            elif any(k in all_text for k in ["裝備", "装备", "装備"]):
                priority = 50
                tag = "装备"
            elif any(k in all_text for k in ["中立卡牌", "中立卡", "中立稀有", "中立傳說", "中立传说"]):
                # 主人 2026/10/11 核心规则：凡是中立卡尽量不选/跳过，优先级降至 5，有多选分支时优先选其他奖励
                priority = 5
                tag = "中立卡(降权)"
            elif any(k in all_text for k in ["跳過", "跳过", "放棄", "放弃"]):
                priority = 8
                tag = "跳过/放弃"
            elif any(k in all_text for k in ["選擇", "选择", "搜索", "搭話", "搭话", "調查", "调查", "前進", "前进", "觀察", "观察", "觸碰", "触碰", "無視", "无视", "獲得", "获得",
                                             # 交互提示框常用词（旧表里没有 -> 曾被判成「台词/旁白」丢弃）
                                             "搜查", "觸發", "触发", "結束", "结束", "事件", "互動", "互动",
                                             "移除", "删除", "刪除", "忘卻", "忘却", "銷毀", "销毁", "丟棄", "丢弃", "卡牌", "卡片"]):
                priority = 10
                tag = "其他"
            elif len(clusters) >= 2 and not any(k in all_text for k in ["……", "...", "？", "！", "。"]):
                priority = 10
                tag = "其他"
            else:
                # 形态兜底：底部中央的「事件框」（标题+效果说明的深色面板，例：
                # 「尋找生存訊號 / 選擇3張隨機中立稀有～傳說卡 / 牌的其中1張獲得」，
                # 「結束搜查 / 觸發【結束搜查】事件」）。这类框的文字往往一个白名单词都不沾，
                # 旧逻辑会把它判成「台词/旁白」丢掉 -> 永远不点 -> 卡死。
                # 所以这里只按位置与形态兜底。
                is_combat_floating_noise = bool(
                    re.fullmatch(
                        r"(?:WEAK|BREAK|CRIT|MISS|BLOCK|IMMUNE|RESIST|[\d,.\+\-%/\s])+",
                        all_text.strip(),
                        re.IGNORECASE,
                    )
                )
                is_box_shape = (
                    not is_combat_floating_noise
                    and 0.15 <= mean_rx <= 0.85
                    and 0.68 <= mean_ry <= 0.96
                    and len(all_text) <= 60
                    and not any(k in all_text for k in ["長按卡牌", "长按卡牌", "查看內容", "查看内容", "效果選擇", "效果选择"])
                )
                if is_box_shape:
                    priority = 10
                    tag = "事件框"
                else:
                    priority = -1
                    tag = "台词/旁白"

            # 2026/12/26 LV.110 实测避坑：若选项虽带灵光/装备等奖励，但同时强制塞入诅咒/污染卡
            # （如「咒卡牌[染徽兆]強制」），扣分降权至 prio<50 之下，优先选无负面代价的干净奖励/删牌。
            if priority > 0 and priority < 200 and any(
                k in all_text for k in (
                    "詛咒", "诅咒", "咒卡", "汙染", "污染", "染徽兆", "染徵兆",
                    "強制獲得", "强制获得", "傷口", "伤口",
                )
            ):
                priority = max(5, priority - 60)
                tag = f"{tag}(含诅咒降权)"

            options.append({
                'text': all_text,
                'rx': mean_rx,
                'ry': mean_ry,
                'priority': priority,
                'tag': tag
            })

        options = [o for o in options if o['priority'] > 0]
        options.sort(key=lambda o: (-o['priority'], o['rx']))
        return options

    def has_event_choices(self, raw_img: np.ndarray, state: Optional[GameState] = None) -> bool:
        """Check if any multi-choice dialog boxes are currently on screen."""
        return len(self.get_event_choices(raw_img, state)) > 0

    def check_and_click_close_x(self, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Check and click the top-right close [X] button.
        Used to close drawers, info popups, or accidental overlays.
        """
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
        if raw_img is None or raw_img.size == 0:
            return False

        h, w = raw_img.shape[:2]
        crop = raw_img[:int(0.15 * h), int(0.85 * w):]
        if crop.size == 0:
            return False

        tpl_x = self._get_close_x_template()
        if tpl_x is None:
            return False

        scale = h / 576.0
        ts = cv2.resize(tpl_x, (0, 0), fx=scale, fy=scale)
        if crop.shape[0] < ts.shape[0] or crop.shape[1] < ts.shape[1]:
            return False

        res = cv2.matchTemplate(crop, ts, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv >= 0.70:
            cx = int(0.85 * w + ml[0] + ts.shape[1] // 2)
            cy = int(ml[1] + ts.shape[0] // 2)
            rx, ry = cx / w, cy / h
            logger.info(f"【关闭弹窗】检测到右上角 [X] 关闭按钮 (置信度={mv:.2f}, 坐标: {rx:.3f}, {ry:.3f})，点击关闭...")
            if getattr(self.ctx, "overlay", None):
                self.ctx.overlay.show_boxes([{
                    'bbox': (cx - 20, cy - 20, 40, 40),
                    'label': "【关闭】X 按钮",
                    'click': (cx, cy),
                    'color': '#FF5555'
                }], duration=1.0)
            self.ctx.input.click_client(cx, cy, delay_after=1.2)
            return True
        return False

    def check_and_click_leave_button(self, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Check and click the universal bottom-right orange button [▷ 離開 / ✓ 獲得]
        present at the end of combat, events, and campfire rest.
        Note: If this is an info drawer with a close [X] and a "撤退" button, NEVER click retreat!
        """
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
        if raw_img is None or raw_img.size == 0:
            return False

        # If there's an X button on screen (like 关卡资讯), prioritize X and NEVER click retreat!
        if self.check_and_click_close_x(raw_img):
            return True

        h, w = raw_img.shape[:2]
        crop_btn = raw_img[int(0.85 * h):int(0.96 * h), int(0.75 * w):int(0.98 * w)]
        if crop_btn.size == 0:
            return False

        hsv = cv2.cvtColor(crop_btn, cv2.COLOR_BGR2HSV)
        mask_orange = cv2.inRange(hsv, np.array([8, 120, 120]), np.array([25, 255, 255]))
        orange_pixels = np.count_nonzero(mask_orange)

        if orange_pixels >= 2200:
            logger.info("【局内出口】检测到右下角橙色带箭头【▷ 離開/獲得】按钮，点击离开返回路线 (坐标: 0.885, 0.915)...")
            self.ctx.input.click_area_rel(0.82, 0.87, 0.95, 0.96, delay_after=2.0, label="【出口】▷ 離開/獲得")
            return True

        return False

    def handle_event(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Handle Question Mark (Event) selection and multi-choice dialog boxes:
        1. If close [X] button exists (e.g. opened drawer/info popup): click [X] to close
        2. If an Epiphany / equip-assign screen is showing: delegate to its dedicated handler
        3. 底部「事件框 / 选项框」——这才是局内事件真正可点的目标（主人指定规则）：
           只有 1 个就直接点；多个就点第 1 个；同一幕反复触发（点了没反应）就依次改点
           第 2、第 3 个，最多 3 个。优先级 确认 > 灵光一闪 > 装备 仍然保留。
           框的识别带「形态兜底」，不依赖关键字白名单（见 get_event_choices）。
        4. If in-scene search bubbles [🔍] exist: click them; if the screen stays the same
           (click seems ineffective), escalate along _EVT_LADDER instead of retrying forever
        5. If orange leave button is visible: click to leave
        6. Otherwise: advance dialog / interaction
        """
        logger.info("【神秘事件】处理局内事件抉择与交互...")
        if raw_img is None:
            raw_img = self.ctx.capture.capture()

        # 每轮更新「是否还停在同一幕」计数：下面的「事件框轮换」和「气泡升级阶梯」共用它
        self._event_scene_same(raw_img)
        stuck = getattr(self, "_evt_stuck", 0)

        # 0. Check if close [X] exists (e.g. opened stage info or drawer)
        if self.check_and_click_close_x(raw_img):
            return True

        # 0.4 TIP 教程浮层（「TIP 天上防護牆 推薦 Lv.60 ... 潛力材料 [ENTER] 下一步」）：
        # 主人 2026/12/19：这是教学提示弹窗，不是局内事件！
        # 09:58 卡死帧实锤：被误当事件框连点 3 个选项空转，最后靠卡死守卫 ESC 才退出。
        # 直接按 ENTER【下一步】关闭，绝不当事件处理。
        _tip_corpus = " ".join(state.raw_texts) if state is not None else ""
        if ("TIP" in _tip_corpus.upper()) and any(
            w in _tip_corpus for w in ("潛力材料", "潜力材料", "進一步的成長", "进一步的成长",
                                       "推薦", "推荐", "戰鬥員", "战斗员")
        ):
            logger.info("【TIP教学浮层】检测到教程提示弹窗 (TIP/成长提示) -> 不当事件处理，直接关闭...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.2, label="【TIP浮层】下一步(ENTER)"):
                self.ctx.input.click_rel(0.878, 0.912, delay_after=1.2, label="【TIP浮层】点击下一步")
            return True

        # 0.5 特殊二选一 BOSS 抉择界面（「請選擇在記憶的盡頭遭遇的BOSS。」）
        # 左右两张立绘卡位于 rx≈0.360 / 0.640, ry≈0.450，正中央(0.50, 0.45)是空白缝隙！
        # 110级自动策略：避开机制杀BOSS「瓦爾特勞特」（需连续交替出牌叠保护罩），优先选「審判的使者」等直伤可破韧BOSS！
        text_corpus_boss = " ".join(state.raw_texts) if state is not None else ""
        if any(w in text_corpus_boss for w in ("記憶的盡頭", "记忆的尽头", "遭遇的BOSS", "遭遇的boss", "審判的使者", "瓦爾特勞特", "瓦爾特劳特", "判的使者")):
            boss_tgts = getattr(state, "targets", None) or []
            left_txt = " ".join(getattr(t, "text", "") or "" for t in boss_tgts if getattr(t, "center_rel", (0.5, 0.5))[0] < 0.50)
            right_txt = " ".join(getattr(t, "text", "") or "" for t in boss_tgts if getattr(t, "center_rel", (0.5, 0.5))[0] >= 0.50)
            avoid_kws = ("瓦爾特", "瓦尔特", "勞特", "劳特", "特劳", "特勞")
            prefer_kws = ("審判", "审判", "判的使者", "使者")
            left_avoid = any(k in left_txt for k in avoid_kws)
            right_avoid = any(k in right_txt for k in avoid_kws)
            left_pref = any(k in left_txt for k in prefer_kws)
            right_pref = any(k in right_txt for k in prefer_kws)
            if (left_avoid and not right_avoid) or (right_pref and not left_pref):
                base_right = True
                boss_reason = "避开「瓦爾特勞特」优先右侧"
            elif (right_avoid and not left_avoid) or (left_pref and not right_pref):
                base_right = False
                boss_reason = "避开「瓦爾特勞特」优先左侧"
            else:
                base_right = False
                boss_reason = "未识别BOSS名，默认左侧"
            use_right = (not base_right) if (stuck >= 2 and stuck % 2 == 1) else base_right
            pick_x = 0.640 if use_right else 0.360
            logger.info(f"【终局BOSS抉择】{boss_reason} -> 点击选中 {'右侧' if use_right else '左侧'} BOSS ({pick_x:.3f}, 0.450) 并按 ENTER 確認...")
            self.ctx.input.click_rel(pick_x, 0.450, delay_after=0.4, label="【BOSS抉择】选中目标BOSS")
            if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【BOSS抉择】確認(ENTER)"):
                self.ctx.input.click_rel(0.890, 0.885, delay_after=1.0, label="【BOSS抉择】点击確認")
            return True

        # 1. 优先检查：底部「事件框 / 选项框」！
        # 主人规则与真机证据：事件界面往往有多个选项卡片（如「詢問...」「獲得獎勵...」），
        # 选项描述里可能包含"裝備"、"靈光一閃"、"重鑄"等奖励名词。
        # 只要存在事件选项框，必须优先进行事件选择，绝不能被后续子界面判定抢走！
        if raw_img is not None:
            choices = self.get_event_choices(raw_img, state)
            if choices:
                # 防止 A↔B 事件往返死循环（如 选项1 -> 对话 -> 回到同房间再弹完全相同的选项框导致 stuck 归 0）：
                # 若 20s 内再次遇到相同选项集合且 >=2 项，递增重访计数，强制轮换到下一个选项！
                _now_ec = time.time()
                _ec_sig = tuple(c['text'][:8] for c in choices[:3])
                _prev_ec_sig = getattr(self, "_evt_choice_sig", None)
                _prev_ec_ts = float(getattr(self, "_evt_choice_ts", 0.0) or 0.0)
                if len(choices) >= 2 and _prev_ec_sig == _ec_sig and (_now_ec - _prev_ec_ts) <= 20.0:
                    _ec_revisit = int(getattr(self, "_evt_choice_revisit", 0)) + 1
                else:
                    _ec_revisit = 0
                self._evt_choice_sig = _ec_sig
                self._evt_choice_ts = _now_ec
                self._evt_choice_revisit = _ec_revisit
                _eff_ec_stuck = max(stuck, _ec_revisit)

                carve_left_until = getattr(self, "_memory_carve_left_until", 0.0)
                if carve_left_until > time.time() and len(choices) >= 2 and any("雕琢" in c['text'] for c in choices):
                    exit_choices = [
                        c for c in choices
                        if any(k in c['text'] for k in ("離開", "离开", "事件結束", "事件结束", "結束", "结束"))
                    ]
                    if not exit_choices:
                        exit_choices = [c for c in choices if "雕琢" not in c['text']]
                    chosen = exit_choices[0] if exit_choices else choices[-1]
                    why = "记忆雕琢已用完，选离开结束事件"
                    idx = choices.index(chosen)
                else:
                    prio = [c for c in choices if c['priority'] >= 50]   # 确认 / 灵光一闪 / 装备
                    if prio and _ec_revisit == 0:
                        n = min(len(prio), 3)
                        idx = min(_eff_ec_stuck, n - 1)
                        chosen = prio[idx]
                        why = f"按优先级 [{chosen['tag']}]" + (f" (第{idx + 1}/{n}项)" if n > 1 else "")
                    else:
                        # 主人规则：1 个就直接点；多个先点第 1 个；同一幕卡住或重访就依次改点第 2、第 3 个（最多 3 个）
                        n = min(len(choices), 3)
                        idx = min(_eff_ec_stuck, n - 1)
                        chosen = choices[idx]
                        why = f"事件框第 {idx + 1}/{n} 个" + ("（上一轮点击后画面未变或重访，轮换中）" if idx > 0 else "")
                if min(_eff_ec_stuck, min(len(choices), 3) - 1) > 0:
                    logger.warning(f"【局内事件轮换】检测到 {len(choices)} 个选项，{why} 尝试第 {idx + 1} 项: "
                                   f"[{chosen['tag']}] \"{chosen['text']}\" (得分: {chosen['priority']})，"
                                   f"点击坐标 ({chosen['rx']:.3f}, {chosen['ry']:.3f})...")
                else:
                    logger.info(f"【局内事件选择】检测到 {len(choices)} 个选项，{why} 选定: "
                                f"[{chosen['tag']}] \"{chosen['text']}\" (得分: {chosen['priority']})，"
                                f"执行选择 (坐标: {chosen['rx']:.3f}, {chosen['ry']:.3f})...")
                if getattr(self.ctx, "overlay", None):
                    h, w = raw_img.shape[:2]
                    overlay_boxes = []
                    for b_idx, c in enumerate(choices):
                        cx, cy = int(c['rx'] * w), int(c['ry'] * h)
                        overlay_boxes.append({
                            'bbox': (cx - 240, cy - 60, 480, 120),
                            'label': f"[{c['tag']}] {c['text'][:8]}",
                            'click': (cx, cy),
                            'color': '#00FF00' if c is chosen else '#FFD700'
                        })
                    self.ctx.overlay.show_boxes(overlay_boxes, duration=1.2)
                # 键盘优先（主人 2026/10/6 定的规则）：**事件选项框 = 1/2/3**，框上就标着编号。
                # ⚠️ 关键修正：界面上的 1/2/3 对应屏幕上【从左到右】的物理顺序 (rx)，
                # 不能用按优先级重排后的列表下标（否则选第 3 个高优先级选项会误按 1 号键）
                sorted_by_pos = sorted(choices, key=lambda c: c['rx'])
                choice_index = sorted_by_pos.index(chosen) + 1 if chosen in sorted_by_pos else 1
                if choice_index <= 3 and not self.ctx.input.tap_card(
                        choice_index, delay_after=0.6,
                        label=f"【事件框】选项 {choice_index} (键 {choice_index})"):
                    self.ctx.input.click_rel(chosen['rx'], chosen['ry'], delay_after=0.8,
                                             label=f"【事件框】{chosen['tag']}")
                elif choice_index > 3:
                    self.ctx.input.click_rel(chosen['rx'], chosen['ry'], delay_after=0.8,
                                             label=f"【事件框】{chosen['tag']}")
                return True

        # 2. Check if this is an Epiphany selection screen
        if (state is not None and state.screen == ScreenState.EPIPHANY_SELECTION) or self.is_epiphany_screen(raw_img, state):
            if self.is_epiphany_hero_screen(raw_img, state):
                return self.handle_epiphany_hero_selection(state, raw_img=raw_img)
            return self.handle_epiphany_selection(state, raw_img=raw_img)

        # 3. Check if this is an equipment acquisition screen
        if self.is_equip_screen(raw_img, state):
            return self.handle_equip_selection(state, raw_img=raw_img)

        # 4. Check if this is a card removal screen (請選擇1張欲移除的卡牌 / 忘卻卡牌)
        text_corpus = " ".join(state.raw_texts) if state is not None else ""
        is_event_choice_modal = any(
            w in text_corpus for w in ("成功時", "成功时", "[巧手]", "[分析]", "[口才]", "[直覺]", "[直觉]", "般8", "般10", "骰8", "骰10")
        )
        is_remove_card = (not is_event_choice_modal) and (
            any(w in text_corpus for w in ["欲移除的卡牌", "欲移除", "移除的卡牌", "移除卡牌", "忘卻", "忘却"]) or (
                "移除" in text_corpus and any(w in text_corpus for w in ["F1", "跳過", "跳过"]) and "ENTER" in text_corpus
            )
        )
        if is_remove_card:
            self._event_scene_same(raw_img)
            rm_stuck = getattr(self, "_evt_stuck", 0)
            targets_rm = self._ocr_targets(raw_img, state)
            hero_pts = self.parse_hero_pt_caps(targets_rm, row_bounds=[(0.15, 0.50), (0.50, 0.88)], x_min=0.05, x_max=0.32)
            top_pt = hero_pts.get(1)
            bot_pt = hero_pts.get(2)
            top_capped = (top_pt is not None and top_pt[0] >= top_pt[1])
            bot_capped = (bot_pt is not None and bot_pt[0] >= bot_pt[1])

            if rm_stuck >= 5:
                logger.warning(f"【卡牌移除】多轮选牌与下滑均未推进 (stuck={rm_stuck}) -> 按 F1 跳过防止卡死！")
                self.ctx.input.send_key(0x70, delay_after=1.2, label="【删牌】卡住跳过(F1)")
                return True

            # 每 2 轮无法移除就向下滑动列表，露显第 2 / 3 名队员的卡组
            if rm_stuck in (2, 4) or (top_capped and bot_capped):
                logger.info(f"【卡牌移除】当前可见队员不可删/已满记忆 (top={top_pt}, bot={bot_pt}, stuck={rm_stuck}) -> 向下滑动查看其他队员卡组...")
                self.ctx.input.drag_rel(0.500, 0.740, 0.500, 0.260, delay_after=0.7, label="【删牌】下滑切换队员")
                return True

            # FSM 硬掩码过滤合法未满记忆行，交由 AlphaChaos RL 优化决定选哪位队员删牌（支持下滑露显第3位队员）
            legal_rows = [r for r, capped in ((0, top_capped), (1, bot_capped)) if not capped]
            if not legal_rows:
                legal_rows = [0, 1]
            rl_row = None
            econ = getattr(self, "econ", None)
            try:
                from ..rl.macro_advisor import RL_MACRO_ADVISOR
                pts_list = list(econ.hero_pts) if econ is not None else [top_pt[0] if top_pt else 0, bot_pt[0] if bot_pt else 0, 0]
                adv = RL_MACRO_ADVISOR.advise_card_hero(
                    op_type="remove",
                    legal_heroes=legal_rows,
                    hero_pts=pts_list,
                    pt_cap=(econ.pt_cap if econ is not None else 140),
                    progress_ratio=(econ.progress_ratio if econ is not None else 0.5),
                    cards_removed=(econ.cards_removed if econ is not None else 0),
                    cards_copied=(econ.cards_copied if econ is not None else 0),
                )
                if adv is not None:
                    rl_row = adv[0]
                    logger.info(f"【卡牌移除 -> 状态机+RL决策】合法行={legal_rows} | {adv[2]}")
            except Exception:
                pass
            chosen_row = rl_row if (rl_row in legal_rows and rm_stuck == 0) else legal_rows[rm_stuck % len(legal_rows)]
            pick_row_y = 0.700 if chosen_row == 1 else 0.310
            pick_col_x = 0.520 if rm_stuck >= 3 else 0.355
            logger.info(
                f"【局内事件 -> 卡牌移除】选中候选卡牌 (坐标: {pick_col_x:.3f}, {pick_row_y:.3f}, top={top_pt}, bot={bot_pt}, stuck={rm_stuck})..."
            )
            self.ctx.input.click_rel(pick_col_x, pick_row_y, delay_after=0.4, label="【删牌】选中候选卡牌")
            self.ctx.input.send_key(32, delay_after=0.3, label="【删牌】SPACE选择")
            logger.info("【卡牌移除】按 ENTER 确认移除该卡牌（官方：ENTER 移除）...")
            LIVE_RUN_STATE.record_card_remove(chosen_row, f"row{chosen_row + 1}")
            if not self.ctx.input.tap_action("confirm", delay_after=1.0, label="【删牌】ENTER确认移除"):
                self.ctx.input.click_area_rel(0.84, 0.88, 0.96, 0.94, delay_after=1.0, label="【删牌】点击移除按钮")
            return True

        # 5. Check if this is a dice roll screen (Tap / 請點擊畫面查看骰子結果 / 擲骰影響)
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
            logger.info("【局内事件 -> 掷骰】检测到局内掷骰判定界面 -> 优先按 ENTER 掷骰（失败时回退点击）...")
            if not self.ctx.input.tap_action("confirm", delay_after=0.5, label="【掷骰】ENTER确认"):
                self.ctx.input.click_rel(0.50, 0.46, delay_after=0.6, label="【掷骰】点击中央骰子")
            return True

        # 3.5 Check if treasure chests exist in scene (优先按头顶 F1/F2/F3 官方快捷键，兜底点气泡/箱体)
        if raw_img is not None:
            from ..core.features import detect_treasure_chests
            chests = detect_treasure_chests(raw_img)
            if chests:
                fk_pool = [("F1", 0x70), ("F2", 0x71), ("F3", 0x72)]
                if stuck < min(3, len(chests)):
                    fk_name, fk_vk = fk_pool[stuck % min(3, len(chests))]
                    logger.info(f"【局内探索 -> 宝物库】发现 {len(chests)} 个未开启宝箱 -> 优先按快捷键 {fk_name} 开启...")
                    self.ctx.input.send_key(fk_vk, delay_after=1.8, label=f"【宝物库】开启宝箱({fk_name})")
                    return True
                t_idx = min(stuck, len(chests) - 1)
                cx, cy, sc = chests[t_idx]
                click_y = max(0.32, cy - 0.13)
                logger.info(f"【局内探索 -> 宝物库】发现场景中存在 {len(chests)} 个未开启宝箱 (置信度={sc:.2f}) -> "
                            f"兜底点击第 {t_idx + 1} 个宝箱气泡 (坐标: {cx:.3f}, {click_y:.3f})...")
                self.ctx.input.click_rel(cx, click_y, delay_after=1.8, label=f"【宝物库】开启宝箱 #{t_idx + 1}")
                return True

        # 4. Check if in-scene interactive search bubbles [🔍] exist
        if raw_img is not None:
            bubbles = self.detect_search_bubbles(raw_img)
            if bubbles:
                h, w = raw_img.shape[:2]
                # 打印「全部」气泡坐标（以前只打印第 1 个，排查时看不到其它可选目标）
                coords_text = " | ".join(
                    f"#{i} ({b['rx']:.3f},{b['ry']:.3f}) 置信度={b['score']:.2f}" for i, b in enumerate(bubbles)
                )

                # 卡死检测 + 升级阶梯：统一走 logic/action_runner（选级规则 min(stuck, n-1)、封顶）
                # 若在 20s 内反复回到完全相同的一组气泡（如 F1 -> 事件选项1 -> 回到同房间 F1 的 A↔B 往返），
                # 递增重访计数，强制升级到下一个交互点（如 F2）打破死循环。
                _now_b = time.time()
                _b_sig = (len(bubbles), tuple((round(b['rx'], 1), round(b['ry'], 1)) for b in bubbles[:3]))
                _prev_sig = getattr(self, "_bubble_revisit_sig", None)
                _prev_ts = float(getattr(self, "_bubble_revisit_ts", 0.0) or 0.0)
                if _prev_sig == _b_sig and (_now_b - _prev_ts) <= 20.0:
                    _revisit = int(getattr(self, "_bubble_revisit_streak", 0)) + 1
                else:
                    _revisit = 0
                self._bubble_revisit_sig = _b_sig
                self._bubble_revisit_ts = _now_b
                self._bubble_revisit_streak = _revisit
                _eff_stuck = max(stuck, _revisit)

                ladder = self._build_bubble_ladder(bubbles, h, w)
                n_steps = ladder.n

                def _on_pick(idx: int, label: str) -> None:
                    if _eff_stuck > 0 and idx > 0:
                        logger.warning(
                            f"【局内探索】同一画面/气泡已停留或重访 {_eff_stuck} 轮 -> 升级措施 "
                            f"[{idx + 1}/{n_steps}]: {label}（气泡: {coords_text}）"
                        )
                    else:
                        logger.info(
                            f"【局内探索】发现场景内 {len(bubbles)} 个搜索气泡 [🔍]: {coords_text}，"
                            f"执行措施 [{idx + 1}/{n_steps}]: {label}"
                            f"（搜索点击: 同点快速连点 {self._BUBBLE_CLICK_COUNT} 次 / 每次按住 {self._BUBBLE_CLICK_PRESS_MS}ms"
                            f" / 间隔 {self._BUBBLE_CLICK_GAP_MS}ms）"
                        )
                    self._draw_bubble_overlay(bubbles)

                ladder.escalate(_eff_stuck, on_pick=_on_pick)
                return True

        # 5. If orange leave button is visible, click to leave
        if self.check_and_click_leave_button(raw_img):
            return True

        # 6. Check if standard choice buttons exist (center area: rx: 0.25~0.75, ry: 0.40~0.75)
        text_corpus = " ".join(state.raw_texts) if state is not None else ""
        if any(w in text_corpus for w in ["選擇", "选择", "確認", "确认", "前進", "前进"]):
            # Click primary event option
            self.ctx.input.click_rel(0.50, 0.45, delay_after=1.0)
            time.sleep(0.5)
            # Confirm if prompt appeared
            self.ctx.input.click_rel(0.50, 0.70, delay_after=1.0)
            return True

        # Advance dialog
        self.ctx.input.click_rel(0.50, 0.50, delay_after=1.0)
        return True

    def handle_shop(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Handle Shop (德朗商店) with Roguelike Economy & Stage Awareness:
        1. 优先点击商店内【靈光一閃】服务；
        2. 优先点击【移除卡牌】精简卡组（全流程最高优先级）；
        3. 经济与节奏控制：
           - 前半场（本局前 2 个商店 或 删牌 < 2 次）：严格攒钱留给后续【移除卡牌】，绝不乱买任何物品！
           - 后半场（第 3 个商店起 且 已删牌 >= 2 次）：仅当剩余金币扣除删牌保留金 (150g) 后仍足够，
             才选购命中高分毕业装备词条 (>=50) 的装备（绝不买卡片）；
        4. 其余情况立即按 ESC 离开，零卡死、零浪费金币。
        """
        logger.info("【德朗商店】正在处理商店经济决策与删牌...")
        if raw_img is None:
            raw_img = self.ctx.capture.capture()

        if self._shop_visit_ticks == 0:
            self.econ.shops_visited += 1
            self._save_camp_shop_snap(raw_img, "shop")
            LIVE_RUN_STATE.sync_vitals(shops_visited=self.econ.shops_visited)
        self._shop_visit_ticks += 1
        if self._shop_visit_ticks > 3:
            _exit_step = (self._shop_visit_ticks - 4) % 3
            if _exit_step == 0:
                logger.info("【德朗商店】本轮商店处理完毕，按 ESC 返回营地...")
                self.ctx.input.tap_action("cancel", delay_after=1.0, label="【商店】ESC离开")
            elif _exit_step == 1:
                logger.info("【德朗商店】ESC 未能退出商店 -> 点击右下角粉红【× 離開】(0.895, 0.918)...")
                self.ctx.input.click_rel(0.895, 0.918, delay_after=1.2, label="【商店】点击离开按钮")
            else:
                logger.info("【德朗商店】离开按钮未响应 -> 先点空白区解除商品焦点并点击离开右侧(0.935, 0.918)...")
                self.ctx.input.click_rel(0.50, 0.15, delay_after=0.3, label="【商店】点击空白解除焦点")
                self.ctx.input.click_rel(0.935, 0.918, delay_after=1.2, label="【商店】点击离开右侧")
            return True

        # 1. If orange leave button is visible, click to leave
        if self.check_and_click_leave_button(raw_img):
            return True

        targets = self._ocr_targets(raw_img, state)
        path_cfg = (self.config or {}).get("path_planning", {}) or {}
        auto_buy = bool(path_cfg.get("shop_auto_buy", True))
        auto_del = bool(path_cfg.get("shop_auto_delete_card", True))

        # 读取当前金币：统一走 core.hud_state 的金币解析（支持 `22046K` / `2,101` / `85g` 等格式）
        # 优先级：① 本帧 HUD 观测已写入 state.gold；② core.hud_state 槽位解析（右上金币槽 + 旧商店槽）。
        from ..core.hud_state import extract_gold_from_targets
        cur_gold: Optional[int] = None
        hud_gold = getattr(state, "gold", None) if state is not None else None
        if isinstance(hud_gold, (int, float)) and not isinstance(hud_gold, bool) and hud_gold >= 0:
            cur_gold = int(hud_gold)
        if cur_gold is None:
            cur_gold = extract_gold_from_targets(targets, allow_hud_plain=True)
        if cur_gold is not None:
            LIVE_RUN_STATE.sync_vitals(gold=cur_gold)

        # 2. 优先级 1：商店内【靈光一閃】服务 -> 边际效用最高 (120)，有就先点！
        epi_btn = next(
            (
                t for t in targets
                if any(k in (getattr(t, "text", "") or "") for k in ("靈光一閃", "灵光一闪", "靈光一", "灵光一"))
                and 0.16 <= t.center_rel[1] <= 0.88
            ),
            None,
        )
        if epi_btn is not None and not getattr(self, "_shop_clicked_epiphany", False):
            self._shop_clicked_epiphany = True
            logger.info(f"【德朗商店】发现商店【{epi_btn.text}】服务 -> 最高优先级触发灵光一闪！")
            self.ctx.input.click_target(epi_btn, delay_after=1.2, label="【商店】触发灵光一闪")
            return True

        # 3. 优先级 2：【移除卡牌】精简卡组（全流程最高优先级；官方快捷键 F1）
        # 2026/12/22 19:10 实机 P0：router._run_remove_count 已达 max_auto_deletions=1 后，仍被误当成商店货架 → handle_shop
        #   又把 OCR 里的右上 F1 服务 tooltip「移除卡牌 80」当可点服务，继续按 F1 打开真正移除列表 → 与 router 上限跳过循环卡死。
        #   修：handle_shop 也遵守单局自动删牌上限；到上限后不再按 F1 进入移除服务（_shop_deleted_card 置位，让后续走购装/ESC离开）。
        _pp_cfg_shop = (self.config or {}).get("path_planning", {}) or {}
        try:
            _max_del_shop = int(_pp_cfg_shop.get("max_auto_deletions", -1))
        except Exception:  # noqa: BLE001
            _max_del_shop = -1
        _router = getattr(self, "_remove_router", None)
        _already_deleted_cap = False
        if _max_del_shop >= 0:
            if _router is not None and getattr(_router, "_run_remove_count", 0) >= _max_del_shop:
                _already_deleted_cap = True
            elif getattr(self.econ, "cards_removed", 0) >= _max_del_shop:
                _already_deleted_cap = True
        if _already_deleted_cap:
            if not getattr(self, "_shop_cap_noted", False):
                self._shop_cap_noted = True
                logger.info(f"【德朗商店】已达单局自动删牌上限 {_max_del_shop} -> 不再进入移除卡牌服务，改用购装/离开")
            self._shop_deleted_card = True
        if auto_del and not self._shop_deleted_card:
            del_btn = next(
                (
                    t for t in targets
                    if any(k in (getattr(t, "text", "") or "") for k in ("移除卡牌", "卡牌移除", "移除卡片", "卡片移除", "刪除卡牌", "删除卡牌"))
                ),
                None,
            )
            if del_btn is not None:
                if cur_gold is not None and cur_gold < 50:
                    logger.info(f"【德朗商店】当前金币={cur_gold} 不足以移除卡牌，跳过删牌...")
                    self._shop_deleted_card = True
                else:
                    self._shop_deleted_card = True
                    self.econ.cards_removed += 1
                    LIVE_RUN_STATE.record_card_remove(0, "shop_remove")
                    logger.info(
                        f"【德朗商店】发现【{del_btn.text}】(金币={cur_gold}, 本局第 {self.econ.cards_removed} 次删牌) | {LIVE_RUN_STATE.summary_str()} -> 优先按 F1 进入移除卡牌..."
                    )
                    if not self.ctx.input.send_key(KEYS["F1"], delay_after=1.4, label="【商店】进入移除卡牌(F1)"):
                        self.ctx.input.click_target(del_btn, delay_after=1.4, label="【商店】进入移除卡牌")
                    return True

        # 4. 优先级 3：动态边际效用购装决策（严设商店买卡门禁：仅允许买装备，整列带卡牌特征一律硬拒！）
        if auto_buy:
            from .economy_planner import evaluate_shop_purchase
            bp = resolve_build_preferences(self.config)
            eq_weights = bp.get("equipment_keywords", {}) if bp.get("enabled", True) else {}
            allow_shop_cards = bool(path_cfg.get("shop_allow_buy_cards", False))
            card_markers = (
                "技能", "攻擊", "攻擎", "強化", "强化", "卡牌", "卡片", "記憶", "偽裝", "中立", "基本", "消滅", "保留",
                "費用", "费用", "傷害", "伤害", "抽牌", "抽取", "脆弱", "護盾", "治癒", "凝聚",
            )
            best_cand = None  # (utility, target, price, txt, reason, eq_hits)
            for t in targets:
                txt = getattr(t, "text", "") or ""
                if t.center_rel[1] < 0.50 or t.center_rel[1] > 0.74:
                    continue
                # 货架整列门禁：汇总同一纵列 (dx <= 0.11) 全部 OCR 文字，只要该商品槽位出现卡牌词条，直接硬拒！
                col_text = " ".join(
                    (getattr(ot, "text", "") or "")
                    for ot in targets
                    if abs(ot.center_rel[0] - t.center_rel[0]) <= 0.11 and 0.18 <= ot.center_rel[1] <= 0.76
                )
                if (not allow_shop_cards) and any(card_w in col_text for card_w in card_markers):
                    continue
                eq_score, eq_hits = TargetManager.score_text_keywords(txt, eq_weights)
                # 门禁：必须命中真正毕业/高分装备词条 (>=45)，拒绝被普通通用描述词误触
                if eq_score < 45:
                    continue
                slot_price = 200
                for pt in targets:
                    if abs(pt.center_rel[0] - t.center_rel[0]) <= 0.12 and 0.74 <= pt.center_rel[1] <= 0.84:
                        nums = re.findall(r"\d+", getattr(pt, "text", "") or "")
                        if nums:
                            slot_price = int(nums[-1])
                            break
                should_buy, util, why = evaluate_shop_purchase(self.econ, cur_gold, slot_price, eq_score)
                if should_buy and (best_cand is None or util > best_cand[0]):
                    best_cand = (util, t, slot_price, txt, why, eq_hits)
                else:
                    logger.info(f"【德朗商店 -> 经济算法】评估 [{txt}] (价={slot_price}g, 词条={eq_hits}) -> 不买: {why}")

            if best_cand is not None:
                util, t, slot_price, txt, why, eq_hits = best_cand
                slot_idx = min(5, max(1, int(t.center_rel[0] * 5.0) + 1))
                logger.info(f"【德朗商店 -> 经济算法决策】选定购买 [{txt}] ({eq_hits}, 价={slot_price}g, 槽位={slot_idx}) | {why}")
                if not self.ctx.input.send_key(KEYS[str(slot_idx)], delay_after=0.9, label=f"【商店】购装{txt[:8]}(键{slot_idx})"):
                    self.ctx.input.click_target(t, delay_after=0.9, label=f"【商店】购装{txt[:8]}")
                return True

        # 4. Leave shop cleanly back to campfire (官方快捷键 ESC 離開)
        leave_btn = next(
            (
                t for t in targets
                if any(k in (getattr(t, "text", "") or "") for k in ("離開", "离开", "退出", "返回"))
            ),
            None,
        )
        if not self.ctx.input.tap_action("cancel", delay_after=1.4, label="【商店】ESC离开"):
            if leave_btn is not None:
                self.ctx.input.click_target(leave_btn, delay_after=1.4, label="【商店】点击离开")
        return True

    @staticmethod
    def detect_camp_epiphany_bubble(raw_img: Optional[np.ndarray]) -> list[tuple[float, float, float]]:
        """
        检测篝火安全区角色头顶的【靈光一閃】金色发光卡牌气泡（无文字，纯视觉特效）。
        返回按面积降序排列的 [(cx_rel, cy_rel, area_ratio), ...]。
        """
        if raw_img is None or raw_img.size == 0:
            return []
        h, w = raw_img.shape[:2]
        hsv = cv2.cvtColor(raw_img, cv2.COLOR_BGR2HSV)
        # 金黄色发光气泡：高饱和 + 高亮度金黄区
        gmask = cv2.inRange(hsv, (15, 130, 200), (36, 255, 255))
        # 限定在角色气泡悬浮带 (rx: 0.22~0.78, ry: 0.20~0.56)，避开顶部栏与底部篝火火焰
        roi_mask = np.zeros_like(gmask)
        roi_mask[int(h * 0.20):int(h * 0.56), int(w * 0.22):int(w * 0.78)] = 255
        gmask = cv2.bitwise_and(gmask, roi_mask)

        k_sz = max(5, int(w * 0.008))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        closed = cv2.morphologyEx(gmask, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        total_px = float(w * h)
        # 实测 2560x1600 下真实金色灵光气泡面积为 14,500~26,000 px (0.0035~0.0064)，角色金发仅 2,500~4,000 px
        min_area = total_px * 0.0022
        max_area = total_px * 0.025
        cands: list[tuple[float, float, float]] = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            aspect = bw / max(1, bh)
            if not (0.55 <= aspect <= 1.55):
                continue
            cx = (x + bw * 0.5) / w
            cy = (y + bh * 0.5) / h
            # 排除中央篝火顶部火苗
            if 0.43 <= cx <= 0.57 and cy > 0.48:
                continue
            sub = hsv[y:y + bh, x:x + bw]
            bright_ratio = float((sub[:, :, 2] >= 240).mean())
            if bright_ratio < 0.15:
                continue
            cands.append((cx, cy, area / total_px))
        cands.sort(key=lambda item: item[2], reverse=True)
        return cands

    def handle_camp(self, state: GameState, raw_img: Optional[np.ndarray] = None) -> bool:
        """
        Handle Camp/Safe Area (篝火区):
        0. If inside 德朗商店 shelf/service screen -> delegate to handle_shop.
        0.5. If glowing golden Epiphany bubble (靈光一閃) floats above a chibi hero -> click it FIRST (free, high value!).
        1. If camp hub has 德朗商店 and not yet visited this camp -> enter shop first (free, does not consume camp action!).
        2. If orange [▷ 離開] button is present (rest already applied): click to leave and reset camp flags!
        3. If confirmation dialog is visible (HP恢復 / 取消 / 確認): click orange [確認] at (0.660, 0.670)
        4. If main camp screen: click free rest [休息 (免費)] at (0.334, 0.735)
        """
        logger.info("【篝火区】处理安全区域功能与休息...")
        if raw_img is None:
            raw_img = self.ctx.capture.capture()
        self._save_camp_shop_snap(raw_img, "camp")

        text_corpus = " ".join(state.raw_texts)

        # 0a. 拦截误触打开的「訓練」(50g 买3选1中立卡，且提示「不會退還」) -> 立刻按 ESC 取消，绝不浪费 50g 买中立卡污染卡组！
        if any(w in text_corpus for w in ("3張中立卡牌", "3张中立卡牌", "不會退還", "不会退还", "中立卡牌中選擇")) and any(w in text_corpus for w in ("取消", "訓練", "訓鍊", "训练")):
            logger.info("【篝火区】检测到「訓練 (50g 中立卡)」弹窗 -> 绝不浪费金币买中立卡，按 ESC 取消！")
            self.ctx.input.tap_action("cancel", delay_after=1.0, label="【营地】取消訓練(ESC)")
            return True

        # 0. Inside 德朗商店 (no camp "休息" / "安全區域" prompts, has shop shelf/service UI)
        is_camp_hub = any(
            w in text_corpus for w in ("休息", "体息", "安全區域", "安全区", "使用商店並不會消耗次數", "使用商店并不会消耗次数", "冥想", "訓練", "訓鍊")
        ) or (
            any(w in text_corpus for w in ("無法使用", "无法使用")) and any(w in text_corpus for w in ("免費", "免费"))
        )
        is_inside_shop = (not is_camp_hub) and any(
            w in text_corpus for w in (
                "德朗商店", "購買", "购买", "移除卡牌", "卡牌移除", "卡片移除", "商品",
                "剩餘次", "剩余次", "已購買過", "已购买过", "售罄", "售馨", "特價", "特价", "3/3", "2/3", "1/3"
            )
        )
        if is_inside_shop:
            return self.handle_shop(state, raw_img=raw_img)

        is_confirm_dialog = any(w in text_corpus for w in ["HP恢復", "HP恢复", "壓力恢復", "压力恢复", "取消"])

        # 0.5 最高优先级：检测角色头顶【靈光一閃】金色发光气泡（免费且不耗休息次数，甚至休息完后仍可点！）
        if is_camp_hub and not is_confirm_dialog and getattr(self, "_camp_epiphany_clicks", 0) < 2:
            epi_bubbles = self.detect_camp_epiphany_bubble(raw_img)
            if epi_bubbles:
                cx, cy, area_r = epi_bubbles[0]
                self._camp_epiphany_clicks = getattr(self, "_camp_epiphany_clicks", 0) + 1
                rl_note = ""
                try:
                    from ..rl.macro_advisor import RL_MACRO_ADVISOR
                    from ..core.sample_logger import SAMPLE_LOGGER
                    adv = RL_MACRO_ADVISOR.advise_camp_action(
                        hp_ratio=getattr(state, "hp_ratio", None),
                        has_epiphany_bubble=True,
                        progress_ratio=self.econ.progress_ratio,
                    )
                    if adv is not None:
                        rl_note = f" | {adv[2]}"
                        # core.sample_logger.SampleLogger 只有 log(event, **fields)，没有 log_event(dict)
                        SAMPLE_LOGGER.log(
                            "rl_camp_decision",
                            action="epiphany",
                            rl_rec=adv[0],
                            rl_prob=adv[1],
                            has_bubble=True,
                        )
                except Exception:
                    pass
                logger.info(
                    f"【篝火区 -> 靈光一閃】检测到角色头顶金色灵光气泡 (坐标: {cx:.3f}, {cy:.3f}, 面积比={area_r:.4f}) -> "
                    f"最高优先级点击触发灵光一闪 (第 {self._camp_epiphany_clicks} 次){rl_note}！"
                )
                self.ctx.input.click_rel(cx, cy, delay_after=1.5, label="【营地】触发角色灵光一闪气泡")
                return True

        # 1. Step 3: Check if already finished rest and orange [▷ 離開] button is visible
        if self.check_and_click_leave_button(raw_img):
            self._camp_shop_visited = False
            self._camp_epiphany_clicks = 0
            self._shop_visit_ticks = 0
            self._shop_deleted_card = False
            self._shop_clicked_epiphany = False
            logger.info("【篝火区】已顺利离开篝火区，返回路线地图！")
            return True

        # Check if rest was already consumed / unavailable (must NOT confuse with 冥想 無法使用 when 休息 免費 is still active!)
        has_free_rest = any(w in text_corpus for w in ("免費", "免费")) and any(w in text_corpus for w in ("休息", "体息"))
        if (not has_free_rest) and any(w in text_corpus for w in ["無法使用", "无法使用", "自前无法使用", "目前無法使用"]):
            self._camp_shop_visited = False
            self._camp_epiphany_clicks = 0
            self._shop_visit_ticks = 0
            self._shop_deleted_card = False
            self._shop_clicked_epiphany = False
            if "跳過" in text_corpus or "跳过" in text_corpus:
                logger.info("【篝火区】功能次数已用完，优先按 F1 跳过离开营地（官方：F1 跳過）...")
                if not self.ctx.input.send_key(KEYS["F1"], delay_after=1.8, label="【营地】跳过离开(F1)"):
                    self.ctx.input.click_area_rel(0.84, 0.88, 0.94, 0.95, delay_after=1.8, label="【营地】离开")
            else:
                logger.info("【篝火区】免费休息已使用完毕，按 ENTER 离开营地/商店（官方：ENTER ▷ 離開）...")
                if not self.ctx.input.tap_action("confirm", delay_after=1.8, label="【营地】离开(ENTER)"):
                    self.ctx.input.click_area_rel(0.84, 0.88, 0.94, 0.95, delay_after=1.8, label="【营地】离开")
            return True

        # 2. Step 2: Check if confirmation dialog is visible (官方：ENTER 確認 免費)
        if is_confirm_dialog:
            logger.info("【篝火区】检测到休息确认弹窗，优先按 ENTER 确认休息（官方：ENTER 確認）...")
            if not self.ctx.input.tap_action("confirm", delay_after=1.5, label="【营地】确认休息(ENTER)"):
                self.ctx.input.click_area_rel(0.55, 0.63, 0.77, 0.71, delay_after=1.5, label="【营地】确认休息")
            return True

        # 2.5 Visit 德朗商店 first if present on this campfire (使用商店並不會消耗次數; 官方快捷键 3)
        path_cfg = (self.config or {}).get("path_planning", {}) or {}
        want_shop = bool(path_cfg.get("shop_auto_buy", True) or path_cfg.get("shop_auto_delete_card", True))
        if want_shop and not self._camp_shop_visited and any(k in text_corpus for k in ("德朗商店", "德朗", "使用商店並不會消耗次數", "使用商店并不会消耗次数")):
            self._camp_shop_visited = True
            self._shop_visit_ticks = 0
            self._shop_deleted_card = False
            self._shop_clicked_epiphany = False
            logger.info("【篝火区 -> 德朗商店】检测到营地自带免费商店入口 -> 优先按快捷键 3 进入德朗商店（官方：德朗商店 [3]）...")
            if not self.ctx.input.send_key(KEYS["3"], delay_after=1.6, label="【营地】进入德朗商店(键3)"):
                targets = self._ocr_targets(raw_img, state)
                shop_t = next((t for t in targets if ("德朗商店" in (getattr(t, "text", "") or "") or "商店" in (getattr(t, "text", "") or "")) and t.center_rel[1] < 0.35), None)
                if shop_t is not None:
                    self.ctx.input.click_target(shop_t, delay_after=1.6, label="【营地】进入德朗商店(OCR)")
                else:
                    self.ctx.input.click_rel(0.360, 0.175, delay_after=1.6, label="【营地】进入德朗商店")
            return True

        # 3. Step 1: 营地功能选择（主人 2026/12/19 调优）：
        #    LV130 局满血(2384/2384)离开营地却结算「觸發精神異常/精神嚴重崩潰」——
        #    压力管理优先于回血：优先【冥想】(降压力, 0.82/0.59)，否则免费休息回HP。
        #    config camp.preferred_action: "auto"(默认) | "meditation" | "rest"
        #    2026/12/19 状态观测修正（血线未知时不再默认健康去冥想）：
        #      - 冥想：降压力但**不回 HP**（说明里的 0.82/0.59 是点击坐标，不是回血量）；
        #        只有明确读到 HP>=50%（OCR/像素观测）才在 auto 下选冥想。
        #      - HP 未知（None/无读数）或偏低（<50%）：保守选【休息(免費)】回 HP；
        #        只有配置显式 preferred_action="meditation" 才在未知时冥想，且记录警告。
        camp_cfg = (self.config or {}).get("camp", {}) or {}
        pref = str(camp_cfg.get("preferred_action", "auto")).strip().lower()
        # 冥想可用 = 读到「冥想」且该按钮附近没有「無法使用/无法使用」，且费用可负担（非红字缺钱）
        _camp_ocr = self._ocr_targets(raw_img, state)
        has_meditation = False
        med_unaffordable_reason = ""
        if any(w in text_corpus for w in ("冥想",)):
            med_targets = [
                t for t in _camp_ocr
                if "冥想" in (getattr(t, "text", "") or "")
            ]
            if med_targets:
                has_meditation = not any(
                    any(w in (getattr(t, "text", "") or "") for w in ("無法使用", "无法使用"))
                    or any(
                        abs(getattr(o, "center_rel", (9, 9))[0] - getattr(t, "center_rel", (0, 0))[0]) <= 0.12
                        and 0.0 < (getattr(o, "center_rel", (9, 9))[1] - getattr(t, "center_rel", (0, 0))[1]) <= 0.10
                        and any(w in (getattr(o, "text", "") or "") for w in ("無法使用", "无法使用"))
                        for o in _camp_ocr
                    )
                    for t in med_targets
                )
                # 2026/12/25 实机取证修复：新赛季营地「冥想 160」在金币仅 18 时数字标红，无「無法使用」字样，
                # 旧逻辑死点 (0.82, 0.59) 无限卡死。补上费用/红字可负担性判断。
                if has_meditation:
                    mt = med_targets[0]
                    mx, my = getattr(mt, "center_rel", (0.82, 0.58))
                    med_cost = None
                    cost_target = None
                    for o in _camp_ocr:
                        otxt = (getattr(o, "text", "") or "").strip().replace(",", "")
                        ox, oy = getattr(o, "center_rel", (9, 9))
                        if abs(ox - mx) <= 0.10 and 0.0 < (oy - my) <= 0.09 and otxt.isdigit():
                            med_cost = int(otxt)
                            cost_target = o
                            break
                    cur_gold = None
                    for o in _camp_ocr:
                        otxt = (getattr(o, "text", "") or "").strip().replace(",", "")
                        ox, oy = getattr(o, "center_rel", (9, 9))
                        if 0.64 <= ox <= 0.78 and 0.02 <= oy <= 0.09 and otxt.isdigit():
                            cur_gold = int(otxt)
                            break
                    if cur_gold is None and hasattr(self, "econ"):
                        _eg = getattr(self.econ, "gold", None)
                        if isinstance(_eg, int) and _eg > 0:
                            cur_gold = _eg
                    if med_cost is not None and cur_gold is not None and cur_gold < med_cost:
                        has_meditation = False
                        med_unaffordable_reason = f"金币不足 ({cur_gold} < {med_cost})"
                    elif cost_target is not None and raw_img is not None and raw_img.size > 0:
                        _ih, _iw = raw_img.shape[:2]
                        _cx, _cy = getattr(cost_target, "center_rel", (0.827, 0.621))
                        _x1 = max(0, int((_cx - 0.03) * _iw))
                        _x2 = min(_iw, int((_cx + 0.03) * _iw))
                        _y1 = max(0, int((_cy - 0.022) * _ih))
                        _y2 = min(_ih, int((_cy + 0.022) * _ih))
                        _croi = raw_img[_y1:_y2, _x1:_x2]
                        if _croi.size > 0:
                            _chsv = cv2.cvtColor(_croi, cv2.COLOR_BGR2HSV)
                            _red_px = int(
                                np.count_nonzero(
                                    ((_chsv[:, :, 0] <= 12) | (_chsv[:, :, 0] >= 165))
                                    & (_chsv[:, :, 1] >= 100)
                                    & (_chsv[:, :, 2] >= 130)
                                )
                            )
                            _red_ratio = float(_red_px) / float(_croi.shape[0] * _croi.shape[1])
                            if _red_ratio >= 0.035:
                                has_meditation = False
                                med_unaffordable_reason = f"价格标红(不可负担, red={_red_ratio:.2%})"
            else:
                # 无坐标文本（纯 corpus）时退回旧判据：出现「冥想」且全局没有「無法使用」
                has_meditation = not any(w in text_corpus for w in ("無法使用", "无法使用"))

        hp = getattr(state, "hp_ratio", None)
        hp_known = isinstance(hp, (int, float)) and not isinstance(hp, bool)
        hp_str = f"{hp * 100:.0f}%" if hp_known else "未知"

        want_meditate = False
        if has_meditation:
            if pref == "meditation":
                # 显式强制冥想：尊重配置；但 HP 未知时打警告（冥想不回血）
                want_meditate = True
                if not hp_known:
                    logger.warning(
                        "【篝火区】配置强制冥想，但本帧 HP 未知（OCR/像素均未读到可信血条）-> 按配置执行，请注意低血风险"
                    )
            elif pref == "auto" and hp_known:
                # 只有**确证** HP>=50% 才优先冥想降压；未知一律不冥想
                want_meditate = hp >= 0.5
        elif med_unaffordable_reason:
            logger.info(f"【篝火区】检测到【冥想】不可负担 ({med_unaffordable_reason}) -> 跳过冥想，改走免费休息！")
        elif hp_known and hp < 0.5:
            logger.warning(f"【篝火区】HP 偏低 ({hp_str}) 且未读到可用的冥想选项 -> 选择免费休息回血")

        if want_meditate:
            _med_fails = int(getattr(self, "_camp_meditate_fails", 0))
            if _med_fails >= 2:
                self._camp_meditate_fails = 0
                logger.warning("【篝火区】连续 2 次点击【冥想】仍停留在营地（可能费用不足/弹窗未响）-> 强制回退免费休息 [1]！")
            else:
                self._camp_meditate_fails = _med_fails + 1
                logger.info(f"【篝火区】优先【冥想】降低压力 (HP={hp_str}, 配置={pref}, 第{_med_fails + 1}次) -> 点击冥想 (0.82, 0.59)...")
                if not self.ctx.input.click_rel(0.82, 0.59, delay_after=1.2, label="【营地】冥想(降压力)"):
                    self.ctx.input.click_area_rel(0.74, 0.52, 0.92, 0.65, delay_after=1.2, label="【营地】冥想")
                return True
        self._camp_meditate_fails = 0
        if pref == "meditation" and not has_meditation:
            logger.warning("【篝火区】配置要求冥想，但本帧未读到可用的冥想选项 -> 保守回退免费休息")
        elif pref == "auto" and has_meditation and not hp_known:
            logger.info("【篝火区】读到冥想选项但 HP 未知 -> 保守选择【休息 (免費)】回 HP（冥想不回血）")
        logger.info("【篝火区】选择免费休息，优先按快捷键 1 触发【休息 (免費)】（官方：休息 [1]）...")
        if not self.ctx.input.send_key(KEYS["1"], delay_after=1.2, label="【营地】免费休息(键1)"):
            self.ctx.input.click_area_rel(0.28, 0.68, 0.38, 0.78, delay_after=1.2, label="【营地】免费休息")
        return True
