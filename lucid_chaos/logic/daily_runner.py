"""
Daily Routine Automation Runner (一键清日常状态机).
Covers:
  1. Ark City Coffee (庭院咖啡廳: 外帶/內用智能防溢出)
  2. Ark City Policy Approval (政策室: 自动拖拽印章批复全部政策至 0/8)
  3. Ark City Character Outings (行政區域: 自动识别粉色心形气泡，清完每日 3/3 外出)
  4. Simulation Stamina Clearing (模擬 -> 戰鬥訓練: 按配置分类与子副本消耗自然体力，默认绝不补体、永久禁用第 4 格水晶)
  5. Daily & Battle Pass Reward Claim (大厅右上角 F3 當日行程 + F2 阿爾基亞補給 一键全领)
"""

import logging
import re
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import win32con

from ..core.frame import FrameContext
from ..core.keys import KEYS
from ..state.screen_state import ScreenState
from .battle_manager import BattleManager

logger = logging.getLogger("DailyRunner")


def _strip_brand_title(text: str) -> str:
    """剔除窗口标题/品牌词，避免「卡厄思梦境」里的「卡厄思」被当成大厅菜单项。"""
    out = text or ""
    for brand in ("卡厄思梦境", "卡厄思夢境", "卡厄思梦镜", "卡厄思夢镜"):
        out = out.replace(brand, " ")
    return out


# 清体力副本分类配置（SettingsInterface、DailyTaskRunner 与 MaterialFarmRunner 共用同一份真实数据源）
SIM_CATEGORIES: Dict[str, Dict[str, Any]] = {
    "memory": {
        "label": "記憶碎片 (60体/次)",
        "tab_pos": (0.11, 0.60),
        "cost": 60,
        "stages": [
            {"name": "光輝與雪花", "pos": (0.75, 0.25), "keywords": ["光輝與雪花", "光輝舆雪花", "光辉与雪花"]},
            {"name": "進化與荊棘", "pos": (0.75, 0.42), "keywords": ["進化與荊棘", "進化舆荆棘", "化舆荆棘", "进化与荆棘"]},
            {"name": "序曲與夢境", "pos": (0.75, 0.59), "keywords": ["序曲與夢境", "序曲舆夢境", "序曲与梦境"]},
            {"name": "夙願與君臨", "pos": (0.75, 0.76), "keywords": ["夙願與君臨", "夙願舆君臨", "夙愿与君临"]},
            {"name": "火焰與寶珠", "pos": (0.75, 0.21), "scroll": True, "keywords": ["火焰與寶珠", "火焰舆寶珠", "火焰与宝珠", "寶珠"]},
            {"name": "地位與事跡", "pos": (0.75, 0.38), "scroll": True, "keywords": ["地位與事跡", "地位舆事", "地位与事迹", "地位"]},
            {"name": "榮譽與權位", "pos": (0.75, 0.56), "scroll": True, "keywords": ["榮譽與權位", "榮譽舆權位", "荣誉与权位", "權位"]},
            {"name": "循環與命運", "pos": (0.75, 0.73), "scroll": True, "keywords": ["循環與命運", "循環舆命運", "循环与命运", "循環"]},
            {"name": "貪婪與執念", "pos": (0.75, 0.89), "scroll": True, "keywords": ["貪婪與執念", "食婪舆念", "貪婪", "贪婪与执念", "執念"]},
        ],
    },
    "growth": {
        "label": "成長 (20体/次)",
        "tab_pos": (0.11, 0.20),
        "cost": 20,
        "stages": [
            {"name": "單元幣", "pos": (0.75, 0.25), "keywords": ["單元幣", "单元币", "軍元"]},
            {"name": "戰鬥員升級材料", "pos": (0.75, 0.42), "keywords": ["戰鬥員升級材料", "战斗员升级材料", "国升级材料"]},
            {"name": "夥伴升級材料", "pos": (0.75, 0.60), "keywords": ["夥伴升級材料", "伙伴升级材料", "伴升级材料"]},
        ],
    },
    "combatant": {
        "label": "戰鬥員升階材料 (20体/次)",
        "tab_pos": (0.11, 0.30),
        "cost": 20,
        "stages": [
            {"name": "決鬥家", "pos": (0.75, 0.25), "keywords": ["決鬥家", "决斗家", "决闺家"]},
            {"name": "先鋒", "pos": (0.75, 0.42), "keywords": ["先鋒", "先锋"]},
            {"name": "遊俠", "pos": (0.75, 0.60), "keywords": ["遊俠", "游侠", "游恢"]},
            {"name": "獵人", "pos": (0.75, 0.77), "keywords": ["獵人", "猎人"]},
            {"name": "心靈術士", "pos": (0.75, 0.73), "scroll": True, "keywords": ["心靈術士", "心灵术士", "心術士", "術士"]},
            {"name": "控制師", "pos": (0.75, 0.89), "scroll": True, "keywords": ["控制師", "控制师", "控制"]},
        ],
    },
    "partner": {
        "label": "夥伴升階材料 (20体/次)",
        "tab_pos": (0.11, 0.40),
        "cost": 20,
        "stages": [
            {"name": "決鬥家", "pos": (0.75, 0.25), "keywords": ["決鬥家", "决斗家", "决国家"]},
            {"name": "先鋒", "pos": (0.75, 0.42), "keywords": ["先鋒", "先锋"]},
            {"name": "遊俠", "pos": (0.75, 0.60), "keywords": ["遊俠", "游侠", "一游"]},
            {"name": "獵人", "pos": (0.75, 0.77), "keywords": ["獵人", "猎人", "辙人"]},
            {"name": "心靈術士", "pos": (0.75, 0.73), "scroll": True, "keywords": ["心靈術士", "心灵术士", "心術士", "術士"]},
            {"name": "控制師", "pos": (0.75, 0.89), "scroll": True, "keywords": ["控制師", "控制师", "控制"]},
        ],
    },
    "potential": {
        "label": "潛力材料 (20体/次)",
        "tab_pos": (0.11, 0.50),
        "cost": 20,
        "stages": [
            {"name": "熱情", "pos": (0.75, 0.25), "keywords": ["熱情", "热情"]},
            {"name": "秩序", "pos": (0.75, 0.42), "keywords": ["秩序"]},
            {"name": "本能", "pos": (0.75, 0.60), "keywords": ["本能"]},
            {"name": "虛無", "pos": (0.75, 0.77), "keywords": ["虛無", "虚无", "虚無"]},
            {"name": "正義", "pos": (0.75, 0.88), "scroll": True, "keywords": ["正義", "正义", "正羲", "材料一正", "材料一正羲"]},
        ],
    },
    "challenge": {
        "label": "挑戰周本 (30体/次)",
        "tab_pos": (0.11, 0.70),
        "cost": 30,
        "stages": [
            {"name": "嚎叫浪子", "pos": (0.75, 0.30), "keywords": ["嚎叫浪子", "喙叫浪子"]},
            {"name": "面對的恐懼", "pos": (0.75, 0.50), "keywords": ["面對的恐懼", "面对的恐惧", "面對的恐"]},
        ],
    },
}


# ----------------------------------------------------------------------
# Shared Simulation Training Helpers (used by DailyTaskRunner & MaterialFarmRunner)
# ----------------------------------------------------------------------
def parse_stamina(texts: List[str]) -> Optional[Tuple[int, int]]:
    for t in texts:
        m = re.search(r'(\d+)\s*/\s*(2\d\d)', t)
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def parse_prep_enter_cost(targets, corpus: str, base_cost: int) -> Optional[int]:
    """Read stamina cost on the 【進入】 button or infer from 戰鬥效率 multiplier."""
    for t in targets:
        rx, ry = getattr(t, "center_rel", (0.0, 0.0))
        txt = (getattr(t, "text", "") or "").strip()
        if 0.85 <= rx <= 0.98 and 0.83 <= ry <= 0.92 and re.fullmatch(r"\d+", txt):
            return int(txt)
    m = re.search(r"(?:戰鬥|戟闺|战)?效率[:：\s]*(\d+)", corpus)
    if m:
        return int(m.group(1)) * max(1, int(base_cost))
    return None


REFILL_SLOT_CENTERS: Dict[int, Tuple[float, float]] = {
    1: (0.358, 0.354),
    2: (0.453, 0.354),
    3: (0.548, 0.354),
    4: (0.644, 0.354),
}
REFILL_CANCEL_POS: Tuple[float, float] = (0.351, 0.775)
REFILL_CONFIRM_POS: Tuple[float, float] = (0.658, 0.775)
PREP_STAMINA_PLUS_POS: Tuple[float, float] = (0.974, 0.055)
TOP_BACK_POS: Tuple[float, float] = (0.045, 0.093)
TOP_HOME_POS: Tuple[float, float] = (0.900, 0.095)
CRYSTAL_REFILL_TOKENS = (
    "水晶",
    "一定區間",
    "一定区间",
    "一定匾間",
    "剩餘次數",
    "剩餘次数",
    "剩余次数",
)


def is_stamina_refill_modal(corpus: str) -> bool:
    return (
        any(w in corpus for w in ("補充埃忒耳", "补充埃忒耳", "補充埃耳", "請選擇補充方式", "请选择补充方式", "補充方式", "请撑補充"))
        or ("水晶" in corpus and ("埃忒耳" in corpus or "埃耳" in corpus) and ("補充" in corpus or "补充" in corpus))
    )


def dismiss_stamina_refill_modal(ctx, log_prefix: str = "【安全拦截】") -> None:
    logger.warning(f"{log_prefix}检测到「補充埃忒耳」补体弹窗 -> 取消关闭（严禁消耗水晶）...")
    ctx.input.click_rel(*REFILL_CANCEL_POS, delay_after=0.6, label=f"{log_prefix}取消")
    ctx.input.tap_action("cancel", delay_after=0.8, label=f"{log_prefix}ESC")


def inspect_stamina_refill_modal(img_bgr: Optional[np.ndarray], targets, corpus: str) -> Dict[str, Any]:
    """
    Inspect the 「補充埃忒耳」 modal using calibrated outer-ring orange borders,
    slot stock boxes (slots 1..3), and center description tokens.
    """
    ring_orange: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    slot_available: Dict[int, bool] = {1: False, 2: False, 3: False}
    selected_slot: Optional[int] = None

    if img_bgr is not None and img_bgr.size > 0:
        h, w = img_bgr.shape[:2]
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        for slot, (cx, _) in REFILL_SLOT_CENTERS.items():
            ox1, ox2 = max(0, int((cx - 0.044) * w)), min(w, int((cx + 0.044) * w))
            oy1, oy2 = max(0, int(0.286 * h)), min(h, int(0.423 * h))
            if ox2 > ox1 and oy2 > oy1:
                ix1 = max(0, int((cx - 0.0385) * w) - ox1)
                ix2 = max(ix1, int((cx + 0.0385) * w) - ox1)
                iy1 = max(0, int(0.297 * h) - oy1)
                iy2 = max(iy1, int(0.413 * h) - oy1)
                crop = hsv[oy1:oy2, ox1:ox2]
                mask = np.ones(crop.shape[:2], dtype=bool)
                mask[iy1:iy2, ix1:ix2] = False
                mask_pixels = int(mask.sum())
                if mask_pixels > 0:
                    orange = (
                        (crop[:, :, 0] >= 10)
                        & (crop[:, :, 0] <= 26)
                        & (crop[:, :, 1] >= 140)
                        & (crop[:, :, 2] >= 175)
                        & mask
                    )
                    ring_orange[slot] = float(orange.sum()) / float(mask_pixels)

            if slot in (1, 2, 3):
                # Prefer exact OCR count inside this slot's stock box if present
                ocr_known = None
                for t in targets or ():
                    rx, ry = getattr(t, "center_rel", (0.0, 0.0))
                    txt = (getattr(t, "text", "") or "").strip()
                    if (cx - 0.042) <= rx <= (cx + 0.042) and 0.432 <= ry <= 0.482 and re.fullmatch(r"\d+", txt):
                        ocr_known = int(txt) > 0
                        break
                if ocr_known is not None:
                    slot_available[slot] = ocr_known
                else:
                    cx1, cx2 = max(0, int((cx - 0.042) * w)), min(w, int((cx + 0.042) * w))
                    cy1, cy2 = max(0, int(0.432 * h)), min(h, int(0.482 * h))
                    ccrop = hsv[cy1:cy2, cx1:cx2]
                    if ccrop.size > 0:
                        red = float(
                            (((ccrop[:, :, 0] <= 10) | (ccrop[:, :, 0] >= 170)) & (ccrop[:, :, 1] >= 80) & (ccrop[:, :, 2] >= 80)).mean()
                        )
                        dark = float(((ccrop[:, :, 1] < 50) & (ccrop[:, :, 2] < 130)).mean())
                        slot_available[slot] = (red < 0.004) and (dark >= 0.002)

        ranked = sorted(((v, s) for s, v in ring_orange.items()), reverse=True)
        top_ratio, top_slot = ranked[0]
        second_ratio = ranked[1][0]
        if top_ratio >= 0.04 and (second_ratio <= 0.0 or top_ratio >= 2.0 * second_ratio):
            selected_slot = top_slot

    desc_texts = [
        (getattr(t, "text", "") or "")
        for t in (targets or ())
        if 0.22 <= getattr(t, "center_rel", (0.0, 0.0))[0] <= 0.78
        and 0.47 <= getattr(t, "center_rel", (0.0, 0.0))[1] <= 0.66
    ]
    desc_corpus = " ".join(desc_texts) if desc_texts else (corpus or "")
    crystal_selected_by_text = any(tok in desc_corpus for tok in CRYSTAL_REFILL_TOKENS)

    safe_to_confirm = (
        (selected_slot in (1, 2, 3))
        and (ring_orange.get(4, 0.0) < 0.025)
        and (not crystal_selected_by_text)
        and bool(slot_available.get(selected_slot, False))
    )
    return {
        "selected_slot": selected_slot,
        "ring_orange": ring_orange,
        "slot_available": slot_available,
        "crystal_selected_by_text": crystal_selected_by_text,
        "safe_to_confirm": safe_to_confirm,
    }


def handle_stamina_refill_modal(
    ctx,
    img_bgr: Optional[np.ndarray],
    targets,
    corpus: str,
    allow_non_crystal_refill: bool,
    allowed_slots=(1, 2, 3),
    log_prefix: str = "【刷材料】",
) -> str:
    """
    Triple-locked handler for 「補充埃忒耳」 modal.
    Only slots 1..3 can ever be confirmed; Slot 4 (Crystal) is strictly forbidden.
    Returns one of {'dismissed', 'refilled', 'selecting', 'exhausted'}.
    """
    slots = [s for s in (allowed_slots or ()) if s in (1, 2, 3)]
    if not allow_non_crystal_refill or not slots:
        dismiss_stamina_refill_modal(ctx, log_prefix=log_prefix)
        return "dismissed"

    info = inspect_stamina_refill_modal(img_bgr, targets, corpus)
    if info["safe_to_confirm"] and info["selected_slot"] in slots:
        logger.info(
            f"{log_prefix}补体弹窗三重校验通过（第{info['selected_slot']}格非水晶道具，无水晶消耗）-> 点击【確認】补体..."
        )
        ctx.input.click_rel(*REFILL_CONFIRM_POS, delay_after=1.5, label=f"{log_prefix}確認补体(非水晶)")
        return "refilled"

    pick = next((s for s in slots if info["slot_available"].get(s, False)), None)
    if pick is not None:
        logger.info(
            f"{log_prefix}准备使用第{pick}格非水晶道具补体（当前选中={info['selected_slot']}，水晶文本={info['crystal_selected_by_text']}）-> 点击切换第{pick}格..."
        )
        ctx.input.click_rel(*REFILL_SLOT_CENTERS[pick], delay_after=0.9, label=f"{log_prefix}选中第{pick}格补体")
        return "selecting"

    logger.warning(f"{log_prefix}前3格非水晶补体道具均无可用库存，取消关闭（严禁使用第4格水晶）...")
    dismiss_stamina_refill_modal(ctx, log_prefix=log_prefix)
    return "exhausted"


def is_sim_settlement(corpus: str) -> bool:
    return any(k in corpus for k in ("重新開始", "重新开始", "收集記憶碎片")) or (
        "獎勵" in corpus and "確認" in corpus and "LV." in corpus
    )


def is_sim_battle(targets, corpus: str, game_state=None) -> bool:
    if not (corpus or "").strip():
        return False
    non_combat_markers = (
        "方舟都市", "卡厄思", "模擬", "模凝", "救援",
        "配置隊伍", "配置隧伍", "戰鬥訓練", "當日行程",
        "阿爾基亞", "潛力材料", "記憶碎片",
    )
    # 2026/12/20 实机：窗口标题品牌「卡厄思梦境」永远带「卡厄思」→ 真实模拟战画面被当成非战斗 →
    # 清体力阶段不调用 play_round、进入 _exit_to_lobby 狂按 ESC/返回/主页 三十多轮（17:05:54–17:07:07）。
    # 先剔除品牌词再判标记。
    corpus_wo_brand = _strip_brand_title(corpus)
    if any(k in corpus_wo_brand for k in non_combat_markers):
        return False
    has_left_ep = any(
        (getattr(t, "text", "") or "").strip().upper() == "EP"
        and getattr(t, "center_rel", (1.0, 0.0))[0] < 0.15
        and getattr(t, "center_rel", (1.0, 0.0))[1] > 0.55
        for t in (targets or [])
    )
    screen_name = getattr(getattr(game_state, "screen", None), "name", "") if game_state is not None else ""
    conf = float(getattr(game_state, "confidence", 0.0) or 0.0) if game_state is not None else 0.0
    return (
        has_left_ep
        or "CTRL" in corpus
        or "/10" in corpus
        or ("F1" in corpus and "F2" in corpus and "F3" in corpus and any(k in corpus for k in ("EP", "AP", "回合", "結束", "结束")))
        or (screen_name == "BATTLE" and conf >= 20.0)
    )


def classify_outer_scene(corpus: str, targets=(), game_state=None) -> str:
    """Classify current outer-game / daily UI screen into stable scene tags for logging & fixture sampling."""
    text = corpus or ""
    if is_stamina_refill_modal(text):
        return "DAILY_REFILL_MODAL"
    if "得道具" in text and any(k in text for k in ("關閉視窗", "關阴視窗", "點擎", "點擊")):
        return "DAILY_REWARD_POPUP"
    if not any(k in text for k in ("政策室", "提案政策", "印章")) and any(
        k in text
        for k in (
            "自動配置", "自动配置", "副官",
            "目標設定完成", "目标设定完成", "作戰目標", "作战目标", "作目標", "作目标",
            "災難修復", "灾难修复", "修復作戰", "修复作战", "修復作", "穩定化", "稳定化",
            "達成獎勵", "达成奖励", "達成樊", "達成励",
            "高度化觀", "高度化观", "觀測系統", "观测系统",
            "次元移動", "次元移动", "應對計", "應對计", "应对计",
            "幸福度", "行政指數", "行政指数", "經濟活動", "经济活动", "經湾活動", "維持在", "维持在",
        )
    ):
        return "DAILY_DISASTER_POPUP"
    # 2026/12/20：窗口标题品牌词「卡厄思梦境」含「卡厄思」，必须先剔除，否则方舟都市总览
    # （也有「方舟都市」）会被误判成大厅。先判方舟都市主城，再判大厅。
    if "方舟都市" in text and sum(1 for k in ("市中心", "渡假區", "學院", "行政區域") if k in text) >= 2:
        return "DAILY_ARK_CITY"
    if "方舟都市" in text and any(k in _strip_brand_title(text) for k in ("卡厄思", "模擬", "模凝", "救援", "故事")):
        return "DAILY_LOBBY"
    if ("内用" in text or "內用" in text) and ("外带" in text or "外帶" in text):
        return "DAILY_CAFE_MENU"
    if "庭院咖啡" in text and not any(k in text for k in ("星光食堂", "政策室", "諾諾商店")):
        return "DAILY_CAFE"
    if "政策室" in text and not any(k in text for k in ("庭院咖啡", "星光食堂", "諾諾商店")):
        return "DAILY_POLICY"
    if "外出報告" in text or "好感度上升" in text:
        return "DAILY_OUTING_REPORT"
    if "外出" in text and ("一起消磨" in text or "送禮" in text):
        return "DAILY_OUTING_DETAIL"
    if "行政區域" in text:
        return "DAILY_OUTING_MAP"
    if is_sim_settlement(text):
        return "DAILY_SIM_SETTLE"
    if is_sim_battle(targets, text, game_state=game_state):
        return "DAILY_SIM_BATTLE"
    if any(k in text for k in ("配置隊伍", "配置隧伍", "配置伍", "配置队伍")):
        return "DAILY_SIM_PREP"
    if any(k in text for k in ("内容介绍", "內容介紹", "記憶碎片", "潛力", "潜力", "成長", "成长")) and any(
        k in text for k in ("20", "30", "60")
    ):
        return "DAILY_SIM_LIST"
    if any(k in text for k in ("戰鬥訓練", "战斗训练", "超空間的流域", "哀嚎螺旋塔", "哀濠螺旋塔")):
        return "DAILY_SIM_HUB"
    if any(k in text for k in ("當日行程", "当日行程", "日程進度", "日程进度")):
        return "DAILY_CLAIM_F3"
    if any(k in text for k in ("阿爾基亞", "阿尔基亚", "解鎖額外資料", "解锁额外资料")):
        return "DAILY_CLAIM_F2"
    return "DAILY_UNKNOWN"


def _match_stage_target(targets, cat_key: str, stage_cfg: Dict[str, Any]):
    keywords = stage_cfg.get("keywords", [])
    for t in targets:
        rx, ry = getattr(t, "center_rel", (0.0, 0.0))
        txt = getattr(t, "text", "") or ""
        if rx <= 0.45 or not (0.15 <= ry <= 0.92):
            continue
        if not any(kw in txt for kw in keywords):
            continue
        if cat_key == "combatant" and ("夥伴" in txt or "伴" in txt):
            continue
        if cat_key == "partner" and not any(k in txt for k in ("夥伴", "伴", "升")):
            continue
        return t
    return None


def prep_stage_matches(targets, cat_key: str, stage_cfg: Dict[str, Any]) -> bool:
    """Verify the upper-right stage title on 配置隊伍 matches the configured stage."""
    generic_titles = {"潛力", "潜力", "成長", "成长", "戰鬥員", "战斗员", "夥伴", "伙伴", "記憶碎片", "记忆碎片", "挑戰", "挑战", "難度", "难度"}
    headers = [
        t for t in targets
        if 0.65 <= getattr(t, "center_rel", (0.0, 0.0))[0] <= 0.96
        and 0.14 <= getattr(t, "center_rel", (0.0, 0.0))[1] <= 0.24
        and len((getattr(t, "text", "") or "").strip()) >= 2
        and (getattr(t, "text", "") or "").strip() not in generic_titles
    ]
    if not headers:
        return True
    keywords = stage_cfg.get("keywords", [])
    for t in headers:
        txt = getattr(t, "text", "") or ""
        if not any(kw in txt for kw in keywords):
            continue
        if cat_key == "combatant" and ("夥伴" in txt or "伴" in txt):
            continue
        if cat_key == "partner" and not any(k in txt for k in ("夥伴", "伴", "升")):
            continue
        return True
    return False


def select_sim_training_stage(
    ctx, targets, cat_key: str, cat: Dict[str, Any], stage_cfg: Optional[Dict[str, Any]], log_prefix: str = "【清体力】"
) -> None:
    """Select target Simulation Training stage, scrolling the right panel when needed."""
    if stage_cfg:
        hit_t = _match_stage_target(targets, cat_key, stage_cfg)
        if hit_t is not None:
            logger.info(f"{log_prefix}锁定目标子副本【{stage_cfg['name']}】，点击进入备战...")
            ctx.input.click_target(hit_t, delay_after=1.5, label=f"{log_prefix}{stage_cfg['name']}")
            return

    tx, ty = cat["tab_pos"]
    logger.info(f"{log_prefix}切换到分類【{cat['label']}】...")
    ctx.input.click_rel(tx, ty, delay_after=1.0, label=f"{log_prefix}分类{cat_key}")
    if not stage_cfg:
        return

    if stage_cfg.get("scroll", False):
        logger.info(f"{log_prefix}下滑右侧列表查找【{stage_cfg['name']}】...")
        ctx.input.drag_rel(0.75, 0.72, 0.75, 0.22, steps=20, duration=0.5, label=f"{log_prefix}下滑{cat_key}")
        time.sleep(0.5)
        img2 = ctx.capture.capture()
        if img2 is not None:
            t2 = ctx.vision.locate_all_texts(img2, min_score=0.45)
            hit2 = _match_stage_target(t2, cat_key, stage_cfg)
            if hit2 is not None:
                ctx.input.click_target(hit2, delay_after=1.4, label=f"{log_prefix}{stage_cfg['name']}")
                return

    sx, sy = stage_cfg["pos"]
    ctx.input.click_rel(sx, sy, delay_after=1.4, label=f"{log_prefix}{stage_cfg['name']}")


def adjust_prep_efficiency_and_enter(
    ctx,
    targets,
    corpus: str,
    cur_stam: Optional[int],
    cost: int,
    stage_name: str,
    max_allowed_stam: Optional[int] = None,
    log_prefix: str = "【清体力】",
    allow_raise: bool = True,
) -> Tuple[str, int]:
    """
    Verify stamina and battle efficiency multiplier on 配置隊伍 screen, then enter.
    Automatically adjusts multiplier to max affordable (up to x6) so stamina clears fast.
    Returns (action, efficiency_used) where action in {'insufficient', 'adjusted', 'entered'}.
    """
    if cur_stam is not None and cur_stam < cost:
        return "insufficient", 0

    cap = cur_stam if max_allowed_stam is None else (min(cur_stam, max_allowed_stam) if cur_stam is not None else max_allowed_stam)
    enter_cost = parse_prep_enter_cost(targets, corpus, cost)
    if cap is not None and enter_cost is not None:
        eff_now = max(1, enter_cost // max(1, cost))
        max_eff = min(6, max(1, cap // max(1, cost)))
        if enter_cost > cap:
            clicks = min(5, max(1, eff_now - max_eff))
            logger.info(
                f"{log_prefix}当前【進入】消耗 {enter_cost} > 允许体力 {cap}，下调戰鬥效率 ({eff_now}->{max_eff})..."
            )
            for _ in range(clicks):
                ctx.input.click_rel(0.6989, 0.8286, delay_after=0.35, label=f"{log_prefix}下调效率(-)")
            time.sleep(0.25)
            return "adjusted", max_eff
        if allow_raise and eff_now < max_eff:
            clicks = min(5, max_eff - eff_now)
            logger.info(
                f"{log_prefix}体力充裕 ({cap} >= {max_eff * cost})，上调戰鬥效率 ({eff_now}->{max_eff}) 加速清体..."
            )
            for _ in range(clicks):
                ctx.input.click_rel(0.9692, 0.8286, delay_after=0.30, label=f"{log_prefix}上调效率(+)")
            time.sleep(0.25)
            return "adjusted", max_eff

    eff_used = max(1, enter_cost // max(1, cost)) if enter_cost is not None else 1
    logger.info(f"{log_prefix}预设队伍就绪，点击右下【進入】开打 ({stage_name}, x{eff_used})...")
    ctx.input.click_rel(0.830, 0.875, delay_after=2.2, label=f"{log_prefix}進入副本")
    return "entered", eff_used


class DailyTaskRunner:
    """Sequential phase state machine executing the daily routine cleanly in background."""

    PHASE_ORDER = ["COFFEE", "POLICY", "OUTING", "STAMINA", "CLAIM", "DONE"]

    def __init__(self, ctx, config: Dict[str, Any], battle_mgr=None):
        self.ctx = ctx
        self.config = config
        self.daily_cfg = config.get("daily", {}) if isinstance(config, dict) else {}
        self.battle_mgr = battle_mgr or BattleManager(ctx)
        self.phase = "COFFEE"
        self.is_finished = False

        # Sub-state trackers
        self._coffee_order_attempts = 0
        self._outing_done_cur = False
        self._outing_started_pin = None
        self._outing_no_pin_rounds = 0
        self._outing_exhausted_pins: List[Tuple[float, float]] = []
        self._outing_last_pin: Optional[Tuple[float, float]] = None
        self._outing_pin_attempts = 0
        self._outing_completed_count = 0
        self._exit_esc_count = 0
        self._stamina_runs = 0
        self._last_settle_stamina: Optional[int] = None
        self._in_sim_battle = False
        self._battle_last_seen_ts = 0.0
        self._last_efficiency = 1
        self._stamina_refill_dismiss_count = 0
        self.last_scene_tag = "DAILY_INIT"
        self._claim_f3_done = False
        self._claim_f2_done = False
        self._phase_ticks = 0
        # 导航过渡保护窗口（配合 0.35x 极速倍率）：点击跨页面入口后短时间内绝不误按 ESC 回退
        self._nav_wait_until = 0.0
        self._eff_raise_tried = False

        self._advance_to_next_enabled_phase(initial=True)

    def _is_phase_enabled(self, phase: str) -> bool:
        mapping = {
            "COFFEE": "do_coffee",
            "POLICY": "do_policy",
            "OUTING": "do_outing",
            "STAMINA": "do_stamina",
            "CLAIM": "do_claim_rewards",
        }
        key = mapping.get(phase)
        if not key:
            return True
        return bool(self.daily_cfg.get(key, True))

    def _advance_to_next_enabled_phase(self, initial: bool = False):
        idx = 0 if initial else self.PHASE_ORDER.index(self.phase) + 1
        while idx < len(self.PHASE_ORDER):
            cand = self.PHASE_ORDER[idx]
            if cand == "DONE":
                self.phase = "DONE"
                self.is_finished = True
                logger.info("【一键清日常】全部日常阶段已完成，准备安全停止！")
                return
            if self._is_phase_enabled(cand):
                if not initial:
                    logger.info(f"【一键清日常】阶段切换: [{self.phase}] -> [{cand}]")
                self.phase = cand
                self._phase_ticks = 0
                return
            idx += 1

    # ------------------------------------------------------------------
    # Helper detectors
    # ------------------------------------------------------------------
    @staticmethod
    def _parse_stamina(texts: List[str]) -> Optional[Tuple[int, int]]:
        return parse_stamina(texts)

    @staticmethod
    def _is_lobby(corpus: str) -> bool:
        # 2026/12/20 实机：窗口标题品牌「卡厄思梦境」里的「卡厄思」让方舟都市总览也满足旧判据 →
        # 清体力阶段把方舟都市当大厅，空按快捷键 3 三十多轮（实测 11:39:37–11:40:21）。
        # 先剔除品牌词，且方舟都市主城不算大厅。
        if "方舟都市" not in corpus:
            return False
        if DailyTaskRunner._is_ark_city_hub(corpus):
            return False
        return any(k in _strip_brand_title(corpus) for k in ("卡厄思", "模擬", "模凝", "救援", "故事"))

    @staticmethod
    def _is_ark_city_hub(corpus: str) -> bool:
        if "方舟都市" not in corpus:
            return False
        # 注意：进入【行政區域】后，左上“方舟都市”与底部功能栏（政策室/庭院咖啡廳等）依然可见；
        # 只有四大区域（市中心/渡假區/學院/行政區域）同时出现至少 2 个时，才代表处于方舟都市主城总览！
        district_markers = ("市中心", "渡假區", "學院", "行政區域")
        return sum(1 for k in district_markers if k in corpus) >= 2

    @staticmethod
    def _find_pink_outing_pins(img_bgr: np.ndarray) -> List[Tuple[float, float]]:
        """Detect unvisited Outing pins in Admin District by their pink heart badge."""
        h, w = img_bgr.shape[:2]
        # 底部 0.72 以下为方舟都市底栏（政策室/治疗中心/研究设施等），严禁将底栏或红点误识别为外出气泡
        roi = img_bgr[int(0.12 * h):int(0.72 * h), int(0.12 * w):int(0.85 * w)]
        if roi.size == 0:
            return []
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # 仅匹配亮粉/品红心形气泡 (Hue 155..175)，不匹配纯红通知菱形 (Hue 0..4)
        mask = cv2.inRange(hsv, np.array([155, 85, 160]), np.array([175, 255, 255]))
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pins: List[Tuple[float, float]] = []
        min_area = 180 * (h / 1600.0) ** 2
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            # 若整个水滴形粉色外框也被框入 (bh/h >= 0.09)，中心即角色头像，绝不能再下移 1.45*bh 点空到路面上
            if (bh / h) >= 0.09:
                rx = (x + bw * 0.50 + int(0.12 * w)) / w
                ry = min(0.73, (y + bh * 0.50 + int(0.12 * h)) / h)
            else:
                # 仅框到头顶小爱心角标时：向右下偏置落到头像中心
                rx = (x + bw * 0.85 + int(0.12 * w)) / w
                ry = min(0.73, (y + bh * 1.45 + int(0.12 * h)) / h)
            pins.append((rx, ry))
        return pins

    def _handle_disaster_op_popup(self, corpus: str) -> bool:
        """Handle Ark City Disaster Repair Operation evaluation / target-selection / deputy popups."""
        if any(k in corpus for k in ("政策室", "提案政策", "印章")):
            return False
        if any(k in corpus for k in ("自動配置", "自动配置", "副官")):
            logger.info("【方舟都市 -> 灾难修复作战】任命作战副官 -> 点击【自動配置】并【完成】...")
            self.ctx.input.click_rel(0.560, 0.928, delay_after=0.6, label="【政策室】自動配置副官")
            self.ctx.input.click_rel(0.840, 0.928, delay_after=1.6, label="【政策室】完成副官任命")
            return True
        if any(k in corpus for k in (
            "目標設定完成", "目标设定完成", "作戰目標", "作战目标", "作目標", "作目标"
        )):
            logger.info("【方舟都市 -> 灾难修复作战】选择作战目标并点击【目標設定完成】...")
            self.ctx.input.click_rel(0.500, 0.550, delay_after=0.5, label="【政策室】选择作战目标")
            self.ctx.input.click_rel(0.840, 0.925, delay_after=1.6, label="【政策室】目標設定完成")
            return True
        if any(k in corpus for k in (
            "災難修復", "灾难修复", "修復作戰", "修复作战", "修復作", "穩定化", "稳定化",
            "達成獎勵", "达成奖励", "達成樊", "達成励",
            "高度化觀", "高度化观", "觀測系統", "观测系统",
            "次元移動", "次元移动", "應對計", "應對计", "应对计",
            "幸福度", "行政指數", "行政指数", "經濟活動", "经济活动", "經湾活動", "維持在", "维持在", "達成励", "倒數", "倒数",
            # OCR 实测变体（2026-12-13 & 2026-12-27 卡死取证）：小灰字"災難修復作戰/達成獎勵"常被 RapidOCR 漏读，
            # 但三大通用评估指标（幸福度/行政指數/經濟活動/維持在）清晰可读，覆盖所有周期计畫而不依赖具体副标题。
            "高度化觀", "高度化观", "觀測系統", "观测系统",
            "次元移動", "次元移动", "應對計", "應對计", "应对计",
            "幸福度", "行政指數", "行政指数", "經濟活動", "经济活动", "經湾活動", "維持在", "维持在",
        )):
            logger.info("【方舟都市 -> 灾难修复作战】检测到评估结算弹窗 -> 点击右下【確認】(0.880, 0.920)...")
            self.ctx.input.click_rel(0.880, 0.920, delay_after=1.6, label="【政策室】灾难修复確認")
            return True
        return False

    def _exit_to_lobby(self, log_prefix: str = "【日常】") -> None:
        self._exit_esc_count += 1
        if self._exit_esc_count <= 2 or self._exit_esc_count % 4 == 0:
            logger.info(f"{log_prefix}当前不在大厅，按 ESC 返回上一层...")
            if self.ctx.input.send_key(win32con.VK_ESCAPE, delay_after=1.4, label=f"{log_prefix}ESC返回大厅"):
                return
        if self._exit_esc_count % 2 == 1:
            logger.info(f"{log_prefix}ESC 未能返回大厅，点击左上角【返回】(第 {self._exit_esc_count} 次)...")
            self.ctx.input.click_rel(*TOP_BACK_POS, delay_after=1.4, label=f"{log_prefix}点击左上返回")
        else:
            logger.info(f"{log_prefix}ESC 未能返回大厅，点击右上角【主页】(第 {self._exit_esc_count} 次)...")
            self.ctx.input.click_rel(*TOP_HOME_POS, delay_after=1.4, label=f"{log_prefix}点击右上主页")

    def _navigate_to_ark_city(self, corpus: str) -> bool:
        """Navigate from Lobby/screensaver/sub-pages into Ark City top hub."""
        if self._is_ark_city_hub(corpus):
            return True
        if self._is_lobby(corpus):
            logger.info("【一键清日常】在大厅界面，优先按快捷键 5 进入【方舟都市】...")
            if not self.ctx.input.send_key(KEYS["5"], delay_after=1.6, label="【日常】按键5进入方舟都市"):
                self.ctx.input.click_rel(0.882, 0.521, delay_after=1.6, label="【日常】点击方舟都市")
            return False
        if not corpus.strip():
            # Lobby screensaver idle state
            self.ctx.input.click_rel(0.50, 0.50, delay_after=1.0, label="【日常】唤醒大厅UI")
            return False
        if self._handle_disaster_op_popup(corpus):
            return False
        # In some other menu (e.g., Simulation, Cafe, Policy), go back or Home
        if any(k in corpus for k in ("政策室", "庭院咖啡", "外出", "研究設施", "行政區域")):
            self.ctx.input.click_rel(0.045, 0.093, delay_after=1.4, label="【日常】返回方舟都市")
            return False
        self._exit_to_lobby("【日常】")
        return False

    # ------------------------------------------------------------------
    # Universal Safety Guards inside Daily Mode
    # ------------------------------------------------------------------
    def _handle_safety_modals(self, img, targets, corpus: str) -> bool:
        if any(w in corpus for w in ("圖像設定", "图像设定", "解析度", "全螢幕")):
            logger.warning("【安全拦截】检测到设置弹窗意外开启 -> 按 ESC 关闭...")
            self.ctx.input.send_key(win32con.VK_ESCAPE, delay_after=1.0)
            return True
        # 默认不补体；仅在日常配置显式开启 auto_refill_stamina 时使用前3格非水晶道具，永久严禁水晶
        if is_stamina_refill_modal(corpus):
            allow_refill = bool(self.daily_cfg.get("auto_refill_stamina", False))
            res = handle_stamina_refill_modal(
                self.ctx, img, targets, corpus,
                allow_non_crystal_refill=allow_refill,
                allowed_slots=(1, 2, 3),
                log_prefix="【清体力】",
            )
            if res in ("dismissed", "exhausted") and self.phase == "STAMINA":
                self._stamina_refill_dismiss_count += 1
                if self._stamina_refill_dismiss_count >= 2:
                    logger.warning(
                        f"【清体力】连续 {self._stamina_refill_dismiss_count} 次弹出补体弹窗，确认自然体力已不足 -> 推进下一阶段..."
                    )
                    self._in_sim_battle = False
                    self._advance_to_next_enabled_phase()
                else:
                    logger.info("【清体力】已安全关闭「補充埃忒耳」弹窗，继续核验当前阶段与剩余体力...")
            return True
        return False

    # ------------------------------------------------------------------
    # Phase Step Dispatcher
    # ------------------------------------------------------------------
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

        if self._handle_safety_modals(img, targets, corpus):
            return True

        # 队伍/战斗员/效果详情浮层（偶发误触打开，三标签页右上角 X 均在 0.959, 0.055）
        if (
            any(k in corpus for k in ("套裝效果", "套装效果"))
            and any(k in corpus for k in ("夥伴", "伙伴", "命運", "命运", "戰鬥員", "战斗员", "壓力", "压力"))
        ) or (
            any(k in corpus for k in ("效果",))
            and any(k in corpus for k in ("尚無套用", "尚无套用", "被動效果", "被动效果", "健康", "免疲", "免疫"))
        ):
            logger.info("【日常】检测到队伍/效果详情浮层 -> 点击右上角 [X] (0.959, 0.055) 关闭...")
            self.ctx.input.click_rel(0.959, 0.055, delay_after=1.0, label="【日常】关闭队伍详情X")
            return True

        if self._is_lobby(corpus) or self._is_ark_city_hub(corpus):
            self._exit_esc_count = 0

        self._phase_ticks += 1

        if self.phase == "COFFEE":
            return self._step_coffee(img, targets, texts, corpus)
        if self.phase == "POLICY":
            return self._step_policy(img, targets, texts, corpus)
        if self.phase == "OUTING":
            return self._step_outing(img, targets, texts, corpus)
        if self.phase == "STAMINA":
            return self._step_stamina(img, targets, texts, corpus, game_state=game_state, frame=frame)
        if self.phase == "CLAIM":
            return self._step_claim(img, targets, texts, corpus)
        return True

    # ------------------------------------------------------------------
    # Phase 1: Courtyard Cafe (庭院咖啡廳)
    # ------------------------------------------------------------------
    def _step_coffee(self, img, targets, texts, corpus) -> bool:
        # 奖励结算弹窗（「得道具」「點擊畫面可關閉視窗」）-> 关掉即代表咖啡领取完毕
        if "得道具" in corpus and ("關閉視窗" in corpus or "關阴視窗" in corpus or "點擎" in corpus or "點擊" in corpus):
            logger.info("【方舟都市 -> 咖啡】已领取每日咖啡道具，关闭弹窗进入下一阶段...")
            self.ctx.input.click_rel(0.15, 0.50, delay_after=1.0, label="【咖啡】关闭奖励弹窗")
            self.ctx.input.click_rel(0.045, 0.093, delay_after=1.4, label="【咖啡】返回方舟都市")
            self._advance_to_next_enabled_phase()
            return True

        # 1.5 点餐菜单弹窗：按规则固定选择【內用/现点 (+80体力)】，不选外帶
        if ("内用" in corpus or "內用" in corpus) and ("外带" in corpus or "外帶" in corpus):
            logger.info("【方舟都市 -> 咖啡】按规则固定选择【內用/现点 (+80体力)】...")
            dine_btn = next((t for t in targets if "內用" in t.text or "内用" in t.text), None)
            if dine_btn is not None:
                self.ctx.input.click_target(dine_btn, delay_after=0.6, label="【咖啡】选择內用")
            else:
                self.ctx.input.click_rel(0.629, 0.500, delay_after=0.6, label="【咖啡】选择內用")
            confirm_btn = next(
                (
                    t for t in targets
                    if t.center_rel[0] >= 0.55 and t.center_rel[1] >= 0.75
                    and any(k in t.text for k in ("點餐", "点餐", "確認", "确认"))
                ),
                None,
            )
            if confirm_btn is not None:
                self.ctx.input.click_target(confirm_btn, delay_after=1.8, label="【咖啡】确认點餐")
            else:
                self.ctx.input.click_rel(0.737, 0.839, delay_after=1.8, label="【咖啡】确认點餐")
            return True

        # 2. 方舟都市主页 -> 点击 庭院咖啡廳（必须先于 "庭院咖啡" in corpus 判定，否则底部图标文字会误触发！）
        if self._is_ark_city_hub(corpus):
            logger.info("【方舟都市 -> 咖啡】点击进入【庭院咖啡廳】...")
            self.ctx.input.click_rel(0.444, 0.850, delay_after=1.5, label="【方舟都市】庭院咖啡廳")
            return True

        # 3. 咖啡厅主界面（排除方舟都市主城/行政区域底栏同时出现"星光食堂/政策室"的情况）
        if "庭院咖啡" in corpus and not any(k in corpus for k in ("星光食堂", "政策室", "諾諾商店")):
            if any(k in corpus for k in ("已點餐", "已点餐", "已完成", "明日", "0/1", "今日已", "次數不足", "次数不足")):
                logger.info("【方舟都市 -> 咖啡】OCR 检测到今日咖啡已完成/不可点餐，返回方舟都市推进下一阶段...")
                self.ctx.input.click_rel(0.045, 0.093, delay_after=1.4, label="【咖啡】返回方舟都市")
                self._advance_to_next_enabled_phase()
                return True

            order_btn = next(
                (t for t in targets if ("點餐" in t.text or "点餐" in t.text) and "已點餐" not in t.text and "已点餐" not in t.text),
                None,
            )
            if order_btn is not None:
                h_img, w_img = img.shape[:2]
                bbox = getattr(order_btn, "bbox", None)
                if bbox and len(bbox) == 4:
                    bx, by, bw, bh = bbox
                    px = max(16, int(0.03 * w_img))
                    py = max(10, int(0.02 * h_img))
                    x1, y1 = max(0, int(bx) - px), max(0, int(by) - py)
                    x2, y2 = min(w_img, int(bx + bw) + px), min(h_img, int(by + bh) + py)
                else:
                    x1, y1 = int(0.72 * w_img), int(0.75 * h_img)
                    x2, y2 = int(0.97 * w_img), int(0.93 * h_img)
                crop = img[y1:y2, x1:x2]
                vivid = 0
                if crop.size > 0:
                    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                    vivid = int(np.count_nonzero(cv2.inRange(hsv, np.array([0, 80, 130]), np.array([180, 255, 255]))))
                if vivid < 150 or self._coffee_order_attempts >= 2:
                    logger.info(
                        f"【方舟都市 -> 咖啡】點餐按钮已置灰或达到尝试上限 (彩色像素={vivid}, attempts={self._coffee_order_attempts}) -> 今日咖啡已完成，返回方舟都市..."
                    )
                    self.ctx.input.click_rel(0.045, 0.093, delay_after=1.4, label="【咖啡】返回方舟都市")
                    self._advance_to_next_enabled_phase()
                    return True
                self._coffee_order_attempts += 1
                logger.info(f"【方舟都市 -> 咖啡】进入庭院咖啡廳，点击右下【點餐】(第{self._coffee_order_attempts}次, 彩色像素={vivid})...")
                self.ctx.input.click_target(order_btn, delay_after=1.2, label="【咖啡】點餐")
                return True
            if self._phase_ticks > 2:
                logger.info("【方舟都市 -> 咖啡】今日咖啡已领取完毕（无點餐入口），返回方舟都市...")
                self.ctx.input.click_rel(0.045, 0.093, delay_after=1.4, label="【咖啡】返回方舟都市")
                self._advance_to_next_enabled_phase()
            return True

        self._navigate_to_ark_city(corpus)
        return True

    # ------------------------------------------------------------------
    # Phase 2: Policy Office (政策室)
    # ------------------------------------------------------------------
    def _step_policy(self, img, targets, texts, corpus) -> bool:
        if self._handle_disaster_op_popup(corpus):
            return True
        if "政策室" in corpus and not any(k in corpus for k in ("庭院咖啡", "星光食堂", "諾諾商店")):
            # 1. 已无待处理政策
            if any(k in corpus for k in ("目前没有待", "目前沒有待", "已經確認所有案件", "已經确懿所有案件", "8/0", "0/8")):
                logger.info("【方舟都市 -> 政策室】全部待处理政策已审批完成 (0/8)，返回方舟都市...")
                self.ctx.input.click_rel(0.045, 0.093, delay_after=1.4, label="【政策室】返回方舟都市")
                self._advance_to_next_enabled_phase()
                return True

            # 2. 审批完成后 NPC 总结界面（右上有好感度/獲得道具/倒數）-> 点击对话区推进
            if "好感度" in corpus and ("獲得道具" in corpus or "得道具" in corpus or "評估" in corpus or "评估" in corpus):
                logger.info("【方舟都市 -> 政策室】推进政策批复总结...")
                self.ctx.input.click_rel(0.73, 0.25, delay_after=1.2, label="【政策室】推进总结")
                return True

            # 3. 政策二选一 + 拖拽印章界面
            if "印章" in corpus or "完成批准" in corpus or any(k in corpus for k in ("减少", "減少", "政策點", "研究筆記")):
                # 简单启发式：统计左(x<0.74)与右(x>=0.74)出现“减少/減少”(排除“减少1天/2天”)的负向词条数，优先选无负面的一项
                left_neg = sum(1 for t in targets if t.center_rel[0] < 0.74 and ("減少" in t.text or "减少" in t.text) and "天" not in t.text)
                right_neg = sum(1 for t in targets if t.center_rel[0] >= 0.74 and ("減少" in t.text or "减少" in t.text) and "天" not in t.text)
                target_x = 0.610 if left_neg < right_neg else 0.860
                logger.info(f"【方舟都市 -> 政策室】拖拽印章批复{'左侧' if target_x < 0.74 else '右侧'}政策文件...")
                self.ctx.input.drag_rel(0.735, 0.770, target_x, 0.450, steps=20, duration=0.45, label="【政策室】拖拽印章批准")
                time.sleep(1.5)
                return True

            # 4. 政策室待批封面（黄色文件夹叠）-> 点开第一份政策
            if "提案政策" in corpus or "等待您的批准" in corpus or "/8" in corpus:
                logger.info("【方舟都市 -> 政策室】点开待审批政策文件...")
                self.ctx.input.click_rel(0.73, 0.50, delay_after=1.4, label="【政策室】打开提案")
                return True

        if self._is_ark_city_hub(corpus):
            logger.info("【方舟都市 -> 政策室】点击进入【政策室】...")
            self.ctx.input.click_rel(0.220, 0.850, delay_after=1.5, label="【方舟都市】政策室")
            return True

        self._navigate_to_ark_city(corpus)
        return True

    # ------------------------------------------------------------------
    # Phase 3: Admin District Outings (行政區域外出 3/3)
    # ------------------------------------------------------------------
    def _record_outing_pin_exhausted(self) -> None:
        if self._outing_last_pin is None:
            return
        lx, ly = self._outing_last_pin
        if not any(abs(lx - ex) < 0.05 and abs(ly - ey) < 0.05 for ex, ey in self._outing_exhausted_pins):
            self._outing_exhausted_pins.append((lx, ly))
        self._outing_last_pin = None

    def _step_outing(self, img, targets, texts, corpus) -> bool:
        # 1. 已清完 0/3 或已完成 3 次 / 本阶段保护超时
        if ("外出" in corpus and re.search(r"0\s*/\s*3", corpus)) or self._outing_completed_count >= 3 or self._phase_ticks >= 90:
            logger.info(
                f"【方舟都市 -> 外出】外出阶段结束 (已完成={self._outing_completed_count}, ticks={self._phase_ticks})，返回方舟都市..."
            )
            self.ctx.input.click_rel(0.045, 0.093, delay_after=1.4, label="【外出】返回方舟都市")
            self._advance_to_next_enabled_phase()
            return True

        # 2. 通行证二次确认 / 跳过故事确认 -> ENTER
        if any(k in corpus for k in ("將消耗", "将消耗", "要一起共度", "跳過這個故事", "跳过这个故事", "下次登入前", "確定要跳過", "碓定要跳過")):
            logger.info("【方舟都市 -> 外出】确认通行证/跳过剧情 (ENTER)...")
            self.ctx.input.send_key(win32con.VK_RETURN, delay_after=1.8, label="【外出】ENTER确认")
            return True

        # 3. 外出報告 / 好感度上升
        if "外出報告" in corpus or "好感度上升" in corpus:
            if not self._outing_done_cur:
                self._outing_completed_count += 1
            self._outing_done_cur = True
            self._record_outing_pin_exhausted()
            logger.info(f"【方舟都市 -> 外出】完成本次外出 ({self._outing_completed_count}/3)，关闭外出报告...")
            self.ctx.input.click_rel(0.50, 0.80, delay_after=1.5, label="【外出】关闭外出報告")
            return True

        # 4. 得道具弹窗
        if "得道具" in corpus and ("關閉視窗" in corpus or "關阴視窗" in corpus or "點擎" in corpus or "點擊" in corpus):
            self._outing_done_cur = True
            self._record_outing_pin_exhausted()
            self.ctx.input.click_rel(0.15, 0.50, delay_after=1.2, label="【外出】关闭奖励弹窗")
            return True

        # 5. 角色外出详情页
        if "外出" in corpus and ("一起消磨" in corpus or "送禮" in corpus):
            # 如果当前按钮灰掉或刚做完这名角色，将该坐标加入已访问黑名单并返回行政區域选下一名角色
            btn_crop = img[int(0.81 * img.shape[0]):int(0.89 * img.shape[0]), int(0.69 * img.shape[1]):int(0.97 * img.shape[1])]
            hsv_btn = cv2.cvtColor(btn_crop, cv2.COLOR_BGR2HSV) if btn_crop.size > 0 else None
            is_orange = hsv_btn is not None and np.count_nonzero(cv2.inRange(hsv_btn, np.array([8, 120, 140]), np.array([25, 255, 255]))) >= 1500
            if self._outing_done_cur or not is_orange:
                self._outing_done_cur = False
                self._record_outing_pin_exhausted()
                logger.info(
                    f"【方舟都市 -> 外出】当前角色今日已外出（已排除 {len(self._outing_exhausted_pins)} 个位置），返回【行政區域】选择下一位角色..."
                )
                self.ctx.input.click_rel(0.045, 0.093, delay_after=1.4, label="【外出】返回行政區域")
                return True
            logger.info("【方舟都市 -> 外出】点击【一起消磨時間】发起外出...")
            self.ctx.input.click_rel(0.820, 0.848, delay_after=1.3, label="【外出】一起消磨時間")
            return True

        # 5.5 方舟都市主页 -> 点击 行政區域（必须先于 "行政區域" in corpus 判定，否则主城地图上的 4 颗粉色爱心会被误点！）
        if self._is_ark_city_hub(corpus):
            logger.info("【方舟都市 -> 外出】进入【行政區域】...")
            self.ctx.input.click_rel(0.789, 0.460, delay_after=1.2, label="【方舟都市】行政區域")
            self._nav_wait_until = time.time() + 1.6
            return True

        # 6. 行政區域地图：查找粉色心形气泡（自动跳过已访问坐标）
        if "行政區域" in corpus:
            self._outing_done_cur = False
            pins = self._find_pink_outing_pins(img)
            avail = [
                p for p in pins
                if not any(abs(p[0] - ex) < 0.055 and abs(p[1] - ey) < 0.055 for ex, ey in self._outing_exhausted_pins)
            ]
            avail.sort(key=lambda p: (round(p[0], 2), round(p[1], 2)))
            if avail:
                self._outing_no_pin_rounds = 0
                px, py = avail[0]
                same_pin = (
                    self._outing_last_pin is not None
                    and abs(px - self._outing_last_pin[0]) < 0.03
                    and abs(py - self._outing_last_pin[1]) < 0.03
                )
                self._outing_pin_attempts = (self._outing_pin_attempts + 1) if same_pin else 1
                self._outing_last_pin = (px, py)
                if self._outing_pin_attempts >= 4:
                    logger.warning(f"【方舟都市 -> 外出】同一气泡连续 {self._outing_pin_attempts} 次未进入详情，跳过并切换下一位...")
                    self._record_outing_pin_exhausted()
                    self._outing_pin_attempts = 0
                    return True
                logger.info(
                    f"【方舟都市 -> 外出】发现 {len(pins)} 个粉色气泡 (未尝试 {len(avail)} 个)，点击 ({px:.3f}, {py:.3f})..."
                )
                self.ctx.input.click_rel(px, py, delay_after=1.5, label="【外出】点击粉色角色气泡")
                return True
            self._outing_no_pin_rounds += 1
            if self._outing_no_pin_rounds >= 2 or len(pins) > 0:
                logger.info("【方舟都市 -> 外出】行政區域已无未访问的可外出粉色气泡，结束外出阶段...")
                self.ctx.input.click_rel(0.045, 0.093, delay_after=1.2, label="【外出】返回方舟都市")
                self._advance_to_next_enabled_phase()
            return True

        # 6.5 防误入其他建筑界面（政策室/咖啡厅/治疗中心等）-> 立刻返回方舟都市
        if time.time() < getattr(self, "_nav_wait_until", 0.0):
            time.sleep(0.18)
            return True
        if any(k in corpus for k in ("政策室", "庭院咖啡", "治療中心", "研究設施", "星光食堂", "諾諾商店")) and "行政區域" not in corpus and "外出" not in corpus:
            logger.info("【方舟都市 -> 外出】检测到误入其他建筑界面，返回方舟都市...")
            self.ctx.input.click_rel(0.045, 0.093, delay_after=1.0, label="【外出】退出误入界面")
            self._nav_wait_until = time.time() + 1.2
            return True

        # 7. 剧情对白 / 选项（CTRL / SPACE / 选项框）
        if "CTRL" in corpus or "SPACE" in corpus or (not self._is_ark_city_hub(corpus) and not self._is_lobby(corpus)):
            opts = [t for t in targets if 0.30 <= t.center_rel[1] <= 0.65 and 0.30 <= t.center_rel[0] <= 0.70 and len(t.text) >= 3]
            if opts:
                logger.info(f"【方舟都市 -> 外出】选择对白选项: {opts[0].text}")
                self.ctx.input.click_target(opts[0], delay_after=1.2, label="【外出】对白选项")
                return True
            logger.info("【方舟都市 -> 外出】点击右上角【▷| 跳过】推进外出剧情...")
            self.ctx.input.click_rel(0.766, 0.100, delay_after=1.3, label="【外出】跳过剧情")
            return True

        self._navigate_to_ark_city(corpus)
        return True

    # ------------------------------------------------------------------
    # Phase 4: Simulation Stamina Clearing (模擬 -> 戰鬥訓練)
    # ------------------------------------------------------------------
    def _step_stamina(self, img, targets, texts, corpus, game_state=None, frame=None) -> bool:
        cat_key = str(self.daily_cfg.get("sim_category", "memory"))
        cat = SIM_CATEGORIES.get(cat_key, SIM_CATEGORIES["memory"])
        cost = int(cat.get("cost", 60))
        stage_name = str(self.daily_cfg.get("sim_stage", "")).strip()
        stages = cat.get("stages", [])
        stage_cfg = next((s for s in stages if s["name"] == stage_name), stages[0] if stages else None)

        # 0. 大厅待机/大厅优先判定，防止误识别为战斗观战
        if not corpus.strip():
            self.ctx.input.click_rel(0.50, 0.50, delay_after=0.8, label="【清体力】唤醒大厅UI")
            return True

        if self._is_lobby(corpus):
            self._in_sim_battle = False
            stam = self._parse_stamina(texts)
            if stam is not None and stam[0] < cost:
                logger.info(f"【清体力】大厅检测到体力 {stam[0]}/{stam[1]} < {cost}，直接跳过清体力阶段...")
                self._advance_to_next_enabled_phase()
                return True
            logger.info("【清体力】在大厅界面，优先按快捷键 3 进入【模擬】...")
            if not self.ctx.input.send_key(KEYS["3"], delay_after=1.2, label="【清体力】按3进入模擬"):
                self.ctx.input.click_rel(0.899, 0.368, delay_after=1.2, label="【清体力】点击模擬")
            self._nav_wait_until = time.time() + 1.5
            return True

        # 1. 战斗中（交由 BattleManager 执行 16:10 安全原生 AUTO + CTRL 2X）
        if any(w in corpus for w in ("結束這回合", "结束这回合", "可用的卡牌")):
            self._in_sim_battle = True
            self._battle_last_seen_ts = time.time()
            self.ctx.input.tap_action("confirm", delay_after=1.2, label="【清体力】确认结束回合")
            return True
        if any(w in corpus for w in ("點數不足", "点数不足", "自我意識點數")):
            self._in_sim_battle = True
            self._battle_last_seen_ts = time.time()
            self.ctx.input.tap_action("cancel", delay_after=0.8, label="【清体力】取消选牌(ESC)")
            return True

        if is_sim_battle(targets, corpus, game_state=game_state) and not is_sim_settlement(corpus):
            self._in_sim_battle = True
            self._battle_last_seen_ts = time.time()
            self._stamina_refill_dismiss_count = 0
            gs = game_state if game_state is not None else SimpleNamespace(
                raw_texts=texts, targets=targets, screen=ScreenState.BATTLE, frame=frame
            )
            self.battle_mgr.play_round(gs, raw_img=img)
            time.sleep(1.2)
            return True

        # 2. 战斗结算页（「重新開始」 / 「收集記憶碎片」 / 「獎勵」 + 確認）
        if is_sim_settlement(corpus):
            self._in_sim_battle = False
            self._stamina_refill_dismiss_count = 0
            stam = self._parse_stamina(texts)
            cur_stam = stam[0] if stam else 0
            max_stam = stam[1] if stam else 245
            if cur_stam < cost:
                logger.info(f"【清体力】自然体力已不足单次消耗 ({cur_stam} < {cost})，点击【確認】退出结算（严禁补体）...")
                self.ctx.input.click_rel(0.880, 0.875, delay_after=2.0, label="【清体力】確認退出")
                self._advance_to_next_enabled_phase()
                return True
            needed_for_same_eff = max(1, self._last_efficiency) * cost
            if cur_stam >= needed_for_same_eff and cur_stam != self._last_settle_stamina:
                self._last_settle_stamina = cur_stam
                self._stamina_runs += max(1, self._last_efficiency)
                self._in_sim_battle = True
                self._battle_last_seen_ts = time.time()
                logger.info(
                    f"【清体力】第 {self._stamina_runs} 把结束，剩余体力 {cur_stam}/{max_stam} >= {needed_for_same_eff} (x{self._last_efficiency})，点击【重新開始】继续..."
                )
                self.ctx.input.click_rel(0.660, 0.875, delay_after=2.2, label="【清体力】重新開始")
                return True
            logger.info(
                f"【清体力】剩余体力 {cur_stam}/{max_stam} 不足当前倍率 x{self._last_efficiency} ({needed_for_same_eff})，点击【確認】回备战界面下调倍率..."
            )
            self.ctx.input.click_rel(0.880, 0.875, delay_after=2.0, label="【清体力】確認回备战调倍率")
            return True

        # 3. 配队准备界面（配置隊伍 + 進入）
        if any(k in corpus for k in ("配置隊伍", "配置隧伍", "配置伍", "配置队伍")):
            if self._in_sim_battle and time.time() < getattr(self, "_nav_wait_until", 0.0):
                time.sleep(0.25)
                return True
            self._in_sim_battle = False
            if stage_cfg and not prep_stage_matches(targets, cat_key, stage_cfg):
                logger.warning(f"【清体力】当前备战关卡与设定【{stage_cfg['name']}】不符，点击返回重选...")
                self.ctx.input.click_rel(*TOP_BACK_POS, delay_after=1.4, label="【清体力】返回重选副本")
                return True
            stam = self._parse_stamina(texts)
            cur_stam = stam[0] if stam is not None else None
            action, eff_used = adjust_prep_efficiency_and_enter(
                self.ctx,
                targets,
                corpus,
                cur_stam,
                cost,
                stage_cfg["name"] if stage_cfg else "默认",
                log_prefix="【清体力】",
                allow_raise=(not getattr(self, "_eff_raise_tried", False)),
            )
            if action == "adjusted":
                self._eff_raise_tried = True
            elif action == "entered":
                self._eff_raise_tried = False
                self._last_efficiency = max(1, eff_used)
                self._in_sim_battle = True
                self._battle_last_seen_ts = time.time()
                self._stamina_refill_dismiss_count = 0
                # 点击【進入】后会先扣体力再切入战斗动画，3s 内禁止重读 SIM_PREP 误判体力不足切去 CLAIM
                self._nav_wait_until = time.time() + 3.0
            elif action == "insufficient":
                logger.info(f"【清体力】当前自然体力 {stam[0]}/{stam[1]} < {cost}，无需消耗也不补体，结束清体力阶段...")
                self.ctx.input.click_rel(*TOP_HOME_POS, delay_after=1.5, label="【清体力】返回大厅")
                self._advance_to_next_enabled_phase()
            return True

        # 4. 戰鬥訓練内部（左侧类别栏 + 右侧子副本，含下拉滚动）
        if any(k in corpus for k in ("内容介绍", "內容介紹", "記憶碎片", "潛力", "潜力", "成長", "成长")) and any(
            k in corpus for k in ("20", "30", "60")
        ):
            self._in_sim_battle = False
            select_sim_training_stage(self.ctx, targets, cat_key, cat, stage_cfg, log_prefix="【清体力】")
            self._nav_wait_until = time.time() + 1.4
            return True

        # 5. 模擬主页（戰鬥訓練 / 超空間的流域 / 哀嚎螺旋塔）
        if any(k in corpus for k in ("戰鬥訓練", "战斗训练", "超空間的流域", "哀嚎螺旋塔", "哀濠螺旋塔")):
            self._in_sim_battle = False
            logger.info("【清体力】进入模擬第 1 项【戰鬥訓練】...")
            self.ctx.input.click_rel(0.145, 0.550, delay_after=1.2, label="【模擬】戰鬥訓練")
            self._nav_wait_until = time.time() + 1.8
            return True

        # 5.5 跨页面切换加载保护（防止极速倍率下动画未播完就误按 ESC 回退）
        if time.time() < getattr(self, "_nav_wait_until", 0.0):
            time.sleep(0.18)
            return True

        # 6. 战斗演出/切波过渡保护：刚在战斗中时绝不按 ESC / 返回 / 主页
        if self._in_sim_battle and (time.time() - self._battle_last_seen_ts) < 25.0:
            logger.info("【清体力】模拟战动画/切波过渡中，等待战斗界面稳定（禁止中途返回主页）...")
            time.sleep(0.8)
            return True

        # 7. 退出非大厅界面回到大厅再进 模擬
        self._exit_to_lobby("【清体力】")
        return True

    # ------------------------------------------------------------------
    # Phase 5: Claim Daily Schedule (F3) & Battle Pass (F2)
    # ------------------------------------------------------------------
    def _step_claim(self, img, targets, texts, corpus) -> bool:
        if self._phase_ticks >= 30:
            logger.warning(f"【日常领奖】CLAIM 阶段已超过 {self._phase_ticks} 轮，保护性结束日常流程...")
            self._advance_to_next_enabled_phase()
            return True

        if "得道具" in corpus and ("關閉視窗" in corpus or "關阴視窗" in corpus or "點擎" in corpus or "點擊" in corpus):
            self.ctx.input.click_rel(0.15, 0.50, delay_after=1.0, label="【领奖】关闭道具弹窗")
            return True

        # F3 當日行程界面
        if any(k in corpus for k in ("當日行程", "当日行程", "日程進度", "日程进度")):
            if not self._claim_f3_done:
                self._claim_f3_done = True
                logger.info("【日常领奖 -> F3 當日行程】点击【全部領取】...")
                claim_btn = next((t for t in targets if "全部領取" in t.text or "全部领取" in t.text), None)
                if claim_btn is not None:
                    self.ctx.input.click_target(claim_btn, delay_after=1.4, label="【F3】全部領取")
                else:
                    self.ctx.input.click_rel(0.190, 0.805, delay_after=1.4, label="【F3】全部領取")
                return True
            self.ctx.input.send_key(win32con.VK_ESCAPE, delay_after=1.1, label="【F3】关闭當日行程")
            return True

        # F2 阿爾基亞補給（通行證）界面
        if any(k in corpus for k in ("阿爾基亞", "阿尔基亚", "解鎖額外資料", "解锁额外资料")):
            if not self._claim_f2_done:
                self._claim_f2_done = True
                logger.info("【日常领奖 -> F2 通行證】点击【全部領取】...")
                claim_btn = next((t for t in targets if "全部領取" in t.text or "全部领取" in t.text), None)
                if claim_btn is not None:
                    self.ctx.input.click_target(claim_btn, delay_after=1.4, label="【F2】全部領取")
                else:
                    self.ctx.input.click_rel(0.634, 0.880, delay_after=1.4, label="【F2】全部領取")
                return True
            self.ctx.input.send_key(win32con.VK_ESCAPE, delay_after=1.1, label="【F2】关闭通行證")
            self._advance_to_next_enabled_phase()
            return True

        # 在大厅依序打开 F3 -> F2
        if self._is_lobby(corpus):
            if not self._claim_f3_done:
                logger.info("【日常领奖】在大厅按 F3 打开【當日行程】...")
                if not self.ctx.input.send_key(KEYS["F3"], delay_after=1.5, label="【大厅】按F3打开當日行程"):
                    self.ctx.input.click_rel(0.898, 0.095, delay_after=1.5, label="【大厅】打开F3當日行程")
                return True
            if not self._claim_f2_done:
                logger.info("【日常领奖】在大厅按 F2 打开【阿爾基亞補給通行證】...")
                if not self.ctx.input.send_key(KEYS["F2"], delay_after=1.5, label="【大厅】按F2打开通行證"):
                    self.ctx.input.click_rel(0.838, 0.095, delay_after=1.5, label="【大厅】打开F2通行證")
                return True
            self._advance_to_next_enabled_phase()
            return True

        if not corpus.strip():
            self.ctx.input.click_rel(0.50, 0.50, delay_after=0.8)
            return True

        # 退出其它子界面回到大厅（若意外切进了刚开打的模拟战，先托管打完，绝不按 ESC 开队伍详情）
        if is_sim_battle(targets, corpus) and not is_sim_settlement(corpus):
            self.battle_mgr.play_round(SimpleNamespace(raw_texts=texts, targets=targets, screen=ScreenState.BATTLE, frame=None), raw_img=img)
            time.sleep(0.6)
            return True
        if any(k in corpus for k in ("收集記憶碎片", "重新開始", "重新开始")):
            self.ctx.input.click_rel(0.880, 0.875, delay_after=1.8, label="【领奖】退出结算")
        else:
            self._exit_to_lobby("【日常领奖】")
        return True
