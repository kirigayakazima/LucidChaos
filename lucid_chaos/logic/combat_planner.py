"""
Ultra-fast Tactical Hand Sequence Optimizer (<1ms CPU per turn).

Models the Rossweisse (羅斯薇瑟) + Mika (米卡) + Orlea (奧爾萊亞) combo engine
without adding any extra OCR or vision latency:
  1. Tier 0 (260): Mika AP / Water Wave & 0-cost Draw engines
     (水之根源 -> +1 AP & heal, 泛濫 -> permanent Water Wave/turn, 作戰分析 -> 0-cost Wave)
  2. Tier 1 (225, when HP < 60%): Emergency Heal / Shield (海浪的庇佑 / 治癒 / 護盾)
  3. Tier 2 (185): Setup Buffs / Marks / Sword-Tassel stacks
     (循環之刃 / 凱爾肯的使徒 / 劍之共鳴 / 成長促進 / 神聖香爐 / 脆弱 / 士氣)
  4. Tier 3 (155): Hand-clearing & Discard enablers to merge 明滅劍 (光之劍路 / 丟棄)
  5. Tier 4 (135): Finishers & AOE (明滅劍 / 漩渦 / standard ATTACK cards)
  6. Tier 5 (75, when HP >= 60%): Retain / overflow heals (海浪的庇佑)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


# Keyword rules: (priority_when_healthy, priority_when_low_hp, tag, allow_even_if_enhance, keywords)
TACTICAL_CARD_RULES: Tuple[Tuple[int, int, str, bool, Tuple[str, ...]], ...] = (
    # Tier 0: Mika AP & Water Wave engines (always play first to unlock high-cost combos!)
    (265, 265, "MIKA_AP_ENGINE", True, ("水之根源", "水之根", "根源")),
    (255, 255, "MIKA_WAVE_BUFF", True, ("泛濫", "泛滥", "作戰分析", "作战分析")),
    (245, 245, "AP_OR_DRAW", True, ("獲得1AP", "获得1AP", "行動點數", "行动点数", "抽牌", "抽取")),

    # Tier 1 / 5: Mika Retain Heal & Defensive cards (boosted above DPS when HP < 60%)
    (75, 230, "MIKA_HEAL_RETAIN", True, ("海浪的庇佑", "海浪", "庇佑")),
    (80, 220, "HEAL_SHIELD", False, ("治癒", "治愈", "回復", "回复", "護盾", "护盾", "防護", "防护")),

    # Tier 2: Rossweisse & Orlea setup (Brand / Sword Tassel / Buffs / Vulnerable)
    (195, 190, "ROSS_BRAND", True, ("循環之刃", "循环之刃", "凱爾肯", "凯尔肯")),
    (190, 185, "ROSS_TASSEL", True, ("劍之共鳴", "剑之共鸣", "劍穗", "剑穗")),
    (180, 175, "ORLEA_BUFF", True, ("成長促進", "成长促进", "神聖香爐", "神圣香炉", "創造物", "创造物", "脆弱", "士氣", "士气")),

    # Tier 3: Hand-clearing / Discard enablers to make 片鱗：明 & 片鱗：暗 adjacent -> 明滅劍!
    (160, 155, "ROSS_CLEAR_HAND", False, ("光之劍路", "光之剑路", "丟棄", "丢弃")),

    # Tier 4: Nuclear finishers & Mika high-cost AOE+Heal (played after AP/buffs are up)
    (150, 150, "ROSS_FINISHER", False, ("明滅劍", "明灭剑", "閃擊", "闪击")),
    (140, 165, "MIKA_VORTEX", False, ("漩渦", "漩涡", "水波")),
)


def parse_team_hp_ratio(targets: Optional[List[Any]]) -> Optional[float]:
    """Extract team HP ratio from top-left HUD OCR (e.g. '1019/2085' -> 0.489)."""
    for t in (targets or []):
        rx, ry = getattr(t, "center_rel", (0.5, 0.5))
        if rx > 0.40 or ry > 0.14:
            continue
        txt = (getattr(t, "text", "") or "").replace(" ", "")
        m = re.search(r"(\d{3,5})/(\d{3,5})", txt)
        if m:
            cur, mx = int(m.group(1)), int(m.group(2))
            if mx > 0 and cur <= mx * 1.1:
                return max(0.0, min(1.0, cur / float(mx)))
    return None


def optimize_hand_order(
    card_positions: List[Dict[str, Any]],
    hand_ocr: Optional[List[Any]],
    img_width: int,
    hp_ratio: Optional[float] = None,
    allow_enhance: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Assign tactical combo priorities to hand cards in <1ms.
    Returns (updated_card_positions, human_readable_notes).
    """
    low_hp = hp_ratio is not None and hp_ratio < 0.60
    notes: List[str] = []

    if not card_positions:
        return card_positions, notes

    # Collect all OCR text fragments near each card's x-slot
    slot_texts: Dict[int, List[str]] = {c["index"]: [] for c in card_positions}
    if hand_ocr and img_width > 0:
        x_offset = int(0.18 * img_width)
        for t in hand_ocr:
            txt = (getattr(t, "text", "") or "").strip()
            if not txt:
                continue
            cx_abs = (x_offset + t.center[0]) / float(img_width)
            closest = min(card_positions, key=lambda c: abs(c["rx"] - cx_abs))
            slot_texts[closest["index"]].append(txt)

    # Check if both left & right edge cards are 片鱗 (明/暗) -> boost middle non-片鱗 cards slightly
    # so clearing the middle merges 明滅劍!
    has_split_blade = any(
        any(k in " ".join(txts) for k in ("片鱗", "片鳞", "明滅", "明灭"))
        for txts in slot_texts.values()
    )

    for c in card_positions:
        idx = c["index"]
        joined = " ".join(slot_texts.get(idx, []))
        if joined and not c.get("title"):
            c["title"] = joined[:14]

        best_prio = c.get("priority", 50)
        best_tag = ""
        force_playable = False

        for p_ok, p_low, tag, allow_enh, kws in TACTICAL_CARD_RULES:
            if any(k in joined for k in kws):
                p = p_low if low_hp else p_ok
                if p > best_prio or not best_tag:
                    best_prio = p
                    best_tag = tag
                    if allow_enh:
                        force_playable = True

        # 0-cost badge template match stays top tier (slightly below Mika 水之根源 unless it IS 水之根源)
        if c.get("cost") == 0 and best_prio < 240:
            best_prio = 240
            best_tag = best_tag or "ZERO_COST"

        # If 片鱗 is in hand, clearing middle cards (index 2..N-1) merges 明滅劍 faster
        if has_split_blade and 1 < idx < len(card_positions) and not best_tag:
            if c.get("type") in ("ATTACK", "SKILL"):
                best_prio += 15
                best_tag = "CLEAR_FOR_MERGE"

        c["priority"] = best_prio
        if force_playable and c.get("type") == "ENHANCE":
            c["type"] = "SKILL"  # Unlock core combo enhance cards like Mika's 泛濫 / Rossweisse's 循環之刃
        if best_tag:
            c["tactical_tag"] = best_tag
            notes.append(f"#{idx}:{best_tag}({best_prio})")

    return card_positions, notes
