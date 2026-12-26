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
    (85, 225, "DAHLIA_SHIELD", False, ("花瓣護盾", "花瓣护盾")),
    (80, 220, "HEAL_SHIELD", False, ("治癒", "治愈", "回復", "回复", "護盾", "护盾", "防護", "防护")),

    # Tier 2: Rossweisse, Dahlia & Orlea setup (Buffs / Cohesion / Brand / Sword Tassel)
    (215, 210, "DAHLIA_ENHANCE", True, ("花期將至", "花期将至", "綻放蓄勢", "绽放蓄势", "錠放蓄勢")),
    (195, 190, "ROSS_BRAND", True, ("循環之刃", "循环之刃", "凱爾肯", "凯尔肯")),
    (190, 185, "ROSS_TASSEL", True, ("劍之共鳴", "剑之共鸣", "劍穗", "剑穗")),
    (185, 180, "DAHLIA_COHESION", True, ("花信", "凝聚", "綻放能量", "绽放能量")),
    (180, 175, "ORLEA_BUFF", True, ("成長促進", "成长促进", "神聖香爐", "神圣香炉", "創造物", "创造物", "脆弱", "士氣", "士气")),

    # Tier 3: Hand-clearing / Discard enablers to make 片鱗：明 & 片鱗：暗 adjacent -> 明滅劍!
    (160, 155, "ROSS_CLEAR_HAND", False, ("光之劍路", "光之剑路", "丟棄", "丢弃")),

    # Tier 4: Dahlia Booster strictly right before 明滅劍 (avoid junk ATTACK / 爆破花束 eating the 60%+weakness buff)
    (154, 152, "DAHLIA_BOOSTER", True, ("盛放推進器", "盛放推进器")),
    (150, 150, "ROSS_FINISHER", False, ("明滅劍", "明灭剑", "閃擊", "闪击")),
    (145, 145, "DAHLIA_BURST", False, ("爆裂花束", "爆破花束", "綻放射擊", "绽放射击")),
    (140, 165, "MIKA_VORTEX", False, ("漩渦", "漩涡", "水波")),
)


BOSS_MECHANIC_HINTS: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    ("瓦爾特勞特", ("瓦爾特", "瓦尔特", "勞特", "劳特", "特劳"),
     "注意交替出牌，优先打出机制高耗牌叠「保護罩」扛大招"),
    ("審判的使者", ("審判的使者", "审判的使者", "判的使者"),
     "先叠凝聚/破韧，趁破韧与脆弱窗口集中倾泻明滅劍斩杀"),
    ("被壓迫的僕人", ("被壓迫的僕人", "被压迫的仆人", "僕人"),
     "优先清理小怪/削弱韧性，留护盾防转阶段重击"),
    ("塞拉菲翁", ("塞拉菲翁", "賽拉菲翁", "維亞迪烏斯", "维亚迪乌斯"),
     "高频干扰/叠层高压：先解减益与补盾，破韧后再交核心爆发"),
)

_ROLE_LABELS: Dict[str, Tuple[str, str]] = {
    "MIKA_AP_ENGINE": ("回AP", "#00E676"),
    "MIKA_WAVE_BUFF": ("水波Buff", "#00E676"),
    "AP_OR_DRAW": ("回AP/抽牌", "#00E676"),
    "ZERO_COST": ("0费先打", "#FFD740"),
    "DAHLIA_ENHANCE": ("正義Buff", "#00E676"),
    "DAHLIA_BOOSTER": ("增伤留核爆", "#00E676"),
    "DAHLIA_COHESION": ("叠凝聚", "#69F0AE"),
    "ROSS_BRAND": ("烙印/Buff", "#69F0AE"),
    "ROSS_TASSEL": ("叠劍穗", "#69F0AE"),
    "ORLEA_BUFF": ("增伤/弱点", "#69F0AE"),
    "MIKA_HEAL_RETAIN": ("保命回血", "#40C4FF"),
    "DAHLIA_SHIELD": ("花瓣護盾", "#40C4FF"),
    "HEAL_SHIELD": ("护盾/治疗", "#40C4FF"),
    "ROSS_CLEAR_HAND": ("清夹牌", "#FFD740"),
    "CLEAR_FOR_MERGE": ("腾位合体", "#FFD740"),
    "SPLIT_MATERIAL": ("合体素材(留)", "#B0BEC5"),
    "DAHLIA_BURST": ("凝聚爆发", "#FFAB40"),
    "ROSS_FINISHER": ("合体核爆", "#FF6E40"),
    "MIKA_VORTEX": ("群攻/压血", "#FFAB40"),
}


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

    # 2026/12/19 P0（combat-audit 实锤）：
    #   片鱗：明 / 片鱗：暗 是合成「明滅劍」的素材，不是普通攻击牌；
    #   原逻辑把任何含 片鱗/明滅 的文本都当 has_split_blade，即使明滅劍已在手也加分，
    #   且 片鱗 被归为普通 ATTACK 优先打出 → 素材被提前打掉，永远合不出明滅劍。
    # 现在：仅当手里有 片鱗 且**没有** 明滅劍 时才算"待合体"，并把素材标 hold 保留。
    has_mingmie = any(
        any(k in " ".join(txts) for k in ("明滅劍", "明灭剑"))
        for txts in slot_texts.values()
    )
    has_split_blade = (not has_mingmie) and any(
        any(k in " ".join(txts) for k in ("片鱗", "片鳞"))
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

        # 片鱗合体素材：无明滅劍在手时不单独打出（保留等合体），优先级压到最低。
        # 明滅劍已在手 → 素材不再需要保留（可正常参与出牌/清位）。
        if has_split_blade and not best_tag and any(k in joined for k in ("片鱗", "片鳞")):
            best_prio = 40
            best_tag = "SPLIT_MATERIAL"
            c["hold"] = True

        # If 片鱗 is in hand, clearing middle cards (index 2..N-1) merges 明滅劍 faster
        if has_split_blade and 1 < idx < len(card_positions) and not best_tag:
            if c.get("type") in ("ATTACK", "SKILL"):
                best_prio += 15
                best_tag = "CLEAR_FOR_MERGE"

        # 2026/12/26：盛放推進器增伤窗口保护——无明滅劍但有片鱗待合体时，把推進器稍微压后，
        # 让中间清夹牌先腾位；明滅劍已在手时，推進器(154)紧贴明滅劍(150)前打出，不被普通攻击吃掉。
        if best_tag == "DAHLIA_BOOSTER" and has_split_blade and not has_mingmie:
            best_prio = 138

        c["priority"] = best_prio
        if force_playable and c.get("type") == "ENHANCE":
            c["type"] = "SKILL"  # Unlock core combo enhance cards like Mika's 泛濫 / Rossweisse's 循環之刃
        if best_tag:
            c["tactical_tag"] = best_tag
            notes.append(f"#{idx}:{best_tag}({best_prio})")

    return card_positions, notes


def detect_boss_mechanic_advice(
    text_corpus: str, hp_ratio: Optional[float] = None
) -> Tuple[Optional[str], List[str]]:
    """Identify Boss name and tactical mechanism tips from OCR corpus + HP ratio."""
    boss_name: Optional[str] = None
    tips: List[str] = []
    corpus = text_corpus or ""
    for name, kws, hint in BOSS_MECHANIC_HINTS:
        if any(k in corpus for k in kws):
            boss_name = name
            tips.append(hint)
            break
    if boss_name is None:
        tips.append("优先回AP与叠凝聚/剑穗，破韧/脆弱窗口再合体明滅劍斩杀")
    if hp_ratio is not None and hp_ratio < 0.60:
        tips.append(f"血线偏低({int(hp_ratio * 100)}%)：先打海浪的庇佑/花瓣護盾保命")
    return boss_name, tips


def format_advisor_plan(
    ordered_cards: List[Dict[str, Any]],
    hp_ratio: Optional[float],
    boss_name: Optional[str],
    boss_tips: List[str],
    hand_known: bool,
    native_auto_active: bool = False,
) -> Dict[str, Any]:
    """Format ranked hand cards into a concise overlay & console advisor payload."""
    hp_pct = f"{int(round(hp_ratio * 100))}%" if hp_ratio is not None else "未知"
    boss_label = boss_name or "首领战"
    title = f"参谋长模式｜{boss_label}｜HP {hp_pct}"

    summary_lines: List[str] = []
    if native_auto_active:
        summary_lines.append("⚠ 原生AUTO亮起中：建议按 R 关掉原生AI，避免乱打核心牌")
    for tip in (boss_tips or [])[:2]:
        summary_lines.append(f"机制：{tip}")

    card_markers: List[Dict[str, Any]] = []
    steps_txt: List[str] = []
    for order, c in enumerate(ordered_cards[:6], start=1):
        tag = c.get("tactical_tag", "") or ""
        role_txt, color = _ROLE_LABELS.get(
            tag,
            ("0费先打", "#FFD740") if c.get("cost") == 0 else (
                ("强化Buff", "#69F0AE") if c.get("type") == "ENHANCE" else (
                    ("攻击", "#FFAB40") if c.get("type") == "ATTACK" else ("技能", "#B0BEC5")
                )
            ),
        )
        raw_title = (c.get("title") or "").strip().replace("\n", "")
        short_name = raw_title[:6] if raw_title else role_txt
        steps_txt.append(f"{order}.[{c['index']}号]{short_name}({role_txt})")
        card_markers.append({
            "rank": order,
            "hand_index": int(c["index"]),
            "rx": float(c.get("rx", 0.5)),
            "ry": 0.78,
            "label": f"{order}:{short_name}",
            "role": role_txt,
            "color": color,
        })

    if steps_txt:
        summary_lines.append("推荐：" + " -> ".join(steps_txt[:4]))
        if len(steps_txt) > 4:
            summary_lines.append("后续：" + " -> ".join(steps_txt[4:]))
    elif not hand_known:
        summary_lines.append("等待手牌发牌就绪...")

    sig = "|".join([boss_label, hp_pct, str(native_auto_active)] + [m["label"] for m in card_markers])
    return {
        "title": title,
        "summary_lines": summary_lines,
        "card_markers": card_markers,
        "signature": sig,
    }
