"""
Phase 8: Centralized TargetManager
Unifies card and equipment target matching, acquisition tracking, and completion checks.
"""

from typing import List, Dict, Set, Optional, Tuple, Any
import logging

logger = logging.getLogger("TargetManager")

# 阵容构筑预设（供 SettingsInterface / NodeDecisionEngine / BattleManager 共用）
BUILD_PRESETS: Dict[str, Dict[str, Any]] = {
    "auto": {
        "label": "智能自動識別配隊（推薦 · 自動讀入當前陣容並合成畢業裝）",
        "team": ["羅斯薇瑟", "達莉亞", "米卡"],
    },
    "custom": {
        "label": "自定義配隊（按下方自選 3 位隊員自動合成畢業裝）",
        "team": ["羅斯薇瑟", "達莉亞", "米卡"],
    },
    "rossweisse_dahlia_mika": {
        "label": "羅斯薇瑟 · 達莉亞 · 米卡（雪上正義雙C+回AP）",
        "team": ["羅斯薇瑟", "達莉亞", "米卡"],
    },
    "rossweisse_flash": {
        "label": "羅斯薇瑟 · 明滅劍隊 (明滅劍/米卡/奧爾萊亞)",
        "team": ["羅斯薇瑟", "米卡", "奧爾萊亞"],
        "epiphany_keywords": {
            "水之根源": 55, "水之根": 50,
            "明滅劍": 45, "明灭剑": 45,
            "閃擊": 40, "閃撃": 40, "闪击": 40,
            "劍之共鳴": 40, "剑之共鸣": 40,
            "獲得1AP": 45, "獲得 1 AP": 45, "行動點數": 38, "行动点数": 38,
            "費用減少": 38, "费用减少": 38, "費用減": 32, "0費": 35, "0费": 35,
            "劍穗": 35, "剑穗": 35, "光之劍路": 35, "光之剑路": 35,
            "循環之刃": 35, "循环之刃": 35, "凱爾肯": 30, "凯尔肯": 30,
            "保留": 32, "水波": 30, "泛濫": 28, "泛滥": 28, "丟棄": 28, "丢弃": 28,
            "成長促進": 25, "創造物": 25, "神聖香爐": 22, "海浪的庇佑": 22,
            "漩渦": 20, "漩涡": 20, "作戰分析": 20, "作战分析": 20,
            "脆弱": 22, "士氣": 20, "暴擊": 22, "爆擊": 22, "抽取": 22, "抽牌": 22,
            "治癒": 16, "護盾": 15,
        },
        "equipment_keywords": {
            "章魚": 65, "章鱼": 65, "混沌觸手": 60, "混沌触手": 60,
            "最終指令聲": 65, "最终指令声": 65, "妖精王": 60,
            "RFS-17": 58, "符文圖樣之錘": 55, "符文图样之锤": 55,
            "迷霧水晶球": 55, "翠綠之夜": 55, "翠綠的枷鎖": 55, "懷抱野火": 55,
            "光輝殘片": 48, "光辉残片": 48, "凝結的光輝": 50,
            "王冠": 45, "超負荷": 45, "超负荷": 45,
            "極光劍": 42, "非典型方塊": 40, "量子收集器": 40, "貪食燕尾服": 40,
            "結束攻擊": 38, "结束攻击": 38, "結束": 25,
            "行動點數": 38, "AP": 32, "暴擊率": 35, "暴擊傷害": 35, "0費": 32,
            "攻擊力": 22, "傷害量": 22, "抽取": 22, "抽牌": 22, "士氣": 20,
            "護盾": 16, "治癒": 16,
        },
        "support_equip_keywords": [
            "最終指令聲", "最终指令声", "混沌觸手", "混沌触手", "章魚刀",
            "治癒", "治愈", "護盾", "护盾", "回復", "回复", "防禦力", "生命值",
            "獲得AP", "獲得 AP", "水波",
        ],
        "dps_equip_keywords": [
            "章魚槍", "RFS-17", "符文圖樣之錘", "光輝殘片", "凝結的光輝",
            "迷霧水晶球", "極光劍", "王冠", "超負荷", "結束攻擊",
            "暴擊率", "暴擊傷害", "爆擊", "攻擊力",
        ],
    },
    "general_balanced": {
        "label": "通用萬金油 (回AP/抽牌/減費/暴擊)",
        "team": [],
        "epiphany_keywords": {
            "獲得1AP": 40, "行動點數": 35, "費用減少": 35, "0費": 30,
            "抽取": 25, "抽牌": 25, "保留": 20, "脆弱": 20, "士氣": 20,
            "暴擊": 20, "爆擊": 20, "傷害量": 15, "護盾": 15, "治癒": 15,
        },
        "equipment_keywords": {
            "章魚": 65, "最終指令聲": 60, "妖精王": 60, "RFS-17": 50,
            "迷霧水晶球": 50, "翠綠": 50, "懷抱野火": 50,
            "行動點數": 35, "AP": 30, "暴擊": 30, "抽牌": 25, "攻擊力": 20,
            "護盾": 15, "治癒": 15,
        },
        "support_equip_keywords": [
            "最終指令聲", "治癒", "護盾", "回復", "防禦力", "生命值",
        ],
        "dps_equip_keywords": [
            "章魚槍", "RFS-17", "暴擊", "攻擊力",
        ],
    },
}


def resolve_build_preferences(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge selected BUILD_PRESETS entry (or live auto-detected/custom 41-combatant squad) with config overrides."""
    from .roster_db import LIVE_ROSTER_DETECTOR, synthesize_team_preferences

    bp = (config or {}).get("build_preferences", {}) or {}
    preset_key = str(bp.get("preset", "auto"))

    if preset_key in ("auto", "custom", "rossweisse_dahlia_mika"):
        if preset_key == "auto":
            live_team = LIVE_ROSTER_DETECTOR.get_team_names()
            team_src = live_team if live_team else (bp.get("team") or ["羅斯薇瑟", "達莉亞", "米卡"])
        elif preset_key == "custom":
            team_src = bp.get("team") or ["羅斯薇瑟", "達莉亞", "米卡"]
        else:
            team_src = ["羅斯薇瑟", "達莉亞", "米卡"]
        synth = synthesize_team_preferences(list(team_src))
        merged = {
            "enabled": bool(bp.get("enabled", True)),
            "preset": preset_key,
            "team": synth["team"],
            "roles": synth["roles"],
            "epiphany_keywords": dict(synth["epiphany_keywords"]),
            "equipment_keywords": dict(synth["equipment_keywords"]),
            "support_equip_keywords": list(synth["support_equip_keywords"]),
            "dps_equip_keywords": list(synth["dps_equip_keywords"]),
        }
        return merged

    base = dict(BUILD_PRESETS.get(preset_key, BUILD_PRESETS["rossweisse_flash"]))
    merged = {
        "enabled": bool(bp.get("enabled", True)),
        "preset": preset_key,
        "team": bp.get("team") or base.get("team", []),
        "epiphany_keywords": dict(base.get("epiphany_keywords", {})),
        "equipment_keywords": dict(base.get("equipment_keywords", {})),
        "support_equip_keywords": list(base.get("support_equip_keywords", [])),
        "dps_equip_keywords": list(base.get("dps_equip_keywords", [])),
    }
    if isinstance(bp.get("epiphany_keywords"), dict) and bp["epiphany_keywords"]:
        merged["epiphany_keywords"].update(bp["epiphany_keywords"])
    if isinstance(bp.get("equipment_keywords"), dict) and bp["equipment_keywords"]:
        merged["equipment_keywords"].update(bp["equipment_keywords"])
    return merged

class TargetManager:
    def __init__(self, target_cards: Optional[List[str]] = None, target_equipments: Optional[List[str]] = None):
        self.target_cards: Set[str] = set(target_cards or [])
        self.target_equipments: Set[str] = set(target_equipments or [])
        
        # Track acquired items
        self.acquired_cards: Set[str] = set()
        self.acquired_equipments: Set[str] = set()

    def is_card_target(self, card_name: str) -> bool:
        return any(t in card_name for t in self.target_cards)

    def is_equipment_target(self, equip_name: str) -> bool:
        return any(t in equip_name for t in self.target_equipments)

    def check_matches(self, detected_texts: List[str]) -> Tuple[List[str], List[str]]:
        """Find matching cards and equipments from detected texts."""
        matched_cards = []
        matched_equips = []
        for text in detected_texts:
            for c in self.target_cards:
                if c in text and c not in matched_cards:
                    matched_cards.append(c)
            for e in self.target_equipments:
                if e in text and e not in matched_equips:
                    matched_equips.append(e)
        return matched_cards, matched_equips

    def mark_acquired(self, item_name: str, item_type: str = "auto"):
        if item_type in ("card", "auto") and self.is_card_target(item_name):
            for t in self.target_cards:
                if t in item_name:
                    self.acquired_cards.add(t)
                    logger.info(f"Acquired target card: [{t}]")

        if item_type in ("equipment", "auto") and self.is_equipment_target(item_name):
            for t in self.target_equipments:
                if t in item_name:
                    self.acquired_equipments.add(t)
                    logger.info(f"Acquired target equipment: [{t}]")

    def is_complete(self) -> bool:
        """Returns True if all configured target cards and equipments are acquired."""
        cards_ok = self.acquired_cards.issuperset(self.target_cards)
        equips_ok = self.acquired_equipments.issuperset(self.target_equipments)
        return cards_ok and equips_ok

    def missing_targets(self) -> Dict[str, List[str]]:
        return {
            "cards": list(self.target_cards - self.acquired_cards),
            "equipments": list(self.target_equipments - self.acquired_equipments)
        }

    @staticmethod
    def score_text_keywords(text: str, weights: Dict[str, int]) -> Tuple[int, List[str]]:
        if not text or not weights:
            return 0, []
        total = 0
        hits: List[str] = []
        for kw, w in weights.items():
            if kw and kw in text:
                total += int(w)
                hits.append(f"{kw}({w:+d})")
        return total, hits

    @classmethod
    def pick_best_column(
        cls,
        targets,
        columns: List[Tuple[float, float]],
        weights: Dict[str, int],
        y_range: Tuple[float, float] = (0.15, 0.85),
    ) -> Tuple[Optional[int], int, List[str]]:
        """
        Partition OCR targets into x-columns and return (best_col_idx, best_score, hits).
        Returns (None, 0, []) if no column has a strictly positive match.
        """
        if not targets or not weights or not columns:
            return None, 0, []
        col_texts: List[List[str]] = [[] for _ in columns]
        for t in targets:
            rx, ry = getattr(t, "center_rel", (0.0, 0.0))
            if not (y_range[0] <= ry <= y_range[1]):
                continue
            txt = (getattr(t, "text", "") or "").strip()
            if not txt:
                continue
            for idx, (x1, x2) in enumerate(columns):
                if x1 <= rx <= x2:
                    col_texts[idx].append(txt)
                    break

        best_idx: Optional[int] = None
        best_score = 0
        best_hits: List[str] = []
        for idx, parts in enumerate(col_texts):
            score, hits = cls.score_text_keywords(" ".join(parts), weights)
            if score > best_score:
                best_score = score
                best_idx = idx
                best_hits = hits
        return best_idx, best_score, best_hits
