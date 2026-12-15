"""
Global Combatant Roster & Dynamic BIS Build Synthesizer for Chaos Zero Nightmare (卡厄思夢境).

Covers all 41 global/TW Combatants with:
  - Traditional/Simplified Chinese & English aliases
  - Combat role (`dps`, `sub_dps`, `support`, `tank`)
  - Signature card keywords (for both Epiphany scoring AND automatic in-run team detection)
  - Role- & archetype-calibrated Graduation (BIS) equipment weights

Supports:
  1. Auto-detection of the active 3-hero squad from Team Config or in-run OCR texts.
  2. Custom 3-hero selection from the GUI Settings page.
  3. Zero-latency (<0.1ms) dynamic merging of epiphany & graduation equipment preferences.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("RosterDB")

# ---------------------------------------------------------------------------
# Universal Graduation (BIS) Equipment & Card Baselines by Role
# ---------------------------------------------------------------------------
UNIVERSAL_BIS_EQUIP: Dict[str, int] = {
    "章魚": 65, "章鱼": 65,
    "最終指令聲": 65, "最终指令声": 65,
    "妖精王": 60,
    "RFS-17": 58,
    "符文圖樣之錘": 55, "符文图样之锤": 55,
    "迷霧水晶球": 55, "迷雾水晶球": 55,
    "翠綠之夜": 55, "翠綠的枷鎖": 55, "懷抱野火": 55,
    "凝結的光輝": 52, "光輝殘片": 48, "光辉残片": 48,
    "王冠": 46, "超負荷": 46, "超负荷": 46,
    "極光劍": 44, "非典型方塊": 42, "量子收集器": 42, "貪食燕尾服": 40,
    "行動點數": 38, "AP": 32, "抽取": 24, "抽牌": 24,
}

ROLE_EQUIP_WEIGHTS: Dict[str, Dict[str, int]] = {
    "dps": {
        "暴擊率": 36, "暴擊傷害": 36, "爆擊": 32, "結束攻擊": 38, "结束攻击": 38,
        "攻擊力": 26, "傷害量": 26, "0費": 32, "追加攻擊": 30, "額外攻擊": 30,
    },
    "sub_dps": {
        "暴擊率": 32, "暴擊傷害": 32, "追加攻擊": 34, "額外攻擊": 34,
        "脆弱": 26, "士氣": 24, "傷害量": 24, "攻擊力": 22, "抽牌": 24,
    },
    "support": {
        "獲得AP": 42, "獲得 AP": 42, "行動點數": 40, "抽牌": 30, "抽取": 30,
        "治癒": 26, "治愈": 26, "護盾": 24, "护盾": 24, "防禦力": 18, "生命值": 18,
    },
    "tank": {
        "護盾": 38, "护盾": 38, "防禦力": 32, "生命值": 28, "減傷": 28, "反擊": 26,
    },
}

ROLE_EPIPHANY_BASE: Dict[str, Dict[str, int]] = {
    "dps": {
        "獲得1AP": 42, "獲得 1 AP": 42, "行動點數": 36, "費用減少": 38, "费用减少": 38,
        "0費": 35, "0费": 35, "暴擊": 26, "爆擊": 26, "脆弱": 24, "士氣": 22, "抽取": 22,
    },
    "sub_dps": {
        "獲得1AP": 40, "費用減少": 36, "0費": 32, "保留": 28, "追加": 28,
        "脆弱": 26, "士氣": 24, "抽取": 24, "抽牌": 24, "暴擊": 22,
    },
    "support": {
        "獲得1AP": 48, "獲得 1 AP": 48, "行動點數": 42, "抽取": 32, "抽牌": 32,
        "費用減少": 36, "0費": 34, "保留": 30, "治癒": 20, "護盾": 18,
    },
    "tank": {
        "護盾": 32, "防禦": 26, "保留": 28, "費用減少": 32, "抽取": 22, "脆弱": 20,
    },
}


# ---------------------------------------------------------------------------
# Complete Global Combatants Database (41 Combatants)
# ---------------------------------------------------------------------------
def _c(
    cid: str,
    zh: str,
    en: str,
    role: str,
    aliases: List[str],
    sig_cards: List[str],
    extra_epi: Optional[Dict[str, int]] = None,
    extra_eq: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    epi = {k: 42 for k in sig_cards}
    if extra_epi:
        epi.update(extra_epi)
    return {
        "id": cid,
        "name_zh": zh,
        "name_en": en,
        "role": role,
        "aliases": list(dict.fromkeys([zh, en, *aliases])),
        "sig_cards": sig_cards,
        "epiphany_keywords": epi,
        "equipment_keywords": extra_eq or {},
    }


COMBATANTS: Dict[str, Dict[str, Any]] = {
    c["id"]: c
    for c in [
        # --- T0 / T0.5 Meta Carries & Core Units ---
        _c("rossweisse", "羅斯薇瑟", "Rossweisse", "dps", ["罗斯薇瑟"],
           ["明滅劍", "明灭剑", "劍之共鳴", "剑之共鸣", "光之劍路", "光之剑路", "循環之刃", "循环之刃", "劍穗", "剑穗"],
           {"閃擊": 42, "閃撃": 42, "闪击": 42, "片鱗": 35, "凱爾肯": 30,
            "弱點攻擊": 52, "弱点攻击": 52, "傷害量": 36, "伤害量": 36, "費用減少": 45, "费用减少": 45},
           {"極光劍": 50, "凝結的光輝": 55, "超負荷": 52}),
        _c("dahlia", "達莉亞", "Dahlia", "sub_dps", ["达莉亚", "達莉雅"],
           ["爆破花束", "爆裂花束", "盛放推進器", "綻放射擊", "綻放蓄勢", "錠放蓄勢", "綻放能量", "花瓣護盾",
            "花信", "花期將至", "花期将至"],
           {"凝聚": 46, "約會": 38, "粉碎": 36, "天上": 32, "突襲": 28,
            "弱點傷害": 45, "弱点伤害": 45, "正義": 38, "正义": 38},
           {"超負荷": 55, "符文圖樣之錘": 58, "凝結的光輝": 55}),
        _c("mika", "米卡", "Mika", "support", ["米卡", "Mica"],
           ["水之根源", "水之根", "海浪的庇佑", "漩渦", "漩涡"],
           {"獲得3AP": 95, "獲得 3 AP": 95, "3AP": 80, "水之根源": 85, "水之根": 70,
            "獲得2AP": 70, "獲得1AP": 55, "行動點數": 50, "海浪的庇佑": 45,
            "水波": 38, "泛濫": 35, "泛滥": 35},
           {"最終指令聲": 68, "混沌觸手": 60, "貪食燕尾服": 45}),
        _c("heidemarie", "海德瑪麗", "Heidemarie", "dps", ["海德玛丽"],
           ["光輝之刃", "棄牌", "弃牌", "連結攻擊", "追加攻擊"],
           {"丟棄": 40, "丢弃": 40, "額外攻擊": 38, "暴擊": 32},
           {"RFS-17": 62, "迷霧水晶球": 58}),
        _c("selena", "席琳娜", "Selena", "sub_dps", ["席琳娜", "賽琳娜"],
           ["標記", "标记", "連攜", "破韌", "弱點"],
           {"追加攻擊": 40, "護盾": 26, "脆弱": 32},
           {"章魚": 65, "王冠": 50}),
        _c("hilde", "希爾德", "Hilde", "dps", ["希尔德"],
           ["追蹤箭", "追踪箭", "感應", "感应", "欲望"],
           {"抽牌": 36, "0費": 38, "暴擊": 32},
           {"RFS-17": 60, "迷霧水晶球": 56}),
        _c("cassius", "凱西烏斯", "Cassius", "support", ["凯西乌斯", "小丑"],
           ["洗牌", "抽牌", "抽取", "牌組", "士氣"],
           {"抽取": 45, "抽牌": 45, "士氣": 36, "費用減少": 38},
           {"最終指令聲": 65, "量子收集器": 50}),
        _c("nia", "妮雅", "Nia", "support", ["妮娅"],
           ["棄牌", "丟棄", "過牌", "調律"],
           {"丟棄": 38, "抽取": 40, "治癒": 28, "獲得1AP": 45},
           {"最終指令聲": 65, "混沌觸手": 58}),
        _c("tiphera", "蒂菲拉", "Tiphera", "support", ["蒂菲拉", "Tehila"],
           ["光輝", "聖光", "增益", "治癒"],
           {"獲得1AP": 46, "抽取": 38, "士氣": 32},
           {"最終指令聲": 65, "翠綠之夜": 55}),
        _c("orlea", "奧爾萊亞", "Orlea", "support", ["奥尔莱亚", "奧爾萊雅"],
           ["成長促進", "神聖香爐", "創造物", "保留"],
           {"成長促進": 42, "創造物": 38, "保留": 38, "神聖香爐": 35},
           {"最終指令聲": 65, "翠綠的枷鎖": 58}),
        _c("veronica", "維若妮卡", "Veronica", "sub_dps", ["维若妮卡", "鼠鼠"],
           ["追擊", "額外攻擊", "投射", "彈藥"],
           {"抽牌": 40, "追加攻擊": 42, "0費": 36},
           {"章魚": 65, "RFS-17": 58}),
        _c("hugo", "雨果", "Hugo", "sub_dps", ["雨果"],
           ["狩獵", "印記", "追擊", "連擊"],
           {"追加攻擊": 40, "0費": 36, "暴擊": 30},
           {"章魚": 65, "符文圖樣之錘": 55}),
        _c("sereniel", "塞蕾妮爾", "Sereniel", "dps", ["塞蕾妮尔", "賽蕾妮爾"],
           ["破韌", "粉碎", "高頻", "連擊"],
           {"韌性": 38, "暴擊": 34, "追加攻擊": 34},
           {"符文圖樣之錘": 60, "超負荷": 55}),
        _c("haru", "小春", "Haru", "dps", ["小春", "Koharu"],
           ["回收", "重擊", "高費", "爆發"],
           {"費用減少": 42, "暴擊傷害": 36, "脆弱": 30},
           {"迷霧水晶球": 58, "王冠": 52}),
        _c("meilin", "梅玲", "Mei Lin", "dps", ["梅玲", "Meiling"],
           ["熱情", "連擊", "拳", "疊傷"],
           {"暴擊": 34, "0費": 36, "抽牌": 28},
           {"章魚": 65, "懷抱野火": 60}),
        _c("diana", "黛安娜", "Diana", "dps", ["黛安娜"],
           ["棄牌", "丟棄", "增益"],
           {"丟棄": 40, "暴擊": 32, "抽牌": 30},
           {"RFS-17": 58, "迷霧水晶球": 55}),
        _c("tenebria", "泰妮布里雅", "Tenebria", "dps", ["泰妮布里雅", "泰妮"],
           ["惡夢", "幻影", "虛空", "減益"],
           {"脆弱": 38, "痛苦": 34, "暴擊": 32},
           {"迷霧水晶球": 60, "翠綠的枷鎖": 56}),
        _c("kayron", "凱隆", "Kayron", "dps", ["凯隆", "Kaelon"],
           ["虛無", "消滅", "斬擊"],
           {"消滅": 38, "暴擊": 34, "費用減少": 36},
           {"迷霧水晶球": 58, "王冠": 52}),
        _c("renoa", "雷諾婭", "Renoa", "dps", ["雷诺娅", "雷諾亞", "Lenore"],
           ["鎮魂", "子彈", "處決"],
           {"鎮魂": 45, "子彈": 42, "丟棄": 36, "暴擊": 34},
           {"RFS-17": 62, "章魚": 65}),
        _c("tressa", "德蕾莎", "Tressa", "sub_dps", ["德蕾莎", "奶刀", "Theresa"],
           ["匕首", "痛苦", "中毒", "短劍"],
           {"痛苦": 42, "匕首": 40, "0費": 36},
           {"翠綠之夜": 58, "最終指令聲": 60}),
        _c("narja", "娜嘉", "Narja", "support", ["娜嘉"],
           ["調律", "加速", "減費"],
           {"獲得1AP": 44, "抽取": 38, "費用減少": 38},
           {"最終指令聲": 64, "量子收集器": 50}),
        _c("arabella", "阿拉貝拉", "Arabella", "dps", ["阿拉贝拉"],
           ["星辰", "爆發", "刻印"],
           {"暴擊": 34, "費用減少": 36, "抽牌": 28},
           {"迷霧水晶球": 56, "超負荷": 52}),
        _c("adelheid", "阿黛海特", "Adelheid", "sub_dps", ["阿黛海特"],
           ["夢境", "幻象", "控場"],
           {"脆弱": 34, "抽牌": 32, "保留": 30},
           {"翠綠的枷鎖": 54, "量子收集器": 48}),
        _c("rei", "蕾伊", "Rei", "support", ["蕾伊"],
           ["激勵", "增傷", "虛空"],
           {"士氣": 38, "抽取": 34, "0費": 34},
           {"最終指令聲": 62, "混沌觸手": 56}),
        _c("rin", "琳", "Rin", "dps", ["琳"],
           ["居合", "拔刀", "連斬"],
           {"暴擊": 36, "0費": 36, "抽牌": 30},
           {"極光劍": 54, "章魚": 62}),
        _c("rita", "麗塔", "Rita", "support", ["丽塔"],
           ["支援", "強化", "補給"],
           {"獲得1AP": 42, "抽取": 36, "護盾": 26},
           {"最終指令聲": 62, "非典型方塊": 48}),
        _c("beryl", "貝麗爾", "Beryl", "dps", ["贝丽尔"],
           ["蓄力", "保留", "重砲"],
           {"保留": 44, "暴擊傷害": 36, "費用減少": 34},
           {"符文圖樣之錘": 56, "超負荷": 52}),
        _c("khalipe", "卡莉佩", "Khalipe", "tank", ["卡莉佩"],
           ["天上", "護盾", "反擊", "堅守"],
           {"天上": 44, "護盾": 38, "脆弱": 28},
           {"貪食燕尾服": 52, "符文圖樣之錘": 54}),
        _c("magna", "瑪格納", "Magna", "tank", ["玛格纳"],
           ["反擊", "護盾", "冰霜", "挑釁"],
           {"反擊": 42, "護盾": 38, "防禦": 30},
           {"貪食燕尾服": 52, "翠綠的枷鎖": 50}),
        _c("maribell", "瑪莉貝爾", "Maribell", "tank", ["玛莉贝尔"],
           ["反擊", "護盾", "壁壘"],
           {"護盾": 38, "反擊": 36},
           {"貪食燕尾服": 50}),
        _c("amir", "阿米爾", "Amir", "tank", ["阿米尔"],
           ["金屬化", "護盾", "防禦"],
           {"護盾": 36, "防禦": 32},
           {"貪食燕尾服": 50}),
        _c("chizuru", "千鶴", "Chizuru", "dps", ["千鹤"],
           ["鬼火", "呪印", "斬擊"],
           {"暴擊": 34, "抽牌": 30, "0費": 34},
           {"極光劍": 52, "章魚": 60}),
        _c("yuki", "由紀", "Yuki", "dps", ["由纪", "雪"],
           ["冰霜", "連斬", "抽牌"],
           {"抽取": 36, "暴擊": 32, "0費": 34},
           {"極光劍": 50, "凝結的光輝": 52}),
        _c("owen", "歐文", "Owen", "sub_dps", ["欧文"],
           ["風壓", "連擊", "護盾"],
           {"脆弱": 30, "護盾": 26, "抽牌": 28},
           {"懷抱野火": 52}),
        _c("lucas", "盧卡斯", "Lucas", "sub_dps", ["卢卡斯"],
           ["彈藥", "燃燒", "射擊"],
           {"彈藥": 38, "0費": 34, "暴擊": 28},
           {"RFS-17": 56, "懷抱野火": 54}),
        _c("luke", "路克", "Luke", "dps", ["路克"],
           ["子彈", "魔彈", "連射"],
           {"子彈": 42, "暴擊": 36, "0費": 36},
           {"RFS-17": 60, "章魚": 62}),
        _c("blazebell", "焰鈴", "Blazebell", "dps", ["焰铃"],
           ["灼燒", "火焰", "爆發"],
           {"暴擊": 32, "費用減少": 34},
           {"懷抱野火": 58}),
        _c("anika", "安妮卡", "Anika", "sub_dps", ["安妮卡"],
           ["連擊", "追擊"],
           {"追加攻擊": 34, "抽牌": 28},
           {"章魚": 60}),
        _c("fei", "菲", "Fei", "dps", ["菲"],
           ["連打", "連擊", "武技"],
           {"0費": 34, "暴擊": 32},
           {"章魚": 60}),
        _c("nine", "奈因", "Nine", "dps", ["奈因"],
           ["突刺", "破甲", "弱點"],
           {"脆弱": 36, "暴擊": 34},
           {"符文圖樣之錘": 54}),
        _c("olga", "奧爾加", "Olga", "support", ["奥尔加"],
           ["補給", "護盾", "強化"],
           {"護盾": 32, "抽取": 34, "獲得1AP": 40},
           {"最終指令聲": 60}),
    ]
}

# Build fast lookup maps
_ALIAS_TO_ID: Dict[str, str] = {}
for _cid, _cdata in COMBATANTS.items():
    _ALIAS_TO_ID[_cid.lower()] = _cid
    for _al in _cdata["aliases"]:
        _ALIAS_TO_ID[_al.lower()] = _cid


def resolve_combatant_id(name_or_id: str) -> Optional[str]:
    if not name_or_id:
        return None
    s = str(name_or_id).strip()
    if not s:
        return None
    low = s.lower()
    if low in _ALIAS_TO_ID:
        return _ALIAS_TO_ID[low]
    for al, cid in _ALIAS_TO_ID.items():
        if len(al) >= 2 and (al in low or low in al):
            return cid
    return None


def list_combatant_options() -> List[Tuple[str, str]]:
    """Return [(cid, display_label), ...] sorted with meta units first for GUI dropdowns."""
    role_cn = {"dps": "主C", "sub_dps": "副C", "support": "辅助", "tank": "盾卫"}
    return [
        (cid, f"{c['name_zh']} ({c['name_en']} · {role_cn.get(c['role'], c['role'])})")
        for cid, c in COMBATANTS.items()
    ]


def synthesize_team_preferences(team_names: List[str]) -> Dict[str, Any]:
    """
    Dynamically synthesize Graduation (BIS) epiphany & equipment weights
    for ANY custom or auto-detected 3-hero squad.
    """
    cids = [cid for cid in (resolve_combatant_id(n) for n in (team_names or [])) if cid is not None]
    epi: Dict[str, int] = {}
    eq: Dict[str, int] = dict(UNIVERSAL_BIS_EQUIP)
    sup_eq = {"最終指令聲", "最终指令声", "混沌觸手", "混沌触手", "治癒", "治愈", "護盾", "护盾", "回復", "回复", "防禦力", "生命值", "獲得AP", "獲得 AP", "水波"}
    dps_eq = {"章魚槍", "RFS-17", "符文圖樣之錘", "光輝殘片", "凝結的光輝", "迷霧水晶球", "極光劍", "王冠", "超負荷", "結束攻擊", "暴擊率", "暴擊傷害", "爆擊", "攻擊力"}

    team_zh: List[str] = []
    roles: List[str] = []
    for cid in cids:
        c = COMBATANTS[cid]
        team_zh.append(c["name_zh"])
        role = c["role"]
        roles.append(role)
        for k, v in ROLE_EPIPHANY_BASE.get(role, {}).items():
            epi[k] = max(epi.get(k, 0), v)
        for k, v in c["epiphany_keywords"].items():
            epi[k] = max(epi.get(k, 0), v)
        for k, v in ROLE_EQUIP_WEIGHTS.get(role, {}).items():
            eq[k] = max(eq.get(k, 0), v)
        for k, v in c["equipment_keywords"].items():
            eq[k] = max(eq.get(k, 0), v)
            if role in ("support", "tank"):
                sup_eq.add(k)
            else:
                dps_eq.add(k)

    # Fallback baseline if team empty
    if not epi:
        epi = dict(ROLE_EPIPHANY_BASE["dps"])
        epi.update(ROLE_EPIPHANY_BASE["support"])

    return {
        "team": team_zh,
        "team_ids": cids,
        "roles": roles,
        "epiphany_keywords": epi,
        "equipment_keywords": eq,
        "support_equip_keywords": sorted(sup_eq),
        "dps_equip_keywords": sorted(dps_eq),
    }


class LiveRosterDetector:
    """
    Passively detects the player's active 3-hero squad from Team Config or in-run OCR texts
    (matching either Combatant names or unique signature cards like 劍之共鳴 / 爆破花束 / 水之根源).
    """

    def __init__(self) -> None:
        self.detected_ids: List[str] = []
        self._hits: Dict[str, int] = {}

    def reset(self) -> None:
        self.detected_ids.clear()
        self._hits.clear()

    def observe_texts(self, raw_texts: Optional[List[str]]) -> List[str]:
        if not raw_texts:
            return self.detected_ids
        corpus = " ".join(str(t) for t in raw_texts if t)
        if not corpus:
            return self.detected_ids

        changed = False
        for cid, c in COMBATANTS.items():
            # Name match (strongest, weight +3)
            name_hit = any(len(al) >= 2 and al in corpus for al in c["aliases"] if not al.isascii())
            # Signature card match (strong in-run signal, weight +2; skip generic 2-char words)
            sig_hit = any(len(sc) >= 3 and sc in corpus for sc in c["sig_cards"])
            if name_hit or sig_hit:
                self._hits[cid] = self._hits.get(cid, 0) + (3 if name_hit else 2)
                if cid not in self.detected_ids:
                    changed = True

        if changed:
            ranked = sorted(self._hits.keys(), key=lambda k: self._hits[k], reverse=True)[:3]
            if ranked != self.detected_ids:
                self.detected_ids = ranked
                names = [COMBATANTS[k]["name_zh"] for k in self.detected_ids]
                logger.info(f"【智能配队识别】自动识别当前出战阵容: {names} -> 已动态切换对应毕业装与卡组偏好！")
        return self.detected_ids

    def get_team_names(self) -> List[str]:
        return [COMBATANTS[k]["name_zh"] for k in self.detected_ids if k in COMBATANTS]


LIVE_ROSTER_DETECTOR = LiveRosterDetector()
