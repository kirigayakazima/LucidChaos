"""
Multi-modal Scene Evaluators for Dynamic Feature Scoring Pool.
Each evaluator computes positive evidence (+) and negative vetoes (-)
across OCR tokens, OpenCV templates, color masks, and geometric layouts.
Scores are normalized from 0.0 to 100.0.
"""

import cv2
import re
import numpy as np
from typing import Dict, Any, Tuple, List, Optional
from pathlib import Path
from .scene_types import SceneType
from ..core.template_bank import BANK
from ..core.features import (card_layout, find_button, bright_ratio, group_rows,
                             find_horizontal_bars, edge_density, hsv_ratio_multi,
                             blank_stats, count_game_texts)

# =====================================================================
# 名册 / 角色档案 识别（2026/12/19 P0，路由门控）
#   ？为什么放模块级：eval_roguelike_map / eval_battle / router._roster_hit 三处共用同一套判据。
#   实锤（15:13–15:19）：名册与角色档案被 eval_roguelike_map 的"暗青像素>=3% 单票 65 分"
#   送进肉鸽选路 → 按 1/2/3 盲按近 3 分钟；旧 _roster_markers 只认「戰鬥員列表/列表+等級」字样，
#   而这两帧 OCR 只读出角色名/档案词，因此漏掉。
# =====================================================================
_ROSTER_NAMES_CACHE: Optional[frozenset] = None


def _get_roster_names() -> frozenset:
    """COMBATANTS 的全部角色名（中/英文名 + 别名），过滤单字与空值。"""
    global _ROSTER_NAMES_CACHE
    if _ROSTER_NAMES_CACHE is not None:
        return _ROSTER_NAMES_CACHE
    names = set()
    try:
        from ..logic.roster_db import COMBATANTS
        for c in COMBATANTS.values():
            for f in ("name_zh", "name_en"):
                v = c.get(f)
                if isinstance(v, str) and len(v.strip()) >= 2:
                    names.add(v.strip())
            for a in (c.get("aliases") or []):
                if isinstance(a, str) and len(a.strip()) >= 2:
                    names.add(a.strip())
    except Exception:  # noqa: BLE001
        pass
    _ROSTER_NAMES_CACHE = frozenset(names)
    return _ROSTER_NAMES_CACHE


# OCR 对名册/档案里角色名的常见读歪（2026-12-19 真机夹具实测）→ 规范化到正字。
_OCR_NAME_ALIASES = {
    "罹斯薇瑟": "羅斯薇瑟", "罹斯薇琴": "羅斯薇瑟", "羅斯薇琴": "羅斯薇瑟",
    "赛雷妮爾": "塞蕾妮爾", "賽雷妮爾": "塞蕾妮爾", "實蕾妮爾": "塞蕾妮爾",
    "塞雷妮爾": "塞蕾妮爾", "赛蕾妮尔": "塞蕾妮爾",
    "奥丽莱亞": "奧爾萊亞", "奧麗萊亞": "奧爾萊亞", "奧爾萊雅": "奧爾萊亞",
    "維若妮卡": "維若妮卡", "維若尼卡": "維若妮卡", "维若妮卡": "維若妮卡",
    "阿黛海特": "阿黛海特", "阿黛海将": "阿黛海特", "阿戴海特": "阿黛海特",
    "梅鈴": "梅玲", "梅玲": "梅玲", "友纪": "由紀", "友紀": "由紀",
    "赛雷妮尔": "塞蕾妮爾", "赛蕾妮尔": "塞蕾妮爾", "达莉亚": "達莉亞", "達莉雅": "達莉亞",
    "雨果": "雨果", "变格纳": "瑪格納", "玛格纳": "瑪格納", "瑪格纳": "瑪格納",
}

# 角色档案（商紀/診断）页面的高频词；命中 ≥2 个即判档案页。
_PROFILE_WORDS = (
    "種族", "种族", "診断名", "診斷名", "诊断名", "診断", "診斷", "诊断",
    "罪恶感", "罪惡感", "幻觉", "幻覺", "幻状熊", "記錄", "记录", "尚未經此", "尚未经此",
    "尚未經此商紀", "商紀", "商纪", "刻印", "共鳴", "共鸣", "覺醒", "觉醒",
    "檔案", "档案", "角色資料", "角色资料", "履歷", "履历", "背景故事",
)


def roster_name_hits(ocr_targets: list) -> list:
    """返回 OCR 文本中精确/容错命中的角色名列表（去重）。"""
    names = _get_roster_names()
    if not names:
        return []
    hits = set()
    for t in (ocr_targets or []):
        raw = (getattr(t, "text", "") or "").strip()
        if not raw or len(raw) > 12:
            continue
        txt = _OCR_NAME_ALIASES.get(raw, raw)
        if txt in names:
            hits.add(txt)
            continue
        # 容错：短文本（<=6字）与某个角色名共享 >= len-1 个字 → 视为同一角色（OCR 错 1~2 字）
        if 2 <= len(txt) <= 6:
            for n in names:
                if not (2 <= len(n) <= 6):
                    continue
                if abs(len(n) - len(txt)) > 1:
                    continue
                common = sum(1 for ch in set(txt) if ch in n)
                if common >= max(2, min(len(set(n)), len(set(txt))) - 1) and (common / max(1, len(set(n)))) >= 0.66:
                    hits.add(n)
                    break
    return sorted(hits)


def is_roster_or_profile(text_corpus: str, ocr_targets: Optional[list] = None) -> Tuple[bool, Dict[str, Any]]:
    """名册卡片网格 / 角色档案（商紀）页硬否决判据。

    返回 (是否命中, 证据dict)。宁准勿滥：真实选路图（rogue_map_bright/dim/real）实测
    角色名命中 0~1 个、档案词 0 个，不会被误杀；对白里偶有 1 个角色名也不触发（阈值 >=3 或 需组合）。
    """
    corpus = text_corpus or ""
    if not corpus and ocr_targets:
        corpus = " ".join((getattr(t, "text", "") or "") for t in ocr_targets)
    names = roster_name_hits(ocr_targets or [])
    # 旧信号：明确的「戰鬥員列表」等字样（OCR 常见错字一并保留）
    legacy = any(k in corpus for k in ("戰鬥員列表", "战斗员列表", "戟闺眞列表", "戟闺真列表", "戟闺真列表")) or (
        "列表" in corpus and any(k in corpus for k in ("等級", "等级", "培育", "同步", "共鳴", "共鸣", "全部"))
    )
    id_like = bool(re.search(r"\b\d{3,}-\d[\d-]{4,}\b", corpus)) or bool(re.search(r"\d{3,}-\d{5,}", corpus))
    prof_hits = [w for w in _PROFILE_WORDS if w in corpus]
    unknown_cnt = corpus.count("未知") + corpus.count("末知") + corpus.count("朱知")
    evidence: Dict[str, Any] = {"roster_names": names[:8], "roster_hits": len(names), "legacy": legacy,
                                "id_like": id_like, "profile_hits": prof_hits[:6], "unknown_cnt": unknown_cnt}
    # 1) 名册：≥3 个不同角色名（卡片网格一排排名字）；或 1 个角色名 + 角色ID串；或旧信号
    if len(names) >= 3 or (len(names) >= 1 and id_like) or legacy:
        evidence["kind"] = "roster"
        return True, evidence
    # 2) 角色档案：必须同时出现 >=2 个不同档案词（或 1 个档案词 + 多个「未知」占位）。
    #    2026/12/19 回归实锤：治療中心界面也有「羅斯薇瑟 / 商紀錦」→ 若"1 个档案词 + 1 个角色名"就触发
    #    会把正常治疗中心当档案页按 ESC。因此要求档案词 >=2，且治疗中心/消除記憶等词存在时直接让路。
    if any(k in corpus for k in ("治療中心", "治疗中心", "消除記憶", "消除记忆", "諮商", "咨询")):
        evidence["kind"] = ""
        return False, evidence
    if len(prof_hits) >= 2 or (len(prof_hits) >= 1 and unknown_cnt >= 2):
        evidence["kind"] = "hero_profile"
        return True, evidence
    return False, evidence


# =====================================================================
# 「灵光一闪」强化卡展示弹窗（单卡展示，ENTER 关闭）识别（2026/12/19 18:15 实机卡死实锤）
#   现象：选完强化后弹出单卡说明：顶部中央「靈光一罔」(OCR 把 閃 读成 罔/阁)、卡名、类型「技能」、
#   描述「持1回合，友軍治瘾量 +50%」「持1回合，得士氣1」。线上 OCR 常读不到底部
#   「點擊畫面可關閉視窗。ENTER」；而描述里的「持1回合」「技能」让 eval_battle 误给 60 分 →
#   机器人把它当战斗，盲按 1~10/E 达 20 轮（按键全被弹窗吃掉），看门狗 370s 超时也无效。
#   判据（必须全部满足，绝不误伤真战斗）：
#     ① 顶部中央标题是灵光类（靈光一/灵光一/光一罔/光一阁/光一閣/靈光一罔…），rx 0.30~0.70, ry<=0.28；
#     ② 没有手牌计数 NN/10（真战斗一定有 06/10、00/10 或 07/10 这类底部计数）；
#     ③ 没有左上 HP 数字 a/b（真战斗 HUD 有 2657/2657 等）；
#     ④ 不含「查看內容/CAPS/請選擇/欲獲得/查看内容」等三选一/牌组界面词。
#   注：三选一界面 EPIPHANY_CARDS 会有「查看內容/CAPS」且有 3 张卡列，被 ④ 排除；
#       真实战斗中若恰好有「靈光一」字样也无顶部居中标题+手牌计数，被 ②③ 排除。
# =====================================================================
def is_epiphany_reveal_popup(text_corpus: str, ocr_targets: Optional[list] = None) -> bool:
    corpus = text_corpus or ""
    targets = list(ocr_targets or [])
    if not corpus and targets:
        corpus = " ".join((getattr(t, "text", "") or "") for t in targets)
    if not corpus:
        return False
    # ④ 排除三选一/牌组选牌/查看内容界面
    if any(k in corpus for k in ("查看內容", "查看内容", "CAPS", "請選擇", "请选择", "欲獲得", "欲获得", "欲觸發", "欲触发", "選擇卡牌", "选择卡牌")):
        return False
    # ② ③ 真战斗一定有手牌计数或 HP 数字（任一出现即不是展示弹窗）
    if re.search(r"\b\d{1,2}\s*/\s*(?:10|12)\b", corpus) or re.search(r"\d{3,5}\s*/\s*\d{3,5}", corpus):
        return False
    # 真战斗的特征键位 F1/F2/F3 或 CTRL 提示（展示弹窗只有 ENTER/点画面）
    if any(k in corpus.upper() for k in ("F1", "F2", "F3", "CTRL")):
        return False
    # ① 顶部中央灵光系标题（容忍 OCR 变体：靈光一罔 / 靈光一閃 / 灵光一 / 光一閣 / 光一罔 / 雾光一閣）
    _title_words = ("靈光一", "灵光一", "光一罔", "光一閣", "光一阁", "光一冈", "光一冈", "雾光一", "霧光一", "靈光一閃", "灵光一闪")
    for t in targets:
        txt = (getattr(t, "text", "") or "").strip()
        rx, ry = getattr(t, "center_rel", (0.5, 1.0))
        if not txt or len(txt) > 10:
            continue
        if any(w in txt for w in _title_words) and 0.30 <= rx <= 0.70 and ry <= 0.28:
            return True
    # 没有 targets 坐标时（纯文本调用）退化为：文本含顶部标题词 + 卡面描述「持N回合」+ 无战斗计数
    if not targets and any(w in corpus for w in _title_words) and re.search(r"持\s*\d+\s*回合", corpus):
        return True
    return False


# =====================================================================
# 装备详情/属性预览弹窗（局内，ENTER 返回 / ESC 关闭）识别
#   ⚠️ 2026/12/19 20:30 提权探针纠正：该界面实为**战后战利品「請選擇裝備。」领取页**，
#      不是只读详情预览。ESC = 底部「返回」→ 退回战利品列表；列表 ENTER → 又回到此页，
#      形成「结算 ↔ 装备选择」无限 ping-pong（机器人 20:26–20:27 实测 6 轮）。
#      正确动作：点右下【確認】(0.845, 0.954) → 进入「結算」页 → ENTER【繼續進行】。
#      本函数保留用于「识别该页、禁止当战斗/禁止按 ESC」，动作改由 router 处理。
#   2026/12/19 18:48 实机卡死 17+ 轮：某次行动后弹出装备详情页，OCR：
#     卡厄思梦境 | 3021/3042 | 525 | 第二手段 | 攻擎力 +82 | 自身额外攻擎傷害量+35%
#     | 天使之環 | 防力 +31 | 自身强化卡牌發时，持缆1回合，自身傷害量 +30%
#     | ENTER 返回 | 0.6 蜀特卡牌平均费用 +60
#   eval_battle 因「持缆1回合/攻擎」等描述文字给 60 分 → 被当战斗中，智能出牌每 ~10 秒
#   空按 10 张牌 + E 连续 17+ 轮（按键全被弹窗吃掉）。旧 relic_detail_close 只认「套裝效果」。
#   判据（必须多项同时满足，防误伤真战斗/装备分配页）：
#     ① 有「獨特卡牌平均費用」类 OCR 变体（蜀特/獨特/独特 卡牌平均费用）+ 底部「返回」提示；
#     ② 无手牌计数 NN/10 与 CTRL 提示；
#     ③ 画面有装备属性词（攻擎力/防力/攻擎傷害/强化卡牌發时/套装效果之一）或装备名+ENTER返回。
# =====================================================================
def is_equip_detail_popup(text_corpus: str, ocr_targets: Optional[list] = None) -> bool:
    corpus = text_corpus or ""
    targets = list(ocr_targets or [])
    if not corpus and targets:
        corpus = " ".join((getattr(t, "text", "") or "") for t in targets)
    if not corpus:
        return False
    # ② 真战斗/分配页排除
    if re.search(r"\b\d{1,2}\s*/\s*10\b", corpus) or any(k in corpus.upper() for k in ("F1", "F2", "F3", "CTRL")):
        return False
    if any(k in corpus for k in ("請選擇欲領取", "请选择欲领取", "配置隊伍", "配置队伍", "登場怪物", "登场怪物", "德朗商店")):
        return False
    # ②b 分配/领奖/二选一装备界面也带「獨特卡牌平均費用+攻擎力+ENTER 返回」，必须先排除：
    #     - 「等級/等级」：角色等级行是分配领奖类（卡牌领奖/装备分配）独有；
    #     - 「提煉/提炼/提烦」：二选一装备/神話上限界面的提煉按钮；
    #     - 「欲領取/欲领取/領取卡牌/领取卡牌/卡牌獎勵/卡牌奖励/請選擇/请选择」：分配类提示。
    #     （2026/12/19 回归实锤：card_reward_assign / card_assign_memory_no_skip /
    #       equip_assign_mythic_limit / equip_2choice_battle_misroute 四例被过宽判据误杀。）
    # 2026/12/25 实机修复：先剥离战斗手牌「提煉匣 / 提烦匣」，绝不能被当成装备底栏「提煉」按钮！
    _corpus_no_box = re.sub(r"提[煉炼烦練]匣", "", corpus)
    if any(k in _corpus_no_box for k in ("等級", "等级", "提煉", "提炼", "提烦", "提練", "欲領取", "欲领取", "領取卡牌", "领取卡牌",
                                  "卡牌獎勵", "卡牌奖励", "請選擇", "请选择", "套裝效果", "套装效果", "套裝推薦", "套装推荐",
                                  "欲獲得", "欲获得", "長按卡牌", "长按卡牌", "選撑", "选撑", "撑卡牌", "撑1张", "撑1張",
                                  "1张欲", "1張欲", "跳過", "跳过")):
        return False
    # ① 独特卡牌平均费用 出现即强信号（仅装备/卡牌详情预览会显示）
    _avg_cost = any(k in corpus for k in ("蜀特卡牌平均", "獨特卡牌平均", "独特卡牌平均", "特卡牌平均费用", "特卡牌平均費用"))
    _attr = any(k in corpus for k in ("攻擎力", "攻击力", "攻擎傷害", "攻击伤害", "防力", "防御力", "防禦力", "强化卡牌", "強化卡牌", "套装效果", "套裝效果", "套装推荐", "套裝推薦"))
    _ret = ("返回" in corpus) or any((getattr(t, "text", "") or "").strip().upper() == "ENTER" for t in targets)
    if _avg_cost and (_attr or _ret or "返回" in corpus):
        return True
    # 无平均费用词但装备属性+返回提示同在（OCR 可能漏读费用行）
    if _attr and "返回" in corpus and any(k in corpus for k in ("自身强化卡牌", "自身強化卡牌", "自身额外攻擎", "自身額外攻擎", "套装效果", "套裝效果")):
        return True
    return False


# =====================================================================
# Boss 战后「請選擇要複製卡牌的戰鬥員」界面（残字容忍）
#   2026/12/19 19:07 实机卡死：ESC 关掉装备详情后进入该界面，线上 OCR 只读出
#   「卡厄思梦境 ENTER 睛摆要複卡牌的国冒」（漏了「製」「員」）→ 旧字面关键词
#   （要製卡牌 / 製卡牌的）全部落空 → eval_battle 给 55 分 → handle_battle 战斗证据
#   护栏拒绝出牌 → 10 轮静默后被卡死守卫安全停止。
#   结构：底部中央提示句（含 選摆/睛摆/睛撰摆 + 要複[製]卡牌 + 国冒/員）+ 右下 ENTER。
#   必须同时有底部提示句与 ENTER，避免战后结算摘要里「復製卡牌」列表项被误伤。
# =====================================================================
def is_copy_card_hero_screen(text_corpus: str, ocr_targets: Optional[list] = None) -> bool:
    corpus = text_corpus or ""
    targets = list(ocr_targets or [])
    if not corpus and targets:
        corpus = " ".join((getattr(t, "text", "") or "") for t in targets)
    compact = re.sub(r"\s+", "", corpus or "")
    if not compact:
        return False
    # 强信号：一句话式残字「…摆要複卡牌的…」（选摆/睛摆/睛撰摆/暹撑均含「摆/撑」或直接「要複」）
    strong = re.search(
        r"(?:摆|撑|撐|择|擇|撑要|撰摆|睛摆|睛撰摆)[要]?[復複复]?[製制]?卡牌[的]?(?:國|国|眞|真|員|员|戟|戴|冒|冒)", compact
    ) or re.search(r"要[復複复][製制]?卡牌[的]?(?:國|国|眞|真|員|员|戟|戴|冒)", compact)
    # 兼容旧字面写法（旧夹具「選撑要復製卡牌的眞」）
    literal = any(k in compact for k in ("要複製", "要复制", "要製卡牌", "製卡牌的", "制卡牌的"))
    if not (strong or literal):
        return False
    has_enter = "ENTER" in compact.upper() or any(
        (getattr(t, "text", "") or "").strip().upper() == "ENTER" for t in targets
    )
    # 排除战后结算摘要/奖励说明（含「結算/獲得/信用點/裝備/未顯現」等列表词，不是选人句）
    if any(k in compact for k in ("結算", "结算", "未顯現", "未显现", "信用點", "信用点", "探索度分數", "探索度分数")) and not strong:
        return False
    return bool(has_enter or strong)


# =====================================================================
# 「卡牌複製完成」双卡面展示弹窗（2026/12/19 20:14 实机卡死 10 轮）
#   选 1 号位 + ENTER 后弹出：顶部中央「卡牌復製完成」(OCR 可能漏字/异体)，
#   中间两张卡面（劍之共鳴 技能 生成3張劍穗 持續1回合 獲得士氣2 …），
#   底部「點擊畫面可關閉視窗。ENTER」OCR 几乎读不到 → eval_battle 被「技能/持續1回合/已復製」
#   骗到 100 分 → 智能出牌盲按 1~10/E 十轮。实测（提权探针 20:17）ENTER 一次即关闭，
#   关掉后回到战后结算奖励画面（復製卡牌/裝備/信用點數/ENTER 獲得）。
# =====================================================================
def is_copy_complete_popup(text_corpus: str, ocr_targets: Optional[list] = None) -> bool:
    corpus = text_corpus or ""
    targets = list(ocr_targets or [])
    if not corpus and targets:
        corpus = " ".join((getattr(t, "text", "") or "") for t in targets)
    compact = re.sub(r"\s+", "", corpus or "")
    if not compact:
        return False
    # 真战斗/选牌页排除
    if re.search(r"\b\d{1,2}\s*/\s*10\b", corpus) or any(k in corpus.upper() for k in ("CTRL", "F1", "F2", "F3")):
        return False
    # 标题必须出现在画面上方居中（rx 0.25~0.75, ry 0.08~0.30）
    title_hit = False
    for t in targets:
        tt = re.sub(r"\s+", "", getattr(t, "text", "") or "")
        rx, ry = getattr(t, "center_rel", (0.5, 0.0))
        if 0.25 <= rx <= 0.75 and 0.08 <= ry <= 0.30 and re.search(r"卡牌[復複复][製制]?[完竞]成", tt):
            title_hit = True
            break
    if not title_hit and re.search(r"卡牌[復複复][製制]?[完竞]成", compact):
        # 没有 targets 时退化为全文匹配（但仍要求无手牌计数）
        title_hit = True
    if not title_hit:
        return False
    # 双卡展示特征：技能/已復製(已复制)/生成…卡牌 等，或直接有複製完成标题即可（标题极特异）
    return True


# =====================================================================
# 「記憶加工」三选一界面（2026/12/19 21:16 实机卡死 10 轮）
#   战后/事件触发的记忆强化：顶部居中「記憶加工」，三张 記憶：贪婪 卡（0费 强化），
#   底部 F1 / ENTER【確認·免費】/ CAPS 查看內容。OCR 把卡面「以攻擊卡牌進行全體攻擊3次時…」
#   当战斗文案 → eval_battle 100 分；同时底部「免費」被误认成「繼續進行」→ 空按 ENTER 10 次。
#   处理：选 1 号位（免费强化，无消耗）+ ENTER 確認。
# =====================================================================
def is_memory_process_screen(text_corpus: str, ocr_targets: Optional[list] = None) -> bool:
    corpus = text_corpus or ""
    targets = list(ocr_targets or [])
    if not corpus and targets:
        corpus = " ".join((getattr(t, "text", "") or "") for t in targets)
    compact = re.sub(r"\s+", "", corpus or "")
    if not compact:
        return False
    if re.search(r"(?<!\d)\d{1,2}\s*/\s*10(?!\d)", corpus):
        return False
    # 标题：上方居中「記憶加工 / 记忆加工」（OCR 可能读成 記憶加王/記憶加功）
    title_hit = any(
        0.25 <= getattr(t, "center_rel", (0.5, 0.0))[0] <= 0.75
        and getattr(t, "center_rel", (0.5, 0.0))[1] <= 0.30
        and re.search(r"記[憶忆亿][加咖][工王功]|记忆加工", re.sub(r"\s+", "", getattr(t, "text", "") or ""))
        for t in targets
    )
    if not title_hit and not re.search(r"記[憶忆亿][加咖][工王功]", compact):
        return False
    # 需要至少 2 张「記憶：xxx」卡面（排除单卡详情）
    mem_cards = sum(1 for t in targets if re.search(r"記[憶忆亿][：:]", re.sub(r"\s+", "", getattr(t, "text", "") or "")))
    if mem_cards >= 2:
        return True
    return compact.count("記憶／") + compact.count("記憶/") >= 2


class SceneEvaluators:
    @classmethod
    def _get_template(cls, rel_path: str) -> Optional[np.ndarray]:
        """统一走全项目共用的模板库（原来是本类自己的一份缓存）。"""
        from ..core.template_bank import BANK
        return BANK.get(rel_path)

    # -------------------------------------------------------------
    # 1. ROGUELIKE_MAP (内部肉鸽选路)
    # -------------------------------------------------------------
    @classmethod
    def eval_roguelike_map(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        h, w = img_bgr.shape[:2]
        scale = h / 576.0

        # Veto（2026/12/19 P0，路由门控）：名册卡片网格 / 角色档案页 —— 必须先于一切颜色/模板打分。
        _rp, _rp_ev = is_roster_or_profile(text_corpus, ocr_targets)
        if _rp:
            return 0.0, {"veto": f"roster_or_profile_screen:{_rp_ev.get('kind', '')}", "cyan_ratio": 0.0}

        # Feature 0: 【競技場】特殊未知區域（左下角小地圖被干擾顯示「此區域無法接收到夢境號的訊號。」，
        # OCR 常誤讀為「夢境号的号號」，右側僅有單一 [?] + 藍箭頭 [1]）。
        _tc = text_corpus or ""
        if any(k in _tc for k in (
            "無法接收到夢境", "无法接收到梦境", "夢境號", "梦境号", "夢境号",
            "無法接收", "无法接收",
        )) and ("CTRL" in _tc.upper() or bool(re.search(r"\d{2,5}\s*/\s*\d{2,5}", _tc))):
            return 95.0, {"reason": "no_signal_arena_map", "cyan_ratio": 0.0}

        # Feature 1: Mini-map in bottom-left [0.62*h:0.98*h, 0.01*w:0.42*w]
        # 取「节点模板里的最高分」，不要只看 SWORD 一个：
        # 实测某张选路图上 SWORD 只打到 0.633（差 0.017 没过 0.65 阈值），
        # 而同一位置的 QUESTION 能打到 0.731 —— 单模板依赖会把整个界面判成"未知画面"。
        crop_map = img_bgr[int(0.62 * h):int(0.98 * h), int(0.01 * w):int(0.42 * w)]
        best_map, best_map_name = 0.0, ""
        # 先算"青色面板占比"（1~2ms），用它当**便宜的预筛**：
        # 小地图面板本身就是青色调的（H/S 不受整体压暗影响，实测亮/暗两张都是 3.5%~5.8%），
        # 面板都不存在时没必要去跑 4 个大模板（590x438，合计约 264ms）。
        #
        # ⚠️ 关键区分（真机踩坑）：**面板是"暗青"，角色美术是"亮青"**。
        # 实测 5.32% 青色的结算界面（青发角色 + 青色光环装饰）被误判成肉鸽选路 100 分：
        #   青发结算图：暗青(V<150) 0.89% / 亮青(V>=150) 4.44%
        #   三张真选路图：暗青 4.54% / 53.72% / 57.49%，亮青 0.55% / 0.55% / 1.54%
        # 所以只认**暗青**（面板底色的明度区间），亮青（头发/光效）不算。
        cyan_ratio = 0.0            # 暗青占比（判定用）
        cyan_bright = 0.0           # 亮青占比（诊断用）
        if crop_map.size > 0:
            hsv_map = cv2.cvtColor(crop_map, cv2.COLOR_BGR2HSV)
            m_dark = cv2.inRange(hsv_map, np.array([80, 60, 35]), np.array([105, 255, 150]))
            m_bright = cv2.inRange(hsv_map, np.array([80, 60, 151]), np.array([105, 255, 255]))
            cyan_ratio = float(np.count_nonzero(m_dark)) / float(m_dark.size)
            cyan_bright = float(np.count_nonzero(m_bright)) / float(m_bright.size)
        panel_present = cyan_ratio >= 0.015      # 实测选路图 >=4.5%，青发结算图 0.89%，其它 <=0.22%
        if panel_present and crop_map.size > 0:
            for tname in ("rogue_sword.png", "rogue_question.png", "rogue_fire.png", "rogue_fire_shop.png"):
                rel = str(Path("rogue") / tname)
                tpl = cls._get_template(rel)
                if tpl is None:
                    continue
                ts = BANK.scaled(rel, 0.22 * scale)      # 同一份缩放缓存
                if ts is None:
                    continue
                if crop_map.shape[0] < ts.shape[0] or crop_map.shape[1] < ts.shape[1]:
                    continue
                res = cv2.matchTemplate(crop_map, ts, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(res)
                if max_val > best_map:
                    best_map, best_map_name = float(max_val), tname
            if best_map >= 0.65:
                score += 65.0

        # Feature 1b: 青色小地图面板占比。
        # 画面被压暗（进出房间的渐变蒙版）时模板分数会整体下滑（实测 question 0.731 -> 0.632，
        # 刚好掉到 0.65 阈值以下），但 HSV 的 H/S 基本不受整体压暗影响，用「青色面板占比」很稳。
        # 2026/12/19 P0 收紧（vision-router-audit 实锤）：原 `cyan_ratio>=0.03 → 65 分单票放行`
        # 把 名册(cyan=0.119)/档案(0.038) 送进肉鸽选路。实测真实选路图：
        #   bright 0.537 / dim 0.575（且箭头模板~0.97）；叠对白的 rogue_map_real 0.045。
        # 改为：① 高青面板(>=0.25) 直接给 65（模板分够时已加过分，不会重复）；
        #       ② 低青(0.03~0.25) 的弱证据**不给单票**，只标记 pending，由下方箭头模板/路线文字补证后才给分。
        _cyan_strong = cyan_ratio >= 0.25
        _cyan_weak_pending = (not _cyan_strong) and cyan_ratio >= 0.03 and score == 0.0
        if _cyan_strong and score == 0.0:
            score += 65.0

        # Feature 2: 3D scene cyan arrows on right
        # 预筛：青色箭头只出现在选路界面上（右侧 3D 房间预览里），
        # 面板青色占比过低时直接跳过这次 194ms 的全区域匹配。
        tpl_arrow = cls._get_template(str(Path("rogue") / "cyan_arrow.png"))
        _arrow_max = 0.0
        if tpl_arrow is not None and panel_present:
            crop_right = img_bgr[:, int(0.40 * w):]
            ts_a = cv2.resize(tpl_arrow, (0, 0), fx=scale, fy=scale)
            if crop_right.shape[0] >= ts_a.shape[0] and crop_right.shape[1] >= ts_a.shape[1]:
                res_a = cv2.matchTemplate(crop_right, ts_a, cv2.TM_CCOEFF_NORMED)
                _, max_a, _, _ = cv2.minMaxLoc(res_a)
                _arrow_max = float(max_a)
                if max_a >= 0.75:
                    score += 35.0
        # 弱青证据补证后才给分（2026/12/19 P0）：
        #   rogue_map_real（叠了对白的真实选路图）cyan=0.045/arrow=0.607/模板0.400 —— 旧逻辑靠青色单票65分过线，
        #   直接取消会让真实选路图识别失败（回归例 rogue_map_real）。改为：
        #     弱青 + 右侧箭头模板(>=0.60，放宽但绝非单票) → 只给 55 分（不是 65 满分票）；
        #     名册/档案虽也有类似青色(0.038~0.119)和箭头分(0.68~0.71)，但已被最上方 hard veto 拦下，
        #     不会走到这里。其余界面无箭头(<=0.4) 仍拿不到分 → 弱证据不再单票放行。
        # 2026/12/19 18:00 实机二次修正：弱青+arrow>=0.60 太松 —— 实测战斗画面 arrow=0.680、信息面板 0.726
        # 都被这条送进肉鸽选路（机器人 17:59:59–18:00:23 因此在**战斗中**反复按 1/2/3 选路、
        # 从不出牌也不结束回合）。真实选路画面走强青路径：
        #   实机 17:59:16 选路图 cyan=0.408 arrow=0.957 → 100 分；bright/dim cyan≈0.54~0.58 arrow≈0.97 → 100。
        # 弱青路径（仅剩叠了对白的 rogue_map_real：cyan=0.045 arrow=0.607、OCR 只有台词无战斗词）
        # 必须同时满足：arrow>=0.60 且画面**没有任何战斗/信息面板证据**（手牌计数 NN/MM、技能/攻擊/回合/手牌、
        # CTRL 倍速提示、End/撤退/戰利品/存檔/精英/pt 等信息面板词）—— 有则说明是战斗或面板，不是选路。
        _battle_or_info_like = bool(re.search(r"\d{1,2}\s*/\s*\d{1,2}", text_corpus)) or any(
            k in text_corpus for k in (
                "技能", "攻擊", "攻击", "攻擎", "回合", "手牌", "CTRL", "End", "撤退", "戰利品", "战利品", "戴利品",
                "存檔", "存档", "卡厄思资讯", "卡厄思資訊", "精英", "復仇", "复仇", "pt", "PT", "費用", "费用", "點數", "点数",
            )
        )
        if _cyan_weak_pending and _arrow_max >= 0.60 and (not _battle_or_info_like) and cyan_ratio <= 0.20:
            score += 60.0

        # Vetoes
        if any(w in text_corpus for w in ["EP", "連鎖結晶", "查看內容", "長按卡牌"]):
            score -= 60.0

        # Veto: 梦境模式、治疗中心与德朗商店货架（绝不能把商店货架误判成肉鸽选路而按 1/2 乱买商店卡片！）
        if any(w in text_corpus for w in ["夢境模式", "梦境模式", "治療中心", "治疗中心", "消除記憶", "消除记忆", "德朗商店", "售罄", "售馨", "剩餘次", "剩余次", "移除卡牌", "F5"]):
            return 0.0, {"veto": "dream_treatment_or_shop_screen", "cyan_ratio": round(cyan_ratio, 4)}

        # Veto: 无小地图模板且无右侧青色箭头的纯蓝场景内旁白/气泡对白（如「肉鋪主人歪著頭…。」+ SPACE）
        if best_map < 0.65 and _arrow_max < 0.75:
            if any(p in text_corpus for p in ("。", "......", "……")) and not any(
                w in text_corpus for w in ("進入", "进入", "路線", "路线", "區域", "区域")
            ):
                return 0.0, {"veto": "inroom_narration_without_minimap_or_arrow", "cyan_ratio": round(cyan_ratio, 4)}

        # Veto: 页面切换时的纯白菱形斜切转场遮罩（如 大厅 -> 银河系灾害 载入瞬间）：
        # 实测 20261208-183506 左侧纯白像素 24.17%、小地图模板分仅 0.595(<0.65)；真实选路图左侧纯白 <= 2.89%
        crop_left = img_bgr[:int(0.85 * h), :int(0.30 * w)]
        if crop_left.size > 0 and best_map < 0.65:
            hsv_l = cv2.cvtColor(crop_left, cv2.COLOR_BGR2HSV)
            white_l = float(np.count_nonzero(cv2.inRange(hsv_l, np.array([0, 0, 230]), np.array([180, 28, 255])))) / float(crop_left.shape[0] * crop_left.shape[1])
            if white_l >= 0.12:
                return 0.0, {"veto": "white_diamond_transition_wipe", "white_left": round(white_l, 4)}

        # 反否决（形状）：右上角那条**橙色 XP/进度条**是关卡奖励结算界面的形状特征，
        # 有它就绝不可能是肉鸽选路（实测只有结算界面有，选路图 0 条）。
        # 这是"青发角色把青色判据骗了"那次的纵深防御。
        if find_horizontal_bars(img_bgr, "orange", region=(0.55, 0.08, 1.0, 0.30)):
            return 0.0, {"veto": "settlement_xp_bar", "cyan_ratio": round(cyan_ratio, 4)}

        corpus = " ".join((getattr(t, "text", "") or "") for t in (ocr_targets or []))
        if any(
            k in corpus for k in (
                "銀河系災害", "银河系灾害", "銀河系害", "雪上凝結", "雪上凝结",
                "關於不朽的假說", "关于不朽的假说", "不朽的假說", "不朽的假说", "播種進化", "播种进化",
                "故事", "戰鬥任務", "战斗任务", "方舟都市", "模擬", "配置隊伍",
            )
        ):
            return 0.0, {"veto": "outer_menu_title", "cyan_ratio": round(cyan_ratio, 4)}

        # 反否决（文字）：**底部中央出现"交互提示框"字样** -> 这是局内交互场景，不是选路图。
        # 真机踩坑：蘑菇森林的青色环境光让暗青占比到 4.71%（>=3%），于是这里拿到 65 分，
        # 与"局内互动事件"(65) 打平 -> 按候选顺序被本评估器抢走 -> 路径规划器去点空地。
        # 提示框才有的词（事件/觸發/搜查/調查/互動）是干净的判别依据：
        # 真正的选路图即使叠了对白（rogue_map_real），对白里也不会出现这些词。
        prompt_words = ["事件", "觸發", "触发", "搜查", "調查", "调查", "互動", "互动", "拾取", "採集", "采集"]
        prompt_band = [t for t in ocr_targets
                       if 0.65 <= t.center_rel[1] <= 0.96 and 0.15 <= t.center_rel[0] <= 0.85
                       and any(w in (t.text or "") for w in prompt_words)]
        if not find_horizontal_bars(img_bgr, "orange", region=(0.55, 0.08, 1.0, 0.30)) and prompt_band:
            return 0.0, {"veto": "in_scene_prompt_box",
                         "prompt": [t.text for t in prompt_band][:3],
                         "cyan_ratio": round(cyan_ratio, 4)}

        # 反否决（按键提示）：右下角出现 `ENTER` 字样的按钮 -> 这是"确认/繼續進行"类提示画面，
        # 不是选路图。真机证据：肉鸽里那扇门 + 右下角 `ENTER 繼續進行`（OCR 把 繼續 读成 缆，
        # 但 ENTER 读出来了）被误判成肉鸽选路(65分，青色洞穴地面让 cyan 到 27.5%)，
        # 然后路径规划器在"没有任何分支"的情况下盲按了 2 号键。
        # 真正的选路图**没有**这种右下角 ENTER 按钮（分支用 1/2/3 数字键）。
        enter_hint = [t for t in ocr_targets
                      if "ENTER" in (getattr(t, "text", "") or "").upper()
                      and t.center_rel[0] >= 0.60 and t.center_rel[1] >= 0.70]
        if enter_hint:
            return 0.0, {"veto": "enter_hint_button", "cyan_ratio": round(cyan_ratio, 4)}

        return max(0.0, min(100.0, score)), {"has_mini_map": score >= 50,
                                             "mini_map_score": round(best_map, 3),
                                             "mini_map_tpl": best_map_name,
                                             "cyan_ratio": round(cyan_ratio, 4),
                                             "cyan_bright": round(cyan_bright, 4)}

    # -------------------------------------------------------------
    # 2. EVENT_CHOICE (局内互动事件选项 / 放大镜搜索)
    # -------------------------------------------------------------
    @classmethod
    def eval_event_choice(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        h, w = img_bgr.shape[:2]

        # 否决：开局「選擇您的命運」3选1（2026/12/19 14:41 实锤）。OCR 常把标题认成
        #   「撰摆您的命谨」，命运关键词失配；而卡面「最大HP增加10%」命中 choice_words 的"最大HP"
        #   被误判成事件框按选项1十次卡死。这里用模糊锚点「您的命/命谨」硬否决，交给命运选牌处理。
        if any(k in text_corpus for k in ("選擇您的命運", "选择您的命运", "您的命運", "您的命运", "您的命", "你的命", "選摆你的命", "选摆你的命", "撰摆你的命", "選擇你的命運", "选择你的命运", "你的命運", "你的命运",
                                          "命谨", "命謹", "欲適用的命運", "欲适用的命运", "撰摆您的命", "選擇命運", "选择命运")):
            return 0.0, {"veto": "fate_select_screen"}

        # 否决：右下角明确有 [SPACE] 翻页提示的旁白/剧情台词（即使台词正文含「信用點」「裝備」等词，
        # 也绝不是选项框！实锤 20270101-173146「只默默地遞出了信用點數。」+ SPACE）。
        if any(
            t.center_rel[0] >= 0.80 and t.center_rel[1] >= 0.78
            and any(sp in t.text.upper() for sp in ("SPACE", "SFACE", "5PACE", "SPACF"))
            for t in ocr_targets
        ):
            return 0.0, {"veto": "narration_space_prompt_present"}

        # Feature 1: Option dialogue bubbles in lower half [0.65 <= ry <= 0.95, 0.10 <= rx <= 0.90]
        choice_targets = [t for t in ocr_targets if 0.65 <= t.center_rel[1] <= 0.95 and 0.10 <= t.center_rel[0] <= 0.90]
        # 关键字表（真机补充）：`事件/觸發/触发/互動/互动` 是**局内交互提示框**最常见的词。
        # 踩坑记录：`觸發【費洛蒙孢子】事件` 被 OCR 拆成 `【洛蒙孢子】`/`】事件` —— 关键字里没有"事件"
        # 就只剩"≥2 个文本块"的弱判据(45分)，于是跟"肉鸽选路"(65) 打平 -> 被路径规划器抢走 -> 点空地。
        choice_words = ["分享", "資訊", "资讯", "靈光", "灵光", "鎏光", "光一罔", "光一閣", "光一閃", "光一闪",
                        "裝備", "装备", "装備", "裝备", "得装備", "得裝備", "得装備", "稀有", "傳說", "傅説", "传说",
                        "搜索", "前進", "前进",
                        "選擇", "选择", "調查", "调查", "無視", "无视",
                        "事件", "觸發", "触发", "互動", "互动", "搜查", "查看", "拾取", "採集", "采集",
                        "航點", "航点", "用航點", "啟用", "启用", "移除", "複製", "复制", "卡牌",
                        "信用點", "信用点", "中立", "怪物", "減少", "减少", "獻上", "献上", "銘記", "铭記", "铭记", "洗清", "最大HP",
                        "隨機", "随機", "随机", "替代品"]
        has_choice_text = any(k in t.text for t in choice_targets for k in choice_words)
        if choice_targets and has_choice_text:
            score += 75.0
        elif choice_targets and len(choice_targets) >= 2:
            score += 45.0

        # Feature 2: Search bubble [🔍] in scene
        # 性能：这张模板在全图上做一次 matchTemplate 要 **421ms**（实测）。
        # 先用 1/4 缩略图做一次 17ms 的快筛，只有粗略分够高才去做全分辨率匹配。
        # 阈值 0.55 与真实阈值 0.70 之间留了余量（实测有气泡的夹具粗筛分很高）。
        tpl_bubble = cls._get_template("explore_search_bubble.png")
        if tpl_bubble is not None:
            scale = h / 576.0
            ts_b = cv2.resize(tpl_bubble, (int(tpl_bubble.shape[1] * scale), int(tpl_bubble.shape[0] * scale)))
            if img_bgr.shape[0] >= ts_b.shape[0] and img_bgr.shape[1] >= ts_b.shape[1]:
                coarse = 0.0
                try:
                    small = cv2.resize(img_bgr, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
                    ts_small = cv2.resize(ts_b, (max(1, ts_b.shape[1] // 4), max(1, ts_b.shape[0] // 4)))
                    if small.shape[0] >= ts_small.shape[0] and small.shape[1] >= ts_small.shape[1]:
                        res_s = cv2.matchTemplate(small, ts_small, cv2.TM_CCOEFF_NORMED)
                        _, coarse, _, _ = cv2.minMaxLoc(res_s)
                except Exception:  # noqa: BLE001
                    coarse = 1.0        # 快筛本身出错就别省，老老实实全分辨率匹配
                if coarse >= 0.55:
                    res_b = cv2.matchTemplate(img_bgr, ts_b, cv2.TM_CCOEFF_NORMED)
                    _, max_b, _, _ = cv2.minMaxLoc(res_b)
                    if max_b >= 0.70:
                        score += 70.0

        # Feature 3: Bottom-right circular action button (⚔️ / 🔍 / ✋)
        crop_action = img_bgr[int(0.80 * h):int(0.96 * h), int(0.88 * w):int(0.98 * w)]
        if crop_action.size > 0:
            gray = cv2.cvtColor(crop_action, cv2.COLOR_BGR2GRAY)
            circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=30, param1=100, param2=30,
                                       minRadius=int(22 * (h / 576.0)), maxRadius=int(55 * (h / 576.0)))
            if circles is not None:
                score += 20.0

        # Vetoes: Epiphany 3-card screen
        if ("長按卡牌" in text_corpus or "长按卡牌" in text_corpus) and "分享資訊" not in text_corpus:
            score -= 80.0

        # Vetoes: Epiphany hero selection screen ("請選擇欲獲得【靈光一閃】的戰鬥員")
        if any(k in text_corpus for k in ["欲獲得", "欲获得", "的戰鬥員", "的战斗员", "的眞", "撑欲瘦得"]) and any(k in text_corpus for k in ["靈光", "灵光", "一閃", "一闪", "【靈光一】"]):
            score -= 80.0

        # Veto: 大厅与卡厄思分支
        if any(k in text_corpus for k in ["出擊", "出击", "模擬", "模拟", "方舟都市", "戰鬥員", "救援", "卡厄思顯現", "卡厄思显现", "零號系統", "零号系统"]):
            return 0.0, {"veto": "home_lobby_screen"}

        # Veto: 图像/系统设置弹窗（ESC误按打开）
        if any(k in text_corpus for k in ["圖像設定", "图像设定", "解析度", "分辨率", "全螢幕", "全屏幕", "水面反射", "陰影", "阴影", "顯示模式", "显示模式", "聲音設定", "声音设定"]):
            return 0.0, {"veto": "settings_dialog"}

        hand_edge = edge_density(img_bgr, (0.15, 0.70, 0.78, 0.97))
        has_battle_hud = (
            any(k in text_corpus for k in ("EP", "回合", "TURN", "連鎖結晶", "连锁结晶", "結束這回合", "结束这回合", "可用的卡牌"))
            or bool(re.search(r"\d+/10|/10", text_corpus))
        )
        if hand_edge >= 0.08 and (has_battle_hud or not has_choice_text):
            return 0.0, {"veto": "battle_hand_row", "hand_edge": round(hand_edge, 4),
                         "choice_count": len(choice_targets)}

        # Veto: 局内事件/剧情对白台词（右下角有 SPACE 推进提示且无真实选项强词/无 ENTER -> 应由剧情对白按 SPACE 推进，不该按 1）
        has_space_hint = any(
            (getattr(t, "text", "") or "").strip().upper() == "SPACE"
            and t.center_rel[0] >= 0.85 and t.center_rel[1] >= 0.80
            for t in ocr_targets
        )
        strong_choice_words = (
            "分享", "資訊", "资讯", "靈光", "灵光", "鎏光", "光一罔", "光一閣", "光一閃", "光一闪",
            "裝備", "装备", "裝备", "稀有", "傳說", "傅説", "传说",
            "搜索", "前進", "前进", "選擇", "选择", "調查", "调查", "無視", "无视",
            "搜查", "拾取", "採集", "采集", "航點", "航点", "啟用", "启用",
            "移除", "複製", "复制", "卡牌", "信用點", "信用点", "獻上", "献上",
            "銘記", "铭記", "铭记", "洗清", "最大HP", "隨機", "随機", "随机", "替代品",
        )
        has_strong_choice = any(k in t.text for t in choice_targets for k in strong_choice_words)
        if has_space_hint and (not has_strong_choice) and ("ENTER" not in text_corpus.upper()):
            score -= 55.0

        return max(0.0, min(100.0, score)), {"choice_count": len(choice_targets),
                                             "hand_edge": round(hand_edge, 4)}

    # -------------------------------------------------------------
    # 2.5 EPIPHANY_HERO (灵光一闪选战斗员: 請選擇欲獲得【靈光一閃】的戰鬥員)
    # -------------------------------------------------------------
    @classmethod
    def eval_epiphany_hero(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        h, w = img_bgr.shape[:2]

        # Veto if this is an event choice bubble with "分享資訊" or "所選戰鬥員" or "隨機戰鬥員" (e.g. 可疑的大鍋)
        if any(k in text_corpus for k in [
            "分享資訊", "分享资讯", "所選戰鬥員", "所选战斗员",
            "隨機戰鬥員", "随机战斗员", "隨机戰鬥員", "随機戰鬥員", "随機戟", "隨機戟",
        ]):
            return 0.0, {"veto": "event_choice_text"}

        # Veto: 若无明确选人提示词（請選擇/欲獲得/欲得/欲獲）却命中 >=2 个事件奖励词，直接否决（防止「可疑的大鍋」等事件选项含「戰鬥員」+「靈光一閃」误判）
        _has_hero_prompt = any(k in text_corpus for k in ("欲獲得", "欲获得", "請選擇", "请选择", "撑欲瘦得", "摆欲得", "摆欲", "欲得", "欲獲"))
        _event_reward_words_early = ("最大HP", "友軍", "壓力", "压力", "減少", "减少", "增加", "稀有", "傳說", "传说", "裝備", "装备", "隨機", "随機", "随机", "獲得裝備", "获得装备", "翻倒", "品嘗", "跟隨")
        if not _has_hero_prompt and sum(1 for k in _event_reward_words_early if k in text_corpus) >= 2:
            return 0.0, {"veto": "event_choice_rewards"}

        # Veto: 卡牌奖励分配界面不是灵光一闪选人
        if any(k in text_corpus for k in ["欲領取", "欲领取", "欲取卡牌", "撑欲取", "撐欲取", "領取卡牌", "领取卡牌"]):
            return 0.0, {"veto": "card_reward_assign_screen"}

        # Feature 1: Prompt text keywords ("請選擇欲獲得【靈光一閃】的戰鬥員")
        # OCR 变体（2026/12/19 14:21 实锤）：该界面低对比度时只读出底部提示
        #   '摆欲得' + '（光一閣】'（= 請選擇欲獲得【靈光一閃】的戰鬥員），必须容忍变体。
        # 2026/12/19 17:53 实机：选人提示被读成「撰摆欲得 【光一閣】的冒」「【雾光一閣】E 的闺冒」——
        #   既可能是「欲得…光一閣」完整变体，也可能只剩「【光一閣】/雾光一閣 + 的冒/闺冒/戟闺」残字。
        #   对残字帧同样要认出是选人界面（否则 UNKNOWN 静默卡死）。
        _variant_tail = any(k in text_corpus for k in ["的冒", "的闺冒", "的閨冒", "的戟闺", "的戟問", "戟闺", "戟閨", "戟問", "戳闺", "戳閨", "戟闺冒", "戟罔", "的罔"])
        _variant_dream = any(k in text_corpus for k in ["光一閣", "光一阁", "【光一", "【雾光", "【霧光", "雾光一", "霧光一", "靈光一", "灵光一", "靈光一閃", "灵光一闪"])
        if _variant_tail and _variant_dream:
            return 85.0, {"variant": "fragment_hero_select"}
        has_epiphany_word = any(k in text_corpus for k in ["靈光一閃", "灵光一闪", "靈光", "灵光", "一閃", "一闪", "【靈光一】", "靈光一", "光一閣", "光一阁", "【光一", "光一閣】", "光一", "雾光一", "霧光一", "雾光", "霧光"])
        has_hero_word = any(k in text_corpus for k in ["戰鬥員", "战斗员", "欲獲得", "欲获得", "請選擇", "请选择", "的眞", "撑欲瘦得", "摆欲得", "摆欲", "欲得", "欲獲", "的冒", "的闺冒", "的閨冒", "的闺", "的閨", "的戟闺", "的戟問", "戟闺", "戟問", "戳闺"])
        # 2026/12/25 实机取证修复（可疑的大鍋 播種進化 事件）：
        # 事件选项「隨機1張卡牌靈光一閃」+「獲得隨機稀有~傳說裝備」会同时命中 has_epiphany_word 与单字「獲」，
        # 让 eval_epiphany_hero 误拿 65 分，与 EVENT(75) 仅差 10 分导致 UNKNOWN 卡死。
        # 当存在明显事件选项词且无任何「欲獲/欲得/戰鬥員/請選擇」选人提示时，直接否决。
        _event_reward_words = ("最大HP", "友軍", "壓力", "压力", "減少", "减少", "稀有", "傳說", "传说", "裝備", "装备", "隨機", "随機", "随机")
        if not has_hero_word and sum(1 for k in _event_reward_words if k in text_corpus) >= 2:
            return 0.0, {"veto": "event_choice_rewards"}
        if has_epiphany_word and has_hero_word:
            score += 85.0
        elif has_epiphany_word and any(k in text_corpus for k in ["戰", "战", "獲", "获"]):
            score += 65.0

        # Feature 2: Orange confirm button at bottom right (rx: 0.82~0.96, ry: 0.88~0.96)
        crop_btn = img_bgr[int(0.85 * h):int(0.98 * h), int(0.75 * w):int(0.98 * w)]
        if crop_btn.size > 0:
            hsv = cv2.cvtColor(crop_btn, cv2.COLOR_BGR2HSV)
            mask_o = cv2.inRange(hsv, np.array([8, 120, 120]), np.array([25, 255, 255]))
            if np.count_nonzero(mask_o) >= 2000:
                score += 20.0

        # Feature 3: Golden light bulb glow on top-middle combatant (rx: 0.45~0.55, ry: 0.05~0.25)
        crop_bulb = img_bgr[int(0.05 * h):int(0.25 * h), int(0.42 * w):int(0.58 * w)]
        if crop_bulb.size > 0:
            hsv_bulb = cv2.cvtColor(crop_bulb, cv2.COLOR_BGR2HSV)
            mask_yellow = cv2.inRange(hsv_bulb, np.array([15, 120, 150]), np.array([35, 255, 255]))
            if np.count_nonzero(mask_yellow) >= 300:
                score += 15.0

        return max(0.0, min(100.0, score)), {}

    # -------------------------------------------------------------
    # 3. EPIPHANY_CARDS (局内灵光一闪 3选1 选牌界面)
    # -------------------------------------------------------------
    @classmethod
    def eval_epiphany_cards(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0

        # Must NOT be an event choice bubble with "分享資訊" or "所選戰鬥員"
        if any(k in text_corpus for k in ["分享資訊", "分享资讯", "所選戰鬥員", "所选战斗员"]):
            return 0.0, {"veto": "event_choice_text"}

        # Veto: 零号系统与法典界面绝非局内灵光一闪选牌！
        if any(k in text_corpus for k in ["零號系統", "零号系统", "零号系統", "零號系统", "選擇法典", "选择法典", "撐法典", "撑法典", "選撑法典"]):
            return 0.0, {"veto": "system_zero_codex"}

        # Veto: 卡牌奖励分配战斗员界面不是 3选1 选牌！
        if any(k in text_corpus for k in ["欲領取", "欲领取", "欲取卡牌", "撑欲取", "撐欲取", "領取卡牌", "领取卡牌"]):
            return 0.0, {"veto": "card_reward_assign_screen"}

        # Feature 1: Prompt words
        if "長按卡牌" in text_corpus or "长按卡牌" in text_corpus:
            score += 70.0
        # 2026/12/19 17:53 实机实锤：「灵光一闪·选人」界面的提示被 OCR 读成
        #   「撰摆欲得 【光一閣】的冒」（= 請選擇欲獲得【靈光一閃】的戰鬥員）。
        # 旧版为容忍「撰摆您的命谨」加入了裸关键词「撰摆」→ 误命中「撰摆欲得」→ 给选牌 90 分，
        # 压过 EPIPHANY_HERO 的 85 分且分差仅 5 → 被 margin 门控打回 UNKNOWN 卡死。
        # 修正：① 裸「撰摆」不再作为命运判据；② 明显是"欲獲得…戰鬥員/的冒(的戰鬥員残字) + 光一閣"的选人文本直接让位。
        _is_hero_select_text = any(k in text_corpus for k in ("的冒", "的閨冒", "的闺冒", "的戟闺", "的戟問", "戟闺", "戟閨", "戟問", "戳闺", "戰鬥員", "战斗员")) and any(
            k in text_corpus for k in ("欲得", "欲獲", "欲获", "瘦得", "光一閣", "光一阁", "【光一", "靈光一", "灵光一")
        )
        if _is_hero_select_text:
            return 0.0, {"veto": "epiphany_hero_select_text"}
        if any(k in text_corpus for k in [
            "欲觸發靈光一閃", "欲触发灵光一闪", "觸發靈光一閃", "触发灵光一闪",
            "欲發靈光", "欲发灵光", "欲觸發", "欲触发"
        ]) or (
            any(k in text_corpus for k in ["選擇卡牌", "选择卡牌"]) and any(k in text_corpus for k in ["SPACE", "CAPS", "靈光一閃", "灵光一闪"])
        ):
            score += 90.0
        elif any(k in text_corpus for k in ["請選擇靈光一閃效果", "请选择灵光一闪效果", "選擇靈光一閃效果", "选择灵光一闪效果"]):
            score += 80.0
        elif any(k in text_corpus for k in ["選擇您的命運", "选择您的命运", "您的命運", "您的命运", "選擇命運", "选择命运", "欲適用的命運", "欲适用的命运", "您的命", "你的命", "選摆你的命", "选摆你的命", "撰摆你的命", "選擇你的命運", "选择你的命运", "你的命運", "你的命运", "命谨", "命謹", "撰摆您的命", "撰摆命运", "撰摆命運", "撰摆您的"]):
            score += 90.0
        elif any(k in text_corpus for k in ["命運卡牌", "命运卡牌", "命運效果", "命运效果"]) and any(k in text_corpus for k in ["ENTER", "F1", "AP1", "確認", "确认"]):
            score += 85.0
        elif any(k in text_corpus for k in ["靈光一閃", "灵光一闪", "靈光一", "灵光一", "靈光", "灵光"]) and any(k in text_corpus for k in ["查看內容", "查看内容", "CAPS", "效果選擇"]):
            score += 75.0

        # Feature 2: Center card layout
        center_cards = [t for t in ocr_targets if 0.28 <= t.center_rel[1] <= 0.65]
        if len(center_cards) >= 3 and score >= 40:
            score += 20.0

        # Feature 3（形状优先，主人定的原则）：**三列等距卡牌**布局。
        # 不依赖 OCR 关键字——实测 OCR 会把这些认歪：
        # 「請選擇欲領取卡牌的戰鬥員」-> '撑欲取卡牌的戟国眞'、「長按卡牌以查看資訊」-> '長按卡牌以查看餐讯'、
        # 「選擇3張隨機中立稀有～傳說卡」-> '摆3张随機中立稀有～傅説卡'。
        # 目前只作为**加分/兜底**（+30，不足以单独过 50 分门槛）：要单独成判还需要更强的形状证据，
        # 等 fixtures_auto 收到"关键字被认歪"的真实帧后再调权重。
        layout = card_layout(ocr_targets)
        if layout['ok']:
            score += 30.0

        return max(0.0, min(100.0, score)), {'card_layout': layout}

    # -------------------------------------------------------------
    # 4. BATTLE (战斗中)
    # -------------------------------------------------------------
    @classmethod
    def eval_battle(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det: Dict[str, Any] = {}
        h, w = img_bgr.shape[:2]

        # 2026/12/19 18:07 实机：游戏窗口标题「卡厄思梦境」（左上角 rx≈0.08, ry≈0.03）有时会进入整屏 OCR 文本，
        # 而下面 lobby 否决表含裸词「卡厄思」→ 真战斗画面被 non_battle_lobby_screen 误否决成 0 分，
        # 路由卡在 UNKNOWN 35 静默不出牌。先把品牌标题从战斗判定的文本/目标里剥掉；
        # 真正的大厅/零号系统页面仍有「零號系統/選擇法典/方舟都市/戰鬥員/出擊/賽季」等其它词兜底否决。
        _brand_kws = ("卡厄思梦境", "卡厄思夢境")
        _brand_targets = [t for t in (ocr_targets or []) if any(b in (getattr(t, "text", "") or "") for b in _brand_kws)]
        if _brand_targets:
            text_corpus = " ".join((getattr(t, "text", "") or "") for t in (ocr_targets or []) if t not in _brand_targets)
            ocr_targets = [t for t in (ocr_targets or []) if t not in _brand_targets]
        elif any(b in text_corpus for b in _brand_kws) and not (ocr_targets or []):
            for _b in _brand_kws:
                text_corpus = text_corpus.replace(_b, " ")

        # 2026/12/25 实机取证（_last_unknown_tie.png）：关卡结算页右上橙色 XP 条 + LV.56 +100(107650/308000)，
        # 底部奖励图标行边缘密度达 0.0891 且 XP 分数匹配 \d+/\d+，导致 eval_battle 误拿 90 分压过 SETTLEMENT(80)！
        if (
            (any(k in text_corpus for k in ("LV.", "Lv.", "LV"))
             or bool(re.search(r"\+\d+\s*[（(]\s*\d+\s*/\s*\d+", text_corpus)))
            and find_horizontal_bars(img_bgr, "orange", region=(0.55, 0.08, 1.0, 0.30))
        ):
            return 0.0, {'veto': 'xp_settlement_screen'}

        # 否决：裝備二选一 / 装备分配界面含【提煉】【獨特卡牌平均費用】及装备说明里的「回合」字样，绝不能误判战斗中！
        refine_crop = img_bgr[int(0.88 * h):int(0.95 * h), int(0.58 * w):int(0.77 * w)]
        refine_hsv = cv2.cvtColor(refine_crop, cv2.COLOR_BGR2HSV) if refine_crop.size > 0 else None
        pink_px = (
            int(np.count_nonzero(cv2.inRange(refine_hsv, np.array([150, 70, 100]), np.array([180, 255, 255]))))
            if refine_hsv is not None
            else 0
        )
        has_refine_hsv = (pink_px >= 25000)
        _tc_no_box = re.sub(r"提[煉炼烦練]匣", "", text_corpus)
        if has_refine_hsv or any(k in _tc_no_box for k in ("提煉", "提炼", "提烦", "提練", "獨特卡牌平均", "独特卡牌平均", "請選擇裝備", "请选择装备", "請選擇戰鬥員", "请选择战斗员")):
            return 0.0, {'veto': 'equip_refine_screen'}

        # 否决：戰鬥員列表/名册界面（2026/12/19 13:47 实锤）：
        #   一排排角色卡让底部边缘密度高达 0.135、顶部粉色头像条 boss_pink=0.078，
        #   OCR 把「戰鬥員列表」读成「戟闺眞列表」→ 拿到 80 分被误判成战斗，
        #   智能出牌把「德蕾莎/米卡/小春/等级60」当手牌盲按 82 轮。这里硬否决。
        _roster_markers = ("戰鬥員列表", "战斗员列表", "戟闺眞列表", "戟闺真列表", "戟闺真列表")
        if any(k in text_corpus for k in _roster_markers) or (
            "列表" in text_corpus
            and any(k in text_corpus for k in ("等級", "等级", "培育", "同步", "共鳴", "共鸣", "全部"))
        ):
            return 0.0, {'veto': 'roster_list_screen'}

        # 否决：航点/事件交互框（背景雪地裂纹会让 hand_edge>=0.08，且右上 R 亮着，但无 EP/回合/手牌计数）
        if any(k in text_corpus for k in ("航點", "航点", "用航點", "啟用航點", "启用航点")) and not (
            any(k in text_corpus for k in ("EP", "回合", "TURN", "連鎖結晶", "连锁结晶", "結束這回合", "结束这回合"))
            or bool(re.search(r"\d+/10|/10", text_corpus))
        ):
            return 0.0, {'veto': 'waypoint_event_screen'}

        # 否决：探索结果 / 战斗失败结算（探索結果 / 戰鬥失敗 / 信號消失 / 無新發現）
        if any(k in text_corpus for k in ("探索結果", "探索结果", "戰鬥失敗", "战斗失败", "信號消失", "信号消失", "無新發現", "无新发现")):
            return 0.0, {'veto': 'exploration_result_settlement'}

        # Feature 0（形状优先，主人定的原则）：**底部手牌成排 -> 边缘密度极高**。
        # 这是战斗界面最可靠的判据，因为它的文字根本不可靠：
        # 实测那一帧 OCR 把血量读成 `19431984`、地名读成 `劍之樂園`，
        # 而手牌是一叠带边框的卡牌 -> 底部中央边缘密度 **12.04%**，其它 17 张夹具最高 4.93%（2.4 倍余量）。
        hand_edge = edge_density(img_bgr, (0.15, 0.70, 0.78, 0.97))
        det['hand_edge'] = round(hand_edge, 4)
        if hand_edge >= 0.08:
            score += 55.0

        # 2026/12/20 18:58 实机 P0（修复 capture 后暴露）：局内互动事件选项画面（对白 + 底部两块宽选项框
        # 「[巧手] 撿起聖物砸出 / 收拾周圍後離開 / 獲得隨機稀有~傳說裝備」+ 场景里 F1/F2/F3 搜索气泡）。
        # 它沿用探索 HUD（左上 HP 2316/2316 ry=.04 → +50）且底部选项框把 hand_edge 顶到 .099 → +55
        # → BATTLE 100 与 局内互动事件 100 打平(分差0) → UNKNOWN 静默 25 分钟。没有 EP/回合文字、
        # 没有 NN/10 手牌计数、也没有「使用卡牌/結束這回合」；底部是带 離開/收拾/獲得隨機 文案的选项框。
        # 这不是战斗，硬否决交给事件选择器按 1/2/3/点选项。
        _battle_hud_text = any(k in text_corpus for k in (
            "回合", "結束這回合", "结束这回合", "可用的卡牌", "在手牌中", "連鎖結晶", "连锁结晶",
            "使用卡牌", "結束回合", "结束回合",
        ))
        _has_deck_counter = bool(re.search(r"\d+\s*/\s*10(?!\d)", text_corpus))
        _event_opt_kws = ("離開", "离开", "收拾", "撤出", "褪出", "退出", "獲得隨機", "获得随机", "獲得随機",
                          "成功時", "成功时", "巧手", "失敗時", "失败时",
                          "壓力", "压力", "強制獲得", "强制获得", "強制", "强制",
                          "靈光一閃", "灵光一闪", "轉換", "转换", "移除", "友軍", "友军")
        _event_opt_targets = [t for t in (ocr_targets or [])
                              if 0.65 <= getattr(t, "center_rel", (0.5, 0.0))[1] <= 0.95
                              and any(k in (getattr(t, "text", "") or "") for k in _event_opt_kws)]
        det['event_option_targets'] = len(_event_opt_targets)
        if (not _battle_hud_text) and (not _has_deck_counter) and _event_opt_targets:
            return 0.0, {"veto": "explore_event_choice_overlay", "event_options": len(_event_opt_targets),
                         "hand_edge": round(hand_edge, 4)}

        # 2026/12/20 18:28 实机 P0：战斗中已选中一张手牌、等待目标/确认的状态
        # （左下提示 ENTER 使用卡牌 / CAPS 確認卡牌資訊（OCR 常读成「确懿卡牌讯」）/ ESC 取消選擇）。
        # 该帧 OCR 把 HP 推到 ry=0.10、底部 06/10 没读到，只剩 hand_edge 的 55 分，
        # 与 EQUIP_ASSIGN(45) 分差 10<15 → UNKNOWN 静默 10 分钟（18:18–18:29）。
        # 「ENTER 使用卡牌」+ 取消/卡牌资讯提示是战斗选牌确认态专属的强证据（其它界面不会同时出现）。
        _use_card_hint = any(k in text_corpus for k in ("使用卡牌", "使用卡", "使用牌"))
        _cancel_or_info_hint = any(k in text_corpus for k in (
            "取消選", "取消选", "取消择", "確認卡牌", "确认卡牌", "確認卡友", "确认卡友",
            "確懿卡牌", "确懿卡牌", "确认卡牌讯", "確認卡牌訊", "確認卡牌資", "確認卡牌资",
        ))
        det['use_card_hint'] = bool(_use_card_hint)
        if _use_card_hint and _cancel_or_info_hint:
            score += 60.0
            det['hand_confirm_prompt'] = True

        # Feature 0b（形状）：Boss 血条 —— 顶部窄带里的红/粉色横向长条。
        # 实测该带占比 9.72%，其它界面最高 4.98%。
        boss_pink = hsv_ratio_multi(img_bgr, (
            ((145, 70, 110), (180, 255, 255)),      # 洋红/粉
            ((0, 70, 110), (12, 255, 255)),         # 红
        ), region=(0.40, 0.13, 0.80, 0.20))
        det['boss_pink'] = round(boss_pink, 4)
        if boss_pink >= 0.07:
            score += 25.0

        # Feature 1: Battle HUD elements (EP, 連鎖結晶, 回合, 结束回合确认弹窗) —— 文字已是辅助判据
        if any(k in text_corpus for k in ["結束這回合", "结束这回合", "可用的卡牌", "在手牌中", "不使用它們", "不使用它们"]):
            score += 80.0
        elif any(k in text_corpus for k in ["EP", "回合", "TURN", "連鎖結晶", "连锁结晶"]):
            score += 60.0

        # Feature 2: Top-right auto battle capsule (rx: 0.85~0.91, ry: 0.025~0.085)
        crop_top = img_bgr[int(0.025 * h):int(0.085 * h), int(0.85 * w):int(0.91 * w)]
        if crop_top.size > 0:
            hsv = cv2.cvtColor(crop_top, cv2.COLOR_BGR2HSV)
            mask_gold = cv2.inRange(hsv, np.array([14, 45, 140]), np.array([30, 255, 255]))
            if np.count_nonzero(mask_gold) >= 35 or np.mean(hsv[:, :, 1]) >= 35:
                score += 35.0

        # Feature 3: Team HP bar anchor at top-left [rx: 0.10~0.40, ry <= 0.08] (e.g. 805/805, 1943/1984)
        hp_match = any(
            re.search(r'\d+/\d+', getattr(t, 'text', ''))
            and 0.10 <= getattr(t, 'center_rel', (0, 0))[0] <= 0.40
            and getattr(t, 'center_rel', (0, 0))[1] <= 0.08
            for t in ocr_targets
        )
        if hp_match:
            score += 50.0
            det['has_hp_bar'] = True

        # Feature 4: Deck card counter at bottom-center [rx: 0.38~0.62, ry >= 0.90] (e.g. 00/10, 05/10)
        deck_match = any(
            re.search(r'\d+/10|/10', getattr(t, 'text', ''))
            and 0.38 <= getattr(t, 'center_rel', (0, 0))[0] <= 0.62
            and getattr(t, 'center_rel', (0, 0))[1] >= 0.90
            for t in ocr_targets
        )
        if deck_match:
            score += 50.0
            det['has_deck_counter'] = True

        # Feature 5: Combat shortcut key badges (E/R/K)
        combat_keys = any(
            getattr(t, 'text', '').strip() in ("E", "R", "K")
            and (getattr(t, 'center_rel', (0, 0))[0] >= 0.80 or getattr(t, 'center_rel', (0, 0))[1] >= 0.80)
            for t in ocr_targets
        )
        if combat_keys:
            score += 25.0
            det['has_combat_keys'] = True

        # Ambience HUD (HP bar at top-left and pause button at top-right) also exist during exploration.
        # Campfire sunset brick walls hit boss_pink >= 0.30 (up to 0.66) + top-right R key even when rest-fade hides labels.
        # Require hand card density, deck counter, or battle text so fade-in camp frames stay capped <= 45.0.
        has_combat_text = any(
            k in text_corpus for k in [
                "EP", "回合", "TURN", "連鎖結晶", "连锁结晶",
                "結束這回合", "结束这回合", "可用的卡牌", "在手牌中", "不使用它們", "不使用它们",
            ]
        )
        has_ek_key = any(
            getattr(t, 'text', '').strip() in ("E", "K")
            and (getattr(t, 'center_rel', (0, 0))[0] >= 0.80 or getattr(t, 'center_rel', (0, 0))[1] >= 0.80)
            for t in ocr_targets
        )
        has_real_combat_evidence = (
            hand_edge >= 0.07
            or deck_match
            or has_combat_text
            or (has_ek_key and hand_edge >= 0.05)
        )
        if boss_pink >= 0.30 and hand_edge < 0.06:
            score = min(score, 35.0)
        elif not has_real_combat_evidence:
            score = min(score, 35.0)

        # Veto: Settlement screen (including post-battle ENTER ▷ 結算 summary where 戰鬥\n結束 is vertical-split as left-edge 結束/结束)
        has_bottom_settle = any(
            any(k in (getattr(t, 'text', '') or '') for k in ["結算", "结算"])
            and getattr(t, 'center_rel', (0, 0))[0] >= 0.78
            and getattr(t, 'center_rel', (0, 0))[1] >= 0.82
            for t in (ocr_targets or [])
        )
        has_left_end = any(
            any(k in (getattr(t, 'text', '') or '') for k in ["結束", "结束"])
            and getattr(t, 'center_rel', (0, 0))[0] <= 0.10
            and 0.35 <= getattr(t, 'center_rel', (0, 0))[1] <= 0.65
            for t in (ocr_targets or [])
        )
        if any(k in text_corpus for k in [
            "戰鬥結束", "战斗结束", "獲得分數", "获得分数", "VICTORY",
            "未顯現的靈光", "未显现的灵光", "未无現的靈光", "信用點數", "信用点数", "信用點数",
        ]) or (has_bottom_settle and (not has_real_combat_evidence or has_left_end or "信用" in text_corpus or "復製" in text_corpus or "複製" in text_corpus)):
            return 0.0, {"veto": "settlement_screen"}

        # Veto: 卡牌选择/奖励界面。这类界面的 OCR 噪声里常含 "EPENFT" 之类，
        # 会被上面的 "EP" 子串命中而误判成战斗中（实测「卡牌獎勵」界面因此拿到 60 分，
        # 与「灵光一闪选牌」70 分只差 10 -> 分差不足 -> 掉进 UNKNOWN 乱点）。
        if any(k in text_corpus for k in ["長按卡牌", "长按卡牌", "欲獲得的卡牌", "欲获得的卡牌",
                                          "卡牌獎勵", "卡牌奖励", "欲獲得", "卡牌以查看"]):
            return 0.0, {"veto": "card_choice_screen"}

        # Veto: 移除卡牌事件界面（请选择1张欲移除的卡牌）
        if any(k in text_corpus for k in ["欲移除的卡牌", "欲移除", "移除的卡牌", "移除卡牌", "移除1張", "移除1张"]):
            return 0.0, {"veto": "card_remove_screen"}

        # Veto: 命运选择界面（選擇您的命運 / 您的命運 / 命运3选1；排除手牌名含"命運"如吞噬命運之花时的战斗结束确认框）
        if not any(k in text_corpus for k in ["結束這回合", "结束这回合", "可用的卡牌", "在手牌中", "吞噬命運"]) and (
            any(k in text_corpus for k in ["選擇您的命運", "选择您的命运", "您的命運", "您的命运", "選擇命運", "选择命运"]) or (
                any(k in text_corpus for k in ["命運", "命运"]) and any(k in text_corpus for k in ["ENTER", "F1", "AP1", "確認", "确认"])
            )
        ):
            return 0.0, {"veto": "fate_select_screen"}

        # Veto（2026/12/19 18:15 实机卡死）：灵光强化卡「单卡展示弹窗」——顶部居中「靈光一罔」+ 卡面描述
        #   「持1回合…技能…」被旧逻辑当战斗 HUD 文本给 60 分 → 智能出牌盲按 1~10/E 20 轮全被弹窗吃掉。
        #   展示弹窗没有手牌计数、没有左上 HP 数字、没有 F1/F2/F3/CTRL 键位（见 is_epiphany_reveal_popup）。
        if is_epiphany_reveal_popup(text_corpus, ocr_targets):
            return 0.0, {"veto": "epiphany_reveal_popup"}

        # Veto（2026/12/19 18:48 实机卡死 17+ 轮）：装备详情/属性预览弹窗（第二手段/天使之環 + 攻擎力/防力 +
        #   ENTER 返回 + 蜀特卡牌平均费用）被描述文字骗到 60 分 → 智能出牌每 10 秒空按 10 张牌 + E。
        if is_equip_detail_popup(text_corpus, ocr_targets):
            return 0.0, {"veto": "equip_detail_popup"}

        # Veto（2026/12/19 19:07 实机卡死）：Boss 战后「請選擇要複製卡牌的戰鬥員」选人界面。
        #   线上 OCR 漏「製」「員」读成 `睛摆要複卡牌的国冒` + ENTER → 旧字面关键词全落空 →
        #   这里被手牌边缘/背景打 55 分 → handle_battle 无战斗证据拒绝出牌 → 静默 10 轮安全停止。
        if is_copy_card_hero_screen(text_corpus, ocr_targets):
            return 0.0, {"veto": "copy_card_hero_screen"}

        # Veto（2026/12/19 20:14 实机卡死 10 轮）：「卡牌復製完成」双卡面展示弹窗。
        #   顶部居中标题 + 两张卡面（技能/生成3張劍穗/已復製）→ 被误当战斗 100 分 → 盲出牌 10 轮；
        #   实测 ENTER 一次即关闭，回到战后结算奖励画面。
        if is_copy_complete_popup(text_corpus, ocr_targets):
            return 0.0, {"veto": "copy_complete_popup"}

        # Veto（2026/12/19 21:16 实机卡死 10 轮）：「記憶加工」三选一强化界面。
        #   卡面「以攻擊卡牌進行全體攻擊3次時…」被当战斗文案 → 100 分；底部「免費」被误认
        #   「繼續進行」→ 空按 ENTER 10 次。
        if is_memory_process_screen(text_corpus, ocr_targets):
            return 0.0, {"veto": "memory_process_screen"}

        # Veto: 零号系统/卡厄思分支/大厅/探索度界面（背景科技台座边缘密度高，但包含零号系统/法典/探索度文字）
        if any(k in text_corpus for k in ["零號系統", "零号系统", "零號", "零号", "選擇法典", "选择法典", "法典紀錄", "備援協議", "卡厄思顯現", "卡厄思显现", "卡厄思", "方舟都市", "戰鬥員", "出擊", "探索度", "獎勵資訊", "奖励资讯", "未知區域", "未知区域"]):
            return 0.0, {"veto": "non_battle_lobby_screen"}

        # Veto: 装备重铸界面
        if any(k in text_corpus for k in ["重鑄", "重铸", "重裝備", "重装备", "重装備", "神之錘", "神之锤", "神之鈺", "神之", "重新整理", "欲套用"]):
            return 0.0, {"veto": "equip_reforge_screen"}

        # Veto: 灵光一闪触发选牌界面
        if any(k in text_corpus for k in ["欲觸發", "欲触发", "欲發靈光", "欲发灵光", "觸發靈光", "触发灵光"]):
            return 0.0, {"veto": "epiphany_trigger_card_screen"}

        # Veto: 篝火安全区 / 德朗商店界面（黄昏红砖建筑落在顶部 ry=0.13..0.20 会误触 boss_pink，
        # 且安全区右上角 R 图标与左上角队血条同样常亮，必须用营地/商店专属文字硬否决）
        if not any(k in text_corpus for k in ["結束這回合", "结束这回合", "可用的卡牌", "在手牌中", "連鎖結晶", "连锁结晶"]) and (
            any(k in text_corpus for k in [
                "德朗商店", "安全區域", "安全区",
                "使用商店並不會消耗次數", "使用商店并不会消耗次数", "使用商店",
                "剩餘次數", "剩余次数", "已購買過", "已购买过",
            ]) or (
                any(k in text_corpus for k in ["休息", "体息"])
                and any(k in text_corpus for k in ["免費", "免费", "無法使用", "无法使用", "HP恢復", "HP恢复", "冥想", "訓練", "訓鍊", "跳過", "跳过"])
            ) or (
                any(k in text_corpus for k in ["冥想", "訓練", "訓鍊"])
                and any(k in text_corpus for k in ["免費", "免费", "休息", "体息", "安全區域", "安全区", "德朗商店"])
            ) or (
                any(k in text_corpus for k in ["無法使用", "无法使用"])
                and any(k in text_corpus for k in ["免費", "免费"])
            )
        ):
            return 0.0, {"veto": "camp_shop_safe_area"}

        # 2026/12/22 18:41 实机 P0（卡死守卫 ESC 振荡，人工止损）：章节内「节点分岔选择」画面（右侧上/下两张 3D 地块卡片
        #   带①②箭头、左下青色缩略路线图、左上队伍 HP 2840/2840、右上 CTRL；没有手牌/EP/回合/使用卡牌等任何战斗 HUD）。
        #   本帧 eval_roguelike_map=100（暗青面板 .49 + 节点模板 .743 + 青色箭头 .95×2）没有问题；
        #   但 eval_battle 同样误拿 100：底部手牌带 (0.15,0.70,0.78,0.97) 把左下小地图+3D 地块轮廓当成手牌边缘 hand_edge=.112→+55，
        #   加上探索/选路共用的左上 HP 条 2840/2840→+50，clamp 到 100 → 与选路并列 margin=0 → ScenePool 门禁返回 UNKNOWN。
        #   手牌边缘密度、HP 条都是地图/探索共用特征，不能单独当战斗专属证据。
        #   修：仅当画面**没有任何战斗专属证据**、且肉鸽选路评估本身是强证据(>=80，含双箭头与节点模板)时，给 BATTLE 硬否决，
        #   把画面交回 肉鸽选路（不放松 min_margin / 不做并列优先）。有任一战斗专属证据（牌数/EP/回合/使用卡牌/敌方红条/E·K 键等）
        #   一律不否决，避免临场动画/刚发牌/带锁 AUTO 战斗被误杀。
        # 2026/12/25 实机 P0（20261224-201048_UNKNOWN_未知巡航_stuck6）：三分支肉鸽选路右侧红色剑旗落在
        #   boss_pink 采样带 (0.40..0.80, 0.13..0.20) 触发 boss_pink=0.076 (>=0.07)，绕过了下面的地图复核否决。
        #   真正的 Boss 战必有手牌/EP/回合/E·K 键等文字或计数证据，绝不会同时出现左下暗青路线图 >=0.25 + 选路 100 分。
        _combat_exclusive = bool(
            _battle_hud_text or _has_deck_counter or deck_match or has_combat_text
            or _use_card_hint or has_ek_key
        )
        if score >= 50.0 and not _combat_exclusive:
            # 便宜预筛：只有左下小地图那种「暗青面板」占比很高时才复核地图评估器（避免给普通战斗帧增加模板匹配耗时）。
            _mcrop = img_bgr[int(0.62 * h):int(0.98 * h), int(0.01 * w):int(0.42 * w)]
            _mcy = 0.0
            if _mcrop.size > 0:
                _mhsv = cv2.cvtColor(_mcrop, cv2.COLOR_BGR2HSV)
                _mm = cv2.inRange(_mhsv, np.array([80, 60, 35]), np.array([105, 255, 150]))
                _mcy = float(np.count_nonzero(_mm)) / float(_mm.size)
            det["map_panel_cyan"] = round(_mcy, 4)
            if _mcy >= 0.25:
                _map_score, _map_det = cls.eval_roguelike_map(img_bgr, text_corpus, ocr_targets)
                if _map_score >= 80.0:
                    det["veto"] = "rogue_map_node_choice_overrides_battle"
                    det["map_cross_score"] = round(float(_map_score), 1)
                    det["map_cross_detail"] = {k: _map_det.get(k) for k in ("mini_map_score", "mini_map_tpl", "cyan_ratio") if k in _map_det}
                    return 0.0, det

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 5. CAMP_SHOP (营地与商店安全区)
    # -------------------------------------------------------------
    @classmethod
    def eval_camp_shop(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0

        if any(k in text_corpus for k in ["休息 (免費)", "休息(免費)", "安全區域", "安全区", "德朗商店"]) or (
            any(k in text_corpus for k in ["移除卡牌", "剩餘次", "剩余次", "售罄", "售馨", "F5"])
            and any(k in text_corpus for k in ["離開", "离开", "免費", "免费", "特價", "特价", "售罄", "售馨", "F5", "ESC", "F1"])
        ) or (
            any(k in text_corpus for k in ["休息", "体息"])
            and any(k in text_corpus for k in ["無法使用", "无法使用", "訓練", "訓鍊", "训练", "冥想"])
        ) or (
            any(k in text_corpus for k in ["無法使用", "无法使用"])
            and any(k in text_corpus for k in ["免費", "免费"])
        ):
            score += 90.0
        elif any(k in text_corpus for k in ["HP恢復", "HP恢复", "壓力恢復", "压力恢复"]) and any(k in text_corpus for k in ["確認", "确认", "取消"]):
            score += 90.0
        elif "營地" in text_corpus or "营地" in text_corpus:
            score += 55.0

        if any(k in text_corpus for k in ["EP", "連鎖結晶", "故事"]):
            score -= 60.0

        return max(0.0, min(100.0, score)), {}

    # -------------------------------------------------------------
    # 6. EQUIP_ASSIGN (获得装备分配)
    # -------------------------------------------------------------
    @classmethod
    def eval_equip_assign(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        h, w = img_bgr.shape[:2]

        # Veto: 灵光一闪触发选牌界面不是装备分配
        if any(k in text_corpus for k in ["欲觸發", "欲触发", "欲發靈光", "欲发灵光", "觸發靈光", "触发灵光"]):
            return 0.0, {"veto": "epiphany_trigger_card_screen"}

        # Veto: 梦境模式与治疗中心不是装备分配
        if any(k in text_corpus for k in ["夢境模式", "梦境模式", "治療中心", "治疗中心", "深層創傷", "深层创伤", "消除記憶", "消除记忆"]):
            return 0.0, {"veto": "dream_or_treatment_screen"}

        # Veto: 局内事件选项界面（出现选项气泡且无装备槽/点数/分配提示）绝非装备分配
        has_event_clues = any(w in text_corpus for w in ["詢問", "询问", "競技場", "竞技场", "【競技場", "【竞技场"]) or (
            any(w in text_corpus for w in ["獲得獎勵", "获得奖励"]) and any(w in text_corpus for w in ["資訊", "资讯", "事件", "對話", "对话"])
        )
        if has_event_clues and not any(w in text_corpus for w in ["120pt", "pt", "請選擇", "请选择", "選擇戰鬥員", "选择战斗员", "選擇裝備", "选择装备", "重鑄裝備", "神之錘"]):
            return 0.0, {"veto": "event_choice_screen"}

        crop_red = img_bgr[int(0.88 * h):int(0.97 * h), int(0.55 * w):int(0.75 * w)]
        if crop_red.size > 0:
            hsv = cv2.cvtColor(crop_red, cv2.COLOR_BGR2HSV)
            m1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([170, 100, 100]), np.array([180, 255, 255]))
            if np.count_nonzero(m1 | m2) >= 1500:
                score += 45.0

        reforge_god_kws = [
            "重鑄裝備", "重装备", "重装備", "重新整理", "欲套用",
            "神之錘", "神之锤", "神之鈺", "神之槌", "使用神之", "強化的裝備", "强化的装备", "强化的装備"
        ]
        _ea_no_box = re.sub(r"提[煉炼烦練]匣", "", text_corpus)
        if any(k in _ea_no_box for k in [
            "選擇戰鬥員", "选择战斗员", "請選擇戰鬥員", "请选择战斗员",
            "選擇裝備", "选择装备", "請選擇裝備", "请选择装备", "请摆装備", "請擺裝備",
            "提煉", "提炼", "提烦", "提練", "0/120pt", "130pt", "140pt", "150pt",
            "欲領取卡牌", "欲领取卡牌", "撑欲取卡牌", "撐欲取卡牌",
        ] + reforge_god_kws) or re.search(r"\d+/\d+pt", _ea_no_box, re.IGNORECASE):
            score += 55.0
        elif any(k in text_corpus for k in ["裝備", "装备", "装備"]) and score >= 40:
            score += 30.0

        # Feature: 「選擇欲領取卡牌的戰鬥員」/ 装备分配 这类界面，右侧有三行战斗员，
        # 每行左侧都有一个「等級」标签 —— 这是比文字关键字更稳的结构特征
        # （实测 OCR 会把「請選擇欲領取卡牌的戰鬥員」认成 '撑欲取卡牌的戟国眞'，关键字根本命中不了）。
        level_labels = [t for t in ocr_targets
                        if t.center_rel[0] > 0.35 and any(k in t.text for k in ["等級", "等级", "等摄", "等", "LV", "Lv"])]
        if len(level_labels) >= 2 or any(k in text_corpus for k in [
            "欲領取卡牌", "欲领取卡牌", "撑欲取卡牌", "撐欲取卡牌",
        ] + reforge_god_kws):
            score += 80.0

        return max(0.0, min(100.0, score)), {}

    # -------------------------------------------------------------
    # 7. STAGE_MAP (外层大地图选关)
    # -------------------------------------------------------------
    @classmethod
    def stage_map_shape(cls, img_bgr: np.ndarray, ocr_targets: list) -> Dict[str, Any]:
        """
        「外侧选关」的**形状特征**（与关键字无关，供 STAGE_MAP 加分、CUTSCENE 反否决共用）：

          - `bright`：浅色/雪白大地图背景占比（实测该界面中央 V≈211/S≈18，87.5% 像素又亮又不饱和；
            其它界面背景都偏暗）
          - `badge_rows`：`#0N` 关卡徽章分几行、最多一行有几个（选关界面是一排关卡胶囊）

        为什么要它：实测这个界面 OCR 只认出 `第1章 / 故事 / #04 / #05 / #06 / 关卡名`，
        「主線/章節/進行觀測」这些关键字一个都没有 → 只靠文字时 `外层选关` 只有 35 分，
        被 `剧情对白演出`(55，因为关卡名落进"对白行"竖带) 抢走路由 → 脚本去点屏幕中央。
        """
        bright = bright_ratio(img_bgr, region=(0.05, 0.20, 0.95, 0.90))
        badges = [t for t in ocr_targets if re.search(r'#\s?\d', t.text)]
        rows = group_rows(badges, y_tol=0.06)
        badge_row_max = max((len(r) for r in rows), default=0)
        return {'bright': round(bright, 4), 'badges': len(badges),
                'badge_rows': len(rows), 'badge_row_max': badge_row_max}

    @classmethod
    def eval_stage_map(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det = cls.stage_map_shape(img_bgr, ocr_targets)

        if any(k in text_corpus for k in ["進行觀測", "进行观测", "主線", "主线", "章節", "章节"]):
            score += 65.0
        if det['badges'] >= 1:
            score += 35.0

        # 形状特征（主判据）：浅色雪白大地图背景
        if det['bright'] >= 0.60:
            score += 35.0
        # 形状特征：一排关卡徽章（>=3 个在同一行）
        if det['badge_row_max'] >= 3:
            score += 25.0
        # 辅助：顶部章节标题
        if any("章" in t.text and t.center_rel[1] < 0.12 for t in ocr_targets):
            score += 15.0

        # Drawer check
        if any(k in text_corpus for k in ["進入", "进入", "關卡資訊", "关卡资讯"]):
            score += 30.0

        # Vetoes: rogue mini map
        tpl_sword = cls._get_template(str(Path("rogue") / "rogue_sword.png"))
        if tpl_sword is not None:
            h, w = img_bgr.shape[:2]
            scale = h / 576.0
            crop_map = img_bgr[int(0.62 * h):int(0.98 * h), int(0.01 * w):int(0.42 * w)]
            if crop_map.size > 0:
                ts = cv2.resize(tpl_sword, (0, 0), fx=0.22 * scale, fy=0.22 * scale)
                if crop_map.shape[0] >= ts.shape[0] and crop_map.shape[1] >= ts.shape[1]:
                    res = cv2.matchTemplate(crop_map, ts, cv2.TM_CCOEFF_NORMED)
                    _, max_v, _, _ = cv2.minMaxLoc(res)
                    if max_v >= 0.65:
                        score -= 90.0

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 8. CUTSCENE_DIALOG (纯剧情演出 / 对白推进)
    # -------------------------------------------------------------
    @classmethod
    def eval_cutscene_dialog(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        h, w = img_bgr.shape[:2]

        # Feature 1: Skip button [▷|] in top-right slot 1 (rx: 0.77~0.83, ry: 0.02~0.08)
        tpl_skip = cls._get_template("skip_btn.png")
        if tpl_skip is not None:
            scale = h / 576.0
            ts_s = cv2.resize(tpl_skip, (0, 0), fx=scale, fy=scale)
            crop_tr = img_bgr[int(0.02 * h):int(0.09 * h), int(0.76 * w):int(0.84 * w)]
            if crop_tr.shape[0] >= ts_s.shape[0] and crop_tr.shape[1] >= ts_s.shape[1]:
                res_s = cv2.matchTemplate(crop_tr, ts_s, cv2.TM_CCOEFF_NORMED)
                _, max_s, _, _ = cv2.minMaxLoc(res_s)
                if max_s >= 0.70:
                    score += 75.0

        # Feature 2: Skip modal popup
        if any(k in text_corpus for k in ["是否跳過", "是否跳过", "跳過劇情", "跳过剧情"]):
            score += 90.0

        # Feature 3: Dialogue text lines with no choice bubbles
        dialog_lines = [t for t in ocr_targets if 0.15 <= t.center_rel[1] <= 0.60]
        choice_lines = [t for t in ocr_targets if 0.65 <= t.center_rel[1] <= 0.95]
        if len(dialog_lines) >= 1 and len(choice_lines) == 0 and score < 50:
            score += 55.0

        # Feature 3b: 右下角出现 SPACE 推进提示（如肉鸽事件台词字幕，背景亮且文字在底部，无选项关键字）
        has_space_hint = any(
            (getattr(t, "text", "") or "").strip().upper() == "SPACE"
            and t.center_rel[0] >= 0.85 and t.center_rel[1] >= 0.80
            for t in ocr_targets
        )
        if has_space_hint and score < 60:
            score += 75.0

        # Feature 4（真机新增）：**黑底白字的剧情演出**。
        # 这游戏的剧情文本就是黑底白字，整图亮度跟"淡入淡出全黑帧"几乎一样
        # （实测黑底剧情 均值 6.4 / 过渡帧 3.3），原先被当成过渡帧 -> 脚本什么都不做
        # -> 看门狗超时 -> 硬停止（主人原话："对话的过程不去点跳过和快进，很麻烦"）。
        # 判据：整图**极黑**（均值 <=20；实测其它所有界面都 >=33.7）**且 有游戏文字**（排除脚本角标）。
        DARK_STORY_MAX_MEAN = 20.0
        mean, _std = blank_stats(img_bgr)
        game_texts = count_game_texts(ocr_targets)
        det = {"dark_story": False, "game_texts": game_texts, "mean": round(mean, 1)}
        if mean <= DARK_STORY_MAX_MEAN and game_texts >= 1:
            score += 70.0
            det["dark_story"] = True
            # 黑底时"下方有台词"再加一点（剧情台词通常在下方）
            if any(t.center_rel[1] >= 0.55 for t in ocr_targets if count_game_texts([t])):
                score += 10.0

        # Veto if event choices are present
        if len(choice_lines) >= 1 and any(k in t.text for t in choice_lines for k in ["分享", "資訊", "靈光", "裝備", "搜索", "前進"]):
            score -= 60.0

        # Veto: 这是"外侧选关"大地图（浅色背景 + 一排关卡徽章），不是剧情演出。
        # 这个误判真实发生过：关卡名落进"对白行"竖带 -> 剧情对白演出拿到 55 分抢走路由
        # -> 脚本去点屏幕中央（正确动作其实是点高亮节点上的 ▶）。
        shape = cls.stage_map_shape(img_bgr, ocr_targets)
        if shape['bright'] >= 0.60 and shape['badge_row_max'] >= 3:
            return 0.0, {"veto": "stage_map_shape", **shape}

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 9. SETTLEMENT_LOOT (战后结算与战利品)
    # -------------------------------------------------------------
    @classmethod
    def eval_settlement_loot(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det: Dict[str, Any] = {}
        h, w = img_bgr.shape[:2]

        # 2026/12/25 实机取证（20261225-101149_VICTORY_SETTLEMENT_stuck4 & 103724 B08 MVP 结算）：
        # 故事模式战斗任务抽屉（B01/B04）含「贏得戰鬥 / 15回合內取得戰鬥勝利 / 獎勵」+ 右下紫色【進入】，
        # 需否决交给 STAGE_MAP；但「3星胜利结算页」同样显示这三条星级条件，必须排除带 XP 条/MVP/下一個任務 的真结算页！
        _is_xp_or_mvp_settle = (
            any(k in text_corpus for k in ("MVP", "下一個任務", "下一个任务"))
            or (
                (any(k in text_corpus for k in ("LV.", "Lv.", "LV"))
                 or bool(re.search(r"\+\d+\s*[（(]\s*\d+\s*/\s*\d+", text_corpus)))
                and bool(find_horizontal_bars(img_bgr, "orange", region=(0.55, 0.08, 1.0, 0.30)))
            )
        )
        if not _is_xp_or_mvp_settle and any(k in text_corpus for k in ("委託人資訊", "委托人资讯", "贏得戰鬥", "赢得战斗", "回合內取得", "回合内取得")):
            return 0.0, {"veto": "story_combat_mission_drawer"}

        # Feature 0（形状优先，主人定的原则）：右上角**橙色横向进度条**（关卡奖励结算的 XP 条）。
        # 这是这个界面最干净的形状特征：实测「结算」界面 1 条，而"选关抽屉"0 条
        # （抽屉也有紫色宽按钮，所以光靠按钮颜色区分不开）。
        # 真机教训：这张结算图 OCR 只认出 'LV.50 / +100(13900/48000) / 罪之劇'，
        # 「確認/獲得/勝利」一个都没认出来 -> 旧逻辑只靠右下按钮给 50 分，
        # 被「局内互动事件」(65) 抢走路由 -> 脚本去点屏幕中央，结算永远做不完。
        bars = find_horizontal_bars(img_bgr, "orange", region=(0.55, 0.08, 1.0, 0.30))
        det['xp_bars'] = len(bars)
        if bars:
            score += 45.0

        # Feature 1: Orange or Purple bottom-right button（宽按钮；注意很多界面都有，故只给辅证分）
        crop_btn = img_bgr[int(0.85 * h):int(0.96 * h), int(0.75 * w):int(0.98 * w)]
        has_btn_color = False
        if crop_btn.size > 0:
            hsv = cv2.cvtColor(crop_btn, cv2.COLOR_BGR2HSV)
            mask_o = cv2.inRange(hsv, np.array([8, 120, 120]), np.array([25, 255, 255]))
            mask_p = cv2.inRange(hsv, np.array([125, 90, 120]), np.array([165, 255, 255]))
            if np.count_nonzero(mask_o) >= 2000 or np.count_nonzero(mask_p) >= 1500:
                has_btn_color = True
        det['bottom_right_button'] = has_btn_color
        if has_btn_color:
            score += 20.0 if bars else 50.0     # 有 XP 条时按钮是辅证；没有时仍按原来的强证据

        # Feature 2: Settlement keywords
        if any(k in text_corpus for k in [
            "戰鬥結束", "战斗结束", "獲得分數", "获得分数", "勝利", "胜利", "VICTORY",
            "信用點", "信用点", "結算", "结算", "未顯現的靈光", "未显现的灵光", "未无現的靈光",
            "復製卡牌", "複製卡牌", "复制卡牌",
        ]):
            score += 50.0
        elif any(k in text_corpus for k in ["獲得", "获得", "確認", "确认", "確定", "确定"]) and score >= 40:
            score += 25.0
        # 关卡奖励结算的其它辅助字样
        if any(k in text_corpus for k in ["獎勵", "奖励", "LV.", "Lv.", "LV"]) :
            score += 15.0
        if re.search(r"\+\d+\s*[（(]\s*\d+\s*/\s*\d+", text_corpus):
            score += 20.0

        # Veto 1: Never treat stage info drawer with "撤退" / "關卡資訊" as settlement!
        if any(k in text_corpus for k in ["撤退", "關卡資訊", "关卡资讯"]):
            score -= 80.0

        # Veto 2: 图像/系统设置弹窗（ESC误按打开）
        if any(k in text_corpus for k in ["圖像設定", "图像设定", "解析度", "分辨率", "全螢幕", "全屏幕", "水面反射", "陰影", "阴影", "顯示模式", "显示模式", "聲音設定", "声音设定"]):
            return 0.0, {"veto": "settings_dialog"}

        # Veto 3: 梦境模式、治疗中心、消除记忆绝非关卡结算
        if any(k in text_corpus for k in ["夢境模式", "梦境模式", "治療中心", "治疗中心", "消除記憶", "消除记忆"]):
            return 0.0, {"veto": "dream_or_treatment_screen"}

        # Veto 4: 配置队伍/登场怪物界面（非战胜结算画面）
        if any(k in text_corpus for k in ["配置隊伍", "配置队伍", "配置伍", "登場怪物", "登场怪物"]) and not any(k in text_corpus for k in ["戰鬥結束", "战斗结束", "VICTORY", "勝利", "胜利"]):
            return 0.0, {"veto": "team_config_screen"}

        # Veto 5: 开局神之祝福 / 命运三选一 / 局内事件选项（选项描述含「信用點」+ 紫色选项框，绝非战后结算）
        # 注意：战后结算摘要右上列表自带「未顯現的靈光一閃」，含「靈光一閃」子串，若已有结算/未显现/复制卡牌标记绝不能误杀！
        is_post_battle_summary = any(
            k in text_corpus for k in ["結算", "结算", "戰鬥結束", "战斗结束", "未顯現", "未显现", "未无現", "復製卡牌", "複製卡牌", "复制卡牌", "探索度分數"]
        )
        if not is_post_battle_summary and any(k in text_corpus for k in [
            "祝福", "靈光一閃", "靈光一闪", "靈光一罔", "灵光一闪",
            "移除1張", "移除2張", "移除1张", "移除2张", "對祝福表示", "選擇痛苦", "選摆痛苦",
            "獻上讚美", "献上讚美", "献上讀美", "銘記教誨", "銘記教", "铭記教", "铭记教",
            "獻上肉身", "献上肉身", "洗清罪刑", "温和的面容", "溫和的面容", "看穿真實", "看穿真实",
            "最大HP", "怪物的HP", "隨機中立", "随机中立",
        ]):
            return 0.0, {"veto": "blessing_or_event_screen"}

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 10. SYSTEM_ZERO_LOBBY (零号系统主界面)
    # -------------------------------------------------------------
    @classmethod
    def eval_system_zero_lobby(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det: Dict[str, Any] = {}

        # 区域1: 左上方标题区 (rx <= 0.30, ry <= 0.15) 必须有 "零號系統" / "零号系统"
        has_zero_title = any(
            any(k in t.text for k in ["零號系統", "零号系统", "零號", "零号", "系統", "系统"])
            and t.center_rel[0] <= 0.30 and t.center_rel[1] <= 0.15
            for t in ocr_targets
        ) or any(k in text_corpus for k in ["零號系統", "零号系统"])
        if has_zero_title:
            score += 45.0

        # 区域2: 右侧球形入口 (rx >= 0.70, 0.35 <= ry <= 0.60) 出现 "法典"
        has_codex_sphere = any(
            "法典" in t.text and t.center_rel[0] >= 0.70 and 0.35 <= t.center_rel[1] <= 0.60
            for t in ocr_targets
        ) or ("法典" in text_corpus)
        if has_codex_sphere:
            score += 45.0

        # 区域3: 左侧导航/状态文字
        if any(k in text_corpus for k in ["最高達成難度", "最高达成难度", "升级", "升級", "法典紀錄", "法典纪录", "備援協議", "备援协议"]):
            score += 15.0

        # 反向排他: 如果右下角有 "進入" / "进入" (rx >= 0.85, ry >= 0.85) 或左侧有 "選擇法典" -> 扣分(这是选法典页)
        has_enter_btn = any(
            any(k in t.text for k in ["進入", "进入"]) and t.center_rel[0] >= 0.85 and t.center_rel[1] >= 0.85
            for t in ocr_targets
        )
        if has_enter_btn or any(k in text_corpus for k in ["選擇法典", "选择法典", "選撑法典"]):
            score -= 90.0

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 11. CODEX_SELECT (零号系统法典选择)
    # -------------------------------------------------------------
    @classmethod
    def eval_codex_select(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det: Dict[str, Any] = {}

        # 区域1: 左上方包含 "選擇法典" / "选法典" / "選撑法典"
        has_select_title = any(
            any(k in t.text for k in ["選擇法典", "选择法典", "選撑法典", "法典"])
            and t.center_rel[0] <= 0.30 and 0.15 <= t.center_rel[1] <= 0.35
            for t in ocr_targets
        ) or any(k in text_corpus for k in ["選擇法典", "选择法典", "選撑法典"])
        if has_select_title:
            score += 40.0

        # 区域2: 左侧选项列表区域包含编号 (rx <= 0.25, 0.30 <= ry <= 0.85)
        has_nums = any(
            any(k in t.text for k in ["01", "02", "03", "70", "探索度"])
            and t.center_rel[0] <= 0.25 and 0.30 <= t.center_rel[1] <= 0.85
            for t in ocr_targets
        ) or any(k in text_corpus for k in ["01", "02", "03"])
        if has_nums:
            score += 30.0

        # 区域3: 右下角包含 "進入" / "进入" 按钮 (rx >= 0.85, ry >= 0.85)
        has_enter = any(
            any(k in t.text for k in ["進入", "进入"])
            and t.center_rel[0] >= 0.85 and t.center_rel[1] >= 0.85
            for t in ocr_targets
        ) or ("進入" in text_corpus or "进入" in text_corpus)
        if has_enter:
            score += 30.0

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 12. HOME_LOBBY (游戏大厅主界面)
    # -------------------------------------------------------------
    @classmethod
    def eval_home_lobby(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det: Dict[str, Any] = {}

        # 区域1: 右侧功能导航条 (rx >= 0.80, 0.15 <= ry <= 0.85)
        right_panel_hits = sum(
            1 for t in ocr_targets
            if t.center_rel[0] >= 0.80 and 0.15 <= t.center_rel[1] <= 0.85
            and any(k in t.text for k in ["出擊", "出击", "出擎", "模擬", "模拟", "模凝", "卡厄思", "方舟都市", "戰鬥員", "战斗员", "救援"])
        )
        if right_panel_hits >= 3:
            score += 70.0
        elif right_panel_hits >= 1:
            score += 45.0
        elif any(k in text_corpus for k in ["卡厄思", "方舟都市", "出擊", "出击", "模擬", "模拟"]):
            score += 35.0

        # 区域2: 顶部体力标识 (ry <= 0.15)
        top_bar_hits = any(
            any(k in t.text for k in ["/240", "F2", "F3", "等級", "等级", "Lv"])
            and t.center_rel[1] <= 0.15
            for t in ocr_targets
        )
        if top_bar_hits:
            score += 30.0

        # 反向排他: 若包含零号系统/选择法典，扣分
        if any(k in text_corpus for k in ["零號系統", "零号系统", "選擇法典", "选择法典"]):
            score -= 80.0

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 13. CHAOS_SELECT (卡厄思分支选择: 卡厄思顯現 vs 零號系統)
    # -------------------------------------------------------------
    @classmethod
    def eval_chaos_select(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det: Dict[str, Any] = {}

        # 区域1: 顶部标题栏包含 "卡厄思" (rx <= 0.30, ry <= 0.15)
        has_top_title = any(
            "卡厄思" in t.text and t.center_rel[0] <= 0.30 and t.center_rel[1] <= 0.15
            for t in ocr_targets
        ) or ("卡厄思" in text_corpus)
        if has_top_title:
            score += 30.0

        # 区域2: 左右两张卡片 (ry >= 0.60)
        # 左侧: "卡厄思顯現" (0.15 <= rx <= 0.45)
        has_chaos_card = any(
            any(k in t.text for k in ["卡厄思", "顯現", "显现", "現"])
            and 0.15 <= t.center_rel[0] <= 0.45 and t.center_rel[1] >= 0.60
            for t in ocr_targets
        ) or any(k in text_corpus for k in ["卡厄思顯現", "卡厄思显现", "卡厄思現"])

        # 右侧: "零號系統" (0.55 <= rx <= 0.85)
        has_zero_card = any(
            any(k in t.text for k in ["零號系統", "零号系统", "零號", "零号", "系统", "系統"])
            and 0.55 <= t.center_rel[0] <= 0.85 and t.center_rel[1] >= 0.60
            for t in ocr_targets
        ) or any(k in text_corpus for k in ["零號系統", "零号系统"])

        if has_chaos_card and has_zero_card:
            score += 70.0
        elif has_zero_card or has_chaos_card:
            score += 35.0

        # 反向排他: 选关抽屉或局内事件
        if any(k in text_corpus for k in ["法典紀錄", "法典纪录", "選擇法典", "选择法典"]):
            score -= 80.0

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 13. DREAM_MODE (梦境模式 / 深层创伤提示)
    # -------------------------------------------------------------
    @classmethod
    def eval_dream_mode(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det: Dict[str, Any] = {}

        # 2026/12/19 P0 修复（路由门控验证时实锤）：游戏窗口左上角标题「卡厄思梦境」含「梦境」且在顶部，
        # 旧判据 `"夢境"/"梦境" in t.text and ry<=0.15` 命中它 → 任何帧都白拿 60 分，名册帧因此被送进 DREAM_MODE。
        # 修正：顶部标题必须出现「夢境模式/梦境模式/啟動夢境/启动梦境/深層創傷/深层创伤」这类完整短语，
        # 且排除游戏名文本「卡厄思梦境/卡厄思夢境」。
        def _is_game_brand(s: str) -> bool:
            return any(b in s for b in ("卡厄思梦境", "卡厄思夢境", "卡厄思"))
        has_dream_title = any(
            any(k in t.text for k in ["夢境模式", "梦境模式", "啟動夢境", "启动梦境", "深層創傷", "深层创伤"])
            and t.center_rel[1] <= 0.15
            for t in ocr_targets
        ) or any(k in text_corpus for k in ["夢境模式", "梦境模式", "啟動夢境模式", "启动梦境模式", "深層創傷", "深层创伤"])
        has_dream_title = has_dream_title and not (
            # 仅有品牌标题「卡厄思梦境」且无「梦境模式/啟動夢境/深層創傷」等短语时不算
            not any(k in text_corpus for k in ["夢境模式", "梦境模式", "啟動夢境", "启动梦境", "深層創傷", "深层创伤"])
        )
        if has_dream_title:
            score += 60.0

        if any(k in text_corpus for k in ["深層創傷", "深层创伤", "創傷", "创伤"]):
            score += 30.0

        if any(k in text_corpus for k in ["治療中心", "治疗中心", "治療", "治疗"]):
            score += 30.0

        if any(k in text_corpus for k in ["精神異常", "精神异常", "崩潰加劇", "崩溃加剧", "存檔資料", "存档资料", "靈光一閃機率", "灵光一闪机率", "精神翼常"]):
            score += 25.0

        # 反向排他：战斗手牌或对话
        if any(k in text_corpus for k in ["回合結束", "回合结束", "是否跳過", "是否跳过"]):
            score -= 80.0

        return max(0.0, min(100.0, score)), det

    # -------------------------------------------------------------
    # 14. TREATMENT_CENTER (治疗中心 / 消除记忆)
    # -------------------------------------------------------------
    @classmethod
    def eval_treatment_center(cls, img_bgr: np.ndarray, text_corpus: str, ocr_targets: list) -> Tuple[float, Dict[str, Any]]:
        score = 0.0
        det: Dict[str, Any] = {}

        has_treat_title = any(
            any(k in t.text for k in ["治療中心", "治疗中心", "治療", "治疗"])
            and t.center_rel[1] <= 0.15
            for t in ocr_targets
        ) or any(k in text_corpus for k in ["治療中心", "治疗中心"])
        if has_treat_title:
            score += 60.0

        if any(k in text_corpus for k in ["消除記憶", "消除记忆", "消除"]):
            score += 35.0

        if any(k in text_corpus for k in ["諮商", "咨询", "諮商紀錄", "咨询记录"]):
            score += 20.0

        if any(k in text_corpus for k in ["艦長", "舰长", "馬上就去幫您", "马上就去帮您"]):
            score += 20.0

        # 反向排他
        if any(k in text_corpus for k in ["回合結束", "回合结束", "配置隊伍", "配置队伍"]):
            score -= 80.0

        return max(0.0, min(100.0, score)), det
