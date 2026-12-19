"""
每帧 HUD 状态观测（P0）：HP 读数 / 血条比例 / 金币。

设计原则
--------
- **未知一律 None，绝不默认健康**：读不到就返回 None，不猜 1.0。
- **只依赖本帧已有一帧一次 OCR 的 targets / text_corpus + raw_img 像素**，不额外跑 OCR、不联网。
- HP 优先级：OCR 清晰分数 `1380/1380`（也容忍 `2491/ 2491`）> OCR 黏连 `13801380`
  （仅当读作 4+4 位且两值接近、位置落在左上 HUD 区）> 像素法（左上绿色队伍血条）。
- 金币解析统一在本模块 `parse_gold_text` / `extract_gold`，`node_engine.handle_shop` 复用同一套语义：
  `22046K -> 22046000`、`2,101 -> 2101`、`85g -> 85`；纯数字只有在右上角金币槽位才认。
- 压力值：当前没有可靠的 OCR 读数来源（实机数据里只有「友軍压力恢復5」这类卡牌效果文案，
  不是当前压力值），因此 `stress_values` 暂固定为空列表，留待后续图标/数值识别接入。
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

__all__ = [
    "extract_hud_state",
    "extract_hp_from_targets",
    "extract_hp_from_texts",
    "extract_hp_pixels",
    "parse_gold_text",
    "extract_gold_from_targets",
    "extract_gold",
    "HP_HUD_RX",
    "HP_HUD_RY",
]

# ---------------------------------------------------------------------------
# 布局常量（相对坐标，适配 1024x576 ~ 2560x1600 的 16:9/16:10 客户区）
# ---------------------------------------------------------------------------
# 左上队伍血条文字/血条所在 HUD 带：实测 OCR 文本中心约 (0.213, 0.04)，血条在 rx 0.02~0.40
HP_HUD_RX = 0.42
HP_HUD_RY = 0.16
# 像素法 ROI：与旧 path_planner._estimate_hp_ratio 完全一致（y 0.025h~0.062h, x 0.015w~0.400w）
_HP_ROI_X1, _HP_ROI_X2 = 0.015, 0.400
_HP_ROI_Y1, _HP_ROI_Y2 = 0.025, 0.062

# 右上金币文本：实测 `21269K` 中心 (0.956, 0.051)，`22046K` 在治疗中心同位置
_GOLD_RX1, _GOLD_RX2 = 0.80, 1.0
_GOLD_RY1, _GOLD_RY2 = 0.012, 0.105
# shop 旧解析区域（保留为兼容兜底）：rx 0.63~0.76, ry 0.02~0.12
_GOLD_SHOP_RX1, _GOLD_SHOP_RX2 = 0.63, 0.76
_GOLD_SHOP_RY1, _GOLD_SHOP_RY2 = 0.02, 0.12


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _target_xy_and_text(t: Any) -> Tuple[str, float, float]:
    """从 VisionTarget / SimpleNamespace / dict 里取 (text, rx, ry)；坐标缺失返回 NaN。"""
    if isinstance(t, dict):
        txt = t.get("text", "")
        rx, ry = t.get("center_rel", t.get("rel", (float("nan"), float("nan"))))
    else:
        txt = getattr(t, "text", "")
        rel = getattr(t, "center_rel", None)
        rx, ry = rel if rel is not None else (float("nan"), float("nan"))
    try:
        return str(txt or ""), float(rx), float(ry)
    except (TypeError, ValueError):
        return str(txt or ""), float("nan"), float("nan")


def _iter_texts(ocr_targets: Optional[Iterable[Any]], text_corpus: Optional[str]):
    """产出 (text, rx, ry)：有 targets 先给带坐标的；没有坐标时把 corpus 当无位置文本流。"""
    had_targets = False
    for t in (ocr_targets or []):
        had_targets = True
        yield _target_xy_and_text(t)
    if not had_targets and text_corpus:
        # 没有 targets 时仅凭整段文本（测试/降级路径）：坐标为 NaN，不受 HUD 位置约束。
        # 整段作为一个文本给出（保留 `2491/ 2491` 这类中间带空格的读数）。
        yield str(text_corpus), float("nan"), float("nan")


def _in_hud(rx: float, ry: float, rx_max: float, ry_max: float) -> bool:
    """坐标未知（NaN）视为放行；已知坐标必须在 HUD 区域内。"""
    if rx != rx or ry != ry:  # NaN
        return True
    return 0.0 <= rx <= rx_max and 0.0 <= ry <= ry_max


# ---------------------------------------------------------------------------
# HP：OCR
# ---------------------------------------------------------------------------
# 分数 HP：数字后不得紧跟字母/数字/百分号（排除 `100/150pt` 这类费用/进度的分数）
_SLASH_HP_RE = re.compile(r"(?<![0-9])(\d{3,5})\s*/\s*(\d{3,5})(?![0-9A-Za-z%])")
_GLUED_HP_RE = re.compile(r"(\d{3,5})(\d{3,5})")


def _valid_hp_pair(cur: int, mx: int) -> bool:
    # 实机满血上限 1380~3050，部分模式 8000；当前值不允许超过上限（容忍 1% 的 OCR 误差）
    return mx > 0 and 1 <= cur <= mx * 1.01 and 50 <= mx <= 99999


def extract_hp_from_targets(
    ocr_targets: Optional[Iterable[Any]],
    text_corpus: Optional[str] = None,
) -> Tuple[Optional[int], Optional[int], str]:
    """从 OCR 目标/文本摘要提取 (hp_current, hp_max, path)。

    path: "ocr_slash" | "ocr_glued" | "none"
    """
    targets = list(ocr_targets or [])
    sources = list(_iter_texts(targets, text_corpus))

    # 1) 清晰分数格式 `cur/max`（容忍空格：实机 OCR 常见 `2491/ 2491`、`2416 / 2416`）
    best_slash: Optional[Tuple[float, int, int]] = None
    for txt, rx, ry in sources:
        if not _in_hud(rx, ry, HP_HUD_RX, HP_HUD_RY):
            continue
        m = _SLASH_HP_RE.search(txt)
        if not m:
            continue
        try:
            cur, mx = int(m.group(1)), int(m.group(2))
        except ValueError:
            continue
        if not _valid_hp_pair(cur, mx):
            continue
        # 多条候选时：越靠近实测血条文字位置 (0.213, 0.04) 越可信；同分取先出现
        key = (float(-abs(rx - 0.213)) if rx == rx else 0.0, -ry if ry == ry else 0.0)
        if best_slash is None or key > best_slash[0]:
            best_slash = (key, cur, mx)
    if best_slash is not None:
        return best_slash[1], best_slash[2], "ocr_slash"

    # 2) 黏连格式：OCR 把 `2384/2384` 读成 `23842384`（实机数据里也见 `23842384`、`264972649` 这类
    #    奇数位：一边少读一位）。只在左上 HUD 区域内、且两值接近（满血或小损）时采用。
    best_glued: Optional[Tuple[float, int, int]] = None
    for txt, rx, ry in sources:
        if rx != rx:  # 整段 corpus 无坐标：允许，但仍要求两值接近
            pass
        elif not _in_hud(rx, ry, HP_HUD_RX, HP_HUD_RY):
            continue
        compact = re.sub(r"\s+", "", txt)
        # 去掉形如 `2416/2416` 的数字串不在此处理（上面已处理过）
        if "/" in compact:
            continue
        m = _GLUED_HP_RE.fullmatch(compact)
        if not m:
            continue
        digits = compact
        n = len(digits)
        candidates: List[Tuple[int, int]] = []
        if n % 2 == 0:
            half = n // 2
            candidates.append((int(digits[:half]), int(digits[half:])))
        # 奇数位（漏读一位）：尝试左右两半各偏移一位的所有拆分，取两值最接近的一对
        for cut in range(3, n - 2):
            if abs(cut - (n - cut)) > 1:
                continue
            candidates.append((int(digits[:cut]), int(digits[cut:])))
        for cur, mx in candidates:
            if not _valid_hp_pair(cur, mx):
                continue
            # 两值必须接近：允许 (mx-cur) <= 25%*mx（满血/轻伤）；黏连只在这类场景才可靠
            if (mx - cur) > 0.25 * mx:
                continue
            # 满血/高血优先
            closeness = cur / float(mx)
            if best_glued is None or closeness > best_glued[0]:
                best_glued = (closeness, cur, mx)
    if best_glued is not None:
        return best_glued[1], best_glued[2], "ocr_glued"

    return None, None, "none"


def extract_hp_from_texts(texts: Optional[Sequence[str]]) -> Tuple[Optional[int], Optional[int], str]:
    """便捷入口：只给文本列表（无坐标）时提取 HP。"""
    corpus = " ".join(str(t) for t in (texts or []) if t is not None)
    return extract_hp_from_targets(None, corpus)


# ---------------------------------------------------------------------------
# HP：像素法（左上绿色血条）—— 原样搬自 path_planner._estimate_hp_ratio，全项目仅此一份实现
# ---------------------------------------------------------------------------
def extract_hp_pixels(raw_img: Optional[np.ndarray]) -> Optional[float]:
    """Estimate squad green HP bar fill ratio from top-left HUD bar.

    与旧 `PathPlanner._estimate_hp_ratio` 的算法/阈值/ROI 完全一致：
    取 ROI (x 0.015w~0.400w, y 0.025h~0.062h) 内 HSV 绿色像素的最右列 / ROI 宽度。
    没有任何绿色像素（或图像无效）返回 None——绝不默认健康。

    已知局限（为保持旧回退行为，本轮未改算法）：它量的是"最右绿色列"占比而非真正的血量条，
    画面左上若有非血条的绿色装饰也会量出一个数（例如无 HUD 的选路/对白帧）。
    因此有 OCR HP 读数时始终优先 OCR；像素值只作兜底。
    """
    if raw_img is None or getattr(raw_img, "size", 0) == 0:
        return None
    try:
        if getattr(raw_img, "ndim", 0) not in (2, 3) or raw_img.shape[0] < 2 or raw_img.shape[1] < 2:
            return None
        h, w = raw_img.shape[:2]
        bar = raw_img[int(_HP_ROI_Y1 * h):int(_HP_ROI_Y2 * h), int(_HP_ROI_X1 * w):int(_HP_ROI_X2 * w)]
        if bar.size == 0 or bar.shape[0] < 1 or bar.shape[1] < 1:
            return None
        if bar.ndim == 2:
            bar = cv2.cvtColor(bar, cv2.COLOR_GRAY2BGR)
        elif bar.shape[2] == 4:
            bar = bar[:, :, :3]
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        green = (hsv[:, :, 0] >= 45) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 100)
        col_has_green = green.any(axis=0)
        if not col_has_green.any():
            return None
        rightmost = int(np.where(col_has_green)[0][-1]) + 1
        return max(0.0, min(1.0, float(rightmost) / float(bar.shape[1])))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# 金币（统一解析：node_engine.handle_shop 复用）
# ---------------------------------------------------------------------------
_GOLD_K_RE = re.compile(r"(?<![0-9.])(\d{1,5}(?:\.\d{1,2})?)\s*([KkMm])(?![A-Za-z])")
_GOLD_SUFFIX_G_RE = re.compile(r"(?<![0-9])(\d{1,7})\s*[gG](?![A-Za-z])")
_GOLD_COMMA_RE = re.compile(r"(?<![0-9])(\d{1,3}(?:,\d{3})+)(?![0-9])")
_GOLD_PLAIN_RE = re.compile(r"^\s*(\d{1,7})\s*$")


def parse_gold_text(text: Any) -> Optional[int]:
    """把单条 OCR 文本解析成金币整数；不是金币格式返回 None。

    语义约定（与实机样本一致）：
      - `22046K` / `20893K` -> 22046000 / 20893000（K=1000，整数）；`1.2K` -> 1200；`2M` -> 2000000
      - `85g` / `3741g` -> 85 / 3741（g 即金币单位，原值）
      - `2,101` -> 2101（千分位逗号）
      - 纯数字 `22046`：仅当调用方确认位于金币槽位（`allow_plain=True`）才认；默认不认，
        避免把 HP 黏连、伤害数字、等级当金币。
    """
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    m = _GOLD_K_RE.search(s)
    if m:
        try:
            num = float(m.group(1))
        except ValueError:
            return None
        mult = 1_000_000 if m.group(2).lower() == "m" else 1_000
        val = int(round(num * mult))
        return val if val >= 0 else None
    m = _GOLD_SUFFIX_G_RE.search(s)
    if m:
        return int(m.group(1))
    m = _GOLD_COMMA_RE.search(s)
    if m:
        return int(m.group(1).replace(",", ""))
    return None


def _plain_gold_if_slot(text: str) -> Optional[int]:
    """纯数字只接受位于金币槽位的短文本（长度<=7、无其他字符）。"""
    m = _GOLD_PLAIN_RE.match(text or "")
    if not m:
        return None
    val = int(m.group(1))
    return val if 0 <= val <= 9_999_999 else None


def extract_gold_from_targets(
    ocr_targets: Optional[Iterable[Any]],
    text_corpus: Optional[str] = None,
    allow_hud_plain: bool = True,
    include_shop_slot: bool = True,
) -> Optional[int]:
    """从 OCR 目标里找金币（只在金币槽位内认，避免把战斗伤害/评级数字当金币）。

    槽位：
      - 右上金币槽：rx 0.80~1.0, ry 0.012~0.105（实测 `21269K`@(0.956,0.051)、`22046K`）
          接受 `22046K` -> 22046000、`2,101` -> 2101、`85g` -> 85；
          allow_hud_plain=True 时也接受槽位内纯数字（如 OCR 漏掉 K 后缀）。
      - 旧商店槽：rx 0.63~0.76, ry 0.02~0.12（`node_engine.handle_shop` 旧解析区域）
          接受带单位/逗号格式与纯数字（与旧行为一致）。仅在 include_shop_slot=True 时启用；
          `extract_hud_state` 每帧观测传 False——该位置在战斗/营地画面可能 OCR 出 EP/回合等
          非金币数字，不能写进 game_state.gold；商店 handler 仍保留它作兜底。
    没有任何带坐标 targets 时（只给 text_corpus）：只解析带 K/M/g/逗号 的明确格式。
    """
    targets = list(ocr_targets or [])
    if not targets:
        corpus = text_corpus if isinstance(text_corpus, str) else " ".join(str(x) for x in (text_corpus or []) if x)
        return _parse_gold_from_plain_corpus(corpus or "")
    best: Optional[Tuple[int, int]] = None  # (priority, value)
    for t in targets:
        txt, rx, ry = _target_xy_and_text(t)
        if rx != rx or ry != ry:
            continue
        in_gold_slot = (_GOLD_RX1 <= rx <= _GOLD_RX2 and _GOLD_RY1 <= ry <= _GOLD_RY2)
        in_shop_slot = bool(include_shop_slot) and (_GOLD_SHOP_RX1 <= rx <= _GOLD_SHOP_RX2 and _GOLD_SHOP_RY1 <= ry <= _GOLD_SHOP_RY2)
        if not (in_gold_slot or in_shop_slot):
            continue
        val = parse_gold_text(txt)
        prio = 3 if val is not None else 0
        if val is None and (in_shop_slot or (allow_hud_plain and in_gold_slot)):
            val = _plain_gold_if_slot(txt)
            prio = 2 if val is not None else 0
        if val is None:
            continue
        if best is None or prio > best[0]:
            best = (prio, val)
    return best[1] if best is not None else None


def _parse_gold_from_plain_corpus(corpus: str) -> Optional[int]:
    if not corpus:
        return None
    for regex in (_GOLD_K_RE, _GOLD_SUFFIX_G_RE, _GOLD_COMMA_RE):
        m = regex.search(corpus)
        if m:
            val = parse_gold_text(m.group(0))
            if val is not None:
                return val
    return None


def extract_gold(texts: Optional[Sequence[str]]) -> Optional[int]:
    """便捷入口：只给文本列表时按明确金币格式解析（不看位置）。"""
    corpus = " ".join(str(t) for t in (texts or []) if t is not None)
    return _parse_gold_from_plain_corpus(corpus)


# ---------------------------------------------------------------------------
# 汇总入口
# ---------------------------------------------------------------------------
def _empty_result() -> Dict[str, Any]:
    return {
        "hp_ratio": None,
        "hp_current": None,
        "hp_max": None,
        "gold": None,
        "stress_values": [],
        "source": "none",
    }


def extract_hud_state(
    raw_img: Optional[np.ndarray] = None,
    ocr_targets: Optional[Iterable[Any]] = None,
    text_corpus: Optional[str] = None,
) -> Dict[str, Any]:
    """提取单帧 HUD 状态。任何一项读不到都为 None（绝不默认健康/默认有钱）。

    参数
    ----
    raw_img : BGR 截图（可为 None；仅像素法血条与尺寸校验用）
    ocr_targets : 本帧 OCR 的 VisionTarget 列表（带 text / center_rel）；可为 None
    text_corpus : 可选整段 OCR 文本（无 targets 时作为降级文本源；与 targets 同时给出时
                  只在 targets 为空时使用，避免同一句被重复处理）

    返回
    ----
    {"hp_ratio": float|None, "hp_current": int|None, "hp_max": int|None,
     "gold": int|None, "stress_values": [...], "source": "ocr"|"pixels"|"none"}
    """
    out = _empty_result()
    try:
        targets = list(ocr_targets or [])
        cur, mx, hp_path = extract_hp_from_targets(targets, text_corpus)
        if cur is not None and mx is not None and mx > 0:
            out["hp_current"] = int(cur)
            out["hp_max"] = int(mx)
            out["hp_ratio"] = float(max(0.0, min(1.0, cur / float(mx))))
            out["source"] = "ocr"
        else:
            pix = extract_hp_pixels(raw_img)
            if pix is not None:
                out["hp_ratio"] = float(pix)
                out["source"] = "pixels"
        out["gold"] = extract_gold_from_targets(targets, text_corpus, include_shop_slot=False)
        # stress_values：暂无可信提取源，保持空列表（见模块 docstring）
    except Exception:  # noqa: BLE001 — HUD 观测失败绝不影响主流程
        return _empty_result()
    return out
