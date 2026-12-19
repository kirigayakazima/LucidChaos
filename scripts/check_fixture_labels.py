#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fixtures_auto 标签卫生检查（启发式 + 可选 OCR）。

背景（2026-12-19 审计实锤）:
  lucid_chaos/fixtures_auto/<时间戳>_<screen>_<route>[_stuckN].png 里的标签来自
  **取证当时的路由结果**，不是人工 Ground-Truth。自动路由曾把
    * 名册卡片网格 / 角色档案（诊断记录） 标成 MAP_NAVIGATION_肉鸽选路；
    * 治療中心对话 / 消除記憶确认弹窗 标成 BATTLE / DIALOG；
    * 战后「觸發精神異常」结算画面 标成 VICTORY_SETTLEMENT。
  这些错误标签会污染下一轮 YOLO 训练，因此本脚本独立复核 fixtures_auto，
  构建脚本 scripts/build_yolo_datasets.py 也复用这里的 ``heuristic_suspicion``。

用法:
    C:\\Python314\\python.exe -X utf8 scripts/check_fixture_labels.py
    ... --no-ocr                只按文件名/sidecar 检查（不加载 OCR，最快）
    ... --dir <目录>            扫描其他目录（如隔离区，用于证明误标确实能被检出）
    ... --no-fail               只报告，不因发现不一致而返回非零
    ... --json <文件>           另存机器可读报告

退出码: 0=无不一致（含已隔离名单中的文件重新回流的情况除外）; 1=发现不一致/回流; 2=参数或目录错误。
本脚本只读，不移动/修改任何文件。
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE_DIR = ROOT / "lucid_chaos" / "fixtures_auto"
DEFAULT_QUARANTINE_DIR = ROOT / "runs" / "quarantine_fixtures_20261219"
DEFAULT_MANIFEST = ROOT / "runs" / "fixtures_quarantine_manifest.json"

# ---------------------------------------------------------------------------
# 名册 / 角色档案识别
# ---------------------------------------------------------------------------
# 内置名册（与 lucid_chaos/logic/roster_db.py 的 COMBATANTS.name_zh/aliases 对齐；
# 运行时若能导入 roster_db 会自动扩充，保持单一事实来源）。只收长度>=2 的中文名字，
# 避免单字别名（如「菲」「雪」）在普通对白里误计数。
_ROSTER_FALLBACK = (
    "羅斯薇瑟", "達莉亞", "米卡", "海德瑪麗", "席琳娜", "希爾德", "凱西烏斯", "妮雅",
    "蒂菲拉", "奧爾萊亞", "維若妮卡", "雨果", "塞蕾妮爾", "小春", "梅玲", "黛安娜",
    "泰妮布里雅", "凱隆", "雷諾婭", "德蕾莎", "娜嘉", "阿拉貝拉", "阿黛海特", "蕾伊",
    "麗塔", "貝麗爾", "卡莉佩", "瑪格納", "瑪莉貝爾", "阿米爾", "千鶴", "由紀",
    "歐文", "盧卡斯", "路克", "焰鈴", "安妮卡", "奈因", "奧爾加",
)
# 真机 OCR 对名册卡片的常见读歪（2026-12-19 15:16:39 取证帧实测）：只用于「数角色名」，
# 不用于训练标签。每个变体仍然只算一个角色（按规范化后的正字计数）。
_OCR_NAME_VARIANTS = {
    "友紀": "由紀",
    "梅鈴": "梅玲",
    "賽雷妮爾": "塞蕾妮爾",
    "賽蕾妮爾": "塞蕾妮爾",
    "奧麗萊亞": "奧爾萊亞",
    "奧麗莱亞": "奧爾萊亞",
    "維若妮卡": "維若妮卡",
}

# 角色档案（诊断记录）页面的专有字段；均为 2026-12-19 15:16:58 取证帧 OCR 实测/正字。
ARCHIVE_KEYWORDS = (
    "診断名", "诊断名", "診斷名", "診斷名稱", "诊断名称",
    "開始關於", "开始关于", "尚未經此", "尚未经此",
    "角色檔案", "角色档案", "角色名冊", "角色名册",
)
ROSTER_KEYWORDS = (
    "戰鬥員列表", "战斗员列表", "角色列表", "角色名冊", "角色名册",
    "持有戰鬥員", "持有战斗员", "戰鬥員名冊", "战斗员名册",
)
# 治疗中心 / 消除记忆：合法标签只有 TREATMENT_CENTER 系列（或文件名 route=治療中心）。
TREATMENT_MARKERS = (
    "治療中心", "治疗中心", "消除記憶", "消除记忆", "解除深層創傷", "解除深层创伤",
    "深層創傷", "深层创伤", "無法復原", "无法复原", "即將消滅", "即将消灭",
    "諮商紀錄", "咨询记录", "已消除記憶", "已消除记忆",
)
TREATMENT_ROUTE_ALIASES = {"治療中心", "治疗中心", "TREATMENT_CENTER", "treatment_center"}
# 战后「觸發精神異常」结算（精神严重崩溃 -> 转为损伤资料 -> 右下 治療中心/下一步）。
# 它不是 14 类训练场景之一，绝不能贴成 VICTORY_SETTLEMENT / SETTLEMENT_LOOT。
MENTAL_TRAUMA_MARKERS = (
    "觸發精神異常", "触发精神异常", "發精神翼常", "發精神異常", "發精神异常", "發精神異尝",
    "精神嚴重崩潰", "精神严重崩溃", "精神殿重崩", "精神嚴重崩", "精神崩潰，需要恢復",
    "轉換為損傷資料", "转换为损伤资料", "轉換為損傷", "转为损伤资料", "損傷資料", "损傷餐料",
)
# 规划器/安全护栏的 decision 不等于场景类别。fixture 若由这些护栏动作触发，
# 文件名里的 screen/route 往往记录的是误判中的旧路由。
_GUARD_DECISION_PREFIXES = ("safety:",)


def _roster_vocab() -> Dict[str, str]:
    """返回 {可识别写法: 规范化角色名}。运行时尝试从 roster_db 扩充。"""
    vocab: Dict[str, str] = {}
    names: Set[str] = set(_ROSTER_FALLBACK)
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from lucid_chaos.logic.roster_db import COMBATANTS  # type: ignore

        for c in COMBATANTS.values():
            for raw in [c.get("name_zh", "")] + list(c.get("aliases", []) or []):
                s = str(raw or "").strip()
                # 只要中文名（ascii 英文名可能与 UI 文本撞词），且长度>=2
                if len(s) >= 2 and any("\u4e00" <= ch <= "\u9fff" for ch in s):
                    names.add(s)
    except Exception:  # noqa: BLE001  roster_db 不可用时退回内置表
        pass
    for n in names:
        vocab[n] = n
    for variant, canonical in _OCR_NAME_VARIANTS.items():
        vocab.setdefault(variant, canonical)
    return vocab


_ROSTER_VOCAB = _roster_vocab()


def count_roster_names(texts: List[str]) -> List[str]:
    """统计 OCR 文本框中出现的不同角色名（容忍实测 OCR 变体）。"""
    found: Set[str] = set()
    for raw in texts or []:
        tok = re.sub(r"[\s\[\]【】「」『』:：,，.。!！?？·_\-]+", "", str(raw or ""))
        if not tok:
            continue
        if tok in _ROSTER_VOCAB:
            found.add(_ROSTER_VOCAB[tok])
            continue
        # OCR 多粘了一两个字（如名字+等级/乱码）：只对长度>=3 的纯中文 token 做保守模糊匹配
        if len(tok) >= 4 and all("\u4e00" <= ch <= "\u9fff" for ch in tok):
            for name, canonical in _ROSTER_VOCAB.items():
                if len(name) < 3:
                    continue
                if name in tok or difflib.SequenceMatcher(None, tok[: len(name)], name).ratio() >= 0.84:
                    found.add(canonical)
    return sorted(found)


_STUCK_RE = re.compile(r"_stuck(\d+)$")


def parse_fixture_name(name: str) -> Dict[str, Any]:
    """解析 FixtureCollector 生成的文件名: <YYYYMMDD-HHMMSS>_<screen>_<route>[_stuckN].png"""
    stem = Path(name).stem
    m = _STUCK_RE.search(stem)
    stuck: Optional[int] = int(m.group(1)) if m else None
    if m:
        stem = stem[: m.start()]
    parts = stem.split("_", 2)
    if len(parts) < 3:
        return {"timestamp": parts[0] if parts else "", "screen": "", "route": "", "stuck": stuck, "parsed": False}
    return {"timestamp": parts[0], "screen": parts[1], "route": parts[2] or "-", "stuck": stuck, "parsed": True}


def heuristic_suspicion(
    label_screen: str,
    label_route: str,
    ocr_text: str = "",
    decision: str = "",
    ocr_texts: Optional[List[str]] = None,
) -> List[str]:
    """返回可疑理由列表；空列表表示启发式未发现明显不一致（不等于已人工确认）。

    规则（只拦"明显"的，不猜普通场景）:
      1. OCR 出现角色档案专有字段 -> 不是任何局内训练场景；
      2. OCR 识别出 >=3 个不同角色名且没有档案字段 -> 名册卡片网格；
      3. OCR 出现精神异常结算特征词 -> 非 14 类（旧标签多为 SETTLEMENT/VICTORY）；
      4. OCR 出现治疗中心/消除记忆特征词，但标签不是 TREATMENT_CENTER/route=治療中心 -> 误标；
      5. sidecar decision 为 safety:* 护栏动作 -> 标签来自误判现场，默认不可信。
    """
    reasons: List[str] = []
    screen = str(label_screen or "").strip()
    route = str(label_route or "").strip()
    text = re.sub(r"\s+", "", str(ocr_text or ""))
    tokens = list(ocr_texts) if ocr_texts is not None else ([ocr_text] if ocr_text else [])
    label_all = f"{screen}_{route}"
    decision_s = str(decision or "").strip()

    # --- 1/2. 名册 / 角色档案 ---
    archive_hits = [k for k in ARCHIVE_KEYWORDS if k in text]
    if archive_hits:
        reasons.append(f"archive_or_diagnosis_screen(markers={archive_hits[:3]})_labeled_as[{label_all}]")
    else:
        roster_hits = [k for k in ROSTER_KEYWORDS if k in text]
        names = count_roster_names(tokens)
        if roster_hits:
            reasons.append(f"roster_screen(markers={roster_hits[:2]})_labeled_as[{label_all}]")
        elif len(names) >= 3:
            reasons.append(f"roster_card_grid(hero_names={len(names)}:{','.join(names[:6])})_labeled_as[{label_all}]")

    # --- 3. 触发精神异常结算：不属于任何训练类别 ---
    mental_hits = [k for k in MENTAL_TRAUMA_MARKERS if k in text]
    if mental_hits:
        reasons.append(f"mental_trauma_settlement_out_of_taxonomy(markers={mental_hits[:3]})_labeled_as[{label_all}]")

    # --- 4. 治疗中心 / 消除记忆 ---
    treatment_hits = [k for k in TREATMENT_MARKERS if k in text]
    if treatment_hits:
        legit_treatment_label = (
            route in TREATMENT_ROUTE_ALIASES
            or route.upper().startswith("TREATMENT")
            or screen.upper().startswith("TREATMENT")
        )
        if not legit_treatment_label:
            reasons.append(f"treatment_center_or_therapy_dialog(markers={treatment_hits[:3]})_labeled_as[{label_all}]")

    # --- 5. 护栏 decision 不是场景标签 ---
    if decision_s.startswith(_GUARD_DECISION_PREFIXES):
        reasons.append(f"guard_decision_not_a_scene_label(decision={decision_s})")
    return reasons


def read_sidecar(png: Path) -> Dict[str, str]:
    txt = png.with_suffix(".txt")
    out = {"text": "", "screen": "", "route": "", "decision": "", "stuck": ""}
    if not txt.exists():
        return out
    try:
        raw = txt.read_text(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return out
    out["text"] = raw
    first = raw.splitlines()[0] if raw else ""
    for key in ("screen", "route", "decision", "stuck"):
        m = re.search(rf"(?:^|\s){key}=(\S+)", first)
        if m:
            out[key] = m.group(1)
    return out


def load_manifest(path: Path = DEFAULT_MANIFEST) -> Dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


class _LazyOCR:
    """RapidOCR 只在确有图片需要检查时才加载；没装依赖时给出提示并退回纯启发式。"""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._engine = None
        self.available: Optional[bool] = None
        self.error = ""

    def texts(self, path: Path) -> List[str]:
        if not self.enabled:
            return []
        try:
            if self._engine is None:
                import numpy as np  # noqa: F401
                import cv2
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
                self._cv2 = cv2
                self.available = True
            img = self._cv2.imdecode(self._cv2.numpy.fromfile(str(path), dtype=self._cv2.numpy.uint8), self._cv2.IMREAD_COLOR)
            if img is None:
                return []
            res, _ = self._engine(img)
            return [str(t) for _, t, _ in (res or [])]
        except ImportError as e:
            self.available = False
            self.error = str(e)
            return []
        except Exception as e:  # noqa: BLE001
            self.available = False
            self.error = str(e)
            return []


def audit_dir(
    directory: Path,
    ocr: _LazyOCR,
    quarantined_names: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    quarantined_names = quarantined_names or set()
    results: List[Dict[str, Any]] = []
    for p in sorted(Path(directory).glob("*.png")):
        tags = parse_fixture_name(p.name)
        side = read_sidecar(p)
        screen = side["screen"] or tags["screen"]
        route = side["route"] or tags["route"]
        decision = side["decision"]
        texts = ocr.texts(p)
        reasons = heuristic_suspicion(screen, route, " ".join(texts), decision, ocr_texts=texts or None)
        backflow = p.name in quarantined_names
        if backflow:
            reasons = list(reasons) + ["quarantined_file_reappeared_in_training_dir"]
        results.append({
            "name": p.name,
            "screen": screen,
            "route": route,
            "decision": decision,
            "parsed": tags["parsed"],
            "ocr_used": bool(texts),
            "ocr_text": " ".join(texts),
            "reasons": reasons,
            "ok": not reasons,
            "backflow": backflow,
        })
    return results


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="fixtures_auto 自动标签卫生检查（只读）")
    ap.add_argument("--dir", type=Path, default=DEFAULT_FIXTURE_DIR, help="待检查目录（默认 lucid_chaos/fixtures_auto）")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="隔离清单（用于检测被隔离文件回流）")
    ap.add_argument("--no-ocr", action="store_true", help="不跑 OCR，仅按文件名/sidecar 启发式检查")
    ap.add_argument("--no-fail", action="store_true", help="只报告，不以非零码退出")
    ap.add_argument("--json", type=Path, default=None, help="把报告另存为 JSON")
    args = ap.parse_args(argv)

    target = args.dir.resolve()
    if not target.exists():
        print(f"[ERROR] 目录不存在: {target}")
        return 2
    manifest = load_manifest(args.manifest)
    quarantined = {
        str(e.get("original_name")) for e in manifest.get("files", []) if isinstance(e, dict) and e.get("original_name")
    }
    ocr = _LazyOCR(enabled=not args.no_ocr)
    rows = audit_dir(target, ocr, quarantined)
    print(f"=== fixtures 标签卫生检查: {target} ===")
    if not args.no_ocr and ocr.available is False:
        print(f"[WARN] OCR 不可用（{ocr.error[:100]}），本次仅按文件名/sidecar 检查；名册计数规则未生效。")
    print(f"隔离清单: {args.manifest}（{len(quarantined)} 个已隔离文件名; 在训练目录中再次出现会被判回流）")
    mismatches = 0
    for r in rows:
        if r["ok"]:
            print(f"[OK]      {r['name']}  (label={r['screen']}/{r['route']}, ocr={'yes' if r['ocr_used'] else 'no'})")
        else:
            mismatches += 1
            tag = "BACKFLOW" if r["backflow"] else "MISMATCH"
            print(f"[{tag}] {r['name']}")
            for reason in r["reasons"]:
                print(f"            -> {reason}")
    total = len(rows)
    print(f"SUMMARY: total={total} ok={total - mismatches} mismatch={mismatches} quarantined_names={len(quarantined)} ocr={'off' if args.no_ocr else ('on' if ocr.available else 'unavailable')}")
    report = {
        "schema": "lucid_chaos.fixture_label_check.v1",
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "directory": str(target),
        "ocr": "off" if args.no_ocr else ("on" if ocr.available else "unavailable"),
        "total": total,
        "ok": total - mismatches,
        "mismatch": mismatches,
        "quarantined_names": len(quarantined),
        "files": rows,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report -> {args.json}")
    if mismatches and not args.no_fail:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
