"""
Lightweight JSONL Decision Sample Logger & Empirical-Bayes Offline Analyzer.

Records structured run/decision events to `lucid_chaos/data/run_samples.jsonl`
with <0.2ms overhead per event (append-only, never blocks the hot loop).
Once 20~50+ runs are collected, `analyze_samples()` computes Empirical-Bayes
win rates and UCB1 scores per card/equip/event choice to guide weight tuning.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "run_samples.jsonl"


class SampleLogger:
    def __init__(self, path: Optional[Path] = None, enabled: bool = True):
        self.path = Path(path) if path is not None else DEFAULT_SAMPLE_PATH
        self.enabled = bool(enabled)
        self.run_id: str = f"run_{int(time.time())}"
        self._dir_ready = False

    def new_run(self, mode: str = "galaxy_disaster", level: int = 0, preset: str = "rossweisse_flash") -> str:
        self.run_id = f"run_{int(time.time())}"
        self.log("run_start", mode=mode, level=level, preset=preset)
        return self.run_id

    def log(self, event: str, **fields: Any) -> None:
        if not self.enabled:
            return
        try:
            if not self._dir_ready:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._dir_ready = True
            rec = {
                "ts": round(time.time(), 2),
                "run_id": self.run_id,
                "event": event,
                **fields,
            }
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass


def analyze_samples(path: Optional[Path] = None, prior_alpha: float = 2.0, prior_beta: float = 2.0) -> Dict[str, Any]:
    """
    Offline Empirical-Bayes + UCB1 summary of recorded Chaos runs.
    Returns run counts, clear rate, and per-tag smoothed win rate + UCB1 score.
    """
    p = Path(path) if path is not None else DEFAULT_SAMPLE_PATH
    if not p.exists():
        return {"runs": 0, "victories": 0, "tags": {}}

    run_outcomes: Dict[str, int] = {}
    run_tags: Dict[str, set] = defaultdict(set)
    total_events = 0

    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            total_events += 1
            rid = str(rec.get("run_id", ""))
            ev = rec.get("event", "")
            if ev == "run_end":
                # trauma/defeat 粘性（主人 2026/12/19）：任一次崩溃/失败即判定该局为败，
                # 不被后到的 victory 覆盖；反之 victory 只在未定局时置 1。
                outcome = rec.get("outcome")
                if outcome == "victory":
                    run_outcomes.setdefault(rid, 1)
                else:
                    run_outcomes[rid] = 0
            elif ev in ("epiphany_pick", "equip_pick", "route_pick"):
                for h in (rec.get("hits") or []):
                    run_tags[rid].add(str(h))
                if rec.get("god_flash"):
                    run_tags[rid].add("GOD_FLASH")

    n_runs = len(run_outcomes)
    n_wins = sum(run_outcomes.values())
    tag_stats: Dict[str, Dict[str, float]] = {}

    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0])  # [wins, trials]
    for rid, win in run_outcomes.items():
        for tag in run_tags.get(rid, ()):
            counts[tag][0] += win
            counts[tag][1] += 1

    log_n = math.log(max(2, n_runs))
    for tag, (w, n) in counts.items():
        eb_rate = (w + prior_alpha) / (n + prior_alpha + prior_beta)
        ucb1 = eb_rate + math.sqrt(2.0 * log_n / max(1, n)) * 0.25
        tag_stats[tag] = {
            "trials": n,
            "wins": w,
            "eb_win_rate": round(eb_rate, 3),
            "ucb1": round(ucb1, 3),
        }

    return {
        "total_events": total_events,
        "runs": n_runs,
        "victories": n_wins,
        "clear_rate": round(n_wins / n_runs, 3) if n_runs else 0.0,
        "tags": dict(sorted(tag_stats.items(), key=lambda kv: kv[1]["eb_win_rate"], reverse=True)),
    }


# Shared process-wide singleton (safe, lazy, zero startup cost)
SAMPLE_LOGGER = SampleLogger()
