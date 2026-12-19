"""
轻量性能埋点（P0-3）—— 给「每帧到底慢在哪」一个长期答案。

设计目标（与优化计划 §6 对齐）：
  * 每帧只记耗时（time.perf_counter），**不改变任何流程/阈值/等待**；
  * 维度：capture(截图，step 内所有 capture 调用累计) / ocr(FrameContext 整屏 OCR，带
          vision.ocr_hits 增量判命中) / yolo(cls+det，带命中判定) / action(observer 之外的
          路由+等待+动作逻辑，由 step 墙钟减去 capture/ocr 得到) / sleep(main 轮询空睡) /
          step(整步墙钟)。维度可嵌套：step 包含其余；
  * 聚合：进程内只保留最近 WINDOW 个样本（有界内存），每 N 步或每 30 秒向 logger 打**一行**汇总
    （p50/p95/次数/命中率）；可选按步写 JSONL 时间线（后台线程，不阻塞主流程）。
  * 异常安全：所有对外入口 try/except 吞掉自身错误，埋点绝不能把脚本带崩；
    汇总/落盘失败只降级为不输出，不影响动作。

接入点（都只加计时，不改逻辑）：
  orchestrator.step  -> perf_begin_frame / perf_mark / perf_end_frame
  capture.capture    -> 由 orchestrator 在调用前后包 capture 计时（不修改 capture.py 抓图路径）
  FrameContext.observe -> perf_wrap("ocr", ...)
  yolo_vision        -> perf_record_yolo（真正推理才记，结果缓存命中记 hit）
  （模板池耗时见离线基准 runs/perf/bench_frame.py；template_bank/router 不在本卡可改名单，
   故不 monkeypatch 其内部，不把估算混进主埋点。sleep 仅统计 main 轮询空睡。）

环境变量：
  LUCID_PERF=0              完全关闭（零开销）
  LUCID_PERF_EVERY=50       每 N 步打一行汇总（默认 50）
  LUCID_PERF_SECONDS=30     距上次汇总超过 N 秒也打一行（默认 30）
  LUCID_PERF_TIMELINE=1     额外落盘 runs/perf/timeline.jsonl（默认关：避免无谓 I/O）
  LUCID_PERF_TIMELINE_MAX_MB=32  单文件上限，超过轮转到 timeline.jsonl.1
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional

logger = logging.getLogger("Perf")

#: 对外暴露的维度顺序（汇总行的列顺序）
METRICS = ("capture", "ocr", "yolo", "action", "sleep", "step")

WINDOW = 240  # 每个维度保留最近 240 个样本（约 1~4 分钟的步数，内存 < 200KB）

_ENV = os.environ


def _env_bool(name: str, default: bool) -> bool:
    try:
        raw = _ENV.get(name)
        if raw is None:
            return default
        return str(raw).strip().lower() not in ("0", "false", "off", "no", "")
    except Exception:  # noqa: BLE001
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(_ENV.get(name, default)).strip())
    except Exception:  # noqa: BLE001
        return default


def percentile(values: Iterable[float], q: float) -> float:
    """最近秩百分位（不依赖 numpy / statistics 版本；输入为空返回 0.0）。"""
    try:
        xs = sorted(float(v) for v in values)
        if not xs:
            return 0.0
        if len(xs) == 1:
            return xs[0]
        q = max(0.0, min(1.0, float(q)))
        rank = int(-(-q * len(xs) // 1))  # ceil(q*n)
        idx = min(len(xs) - 1, max(0, (rank if rank > 0 else 1) - 1))
        return xs[idx]
    except Exception:  # noqa: BLE001
        return 0.0


def _fmt_brief(ms: float) -> str:
    """一行摘要：p50/p95(ms)/次数/命中率（有缓存判定的维度）。"""
    return f"{ms:.1f}ms"


class PerfTracker:
    """线程安全的轻量计时聚合器。所有 public 方法都吞掉自身异常。"""

    def __init__(self, every_steps: Optional[int] = None, every_seconds: Optional[float] = None,
                 timeline: Optional[bool] = None, window: int = WINDOW,
                 timeline_path: Optional[Path] = None, timeline_max_mb: Optional[float] = None,
                 logger_override: Optional[logging.Logger] = None, clock=time.perf_counter):
        try:
            self.enabled = _env_bool("LUCID_PERF", True)
            self.every_steps = max(1, int(every_steps if every_steps is not None else _env_int("LUCID_PERF_EVERY", 50)))
            self.every_seconds = max(0.0, float(every_seconds if every_seconds is not None else _env_int("LUCID_PERF_SECONDS", 30)))
            self.timeline = _env_bool("LUCID_PERF_TIMELINE", False) if timeline is None else bool(timeline)
            self.window = max(8, int(window))
            self._clock = clock
            self._log = logger_override or logger
        except Exception:  # noqa: BLE001
            self.enabled = False
            self.every_steps = 50
            self.every_seconds = 30.0
            self.timeline = False
            self.window = WINDOW
            self._clock = time.perf_counter
            self._log = logger
        self._lock = threading.Lock()
        self.reset()
        self._t0 = self._clock()
        self._last_report_ts = self._t0
        # 时间线落盘：daemon 写线程 + 有界队列；目录不可写就静默关闭 timeline
        self._tl_path = Path(timeline_path) if timeline_path is not None else (
            Path(__file__).resolve().parent.parent.parent / "runs" / "perf" / "timeline.jsonl")
        try:
            self._tl_max_bytes = int(float(timeline_max_mb if timeline_max_mb is not None
                                            else float(_ENV.get("LUCID_PERF_TIMELINE_MAX_MB", 32))) * 1024 * 1024)
            if self._tl_max_bytes <= 0:
                self._tl_max_bytes = 32 * 1024 * 1024
        except Exception:  # noqa: BLE001
            self._tl_max_bytes = 32 * 1024 * 1024
        self._tl_queue: Optional["Deque[str]"] = None
        self._tl_cv = threading.Condition()
        self._tl_thread: Optional[threading.Thread] = None
        self._tl_stop = False
        self._tl_warned = False
        self._tl_dropped = 0
        self._tl_written = 0

    # ---------------- 状态 ----------------
    def reset(self) -> None:
        try:
            with self._lock:
                self._samples: Dict[str, Deque[float]] = {m: deque(maxlen=self.window) for m in METRICS}
                self._calls: Dict[str, int] = {m: 0 for m in METRICS}
                self._hits: Dict[str, int] = {m: 0 for m in ("ocr", "yolo_cls", "yolo_det")}
                self._steps = 0
                self._cur: Optional["_FrameRec"] = None
                self._yolo_ms = 0.0
                self._yolo_n = 0
                self._yolo_infer_ms = 0.0
                self._yolo_infer_n = 0
        except Exception:  # noqa: BLE001
            pass

    # ---------------- 每帧上下文 ----------------
    def begin_frame(self) -> Optional["_FrameRec"]:
        """开始一帧计时；返回帧记录令牌（失败返回 None，后续调用自动忽略）。"""
        if not self.enabled:
            return None
        try:
            with self._lock:
                self._cur = _FrameRec(self._clock())
                return self._cur
        except Exception:  # noqa: BLE001
            return None

    def mark(self, rec: Optional["_FrameRec"], name: str) -> None:
        """给帧记录打一个相对 ms 时间点（如 ocr_done/yolo_done/action_done），仅用于时间线。"""
        try:
            if rec is not None and name:
                rec.marks[name] = round((self._clock() - rec.t0) * 1000.0, 2)
        except Exception:  # noqa: BLE001
            pass

    def record(self, metric: str, ms: float, hit: Optional[bool] = None) -> None:
        """记一次耗时（ms）。metric 不在 METRICS 中会自动忽略；hit 仅对 ocr/yolo_cls/yolo_det 有效。"""
        if not self.enabled:
            return
        try:
            if metric not in self._samples:
                return
            ms = float(ms)
            if ms < 0:
                ms = 0.0
            with self._lock:
                self._samples[metric].append(round(ms, 3))
                self._calls[metric] += 1
                if hit is not None and metric in self._hits and hit:
                    self._hits[metric] += 1
                # 帧内自动归档：未显式调用 consume 的维度也要进 step 明细
                cur = self._cur
                if cur is not None and metric != "step":
                    cur.parts[metric] = cur.parts.get(metric, 0.0) + ms
                    if hit is not None and metric in ("ocr", "yolo_cls", "yolo_det"):
                        cur.hits.setdefault(metric, [0, 0])
                        cur.hits[metric][1] += 1
                        if hit:
                            cur.hits[metric][0] += 1
        except Exception:  # noqa: BLE001
            pass

    def record_yolo(self, kind: str, ms: float, hit: bool) -> None:
        """YOLO 专用：kind ∈ {'cls','det'}。真实推理与结果缓存命中都经过这里。"""
        try:
            key = "yolo_cls" if kind == "cls" else "yolo_det"
            if not self.enabled:
                return
            ms = float(ms)
            with self._lock:
                # 总 yolo 维度：每次调用（推理或结果命中）一条，p50/p95 反映调用点实际付出
                self._samples["yolo"].append(round(max(0.0, ms), 3))
                self._calls["yolo"] += 1
                self._calls.setdefault(key, 0)
                self._calls[key] = self._calls.get(key, 0) + 1
                self._hits.setdefault(key, 0)
                self._hits[key] = self._hits.get(key, 0) + (1 if hit else 0)
                self._yolo_ms += ms
                self._yolo_n += 1
                if not hit:
                    self._yolo_infer_ms += ms
                    self._yolo_infer_n += 1
                cur = self._cur
                if cur is not None:
                    cur.parts["yolo"] = cur.parts.get("yolo", 0.0) + ms
                    cur.hits.setdefault(key, [0, 0])
                    cur.hits[key][0] += 1 if hit else 0
                    cur.hits[key][1] += 1
        except Exception:  # noqa: BLE001
            pass

    def end_frame(self, rec: Optional["_FrameRec"], *, action_ms: Optional[float] = None,
                  action_hit: Optional[bool] = None, step_ms: Optional[float] = None,
                  sleep_ms: Optional[float] = None, capture_ms: Optional[float] = None) -> Optional[dict]:
        """结束一帧：写 step 样本、入时间线队列、按步数/秒数触发汇总。返回聚合快照（供测试/调用方读取）。

        action = step 墙钟 − capture − ocr：即路由/打分/ handler 等待/动作/取证等剩余全部耗时。
        step / capture / ocr 由 begin_frame/record/end_frame 的时钟得到，无需调用方再传。
        """
        if not self.enabled:
            return None
        try:
            now = self._clock()
            with self._lock:
                cur = self._cur
                if cur is None or (rec is not None and cur is not rec):
                    # 帧令牌不匹配（例如并发/重入）：不污染当前帧
                    return None
                self._cur = None
                total = (now - cur.t0) * 1000.0 if step_ms is None else float(step_ms)
                total = max(0.0, total)
                self._samples["step"].append(round(max(0.0, total), 3))
                self._calls["step"] += 1
                self._steps += 1
                if action_ms is None:
                    action_ms = max(0.0, total - cur.parts.get("capture", 0.0) - cur.parts.get("ocr", 0.0))
                self._samples["action"].append(round(float(action_ms), 3))
                self._calls["action"] += 1
                if action_hit is not None:
                    cur.hits.setdefault("action", [0, 0])
                    cur.hits["action"][0] += 1 if action_hit else 0
                    cur.hits["action"][1] += 1
                if sleep_ms is not None and float(sleep_ms) > 0:
                    self._samples["sleep"].append(round(float(sleep_ms), 3))
                    self._calls["sleep"] += 1
                line = None
                if self.timeline:
                    line = self._build_line_locked(cur, now, total, action_ms, action_hit,
                                                   sleep_ms, capture_ms)
                steps = self._steps
                due = (steps % self.every_steps == 0) or (
                    self.every_seconds > 0 and (now - self._last_report_ts) >= self.every_seconds)
                report = self._build_report_locked(now) if due else None
                if due:
                    self._last_report_ts = now
            if line is not None:
                self._enqueue_timeline(line)
            if report is not None:
                self._emit(report)
            return report
        except Exception:  # noqa: BLE001
            try:
                with self._lock:
                    self._cur = None
            except Exception:  # noqa: BLE001
                pass
            return None

    def flush(self, now: Optional[float] = None) -> Optional[dict]:
        """立即输出一行汇总（正常停止 / 测试用）。"""
        if not self.enabled:
            return None
        try:
            with self._lock:
                if self._cur is not None:
                    return None
                if self._calls.get("step", 0) <= 0 and all(v == 0 for v in self._calls.values()):
                    return None
                report = self._build_report_locked(self._clock() if now is None else now)
                self._last_report_ts = self._clock()
            self._emit(report)
            return report
        except Exception:  # noqa: BLE001
            return None

    def snapshot(self) -> dict:
        """当前窗口的聚合（测试/诊断可读）。"""
        try:
            with self._lock:
                return self._build_report_locked(self._clock())
        except Exception:  # noqa: BLE001
            return {}

    # ---------------- 聚合/格式化 ----------------
    def _agg_locked(self, metric: str) -> dict:
        xs = list(self._samples.get(metric, ()))
        n = len(xs)
        return {
            "n": self._calls.get(metric, 0),
            "win": n,
            "p50": round(percentile(xs, 0.50), 2) if n else 0.0,
            "p95": round(percentile(xs, 0.95), 2) if n else 0.0,
            "mean": round(sum(xs) / n, 2) if n else 0.0,
            "max": round(max(xs), 2) if n else 0.0,
        }

    def _build_report_locked(self, now: float) -> dict:
        metrics = {m: self._agg_locked(m) for m in METRICS}
        hits = {}
        for k, total in self._hits.items():
            if k in ("ocr", "yolo_cls", "yolo_det"):
                calls = self._calls.get(k, 0)
                hits[k] = {"hits": int(total), "calls": int(calls),
                           "rate": round(100.0 * total / calls, 1) if calls else 0.0}
        return {
            "steps": self._steps,
            "uptime_s": round(now - self._t0, 2),
            "metrics": metrics,
            "hits": hits,
            "yolo": {
                "calls": int(self._yolo_n),
                "try_ms": round(float(self._yolo_ms), 1),
                "infer_calls": int(self._yolo_infer_n),
                "infer_ms": round(float(self._yolo_infer_ms), 1),
            },
        }

    @staticmethod
    def format_report(report: dict) -> str:
        """一行文本汇总，log 里可直接 grep `[PERF]`。"""
        m = report.get("metrics", {})
        h = report.get("hits", {})
        y = report.get("yolo", {})

        def cell(name: str) -> str:
            a = m.get(name, {})
            return f"{name} {a.get('p50', 0.0):.1f}/{a.get('p95', 0.0):.2f}ms×{a.get('n', 0)}"

        ocr_hit = h.get("ocr", {}).get("hits", 0)
        ocr_calls = h.get("ocr", {}).get("calls", 0)
        det_rate = h.get("yolo_det", {}).get("rate", 0.0)
        return (
            f"[PERF] steps={report.get('steps', 0)} uptime={report.get('uptime_s', 0.0):.1f}s "
            f"(p50/p95)" + " | ".join(cell(n) for n in ("step", "capture", "ocr", "yolo", "action", "sleep"))
            + f" | ocr_hit={ocr_hit}/{ocr_calls} yolo_det_hit={det_rate:.0f}% "
            f"yolo_infer={y.get('infer_calls', 0)}次/{y.get('infer_ms', 0.0):.0f}ms"
        )

    def _emit(self, report: dict) -> None:
        try:
            self._log.info(self.format_report(report))
        except Exception:  # noqa: BLE001
            pass

    # ---------------- 时间线（可选，后台落盘） ----------------
    def _build_line_locked(self, cur: "_FrameRec", now: float, total: float,
                           action_ms, action_hit, sleep_ms, capture_ms) -> Optional[str]:
        try:
            parts = dict(cur.parts)
            if action_ms is not None:
                parts["action"] = float(action_ms)
            if action_hit is not None:
                cur.hits.setdefault("action", [0, 0])
                cur.hits["action"][0] += 1 if action_hit else 0
                cur.hits["action"][1] += 1
            rec = {
                "ts": round(time.time(), 3),
                "step": self._steps,
                "total_ms": round(max(0.0, total), 2),
                "ms": {k: round(float(v), 2) for k, v in sorted(parts.items())},
                "hits": {k: list(v) for k, v in cur.hits.items()},
                "marks": cur.marks,
                "tags": cur.tags,
            }
            return json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
        except Exception:  # noqa: BLE001
            return None

    def _enqueue_timeline(self, line: str) -> None:
        """非阻塞入队；写线程首次需要时才启动。队列满时丢弃最旧（埋点不拖慢主流程）。"""
        try:
            with self._tl_cv:
                if self._tl_queue is None:
                    self._tl_queue = deque(maxlen=4096)
                if self._tl_thread is None or not self._tl_thread.is_alive():
                    self._tl_stop = False
                    self._tl_thread = threading.Thread(target=self._timeline_writer, name="PerfTimeline", daemon=True)
                    self._tl_thread.start()
                if len(self._tl_queue) >= 4096:
                    self._tl_dropped += 1
                self._tl_queue.append(line)
                self._tl_cv.notify()
        except Exception:  # noqa: BLE001
            pass

    def _timeline_writer(self) -> None:
        while True:
            try:
                with self._tl_cv:
                    while self._tl_queue is not None and not self._tl_queue and not self._tl_stop:
                        self._tl_cv.wait(timeout=0.5)
                    if self._tl_queue is None or (not self._tl_queue and self._tl_stop):
                        break
                    batch = list(self._tl_queue) if self._tl_queue is not None else []
                    if self._tl_queue is not None:
                        self._tl_queue.clear()
                if not batch:
                    continue
                try:
                    self._tl_path.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        size = self._tl_path.stat().st_size
                    except OSError:
                        size = 0
                    if size + sum(len(x) for x in batch) > self._tl_max_bytes:
                        try:
                            self._tl_path.replace(str(self._tl_path) + ".1")
                        except Exception:  # noqa: BLE001
                            pass
                    with open(self._tl_path, "a", encoding="utf-8") as f:
                        for ln in batch:
                            f.write(ln + "\n")
                    self._tl_written += len(batch)
                except Exception as e:  # noqa: BLE001
                    if not self._tl_warned:
                        self._tl_warned = True
                        try:
                            self._log.debug(f"timeline 写入失败，已静默关闭: {e}")
                        except Exception:  # noqa: BLE001
                            pass
                    return
            except Exception:  # noqa: BLE001
                return

    def close(self, timeout: float = 0.3) -> None:
        """停止时间线写线程（尽力写完队列，至多等 timeout 秒）。"""
        try:
            th = self._tl_thread
            if th is None:
                return
            with self._tl_cv:
                self._tl_stop = True
                self._tl_cv.notify_all()
            th.join(timeout=max(0.0, float(timeout)))
        except Exception:  # noqa: BLE001
            pass
        try:
            if self._tl_thread is not None and not self._tl_thread.is_alive():
                with self._tl_cv:
                    self._tl_thread = None
        except Exception:  # noqa: BLE001
            pass


class _FrameRec:
    """单帧记录令牌：parts=实际耗时累加；marks=时间线里程碑；tags=附加标签（如当前阶段）。"""

    __slots__ = ("t0", "parts", "hits", "marks", "tags")

    def __init__(self, t0: float):
        self.t0 = t0
        self.parts: Dict[str, float] = {}
        self.hits: Dict[str, list] = {}
        self.marks: Dict[str, float] = {}
        self.tags: Dict[str, str] = {}


# ---------------- 模块级单例 + 无异常便捷函数 ----------------
TRACKER = PerfTracker()


def begin_frame():
    try:
        return TRACKER.begin_frame()
    except Exception:  # noqa: BLE001
        return None


def mark(rec, name: str) -> None:
    try:
        TRACKER.mark(rec, name)
    except Exception:  # noqa: BLE001
        pass


def tag(rec, **kv) -> None:
    try:
        if rec is not None:
            rec.tags.update({k: str(v) for k, v in kv.items() if v is not None})
    except Exception:  # noqa: BLE001
        pass


def record(metric: str, ms: float, hit: Optional[bool] = None) -> None:
    try:
        TRACKER.record(metric, ms, hit)
    except Exception:  # noqa: BLE001
        pass


def record_yolo(kind: str, ms: float, hit: bool) -> None:
    try:
        TRACKER.record_yolo(kind, ms, hit)
    except Exception:  # noqa: BLE001
        pass


def end_frame(rec, **kw):
    try:
        return TRACKER.end_frame(rec, **kw)
    except Exception:  # noqa: BLE001
        return None


def flush():
    try:
        return TRACKER.flush()
    except Exception:  # noqa: BLE001
        return None


def close(timeout: float = 0.3) -> None:
    try:
        TRACKER.close(timeout=timeout)
    except Exception:  # noqa: BLE001
        pass


def wrap(metric: str, fn, *args, hit_fn=None, **kwargs):
    """替身调用：计时 fn(*args, **kwargs) 并 record；原样返回或原样抛异常（不改变调用方语义）。"""
    try:
        enabled = TRACKER.enabled
    except Exception:  # noqa: BLE001
        enabled = False
    if not enabled:
        return fn(*args, **kwargs)
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    try:
        ms = (time.perf_counter() - t0) * 1000.0
        hit = None
        if hit_fn is not None:
            try:
                hit = bool(hit_fn(out))
            except Exception:  # noqa: BLE001
                hit = None
        TRACKER.record(metric, ms, hit)
    except Exception:  # noqa: BLE001
        pass
    return out
