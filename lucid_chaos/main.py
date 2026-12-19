"""
Main entry point for Chaos Bot PC automation.
"""

import sys
import os
import json
import time
import logging
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ctypes
from pathlib import Path
from lucid_chaos.core.log_rotator import RunCappedFileHandler
from lucid_chaos.fsm.orchestrator import ChaosOrchestrator
from lucid_chaos.core import perf_tracker

# P0-2：主循环纯轮询空睡（原 0.1s → 25ms）。只缩这一处"每步之后无条件的空等"，
# 不碰 InputController.delay_scale / 动作 delay_after 下限 / AUTO、CTRL 等按键节奏。
LOOP_IDLE_SLEEP_S = 0.025

def ensure_admin():
    """Self-elevate to Administrator so Win32 PostMessage is not blocked by UIPI.

    游戏以管理员权限运行时，非管理员进程的鼠标/键盘 PostMessage 会被系统拒绝
    (WinError 5)。GUI 入口 run_gui.py 已有同样逻辑；无头模式此前缺失，导致
    后台输入全部失败、脚本空转卡死。
    """
    try:
        if os.environ.get("NO_ELEVATE"):
            return
        if not bool(ctypes.windll.shell32.IsUserAnAdmin()):
            script = str(Path(__file__).resolve())
            params = f'"{script}"'
            work_dir = str(Path(__file__).resolve().parent.parent)
            ret = ctypes.windll.shell32.ShellExecuteW(
                None, "runas", sys.executable, params, work_dir, 1
            )
            if ret > 32:
                sys.exit(0)
    except Exception:
        pass

def disable_quick_edit():
    """Disable Windows CMD QuickEdit mode to prevent mouse clicks from freezing the process."""
    try:
        kernel32 = ctypes.windll.kernel32
        hStdin = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(hStdin, ctypes.byref(mode)):
            # Remove ENABLE_QUICK_EDIT_MODE (0x0040) and keep ENABLE_EXTENDED_FLAGS (0x0080)
            new_mode = (mode.value & ~0x0040) | 0x0080
            kernel32.SetConsoleMode(hStdin, new_mode)
    except Exception:
        pass

def setup_logging(cfg: dict = None):
    # Force line buffering for immediate output
    # errors="replace": 控制台若是 GBK，日志里的 🔍/▷ 等字符只会变成 ?，
    # 不会触发 logging 的 UnicodeEncodeError（文件日志仍按 utf-8 完整记录）
    try:
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass

    cfg = cfg or {}
    log_cfg = cfg.get("logging", {}) if isinstance(cfg, dict) else {}
    max_runs = int(log_cfg.get("max_runs", 3))
    max_lines = int(log_cfg.get("max_lines_per_run", 200))

    log_path = Path(__file__).resolve().parent / "chaos_bot.log"
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            # 只保留最近 max_runs 次运行、每次最多 max_lines 行
            RunCappedFileHandler(str(log_path), max_runs=max_runs, max_lines_per_run=max_lines),
        ]
    )

def load_config() -> dict:
    cfg_path = Path(__file__).resolve().parent / "config.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def main():
    ensure_admin()
    disable_quick_edit()
    config = load_config()          # 先读配置：日志滚动上限也在里面
    setup_logging(config)
    logger = logging.getLogger("ChaosBot")
    logger.info("==========================================")
    logger.info("   《卡厄思梦境》PC端自动化挂机脚本启动")
    logger.info("   (基于 Roadmap v0.1 严格分层规范)")
    logger.info("==========================================")

    orchestrator = ChaosOrchestrator(config)

    try:
        while orchestrator.ctx.running:
            orchestrator.step()
            if not orchestrator.ctx.running:
                break
            _t_sleep = time.perf_counter()
            time.sleep(LOOP_IDLE_SLEEP_S)
            perf_tracker.record("sleep", (time.perf_counter() - _t_sleep) * 1000.0)
    except KeyboardInterrupt:
        logger.info("用户手动中止挂机脚本，正在退出...")
    except Exception as e:
        logger.exception(f"运行时异常: {e}")
    finally:
        orchestrator.stop()
        # 停机前补打一行窗口汇总（失败忽略）
        try:
            perf_tracker.flush()
            perf_tracker.close()
        except Exception:  # noqa: BLE001
            pass
        logger.info("脚本已安全停止。")

if __name__ == "__main__":
    main()
