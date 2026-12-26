"""
Full FSM Orchestrator wiring all phase managers together according to Roadmap v0.1.
Enforces OBSERVE -> DECIDE -> ACTION -> VERIFY -> TRANSITION.
"""

import time
import logging
from typing import Dict, Any

import cv2
import numpy as np
import win32con

from .engine import FSMContext, FSMStateId, StateNode
from ..core.frame import FrameContext
from ..state.screen_state import GameState, ScreenState
from ..logic.target_manager import TargetManager
from ..logic.reroll_manager import RerollManager
from ..logic.path_planner import PathPlanner, MapNode
from ..logic.node_engine import NodeDecisionEngine
from ..logic.battle_manager import BattleManager
from ..logic.escape_manager import EscapeManager
from ..logic.archive_manager import ArchiveManager
from ..logic.watchdog import Watchdog

from ..logic.story_pusher import StoryPusher
from ..router.scene_types import SceneType, should_activate_speed, text_locked_scene
from ..rl.run_state import LIVE_RUN_STATE
# P0-3 性能埋点（只读计时/汇总，全部异常安全；不改变任何判定与动作）
from ..core import perf_tracker as _perf

logger = logging.getLogger("Orchestrator")

class _CaptureTimed:
    """透明代理 ctx.capture：每次 capture() 的耗时记到 perf_tracker 的 capture 维度。

    __getattr__ 透传 ScreenCapture 的其它属性/方法，调用方（orchestrator/handlers/测试桩）无感。
    埋点自身任何异常都不影响截图结果。
    """
    __slots__ = ("_inner",)

    def __init__(self, inner):
        self._inner = inner

    def capture(self):
        t0 = time.perf_counter()
        try:
            return self._inner.capture()
        finally:
            try:
                if _perf.TRACKER.enabled:
                    _perf.record("capture", (time.perf_counter() - t0) * 1000.0)
            except Exception:  # noqa: BLE001
                pass

    def __getattr__(self, name):
        return getattr(self._inner, name)


class ChaosOrchestrator:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.mode = config.get("mode", "main_story")
        self.ctx = FSMContext(config)

        # Wire Main Story Pusher
        self.story_pusher = StoryPusher(self.ctx, config)

        # Wire Labyrinth / Phase 7 ~ Phase 14 Managers
        reroll_cfg = config.get("reroll", {})
        self.target_mgr = TargetManager(
            target_cards=reroll_cfg.get("target_cards", []),
            target_equipments=reroll_cfg.get("target_equipments", [])
        )
        self.reroll_mgr = RerollManager(
            self.ctx, self.target_mgr,
            max_retries=reroll_cfg.get("max_retries", 50)
        )
        sz_cfg = config.get("system_zero", {})
        event_only = (self.mode == "system_zero" and sz_cfg.get("event_only", True))
        pref = "event_only" if event_only else config.get("path_planning", {}).get("preference", "adaptive")
        self.path_planner = PathPlanner(
            preference=pref,
            event_only=event_only
        )
        self.node_engine = NodeDecisionEngine(self.ctx, self.target_mgr, config)
        self.story_pusher.node_engine = self.node_engine
        self.battle_mgr = BattleManager(self.ctx)
        self.escape_mgr = EscapeManager(self.ctx, config)
        self.archive_mgr = ArchiveManager(self.ctx, config)
        self.watchdog = Watchdog(self.ctx, config)
        self.router = self.story_pusher.router

        self._last_log_time = 0.0
        self._last_logged_screen = ""
        # P0-3：capture 计时代理（仅当 ctx.capture 是真实 ScreenCapture 实例时启用，测试桩保持原样）
        try:
            from ..core.capture import ScreenCapture as _ScreenCapture
            if isinstance(self.ctx.capture, _ScreenCapture):
                self.ctx.capture = _CaptureTimed(self.ctx.capture)
        except Exception:  # noqa: BLE001
            pass
        self.daily_runner = None
        self.vt_runner = None
        self.hs_runner = None
        self.material_runner = None
        if self.mode == "daily":
            from ..logic.daily_runner import DailyTaskRunner
            self.daily_runner = DailyTaskRunner(self.ctx, config, battle_mgr=self.battle_mgr)
        elif self.mode == "virtual_tactical":
            from ..logic.virtual_tactical_runner import VirtualTacticalRunner
            self.vt_runner = VirtualTacticalRunner(self.ctx, config, battle_mgr=self.battle_mgr)
        elif self.mode == "hyperspace_basin":
            from ..logic.hyperspace_runner import HyperspaceRunner
            self.hs_runner = HyperspaceRunner(self.ctx, config, battle_mgr=self.battle_mgr)
        elif self.mode == "material_farm":
            from ..logic.material_farm_runner import MaterialFarmRunner
            self.material_runner = MaterialFarmRunner(self.ctx, config, battle_mgr=self.battle_mgr)

        # 自动取证（默认开，可在 config.debug.collect_fixtures 关掉）
        debug_cfg = config.get("debug", {}) if isinstance(config, dict) else {}
        if debug_cfg.get("collect_fixtures", True):
            from ..core.fixture_collector import FixtureCollector
            from pathlib import Path as _Path
            self.fixture_collector = FixtureCollector(
                _Path(__file__).resolve().parent.parent / "fixtures_auto",
                max_files=int(debug_cfg.get("max_fixtures", 64)),
                stuck_threshold=int(debug_cfg.get("stuck_threshold", 4)),
            )
        else:
            self.fixture_collector = None

        # 全节点去重图鉴采集器（每遇到一个新奇遇/商店/装备/中立卡节点，自动存一份 1280px JPG + OCR JSON，不覆盖）
        from ..core.knowledge_collector import KnowledgeCollector
        self.knowledge_collector = KnowledgeCollector(
            enabled=bool(debug_cfg.get("collect_knowledge", True)),
            max_gallery=int(debug_cfg.get("max_gallery", 300)),
        )

        # 全局卡死守卫（默认开，`config.debug.stuck_guard` 可调；stop=0 表示不自动停止）
        guard_cfg = debug_cfg.get("stuck_guard", {}) if isinstance(debug_cfg, dict) else {}
        if guard_cfg.get("enabled", True):
            from ..core.stuck_guard import GlobalStuckGuard
            self.stuck_guard = GlobalStuckGuard(
                warn=int(guard_cfg.get("warn", 4)),
                esc=int(guard_cfg.get("esc", 6)),
                close=int(guard_cfg.get("close", 9)),
                stop=int(guard_cfg.get("stop", 14)),
                repeat_action_limit=int(guard_cfg.get("repeat_action_limit", 3)),
                slow_routes=tuple(guard_cfg.get("slow_routes", ["剧情对白演出"])),
            )
        else:
            self.stuck_guard = None

        # 数字键"选择"类动作按几下（主人实测：事件选项 / 出牌 都要**按两下**）
        try:
            times = int((config.get("input", {}) or {}).get("digit_press_times", 2))
            self.ctx.input.DIGIT_PRESS_TIMES = max(1, times)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"读取 input.digit_press_times 失败（用默认 2）: {e}")

        # 动作节拍缩放倍率（默认 1.0；调低如 0.55~0.65 可大幅压缩局内操作间隔）
        try:
            sys_cfg = config.get("system", {}) if isinstance(config, dict) else {}
            self.ctx.input.delay_scale = float(sys_cfg.get("action_delay_multiplier", 1.0))
        except Exception:  # noqa: BLE001
            self.ctx.input.delay_scale = 1.0

        # 局数与循环模式控制（run_mode: 'single'=非循环单局 / 'loop'=循环模式，上限 max_runs）
        rc_cfg = (config.get("run_control", {}) if isinstance(config, dict) else {}) or {}
        self.run_mode = str(rc_cfg.get("run_mode", "loop") or "loop").strip().lower()
        if self.run_mode not in ("single", "loop"):
            self.run_mode = "loop"
        self.max_runs = max(0, int(rc_cfg.get("max_runs", 20) or 0))
        self._target_runs = 1 if self.run_mode == "single" else self.max_runs
        self._runs_completed = 0
        self._in_active_run = False
        self._in_run_confirm_frames = 0
        self._run_finishing = False
        self._outer_hub_streak = 0
        self._last_route_name: str = ""
        if self.mode in ("galaxy_disaster", "system_zero", "labyrinth"):
            mode_desc = "非循环模式(单局)" if self.run_mode == "single" else (
                f"循环模式(上限 {self._target_runs} 局)" if self._target_runs > 0 else "循环模式(不限局数)"
            )
            logger.info(f"【局数控制】已启用 {mode_desc}")

        # Start at INIT
        self.ctx.transition_to(InitState(self))

    def _ensure_speed_2x(self, img, game_state) -> None:
        """
        全程 2X 倍速保活（2026/12/19 主人要求"全程开2倍速 Ctrl"）。

        2026/12/19 17:25-17:31 实机教训：
          * 纯像素法（slot2 bright 即认为有图标）在 难度选择页 / 结算页 / 部分对白页误触发：
            这些页面右上角没有 CTRL 图标，slot2 的亮像素来自其它 UI；反复按 CTRL 把倍速关掉，
            还惊动卡死守卫发 ESC。**必须先用 OCR 读到右上角的 CTRL 字样**（实机：对白页 CTRL 在
            (0.90, 0.15)，难度页读到的是 "2,101" 而非 CTRL），没有 CTRL 证据绝不按键。
          * 点亮阈值：实机 1280x720 帧点亮后 slot2 金色像素约 14（2560x1440 的 proceed_door 为 909），
            原来写 45 会把已点亮误判成未点亮再按一次 → 来回开关。改为自适应：gold >= max(5, 0.00001*面积)。
        保留白名单 + 冷却（3s），连续失败 4 次后放弃本局不再尝试。
        """
        _SPEED_SCENES_2X = {
            "BATTLE", "CUTSCENE_DIALOG", "EVENT_CHOICE", "CAMP_SHOP",
            "EPIPHANY_CARDS", "EPIPHANY_HERO", "EQUIP_ASSIGN", "SETTLEMENT_LOOT",
            "TREATMENT_CENTER", "DREAM_MODE",
        }
        if not getattr(self, "story_pusher", None) or img is None or getattr(img, "size", 0) == 0:
            return
        now = time.time()
        if now - getattr(self, "_speed_2x_last_ts", 0.0) < 3.0:
            return
        try:
            h, w = img.shape[:2]
            route_name = getattr(getattr(game_state, "route", None), "name", "")
            if route_name not in _SPEED_SCENES_2X:
                return
            # ① 必须 OCR 在右上角读到 CTRL 字样（无 CTRL 证据 = 该画面没有倍速按钮，绝不按键）。
            #    实机：对白/事件页 CTRL 位于 (rx≈0.904, ry≈0.147) —— 不是旧代码假设的 ry≈0.03~0.08；
            #    难度选择页同位置读到的是 "2,101" 而非 CTRL。
            ctrl_seen = False
            ctrl_ry = 0.0
            for t in (getattr(game_state, "targets", None) or []):
                tx = (getattr(t, "text", "") or "").upper()
                rx, ry = getattr(t, "center_rel", (0.0, 1.0))
                if "CTRL" in tx and rx >= 0.80 and ry <= 0.22:
                    ctrl_seen = True
                    ctrl_ry = float(ry)
                    break
            if not ctrl_seen:
                # state.targets 漏读时，对右上角做一次小 ROI OCR 复核（只读，无动作）
                try:
                    roi = img[0:int(0.22 * h), int(0.78 * w):w]
                    if roi.size > 0:
                        z = cv2.resize(roi, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                        for t in (self.ctx.vision.locate_all_texts(z, min_score=0.2, ocr_kwargs={"text_score": 0.28, "box_thresh": 0.3}) or []):
                            if "CTRL" in (getattr(t, "text", "") or "").upper():
                                ctrl_seen = True
                                # t.center_rel is relative to roi (0..0.22*h)
                                ctrl_ry = float(getattr(t, "center_rel", (0.0, 0.35))[1]) * 0.22
                                break
                except Exception:  # noqa: BLE001
                    pass
            if not ctrl_seen:
                return
            # ② 金色高亮带：按实际 OCR 到的 CTRL 标签纵坐标自适应（战斗 ry≈0.08 -> 图标 0.02..0.09；
            #    剧情/事件 ry≈0.15 -> 图标 0.09..0.19），修复旧版写死 0.10..0.19 把战斗 2X 反复关掉的 Bug！
            if ctrl_ry > 0.0 and ctrl_ry <= 0.105:
                cy1, cy2 = int(0.020 * h), int(0.090 * h)
            else:
                cy1, cy2 = int(0.100 * h), int(0.190 * h)
            crop = img[cy1:cy2, int(0.870 * w):int(0.930 * w)]
            if crop.size == 0:
                return
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            gold = int(np.count_nonzero(cv2.inRange(hsv, np.array([10, 80, 110]), np.array([35, 255, 255]))))
            lit_threshold = max(40, int(0.000055 * h * w))
            if gold >= lit_threshold:
                self._speed_2x_fails = 0
                return
            fails = getattr(self, "_speed_2x_fails", 0)
            if fails >= 4:
                return
            if now - float(getattr(self.ctx, "_last_speed_2x_ts", 0.0) or 0.0) < 8.0:
                return
            self._speed_2x_last_ts = now
            self.ctx._last_speed_2x_ts = now
            self._speed_2x_fails = fails + 1
            logger.info(f"【全局2X】右上角 CTRL 图标已确认，金色像素={gold}（<{lit_threshold} 未点亮）-> 按 CTRL 激活 2 倍速 [{route_name}]")
            self.ctx.input.tap_action("toggle_speed", delay_after=0.25, label="【全局2X】CTRL激活倍速")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"【全局2X】检查失败（忽略）: {e}")

    def _ensure_speed_2x_legacy(self, img, game_state) -> None:
        """
        旧版：仅 should_activate_speed(scene) 的 7 个场景，经 OCR CTRL 触发。保留未调用。
        """
        if not getattr(self, "story_pusher", None) or img is None:
            return
        if getattr(self, "_speed_cooldown", 0) > 0:
            self._speed_cooldown -= 1
            return
        scene = getattr(game_state, "route", None)
        try:
            if not should_activate_speed(scene):
                return
            if self.story_pusher.ensure_speed_2x(img):
                self._speed_cooldown = 5      # 点过之后给游戏几帧时间去点亮图标
        except Exception as e:  # noqa: BLE001
            logger.debug(f"【常驻加速】检查失败（忽略）: {e}")

    def _collect_outer_fixture(self, img, runner, mode_tag: str) -> None:
        """Sample unique outer-game screens and stuck frames via FixtureCollector."""
        if self.fixture_collector is None or img is None:
            return
        try:
            phase = getattr(runner, "phase", "RUN")
            scene_tag = getattr(runner, "last_scene_tag", mode_tag.upper())
            self.fixture_collector.tick(
                img,
                decision=mode_tag,
                route=f"{mode_tag}:{phase}",
                screen=scene_tag,
            )
        except Exception:  # noqa: BLE001
            pass

    def stop(self):
        """Stop orchestrator and release overlay."""
        try:
            if getattr(self.ctx, "input", None) is not None:
                self.ctx.input.release_modifiers()
        except Exception:  # noqa: BLE001
            pass
        self.ctx.stop()

    def step(self):
        """Single loop step with watchdog protection."""
        # P0-3：整步墙钟埋点（含所有 return 分支；失败零影响）
        _pt = None
        try:
            _pt = _perf.begin_frame() if _perf.TRACKER.enabled else None
        except Exception:  # noqa: BLE001
            _pt = None
        try:
            self._step_body()
        finally:
            try:
                if _pt is not None:
                    _perf.end_frame(_pt)
            except Exception:  # noqa: BLE001
                pass

    def _step_body(self):
        """原 step 主体（逻辑逐行未改，仅由 step 包一层计时）。"""
        if not self.ctx.running:
            return

        # Ensure target window is connected
        if not self.ctx.window.is_valid:
            if not self.ctx.window.find_window():
                logger.info("等待游戏窗口《卡厄思梦境》出现...")
                time.sleep(2.0)
                return

        # Capture & Observe
        img = self.ctx.capture.capture()
        if img is None:
            time.sleep(0.25)
            return

        # OK-script 风格【YOLO-First 极速短路】（<2ms GPU，跳过 240ms 全屏 OCR）：
        # 仅在局内原生 AUTO 已点亮且当前难度不需要 smart 接管时启用，零 OCR 高频观战，
        # 一旦画面切出战斗（胜利/灵光/弹窗）立刻回落正常 OCR 流程。
        if (
            self.mode in ("main_story", "system_zero", "galaxy_disaster")
            and self._in_active_run
            and getattr(self, "story_pusher", None) is not None
        ):
            try:
                _sp = self.story_pusher
                _eff_lv = int(getattr(_sp, "current_chaos_level", 0) or 0)
                _min_lv = int(getattr(_sp, "smart_min_level", 0) or 0)
                _smart_active = (
                    getattr(_sp, "battle_action", "native_auto") == "smart"
                    and not (_min_lv > 0 and 0 < _eff_lv < _min_lv)
                )
                if not _smart_active and _sp.battle_mgr.inspect_auto_battle_status(img) == "ACTIVE":
                    from ..core.yolo_vision import YOLO_VISION
                    _yp = YOLO_VISION.predict_scene(img) if YOLO_VISION.is_cls_ready else None
                    if _yp is not None and _yp.scene_name == "BATTLE" and float(_yp.prob) >= 0.70:
                        now_f = time.time()
                        if now_f - self._last_log_time > 4.0:
                            logger.info(
                                f"【极速观战】YOLO-First 直通 ({_yp.scene_name} {_yp.prob:.0%}，AUTO 已亮，跳过 OCR)"
                            )
                            self._last_log_time = now_f
                        time.sleep(0.45)
                        return
            except Exception:  # noqa: BLE001
                pass

        # 一帧只做一次观测：FrameContext 收拢 OCR 结果 + 共用模板库 + 亮度归一化副本，
        # observer 直接复用其中的 targets（不再重复 OCR）。
        frame = FrameContext.from_image(img, ocr=self.ctx.vision)
        game_state = self.ctx.observer.observe_frame(frame)
        game_state.frame = frame
        # ---- 每帧 HUD 观测（P0）：HP/金币写入 game_state；读不到就写 None，绝不默认健康 ----
        self._apply_hud_state(img, game_state, frame)
        self.ctx.last_game_state = game_state

        # Periodic logging
        now = time.time()
        screen_name = game_state.screen.name
        if screen_name != self._last_logged_screen or (now - self._last_log_time > 4.0):
            if self.mode == "daily":
                mode_tag = "【一键清日常】"
            elif self.mode == "virtual_tactical":
                mode_tag = "【虚拟战术模拟】"
            elif self.mode == "hyperspace_basin":
                mode_tag = "【超空间流域】"
            elif self.mode == "material_farm":
                mode_tag = "【刷材料】"
            elif self.mode == "system_zero":
                mode_tag = "【零号系统】"
            elif self.mode == "galaxy_disaster":
                mode_tag = "【银河系灾害】"
            elif self.mode == "main_story":
                mode_tag = "【主线推进】"
            else:
                mode_tag = "【迷宫肉鸽】"
            from ..ui.worker import SCENE_NAMES_CN
            cn_screen = SCENE_NAMES_CN.get(screen_name, screen_name)
            logger.info(f"{mode_tag} 当前处于: [{cn_screen}] (识别度: {game_state.confidence:.0f}%)")
            self._last_logged_screen = screen_name
            self._last_log_time = now

        # Watchdog Health Check (authoritative SceneRouter route preferred over 1% legacy screen)
        if not self.watchdog.check(game_state, route_name=self._last_route_name):
            return

        # Execution Routing based on Mode
        if self.mode == "daily" and self.daily_runner is not None:
            self.daily_runner.step(game_state)
            self._collect_outer_fixture(img, self.daily_runner, "daily")
            if self.daily_runner.is_finished:
                logger.info("【一键清日常】全部日常任务已安全执行完毕，自动停止。")
                self.ctx.running = False
            return
        elif self.mode == "virtual_tactical" and self.vt_runner is not None:
            self.vt_runner.step(game_state)
            self._collect_outer_fixture(img, self.vt_runner, "virtual_tactical")
            if self.vt_runner.is_finished:
                logger.info("【虚拟战术模拟】全部体验关卡已安全通关并领奖，自动停止。")
                self.ctx.running = False
            return
        elif self.mode == "hyperspace_basin" and self.hs_runner is not None:
            self.hs_runner.step(game_state)
            self._collect_outer_fixture(img, self.hs_runner, "hyperspace_basin")
            if self.hs_runner.is_finished:
                logger.info("【超空间流域】当前次元黄昏可刷关卡已全部处理完毕，自动停止。")
                self.ctx.running = False
            return
        elif self.mode == "material_farm" and self.material_runner is not None:
            self.material_runner.step(game_state)
            self._collect_outer_fixture(img, self.material_runner, "material_farm")
            if self.material_runner.is_finished:
                logger.info("【刷材料】当前模擬戰鬥訓練刷取任务已完成，自动停止。")
                self.ctx.running = False
            return
        elif self.mode in ("main_story", "system_zero", "galaxy_disaster"):
            # 局数控制前置检查：若本局已打完并回到外层大厅/活动页，绝不误点进入下一局，直接结算局数并按配置退出
            if self._check_run_control_before(game_state):
                return
            # 清空上一帧残留的 last_action，避免战斗观战/黑屏静默等待期间把战前旧动作误算成"连续重复 10 次"
            self.ctx.input.last_action = ""
            self.story_pusher.step(game_state)
            if getattr(self.ctx, "overlay", None) is not None and not getattr(self.ctx.input, "last_action", ""):
                try:
                    from ..core.yolo_vision import YOLO_VISION
                    if YOLO_VISION.is_det_ready:
                        ih, iw = img.shape[:2]
                        y_boxes = YOLO_VISION.detect_ui(img, conf_thres=0.45)[:6]
                        if y_boxes:
                            ov_boxes = [
                                {
                                    "bbox": (
                                        int(b.x1 * iw),
                                        int(b.y1 * ih),
                                        max(8, int((b.x2 - b.x1) * iw)),
                                        max(8, int((b.y2 - b.y1) * ih)),
                                    ),
                                    "color": "#00E5FF" if b.cls_name != "confirm_btn" else "#FF9100",
                                    "width": 2,
                                }
                                for b in y_boxes
                            ]
                            self.ctx.overlay.show_boxes(ov_boxes, duration=1.0)
                except Exception:  # noqa: BLE001
                    pass
            r_obj = getattr(game_state, "route", None)
            if r_obj is not None and getattr(r_obj, "name", "UNKNOWN") != "UNKNOWN":
                self._last_route_name = r_obj.name
                self.watchdog.sync_route(game_state)
            self._update_run_control_after(game_state)
        else:
            if self._check_run_control_before(game_state):
                return
            # FSM State execution for labyrinth
            if self.ctx.current_state:
                self.ctx.current_state.step(game_state)
            self._update_run_control_after(game_state)

        # 局内常驻 2X 补刀：右上角 ⏩/AUTO 没点亮就点亮（放在场景动作之后，不抢主动作）
        self._ensure_speed_2x(img, game_state)

        # 自动取证：卡住 / 本场首次出现的界面 -> 存图（给自己攒形状特征素材，不改任何判定）
        if self.fixture_collector is not None:
            self.fixture_collector.tick(
                img,
                decision=getattr(game_state, "decision", ""),
                route=getattr(game_state, "route", None),
                screen=game_state.screen.name,
            )

        # 全节点去重图鉴采集（按节点指纹去重留存原图 + 全量 JSONL 决策日志，供 5~10 轮后离线全局调优）
        if getattr(self, "knowledge_collector", None) is not None:
            route_val = getattr(getattr(game_state, "route", None), "value", "") or ""
            self.knowledge_collector.record(
                img,
                route=route_val,
                targets=getattr(frame, "targets", None),
                action=getattr(self.ctx.input, "last_action", "") or "",
                decision=getattr(game_state, "decision", ""),
            )

        # 全局卡死守卫：发现"原地打转"就逐级自救，实在不行**安全停止**（主人不用再 Ctrl+C）
        self._run_stuck_guard(img, game_state)

    def _apply_hud_state(self, img, game_state, frame=None) -> None:
        """每帧提取 HUD 数值并写入 game_state（及 LIVE_RUN_STATE 的已知字段）。

        - 失败/读不到一律写 None，覆盖上一帧残留，防止旧值被当作本帧证据。
        - LIVE_RUN_STATE 同步只在有真实读数时进行（sync_vitals 会忽略 None；
          hp 只接受 (0,1.05] 的分数，这里直接写 hp_ratio 0..1 合法；gold 接受 >=0 整数）。
          未知时不写，避免用旧值/默认值污染单一事实源。
        """
        try:
            from ..core.hud_state import extract_hud_state
            targets = getattr(frame, "targets", None) or getattr(game_state, "targets", None)
            texts = getattr(game_state, "raw_texts", None)
            hud = extract_hud_state(img, ocr_targets=targets, text_corpus=" ".join(texts) if texts else None)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"【HUD观测】提取失败（忽略，本帧全部置 None）: {e}")
            hud = None
        if hud is None:
            game_state.hp_ratio = None
            game_state.hp_current = None
            game_state.hp_max = None
            game_state.gold = None
            game_state.stress_values = []
            game_state.hud_source = "none"
            self._link_hud_to_planners(game_state)
            return
        game_state.hp_ratio = hud.get("hp_ratio")
        game_state.hp_current = hud.get("hp_current")
        game_state.hp_max = hud.get("hp_max")
        game_state.gold = hud.get("gold")
        game_state.stress_values = list(hud.get("stress_values") or [])
        game_state.hud_source = hud.get("source", "none")
        self._link_hud_to_planners(game_state)
        try:
            LIVE_RUN_STATE.sync_vitals(gold=game_state.gold, hp=game_state.hp_ratio)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"【HUD观测】同步 LIVE_RUN_STATE 失败（忽略）: {e}")
        if game_state.hp_ratio is not None or game_state.gold is not None or game_state.hp_current is not None:
            logger.debug(
                f"【HUD观测】HP={game_state.hp_current}/{game_state.hp_max} "
                f"ratio={game_state.hp_ratio if game_state.hp_ratio is None else round(game_state.hp_ratio, 3)} "
                f"来源={game_state.hud_source} 金币={game_state.gold}"
            )

    def _link_hud_to_planners(self, game_state) -> None:
        """把本帧观测到的 game_state 挂到所有 PathPlanner 实例上，供选路优先采用 hp_ratio。"""
        planners = [getattr(self, "path_planner", None)]
        pusher = getattr(self, "story_pusher", None)
        if pusher is not None:
            planners.append(getattr(pusher, "path_planner", None))
            router = getattr(pusher, "router", None)
            planners.append(getattr(router, "path_planner", None))
        for pl in planners:
            if pl is not None:
                try:
                    pl._last_hud_state = game_state
                except Exception:  # noqa: BLE001
                    pass

    # -------------------------------------------------------------
    # 局数与单次/循环模式控制
    # -------------------------------------------------------------
    _IN_RUN_SCENES = frozenset({
        SceneType.BATTLE,
        SceneType.ROGUELIKE_MAP,
        SceneType.CAMP_SHOP,
        SceneType.EVENT_CHOICE,
        SceneType.EPIPHANY_HERO,
        SceneType.EPIPHANY_CARDS,
        SceneType.EQUIP_ASSIGN,
    })
    _FINISHING_SCENES = frozenset({
        SceneType.SETTLEMENT_LOOT,
        SceneType.DREAM_MODE,
        SceneType.TREATMENT_CENTER,
    })
    _OUTER_HUB_SCENES = frozenset({
        SceneType.HOME_LOBBY,
        SceneType.GALAXY_DISASTER,
        SceneType.CHAOS_SELECT,
        SceneType.SYSTEM_ZERO_LOBBY,
        SceneType.CODEX_SELECT,
    })

    def _check_run_control_before(self, game_state: GameState) -> bool:
        """
        在进入新一帧路由动作前检查：若当前正在追踪一局肉鸽且已回到外层大厅/活动页，
        说明本局已彻底结算完毕 -> 累加已完成局数，达到上限则安全停止（绝不误点开下一局）。
        返回 True 表示本帧已拦截/停止，调用方应直接 return。
        """
        if self.mode not in ("galaxy_disaster", "system_zero", "labyrinth"):
            return False
        if self._target_runs <= 0 or not self._in_active_run:
            return False

        text_corpus = " ".join(game_state.raw_texts or [])
        locked = text_locked_scene(text_corpus)
        if locked is not None and locked[0] in self._OUTER_HUB_SCENES:
            if self._run_finishing or self._outer_hub_streak >= 1:
                self._runs_completed += 1
                self._in_active_run = False
                self._in_run_confirm_frames = 0
                self._run_finishing = False
                self._outer_hub_streak = 0
                logger.info(
                    f"【局数控制】检测到第 {self._runs_completed} 局已完成并返回 [{locked[0].value}] "
                    f"(进度: {self._runs_completed}/{self._target_runs}, 模式: {self.run_mode})"
                )
                if self._runs_completed >= self._target_runs:
                    logger.info(
                        f"【局数控制】已达到设定局数上限 ({self._runs_completed}/{self._target_runs})，安全退出脚本！"
                    )
                    self.ctx.running = False
                    return True
                return False
            # 首次看到外层界面且尚未见过结算页 -> 静默确认 1 帧（不点任何按钮），防单帧 OCR 误判
            self._outer_hub_streak += 1
            logger.info(f"【局数控制】检测到外层界面 [{locked[0].value}]，静默二次确认本局是否已结束...")
            time.sleep(0.6)
            return True

        self._outer_hub_streak = 0
        return False

    def _update_run_control_after(self, game_state: GameState) -> None:
        """根据本帧路由结果维护局内/结算状态机。"""
        if self.mode not in ("galaxy_disaster", "system_zero", "labyrinth"):
            return
        route = getattr(game_state, "route", None)
        if route in self._OUTER_HUB_SCENES:
            if not self._in_active_run:
                self._in_run_confirm_frames = 0
            return
        if route in self._IN_RUN_SCENES:
            if not self._in_active_run:
                self._in_run_confirm_frames += 1
                if self._in_run_confirm_frames < 3:
                    return
                LIVE_RUN_STATE.reset()
                if hasattr(self, "path_planner") and self.path_planner is not None:
                    self.path_planner.reset_full_map_cache()
                self._in_active_run = True
                self._run_finishing = False
                self._outer_hub_streak = 0
                limit_str = "单局" if self.run_mode == "single" else (
                    f"{self._target_runs} 局" if self._target_runs > 0 else "不限"
                )
                logger.info(f"【局数控制】已进入第 {self._runs_completed + 1} 局局内流程 (目标: {limit_str})")
            return
        if self._in_active_run:
            text_corpus = " ".join(game_state.raw_texts or [])
            if route in self._FINISHING_SCENES or any(
                w in text_corpus for w in ("觸發精神異常", "触发精神异常", "探索完成", "探索失敗", "探索失败", "作戰結束", "作战结束")
            ):
                self._run_finishing = True

    # -------------------------------------------------------------
    # 全局卡死守卫
    # -------------------------------------------------------------
    def _run_stuck_guard(self, img, game_state) -> None:
        if self.stuck_guard is None:
            return
        action = getattr(self.ctx.input, "last_action", "") or ""
        route = getattr(getattr(game_state, "route", None), "value", "") or ""
        decision = self.stuck_guard.update(img, action=action, route=route)
        if decision is None:
            return
        # 战斗托管（原生 AUTO 观战）期间脚本本就不发动作，画面在正常变化时绝不能把战前残留的 last_action 当成“同一动作重复卡死”而触发级别 1/2/3/4
        if route == "战斗中" and "同一动作连续重复" in (decision.reason or ""):
            return

        logger.warning(
            f"【卡死守卫】{decision.reason} -> 升级到级别 {decision.level}：{decision.description}"
            f"（路由={decision.route or '-'}｜本轮动作={decision.action or '-'}）"
        )

        if decision.level == 1:
            # 清掉"上一帧稳定场景"的粘连 + 各 handler 的卡死阶梯，让下一轮重新判、重新试
            try:
                self.router.classifier.reset_debounce()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"【卡死守卫】重置防抖失败（忽略）: {e}")
            try:
                self.node_engine.reset_stuck_state()
            except Exception as e:  # noqa: BLE001
                logger.debug(f"【卡死守卫】重置阶梯失败（忽略）: {e}")
            logger.warning("【卡死守卫】已清空判定粘连与卡死阶梯，下一次将重新判定场景并重试动作")

        elif decision.level == 2:
            if route == "战斗中" or getattr(game_state, "screen", None) == ScreenState.BATTLE:
                logger.warning("【卡死守卫】当前处于战斗中，不发送 ESC（防止误退），按 E 键结束回合尝试脱困...")
                self.ctx.input.tap_action("end_turn", delay_after=1.0, label="【卡死守卫】战斗按E脱困")
            else:
                logger.warning("【卡死守卫】发送 ESC，尝试退回上一层...")
                self.ctx.input.send_key(win32con.VK_ESCAPE, delay_after=1.0)

        elif decision.level == 3:
            if route == "战斗中" or getattr(game_state, "screen", None) == ScreenState.BATTLE:
                logger.warning("【卡死守卫】当前处于战斗中，不点击退出区域，点击屏幕中央并按 1 号键尝试出牌...")
                self.ctx.input.click_rel(0.50, 0.50, delay_after=0.5, label="【卡死守卫】点击屏幕中央")
                self.ctx.input.tap_card(1, delay_after=1.0, label="【卡死守卫】尝试出1号牌")
            else:
                logger.warning("【卡死守卫】ESC + 点击右上角关闭/返回区域，尝试强退当前层...")
                self.ctx.input.send_key(win32con.VK_ESCAPE, delay_after=0.6)
                self.ctx.input.click_area_rel(0.93, 0.03, 0.965, 0.075, delay_after=1.0,
                                              label="【卡死守卫】关闭/返回")

        elif decision.level == 4:
            self._dump_stuck_report(decision)
            logger.error(
                "【卡死守卫】多轮自救均无效，按配置**安全停止**脚本（避免死循环空转）。"
                "请把上面那张【自动取证】图片发给开发者即可定位。"
            )
            self.ctx.running = False

    def _dump_stuck_report(self, decision) -> None:
        """打印"卡住报告"：路由、动作、最近识别文本、取证图路径——让主人一句话就能求助。"""
        try:
            st = self.getattr_last_state()
            texts = list(getattr(st, "raw_texts", []) or [])[:8]
            shots = []
            if self.fixture_collector is not None:
                from pathlib import Path as _P
                files = sorted(self.fixture_collector.out_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)
                shots = [f.name for f in files[-2:]]
            logger.error("==================== 卡住报告 ====================")
            logger.error(f"  路由      : {decision.route or '-'}")
            logger.error(f"  重复动作  : {decision.action or '-'}")
            logger.error(f"  停留轮数  : {decision.stuck_rounds}")
            logger.error(f"  原因      : {decision.reason}")
            logger.error(f"  屏幕文字  : {texts}")
            logger.error(f"  取证图片  : {shots}（见 lucid_chaos/fixtures_auto/）")
            logger.error("=================================================")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"【卡死守卫】输出报告失败（忽略）: {e}")

    def getattr_last_state(self):
        return getattr(self.ctx, "last_game_state", None)


class InitState(StateNode):
    def __init__(self, orchestrator: ChaosOrchestrator):
        super().__init__(FSMStateId.INIT, orchestrator.ctx)
        self.orch = orchestrator

    def step(self, state: GameState):
        if not self.ctx.window.find_window():
            logger.info("等待游戏窗口《卡厄思梦境》出现...")
            time.sleep(2.0)
            return

        win_info = self.ctx.window.get_info()
        logger.info(f"成功锁定游戏窗口: {win_info['title']} ({win_info['width']}x{win_info['height']})")
        if self.ctx.config.get("reroll", {}).get("enable_reroll", False):
            self.ctx.transition_to(RerollState(self.orch))
        else:
            self.ctx.transition_to(DungeonState(self.orch))


class RerollState(StateNode):
    def __init__(self, orchestrator: ChaosOrchestrator):
        super().__init__(FSMStateId.REROLL_CHECK, orchestrator.ctx)
        self.orch = orchestrator

    def step(self, state: GameState):
        if state.screen == ScreenState.BATTLE:
            logger.info("检测到处于战斗中，转入战斗状态...")
            self.ctx.transition_to(BattleState(self.orch))
            return

        if state.screen == ScreenState.OPENING_REROLL or any("代理人" in t or "选择" in t for t in state.raw_texts):
            eval_res = self.orch.reroll_mgr.evaluate_candidates(state)
            if eval_res["decision"] == "ACCEPT":
                target_name = eval_res["matched_targets"][0]
                self.orch.reroll_mgr.execute_accept(target_name, state)
                self.ctx.transition_to(DungeonState(self.orch))
            else:
                ok = self.orch.reroll_mgr.execute_retry()
                if not ok:
                    self.ctx.transition_to(StoppedState(self.orch))
            return

        # Still loading or advancing to opening
        self.ctx.input.click_rel(0.5, 0.5, delay_after=1.0)


class DungeonState(StateNode):
    def __init__(self, orchestrator: ChaosOrchestrator):
        super().__init__(FSMStateId.MAP_DETECT, orchestrator.ctx)
        self.orch = orchestrator

    def step(self, state: GameState):
        raw_img = self.ctx.capture.capture()
        if raw_img is None:
            return
        self.orch.router.dispatch(raw_img, state)


class BattleState(StateNode):
    def __init__(self, orchestrator: ChaosOrchestrator):
        super().__init__(FSMStateId.BATTLE, orchestrator.ctx)
        self.orch = orchestrator

    def step(self, state: GameState):
        if self.orch.battle_mgr.check_battle_ended(state):
            # Check if targets complete or reached milestone
            if self.orch.target_mgr.is_complete():
                logger.info("所有目标已达成！准备逃脱返程...")
                self.ctx.transition_to(EscapeState(self.orch))
            else:
                self.ctx.transition_to(DungeonState(self.orch))
            return

        if state.screen == ScreenState.EPIPHANY_SELECTION or self.orch.battle_mgr.is_epiphany_screen(state=state):
            raw_img = self.ctx.capture.capture()
            self.orch.battle_mgr.handle_epiphany_selection(raw_img=raw_img, state=state)
            return

        if state.screen == ScreenState.BATTLE:
            raw_img = self.ctx.capture.capture()
            self.orch.battle_mgr.play_round(state, raw_img=raw_img)
        else:
            self.ctx.transition_to(DungeonState(self.orch))


class EscapeState(StateNode):
    def __init__(self, orchestrator: ChaosOrchestrator):
        super().__init__(FSMStateId.ESCAPE, orchestrator.ctx)
        self.orch = orchestrator

    def step(self, state: GameState):
        self.orch.escape_mgr.execute_escape()
        # After escaping, perform archive cleanup
        self.orch.archive_mgr.maintain_archives()
        self.ctx.transition_to(StoppedState(self.orch))


class StoppedState(StateNode):
    def __init__(self, orchestrator: ChaosOrchestrator):
        super().__init__(FSMStateId.STOPPED, orchestrator.ctx)
        self.orch = orchestrator

    def step(self, state: GameState):
        logger.info("FSM in STOPPED state. Halting execution loop.")
        self.ctx.running = False
