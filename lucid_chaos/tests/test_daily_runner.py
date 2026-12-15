"""Unit tests for DailyTaskRunner bug fixes and outer scene classification."""

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent.parent))

from lucid_chaos.logic.daily_runner import (
    TOP_BACK_POS,
    TOP_HOME_POS,
    DailyTaskRunner,
    classify_outer_scene,
)


class _StubInput:
    def __init__(self, key_ok: bool = False):
        self.calls = []
        self.key_ok = key_ok

    def click_rel(self, rx, ry, **kw):
        self.calls.append(("click_rel", round(rx, 3), round(ry, 3), kw.get("label")))
        return True

    def click_target(self, tgt, **kw):
        rx, ry = getattr(tgt, "center_rel", (0.0, 0.0))
        self.calls.append(("click_target", round(rx, 3), round(ry, 3), kw.get("label")))
        return True

    def send_key(self, vk, **kw):
        self.calls.append(("send_key", vk, kw.get("label")))
        return self.key_ok

    def tap_action(self, action, **kw):
        self.calls.append(("tap_action", action, kw.get("label")))
        return True

    def drag_rel(self, x1, y1, x2, y2, **kw):
        self.calls.append(("drag_rel", x1, y1, x2, y2, kw.get("label")))
        return True


def _make_target(text: str, rx: float, ry: float):
    return SimpleNamespace(text=text, center_rel=(rx, ry), bbox=(0, 0, 10, 10))


def _make_runner(config=None, key_ok: bool = False):
    ctx = SimpleNamespace(
        input=_StubInput(key_ok=key_ok),
        capture=SimpleNamespace(capture=lambda: np.zeros((100, 160, 3), dtype=np.uint8)),
        vision=SimpleNamespace(locate_all_texts=lambda img, min_score=0.45: []),
    )
    cfg = config or {
        "daily": {
            "do_coffee": False,
            "do_policy": False,
            "do_outing": False,
            "do_stamina": True,
            "do_claim_rewards": True,
            "sim_category": "potential",
            "sim_stage": "正義",
            "auto_refill_stamina": False,
        }
    }
    battle_mgr = SimpleNamespace(play_round=lambda gs, raw_img=None: None)
    return DailyTaskRunner(ctx, cfg, battle_mgr=battle_mgr)


def _make_gs(texts_coords):
    img = np.zeros((100, 160, 3), dtype=np.uint8)
    targets = [_make_target(t, x, y) for t, x, y in texts_coords]
    frame = SimpleNamespace(valid=True, img=img, targets=targets)
    return SimpleNamespace(frame=frame, screen=None, confidence=0.0)


class TestDailyRunner(unittest.TestCase):
    def test_exit_to_lobby_uses_safe_back_and_home_coords(self):
        runner = _make_runner(key_ok=False)
        runner._exit_to_lobby("【日常】")
        runner._exit_to_lobby("【日常】")
        runner._exit_to_lobby("【日常】")
        runner._exit_to_lobby("【日常】")

        clicks = [c for c in runner.ctx.input.calls if c[0] == "click_rel"]
        self.assertIn(("click_rel", round(TOP_BACK_POS[0], 3), round(TOP_BACK_POS[1], 3), "【日常】点击左上返回"), clicks)
        self.assertIn(("click_rel", round(TOP_HOME_POS[0], 3), round(TOP_HOME_POS[1], 3), "【日常】点击右上主页"), clicks)
        for _, _, ry, _ in clicks:
            self.assertNotEqual(ry, 0.055)

    def test_stamina_combat_animation_grace_suppresses_exit(self):
        runner = _make_runner()
        runner.phase = "STAMINA"
        runner._in_sim_battle = True
        runner._battle_last_seen_ts = time.time()

        # Simulate ultimate animation / wave transition OCR with no battle tokens
        gs = _make_gs([("9999", 0.50, 0.50)])
        with patch("lucid_chaos.logic.daily_runner.time.sleep") as mock_sleep:
            runner.step(gs)
            mock_sleep.assert_called()

        self.assertEqual(runner.ctx.input.calls, [])
        self.assertEqual(runner.phase, "STAMINA")

    def test_stamina_settlement_downgrades_multiplier_when_below_x6(self):
        runner = _make_runner()
        runner.phase = "STAMINA"
        runner._last_efficiency = 6  # cost=20 -> 120 needed to repeat x6

        # Finished settlement with 65/245 stamina (>= 20 cost, < 120 x6 cost)
        gs = _make_gs([("重新開始", 0.66, 0.88), ("確認", 0.88, 0.88), ("65/245", 0.85, 0.05)])
        runner.step(gs)

        clicks = [c for c in runner.ctx.input.calls if c[0] == "click_rel"]
        self.assertEqual(clicks, [("click_rel", 0.88, 0.875, "【清体力】確認回备战调倍率")])
        self.assertEqual(runner.phase, "STAMINA")
        self.assertFalse(runner._in_sim_battle)

    def test_outing_report_not_double_counted(self):
        runner = _make_runner(
            config={
                "daily": {
                    "do_coffee": False,
                    "do_policy": False,
                    "do_outing": True,
                    "do_stamina": False,
                    "do_claim_rewards": True,
                }
            }
        )
        runner.phase = "OUTING"
        gs = _make_gs([("外出報告", 0.50, 0.25), ("好感度上升", 0.50, 0.50)])

        runner.step(gs)
        runner.step(gs)

        self.assertEqual(runner._outing_completed_count, 1)
        self.assertTrue(runner._outing_done_cur)

    def test_single_refill_dismiss_does_not_abort_stamina(self):
        runner = _make_runner()
        runner.phase = "STAMINA"
        gs = _make_gs([("補充埃忒耳", 0.50, 0.20), ("請選擇補充方式", 0.50, 0.26)])

        runner.step(gs)
        self.assertEqual(runner.phase, "STAMINA")
        self.assertEqual(runner._stamina_refill_dismiss_count, 1)

        runner.step(gs)
        self.assertEqual(runner.phase, "CLAIM")

    def test_classify_outer_scene_tags(self):
        self.assertEqual(classify_outer_scene("補充埃忒耳 請選擇補充方式"), "DAILY_REFILL_MODAL")
        self.assertEqual(classify_outer_scene("方舟都市 卡厄思 模擬 救援"), "DAILY_LOBBY")
        self.assertEqual(classify_outer_scene("方舟都市 市中心 渡假區 學院 行政區域"), "DAILY_ARK_CITY")
        self.assertEqual(classify_outer_scene("內用 外帶 點餐"), "DAILY_CAFE_MENU")
        self.assertEqual(classify_outer_scene("庭院咖啡廳 點餐"), "DAILY_CAFE")
        self.assertEqual(classify_outer_scene("政策室 印章 完成批准"), "DAILY_POLICY")
        self.assertEqual(classify_outer_scene("外出報告 好感度上升"), "DAILY_OUTING_REPORT")
        self.assertEqual(classify_outer_scene("重新開始 確認 65/245"), "DAILY_SIM_SETTLE")
        self.assertEqual(classify_outer_scene("配置隊伍 進入 戰鬥效率 6"), "DAILY_SIM_PREP")
        self.assertEqual(classify_outer_scene("當日行程 全部領取"), "DAILY_CLAIM_F3")
        self.assertEqual(classify_outer_scene("阿爾基亞補給 解鎖額外資料"), "DAILY_CLAIM_F2")


if __name__ == "__main__":
    unittest.main()
