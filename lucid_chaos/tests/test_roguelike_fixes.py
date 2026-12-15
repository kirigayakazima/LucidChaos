"""Unit tests for roguelike interruption fixes and RL fusion safeguards."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent.parent))

from lucid_chaos.core.vision_service import VisionService
from lucid_chaos.logic.node_engine import NodeDecisionEngine
from lucid_chaos.logic.path_planner import PathPlanner
from lucid_chaos.logic.story_pusher import StoryPusher
from lucid_chaos.router.router import SceneRouter
from lucid_chaos.state.screen_state import GameState, ScreenState


class _StubInput:
    def __init__(self, key_ok: bool = True):
        self.calls = []
        self.key_ok = key_ok
        self.last_action = ""

    def tap_action(self, action, **kw):
        self.calls.append(("tap_action", action, kw.get("label")))
        return self.key_ok

    def send_key(self, vk, **kw):
        self.calls.append(("send_key", vk, kw.get("label")))
        return self.key_ok

    def click_rel(self, rx, ry, **kw):
        self.calls.append(("click_rel", round(rx, 3), round(ry, 3), kw.get("label")))
        return True

    def drag_rel(self, x1, y1, x2, y2, **kw):
        self.calls.append(("drag_rel", round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3), kw.get("label")))
        return True

    def tap_card(self, idx, **kw):
        self.calls.append(("tap_card", idx, kw.get("label")))
        return True

    def click_target(self, tgt, **kw):
        rx, ry = getattr(tgt, "center_rel", (0.0, 0.0))
        self.calls.append(("click_target", getattr(tgt, "text", ""), round(rx, 3), round(ry, 3), kw.get("label")))
        return True

    def click_area_rel(self, a, b, c, d, **kw):
        self.calls.append(("click_area_rel", round((a + c) / 2, 3), round((b + d) / 2, 3), kw.get("label")))
        return True


def _t(text: str, rx: float, ry: float):
    return SimpleNamespace(text=text, center_rel=(rx, ry), bbox=(0, 0, 10, 10))


def _imread_unicode(path: Path) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None, f"Failed to load {path}"
    return img


class TestRoguelikeFixes(unittest.TestCase):
    def test_story_dialogue_filters_damage_and_combat_noise(self):
        ctx = SimpleNamespace(input=_StubInput(), overlay=None, vision=None)
        pusher = StoryPusher(ctx, {"mode": "galaxy_disaster"})
        img = np.zeros((100, 160, 3), dtype=np.uint8)
        targets = [
            _t("0508", 0.50, 0.40),
            _t("WEAK", 0.52, 0.45),
            _t("999+", 0.45, 0.50),
            _t("A", 0.48, 0.55),
            _t("跟隨前方的幻影", 0.50, 0.60),
        ]
        choices = pusher._find_story_dialogue_choices(img, ocr_targets=targets)
        self.assertEqual([c.text for c in choices], ["跟隨前方的幻影"])

    def test_banner_fallback_maps_to_valid_score_keys(self):
        planner = PathPlanner(preference="adaptive")
        scores, allow_elite = planner._resolve_node_scores(None)
        self.assertTrue(allow_elite)
        self.assertIn("QUESTION", scores)
        self.assertIn("SWORD", scores)
        # Ensure banner fallback names are actual active_scores keys (no -1000 fallback)
        fake_img = np.zeros((576, 1024, 3), dtype=np.uint8)
        planner.scan_mini_map = lambda img: {}
        planner.detect_scene_arrows = lambda img: [
            {"cx": 640, "cy": 180, "rx": 0.625, "ry": 0.31, "score": 0.9},
            {"cx": 640, "cy": 360, "rx": 0.625, "ry": 0.62, "score": 0.9},
        ]
        planner.detect_scene_banners = lambda img: [
            {"type": "QUESTION", "cx": 740, "cy": 180, "bbox": (720, 160, 40, 40), "area": 400},
            {"type": "SWORD", "cx": 740, "cy": 360, "bbox": (720, 340, 40, 40), "area": 400},
        ]
        branches = planner.evaluate_branches(fake_img)
        score_by_row = {b["row"]: b["total_score"] for b in branches}
        # QUESTION (~105 base) > -500 (never -1000 fallback penalty)
        self.assertGreater(score_by_row[0], -200.0)
        self.assertGreater(score_by_row[1], -200.0)
        self.assertGreater(score_by_row[0], score_by_row[1])

    def test_router_unstucks_full_map_overview(self):
        p = _HERE.parent.parent / "fixtures_auto" / "20261210-204150_UNKNOWN_未知巡航_stuck4.png"
        if not p.exists():
            self.skipTest("Rotating fixtures_auto sample 20261210-204150 was pruned by newer run")
        img = _imread_unicode(p)
        vision = VisionService()
        tgts = vision.locate_all_texts(img)
        stub_in = _StubInput()
        ctx = SimpleNamespace(input=stub_in, overlay=None, vision=vision)
        router = SceneRouter(ctx, {"mode": "galaxy_disaster"})
        state = GameState(screen=ScreenState.UNKNOWN, confidence=0.0)
        state.raw_texts = [t.text for t in tgts]
        state.targets = tgts

        ok = router.dispatch(img, state)
        self.assertTrue(ok)
        self.assertEqual(state.decision, "safety:full_map_overview_close")
        self.assertTrue(any(c[0] == "send_key" and c[1] == 0x4D for c in stub_in.calls))

    def test_router_confirms_single_card_epiphany_showcase(self):
        p = _HERE.parent.parent / "fixtures_auto" / "20261210-204328_UNKNOWN_-.png"
        if p.exists():
            img = _imread_unicode(p)
            vision = VisionService()
            tgts = vision.locate_all_texts(img)
        else:
            img = np.zeros((100, 160, 3), dtype=np.uint8)
            vision = None
            tgts = [_t("靈光一閃", 0.50, 0.10), _t("ENTER", 0.50, 0.94)]
        stub_in = _StubInput()
        ctx = SimpleNamespace(input=stub_in, overlay=None, vision=vision)
        router = SceneRouter(ctx, {"mode": "galaxy_disaster"})
        state = GameState(screen=ScreenState.UNKNOWN, confidence=0.0)
        state.raw_texts = [t.text for t in tgts]
        state.targets = tgts

        ok = router.dispatch(img, state)
        self.assertTrue(ok)
        self.assertIn(state.decision, ("safety:epiphany_single_card_confirm", "safety:click_to_close_modal"))
        self.assertTrue(any(c[0] == "tap_action" and c[1] == "confirm" for c in stub_in.calls))

    def test_memory_cap_modal_unblocks_on_second_hit(self):
        stub_in = _StubInput(key_ok=True)
        ctx = SimpleNamespace(input=stub_in, overlay=None, vision=None)
        router = SceneRouter(ctx, {"mode": "galaxy_disaster"})
        img = np.zeros((100, 160, 3), dtype=np.uint8)
        targets = [_t("模糊的記憶將超過上限", 0.50, 0.45), _t("取消", 0.34, 0.62), _t("確認", 0.65, 0.62)]
        state = GameState(screen=ScreenState.UNKNOWN, confidence=0.0)
        state.raw_texts = [t.text for t in targets]
        state.targets = targets

        router.dispatch(img, state)
        router.dispatch(img, state)
        taps = [c[1] for c in stub_in.calls if c[0] == "tap_action"]
        self.assertEqual(taps, ["cancel", "confirm"])

    def test_epiphany_hero_prioritizes_mika_and_avoids_capped_slot1(self):
        stub_in = _StubInput(key_ok=True)
        ctx = SimpleNamespace(input=stub_in, overlay=None, vision=None, capture=SimpleNamespace(capture=lambda: None))
        cfg = {"build_preferences": {"team": ["羅斯薇瑟", "達莉亞", "米卡"]}}
        eng = NodeDecisionEngine(ctx, None, cfg)
        eng.econ.hero_memory = [140, 0, 0]
        img = np.zeros((200, 320, 3), dtype=np.uint8)
        state = GameState(screen=ScreenState.EPIPHANY_SELECTION, confidence=100.0)

        eng.handle_epiphany_hero_selection(state, raw_img=img)
        card_taps = [c[1] for c in stub_in.calls if c[0] == "tap_card"]
        self.assertEqual(card_taps, [3])

    def test_card_removal_scrolls_and_targets_mika_junk_protecting_water_source(self):
        stub_in = _StubInput(key_ok=True)
        ctx = SimpleNamespace(input=stub_in, overlay=None, vision=None)
        cfg = {"mode": "galaxy_disaster", "build_preferences": {"team": ["羅斯薇瑟", "達莉亞", "米卡"]}}
        router = SceneRouter(ctx, cfg)
        img = np.zeros((100, 160, 3), dtype=np.uint8)

        # Frame 1: only hero 1/2 visible (no Mika) -> should scroll down once to find Mika
        tgts1 = [
            _t("欲移除的卡牌", 0.50, 0.08),
            _t("F1 跳過", 0.85, 0.92),
            _t("羅斯薇瑟", 0.14, 0.25),
            _t("60/140pt", 0.14, 0.32),
            _t("立劍", 0.40, 0.28),
            _t("達莉亞", 0.14, 0.65),
            _t("20/140pt", 0.14, 0.72),
        ]
        st1 = GameState(screen=ScreenState.UNKNOWN, confidence=0.0)
        st1.raw_texts = [t.text for t in tgts1]
        st1.targets = tgts1
        router.dispatch(img, st1)
        self.assertEqual(st1.decision, "safety:card_removal_scroll")

        # Frame 2: Mika visible in bottom row with 水之根源 (protected) and 水箭 (junk)
        stub_in.calls.clear()
        tgts2 = [
            _t("欲移除的卡牌", 0.50, 0.08),
            _t("F1 跳過", 0.85, 0.92),
            _t("達莉亞", 0.14, 0.25),
            _t("立劍", 0.40, 0.28),
            _t("米卡", 0.14, 0.65),
            _t("0/140pt", 0.14, 0.72),
            _t("水之根源", 0.35, 0.68),
            _t("水箭", 0.55, 0.68),
        ]
        st2 = GameState(screen=ScreenState.UNKNOWN, confidence=0.0)
        st2.raw_texts = [t.text for t in tgts2]
        st2.targets = tgts2
        router.dispatch(img, st2)
        self.assertEqual(st2.decision, "safety:card_removal")
        clicked_texts = [c[1] for c in stub_in.calls if c[0] == "click_target"]
        self.assertIn("水箭", clicked_texts)

    def test_event_choices_filters_weak_damage_noise(self):
        stub_in = _StubInput(key_ok=True)
        ctx = SimpleNamespace(input=stub_in, overlay=None, vision=None)
        eng = NodeDecisionEngine(ctx, None, {})
        img = np.zeros((200, 320, 3), dtype=np.uint8)
        st = GameState(screen=ScreenState.EVENT, confidence=65.0)
        st.targets = [
            SimpleNamespace(text="WEAK", center_rel=(0.78, 0.82), center=(250, 164), bbox=(230, 155, 30, 18)),
            SimpleNamespace(text="23656", center_rel=(0.82, 0.82), center=(262, 164), bbox=(245, 155, 35, 18)),
        ]
        self.assertEqual(eng.get_event_choices(img, st), [])


if __name__ == "__main__":
    unittest.main()
