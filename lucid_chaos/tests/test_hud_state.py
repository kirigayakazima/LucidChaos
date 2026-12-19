"""Unit tests for per-frame HUD observation (core.hud_state).

Run:
    C:\\Python314\\python.exe -X utf8 -m lucid_chaos.tests.test_hud_state

No network, no OCR engine, no game: synthetic images/texts + SimpleNamespace targets.
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent.parent))

from lucid_chaos.core.hud_state import (  # noqa: E402
    extract_gold_from_targets,
    extract_hud_state,
    extract_hp_pixels,
    parse_gold_text,
)
from lucid_chaos.logic.path_planner import PathPlanner  # noqa: E402
from lucid_chaos.state.screen_state import GameState, ScreenState  # noqa: E402


def _t(text, rx, ry):
    return SimpleNamespace(text=text, confidence=0.99, center_rel=(rx, ry), bbox=(0, 0, 10, 10), center=(0, 0))


def _blank(w=1280, h=720):
    """Dark HUD background without any green bar."""
    return np.full((h, w, 3), (20, 18, 16), dtype=np.uint8)


def _draw_hp_bar(img, frac, w=None, h=None):
    """Draw a synthetic squad HP bar matching measured real geometry (left rx=0.023, right full rx=0.399)."""
    h, w = img.shape[:2]
    y1, y2 = int(0.032 * h), int(0.045 * h)
    x_left = int(0.023 * w)
    x_right = x_left + int((0.399 - 0.023) * w * frac)
    # measured fill colours: left ~ RGB(104,216,99) -> right ~ RGB(128,194,50) (BGR order)
    for x in range(x_left, x_right):
        k = (x - x_left) / max(1, x_right - x_left)
        img[y1:y2, x] = (int(104 * (1 - k) + 128 * k), int(216 * (1 - k) + 194 * k), int(99 * (1 - k) + 50 * k))
    return x_left, x_right


class TestHudStateText(unittest.TestCase):
    def test_hp_slash_text(self):
        hud = extract_hud_state(None, text_corpus="1380/1380")
        self.assertEqual(hud["hp_current"], 1380)
        self.assertEqual(hud["hp_max"], 1380)
        self.assertAlmostEqual(hud["hp_ratio"], 1.0, places=3)
        self.assertEqual(hud["source"], "ocr")
        self.assertIsNone(hud["gold"])
        self.assertEqual(hud["stress_values"], [])

    def test_hp_slash_damaged_and_spacing(self):
        for txt, cur, mx in (("1380/1380", 1380, 1380), ("2491/ 2491", 2491, 2491), ("1269/1380", 1269, 1380), ("1019 / 2085", 1019, 2085)):
            hud = extract_hud_state(None, text_corpus=txt)
            self.assertEqual((hud["hp_current"], hud["hp_max"]), (cur, mx), txt)
            self.assertAlmostEqual(hud["hp_ratio"], cur / mx, places=4)
            self.assertEqual(hud["source"], "ocr")

    def test_hp_glued_text_same_as_slash(self):
        hud = extract_hud_state(None, text_corpus="13801380")
        self.assertEqual(hud["hp_current"], 1380)
        self.assertEqual(hud["hp_max"], 1380)
        self.assertAlmostEqual(hud["hp_ratio"], 1.0, places=3)
        self.assertEqual(hud["source"], "ocr")
        # real OCR samples from the field (glued, 4+4 and 4+4 with slightly different values)
        for txt, cur, mx in (("24912491", 2491, 2491), ("26492649", 2649, 2649), ("24232499", 2423, 2499)):
            h2 = extract_hud_state(None, text_corpus=txt)
            self.assertEqual((h2["hp_current"], h2["hp_max"]), (cur, mx), txt)
            self.assertEqual(h2["source"], "ocr")

    def test_hp_none_when_no_information(self):
        hud = extract_hud_state(None)
        self.assertEqual(hud, {"hp_ratio": None, "hp_current": None, "hp_max": None, "gold": None, "stress_values": [], "source": "none"})
        hud2 = extract_hud_state(None, text_corpus="完全无关的文本 100/150pt 12345678")
        self.assertIsNone(hud2["hp_ratio"])
        self.assertIsNone(hud2["hp_current"])
        self.assertIsNone(hud2["hp_max"])
        self.assertEqual(hud2["source"], "none")

    def test_hp_glued_rejects_unrelated_numbers(self):
        # 不接近、或不是 HUD 区域的数字不得当 HP
        for txt in ("12345678", "13801980", "1380"):
            hud = extract_hud_state(None, text_corpus=txt)
            self.assertIsNone(hud["hp_ratio"], txt)
        targets = [_t("13801380", 0.70, 0.80)]  # 两值相同但不在左上 HUD
        self.assertIsNone(extract_hud_state(None, ocr_targets=targets)["hp_ratio"])
        targets = [_t("24232499", 0.70, 0.80)]  # 不在 HUD（即使接近也不采用）
        self.assertIsNone(extract_hud_state(None, ocr_targets=targets)["hp_ratio"])

    def test_hp_targets_position_and_glued_in_hud(self):
        targets = [_t("376", 0.70, 0.05), _t("13801380", 0.213, 0.039), _t("13801380", 0.698, 0.051)]
        # note: only the first region-matching numeric-in-HUD is the HP text; the right one (gold area) is ignored
        hud = extract_hud_state(None, ocr_targets=targets)
        self.assertEqual((hud["hp_current"], hud["hp_max"]), (1380, 1380))
        self.assertEqual(hud["source"], "ocr")

    def test_gold_formats(self):
        self.assertEqual(parse_gold_text("22046K"), 22046 * 1000)
        self.assertEqual(parse_gold_text("21269K"), 21269 * 1000)
        self.assertEqual(parse_gold_text("22046k"), 22046000)
        self.assertEqual(parse_gold_text("1.2K"), 1200)
        self.assertEqual(parse_gold_text("2M"), 2000000)
        self.assertEqual(parse_gold_text("2,101"), 2101)
        self.assertEqual(parse_gold_text("85g"), 85)
        self.assertEqual(parse_gold_text("3741g"), 3741)
        # ambiguous plain numbers are not gold unless the caller confirms a gold slot
        self.assertIsNone(parse_gold_text("1380"))
        self.assertIsNone(parse_gold_text("13801380"))
        self.assertIsNone(parse_gold_text("1380/1380"))

    def test_gold_from_hud_slot_target(self):
        # real OCR coordinates of `21269K` on therapy fixture: (0.956, 0.051)
        targets = [_t("治療中心", 0.125, 0.049), _t("21269K", 0.956, 0.051)]
        hud = extract_hud_state(None, ocr_targets=targets)
        self.assertEqual(hud["gold"], 21269000)
        self.assertIsNone(hud["hp_ratio"])  # no HP in therapy fixture
        # plain number only accepted inside the gold slot
        self.assertEqual(extract_hud_state(None, ocr_targets=[_t("22046", 0.955, 0.05)])["gold"], 22046)
        self.assertIsNone(extract_hud_state(None, ocr_targets=[_t("22046", 0.50, 0.50)])["gold"])
        # `2,101` / `85g` style in HUD slot
        self.assertEqual(extract_hud_state(None, ocr_targets=[_t("2,101", 0.95, 0.05)])["gold"], 2101)
        self.assertEqual(extract_hud_state(None, ocr_targets=[_t("85g", 0.95, 0.05)])["gold"], 85)
        # old shop slot plain numeric (0.63~0.76, 0.02~0.12) stays compatible for handle_shop...
        self.assertEqual(extract_gold_from_targets([_t("306", 0.696, 0.051)]) , 306)
        self.assertEqual(extract_gold_from_targets([_t("306", 0.696, 0.051)], include_shop_slot=True), 306)
        # ...but per-frame HUD observation must NOT treat EP/turn-like digits at that spot as gold
        self.assertIsNone(extract_hud_state(None, ocr_targets=[_t("306", 0.696, 0.051)])["gold"])
        self.assertIsNone(extract_hud_state(None, ocr_targets=[_t("150", 0.698, 0.052)])["gold"])
        self.assertIsNone(extract_hud_state(None, ocr_targets=[_t("133", 0.698, 0.098)])["gold"])


class TestHudStatePixels(unittest.TestCase):
    def test_pixel_bar_full_and_partial(self):
        # 旧像素法语义：ROI 内最右绿色列 / ROI 宽度（ROI x 0.015w~0.400w）。
        # 因此合成条从 0.023w 起、满格到 0.399w 时读数 ≈0.996（旧实现同样如此，非严格 1.0）。
        w = 1280
        x1, x2 = int(0.015 * w), int(0.400 * w)
        for frac in (1.0, 0.75, 0.5, 0.25):
            img = _blank(w, 720)
            left, right = _draw_hp_bar(img, frac, w=w)
            expected = float(right - x1) / float(x2 - x1)  # right is exclusive == rightmost+1
            got = extract_hp_pixels(img)
            self.assertIsNotNone(got, frac)
            self.assertAlmostEqual(got, expected, delta=0.002, msg=f"frac={frac} got={got} exp={expected}")
            hud = extract_hud_state(img)
            self.assertEqual(hud["source"], "pixels")
            self.assertEqual(hud["hp_ratio"], got)
            self.assertIsNone(hud["hp_current"])
            self.assertIsNone(hud["gold"])

    def test_pixel_matches_legacy_formula(self):
        # 与旧 path_planner 实现逐像素等价（同一份逻辑，仅搬家）
        def legacy(img):
            if img is None or img.size == 0:
                return None
            h, w = img.shape[:2]
            bar = img[int(0.025 * h):int(0.062 * h), int(0.015 * w):int(0.400 * w)]
            if bar.size == 0:
                return None
            hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
            green = (hsv[:, :, 0] >= 45) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 60) & (hsv[:, :, 2] >= 100)
            col = green.any(axis=0)
            if not col.any():
                return None
            return max(0.0, min(1.0, float(int(np.where(col)[0][-1]) + 1) / float(bar.shape[1])))
        rng = np.random.default_rng(20261219)
        for i in range(12):
            img = rng.integers(0, 255, size=(360, 640, 3), dtype=np.uint8)
            self.assertEqual(extract_hp_pixels(img), legacy(img), i)
            self.assertEqual(PathPlanner._estimate_hp_ratio(img), legacy(img), i)
        for frac in (0.1, 0.33, 0.5, 0.87, 1.0):
            img = _blank(2560, 1440)
            _draw_hp_bar(img, frac)
            self.assertEqual(extract_hp_pixels(img), legacy(img), frac)

    def test_pixel_none_when_no_green(self):
        self.assertIsNone(extract_hp_pixels(None))
        self.assertIsNone(extract_hp_pixels(np.zeros((0, 0, 3), dtype=np.uint8)))
        self.assertIsNone(extract_hud_state(_blank())["hp_ratio"])
        hud = extract_hud_state(_blank())
        self.assertEqual(hud["source"], "none")
        self.assertEqual(hud["hp_ratio"], None)

    def test_ocr_wins_over_pixels(self):
        img = _blank()
        _draw_hp_bar(img, 0.40)
        targets = [_t("1269/1380", 0.213, 0.039)]
        hud = extract_hud_state(img, ocr_targets=targets)
        self.assertEqual(hud["source"], "ocr")
        self.assertEqual((hud["hp_current"], hud["hp_max"]), (1269, 1380))
        self.assertAlmostEqual(hud["hp_ratio"], 1269 / 1380, places=4)

    def test_path_planner_uses_extracted_hp(self):
        img = _blank()
        _draw_hp_bar(img, 0.45)  # pixels alone -> low HP
        planner = PathPlanner(preference="adaptive")
        # game_state 上已有 OCR 读数（0.9）时优先采用它，而不是像素法 0.45
        st = SimpleNamespace(hp_ratio=0.9)
        self.assertEqual(planner._estimate_hp_ratio(img, st), 0.9)
        self.assertAlmostEqual(planner._estimate_hp_ratio(img), 0.45, delta=0.015)
        self.assertAlmostEqual(PathPlanner._estimate_hp_ratio(img), 0.45, delta=0.015)  # old call signature
        scores_known, allow_elite_known = planner._resolve_node_scores(img, st)
        scores_low, allow_elite_low = planner._resolve_node_scores(img, SimpleNamespace(hp_ratio=0.30))
        scores_pix, allow_elite_pix = planner._resolve_node_scores(img)
        self.assertGreater(scores_known["SWORD"], scores_low["SWORD"])
        self.assertTrue(allow_elite_known)
        self.assertFalse(allow_elite_low)
        self.assertFalse(allow_elite_pix)
        # 未知 HP 时保持旧的“健康权重”回退（不改既有选路行为）
        scores_none, allow_none = planner._resolve_node_scores(None, SimpleNamespace(hp_ratio=None))
        self.assertTrue(allow_none)
        self.assertEqual(scores_none["FIRE"], 130.0)
        # 低血观测会切到自保权重并压掉精英
        self.assertEqual(scores_low["FIRE"], 165.0)
        self.assertLess(scores_low["SWORD"], 0.0)
        # 中等血线 (0.50~0.65) 不禁精英但压到 -600；健康 (>=0.65) 才 -200
        scores_mid, allow_mid = planner._resolve_node_scores(None, SimpleNamespace(hp_ratio=0.55))
        self.assertFalse(allow_mid)
        self.assertEqual(scores_mid["FORBIDDEN_UNKNOWN"], -600.0)
        scores_hi, allow_hi = planner._resolve_node_scores(None, SimpleNamespace(hp_ratio=0.90))
        self.assertTrue(allow_hi)
        self.assertEqual(scores_hi["FORBIDDEN_UNKNOWN"], -200.0)
        # 非法 hp_ratio（越界/非数值）回退像素法/旧行为，不抛异常
        for bad in (float("nan"), -1.0, 2.0, "0.3", True):
            got = planner._estimate_hp_ratio(None, SimpleNamespace(hp_ratio=bad))
            self.assertIsNone(got, repr(bad))


class TestGameStateCompat(unittest.TestCase):
    def test_gamestate_defaults_backward_compatible(self):
        gs = GameState(screen=ScreenState.UNKNOWN, confidence=0.0)
        for attr in ("hp_ratio", "hp_current", "hp_max", "gold"):
            self.assertIsNone(getattr(gs, attr), attr)
        self.assertEqual(gs.stress_values, [])
        # old positional construction keeps working
        gs2 = GameState(ScreenState.BATTLE, 90.0, ["a"])
        self.assertEqual(gs2.raw_texts, ["a"])
        self.assertIsNone(gs2.hp_ratio)
        # each instance gets its own list
        gs2.stress_values.append(1)
        self.assertEqual(gs.stress_values, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
