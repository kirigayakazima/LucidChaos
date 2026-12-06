"""
Full-Map DAG Scanner & Global Bellman Optimal Path Solver for Chaos Zero Nightmare.

Opens the expandable Chaos Act Map (`M` / magnifying glass), pans gently from left
to right across the entire Act to capture overlapping frames, stitches every column
and directed white edge into a single complete DAG (5 rows x N columns + Boss),
detects the active position pin, and computes the exact globally optimal path
using backward Bellman DP fused with team/HP/economy state & AlphaChaos v5 priors.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..core.window import crop_to_16_9_viewport

logger = logging.getLogger("FullMapDAG")

# Calibrated 5-row full-map lattice coordinates in normalized 16:9 viewport
ROW_Y_CENTERS: Tuple[float, ...] = (0.207, 0.357, 0.507, 0.657, 0.807)
ROW_Y_EDGES: Tuple[float, ...] = (0.217, 0.369, 0.519, 0.669, 0.819)
COL_PITCH_REL: float = 0.128


@dataclass
class FrameParseResult:
    col_xs: List[float]
    nodes: Dict[Tuple[int, int], str]
    edges: Dict[Tuple[int, int], List[Tuple[int, int]]]
    pin_pos: Optional[Tuple[int, int]]
    has_boss: bool
    boss_col: Optional[int]


@dataclass
class FullMapDAG:
    nodes: Dict[Tuple[int, int], str]
    edges: Dict[Tuple[int, int], List[Tuple[int, int]]]
    current_pos: Tuple[int, int]
    total_cols: int
    has_boss: bool
    planned_path: List[Tuple[int, int]] = field(default_factory=list)
    branch_values: Dict[int, float] = field(default_factory=dict)
    branch_paths: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    step_cursor: int = 0
    created_ts: float = 0.0

    def current_node_at_cursor(self) -> Tuple[int, int]:
        if 0 <= self.step_cursor < len(self.planned_path):
            return self.planned_path[self.step_cursor]
        return self.current_pos


def is_full_map_screen(img_bgr: Optional[np.ndarray]) -> bool:
    """Detect whether the expandable full-screen Act map (`M`) is currently open."""
    if img_bgr is None or img_bgr.size == 0:
        return False
    img_bgr, _, _ = crop_to_16_9_viewport(img_bgr)
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Bright saturated diamond nodes strictly aligned on the 5-row 16:9 full-map lattice
    sat = (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 120)
    canvas = np.zeros(sat.shape, dtype=np.uint8)
    canvas[int(0.12 * h):int(0.88 * h), int(0.03 * w):int(0.97 * w)] = 255
    canvas[int(0.86 * h):, :int(0.17 * w)] = 0
    mask = cv2.bitwise_and(canvas, sat.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, int(0.006 * w)), max(7, int(0.006 * w))))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lattice_nodes = 0
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if not (int(0.050 * w) <= bw <= int(0.115 * w) and int(0.050 * h) <= bh <= int(0.125 * h)):
            continue
        cy_rel = (y + 0.5 * bh) / float(h)
        if any(abs(cy_rel - ry) <= 0.038 for ry in ROW_Y_CENTERS):
            lattice_nodes += 1
    return lattice_nodes >= 4


def _cluster_columns(xs: List[float], tol: float = 0.042) -> List[float]:
    if not xs:
        return []
    xs_sorted = sorted(xs)
    groups: List[List[float]] = [[xs_sorted[0]]]
    for x in xs_sorted[1:]:
        if abs(x - groups[-1][-1]) <= tol:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [float(np.median(g)) for g in groups]


def _classify_cell(
    hsv: np.ndarray,
    gray: np.ndarray,
    w: int,
    h: int,
    rx: float,
    ry: float,
    area_scale: float,
) -> Optional[str]:
    cx, cy = int(rx * w), int(ry * h)
    y1, y2 = max(0, cy - int(0.020 * h)), min(h, cy + int(0.020 * h))
    x1, x2 = max(0, cx - int(0.020 * w)), min(w, cx + int(0.020 * w))
    patch = hsv[y1:y2, x1:x2]
    if patch.size == 0:
        return None

    sat_mask = patch[:, :, 1] >= 70
    sat_ratio = float(sat_mask.mean())
    if sat_ratio < 0.35:
        return None

    med_h = float(np.median(patch[:, :, 0][sat_mask]))
    med_s = float(np.median(patch[:, :, 1][sat_mask]))
    med_v = float(np.median(patch[:, :, 2][sat_mask]))
    if med_v < 115.0 or med_s < 100.0:
        return None

    # Inspect floating top-right badge (Shop awning vs Purple Chaos flame)
    bx1, bx2 = max(0, int((rx + 0.015) * w)), min(w, int((rx + 0.044) * w))
    by1, by2 = max(0, int((ry - 0.070) * h)), min(h, int((ry - 0.015) * h))
    b_hsv = hsv[by1:by2, bx1:bx2]
    has_shop_badge = False
    has_chaos_flame = False
    if b_hsv.size > 0:
        shop_px = int(((b_hsv[:, :, 2] >= 200) & (b_hsv[:, :, 0] >= 12) & (b_hsv[:, :, 0] <= 38) & (b_hsv[:, :, 1] >= 35)).sum())
        flame_px = int(((b_hsv[:, :, 0] >= 125) & (b_hsv[:, :, 0] <= 155) & (b_hsv[:, :, 1] >= 90) & (b_hsv[:, :, 2] >= 150)).sum())
        has_shop_badge = shop_px >= max(30, int(250 * area_scale))
        has_chaos_flame = flame_px >= max(30, int(250 * area_scale))

    if med_h >= 150.0 or med_h <= 6.0:
        return "CHAOS_SWORD" if has_chaos_flame else "SWORD"
    if 115.0 <= med_h < 150.0:
        return "ELITE"
    if 85.0 <= med_h < 115.0:
        return "QUESTION"
    if 7.0 <= med_h <= 32.0:
        if has_shop_badge:
            return "FIRE_SHOP"
        # Distinguish narrow vertical Waypoint slit from wide Campfire flame
        inner_y1, inner_y2 = max(0, cy - int(0.014 * h)), min(h, cy + int(0.014 * h))
        inner_x1, inner_x2 = max(0, cx - int(0.012 * w)), min(w, cx + int(0.012 * w))
        white_cols = (gray[inner_y1:inner_y2, inner_x1:inner_x2] >= 210).mean(axis=0)
        tall_slit = int((white_cols >= 0.45).sum())
        wide_flame = int((white_cols >= 0.15).sum())
        if tall_slit >= 2 and wide_flame <= max(6, int(0.004 * w)):
            return "WAYPOINT"
        return "FIRE"
    return None


def _detect_pin_pos(
    hsv: np.ndarray,
    gray: np.ndarray,
    w: int,
    h: int,
    col_xs: List[float],
    nodes: Dict[Tuple[int, int], str],
    max_scan_cols: int = 3,
) -> Optional[Tuple[int, int]]:
    best_pos: Optional[Tuple[int, int]] = None
    best_score = 0.0
    area_scale = (w * h) / (2560.0 * 1440.0)
    for (c, r), _ntype in nodes.items():
        if c >= max_scan_cols or r >= len(ROW_Y_CENTERS):
            continue
        rx, ry = col_xs[c], ROW_Y_CENTERS[r]
        px1, px2 = max(0, int((rx - 0.014) * w)), min(w, int((rx + 0.014) * w))
        py1, py2 = max(0, int((ry - 0.068) * h)), min(h, int((ry - 0.024) * h))
        g_roi = gray[py1:py2, px1:px2]
        h_roi = hsv[py1:py2, px1:px2]
        if g_roi.size == 0:
            continue
        white_core = float((g_roi >= 225).sum())
        cyan_halo = float(((h_roi[:, :, 0] >= 82) & (h_roi[:, :, 0] <= 106) & (h_roi[:, :, 2] >= 150)).sum())
        score = (white_core + 0.6 * cyan_halo) / max(0.1, area_scale)
        if score > best_score:
            best_score = score
            best_pos = (c, r)
    return best_pos if best_score >= 350.0 else None


def parse_fullmap_frame(img_bgr: np.ndarray) -> FrameParseResult:
    """Parse one full-map frame into grid columns, typed nodes, white directed edges, and pin."""
    img_bgr, _, _ = crop_to_16_9_viewport(img_bgr)
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    area_scale = (w * h) / (2560.0 * 1440.0)

    sat = (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 120)
    mask = np.zeros(sat.shape, dtype=np.uint8)
    mask[int(0.12 * h):int(0.88 * h), int(0.03 * w):int(0.97 * w)] = 255
    mask[int(0.86 * h):, :int(0.17 * w)] = 0
    mask = cv2.bitwise_and(mask, sat.astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, int(0.006 * w)), max(7, int(0.006 * w))))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_cxs: List[float] = []
    has_boss = False
    boss_cx: Optional[float] = None
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        cx_rel = (x + 0.5 * bw) / float(w)
        if bw >= int(0.11 * w) and bh >= int(0.11 * h) and cx_rel >= 0.55:
            has_boss = True
            boss_cx = cx_rel
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        cx_rel = (x + 0.5 * bw) / float(w)
        if has_boss and boss_cx is not None and abs(cx_rel - boss_cx) < 0.095:
            continue
        if int(0.048 * w) <= bw <= int(0.092 * w) and int(0.050 * h) <= bh <= int(0.110 * h):
            raw_cxs.append(cx_rel)

    col_xs = _cluster_columns(raw_cxs, tol=0.042)
    boss_col: Optional[int] = None
    if has_boss and boss_cx is not None:
        boss_col = len(col_xs)
        col_xs.append(boss_cx)

    nodes: Dict[Tuple[int, int], str] = {}
    for c_idx, cx_rel in enumerate(col_xs):
        if boss_col is not None and c_idx == boss_col:
            nodes[(c_idx, 2)] = "BOSS"
            continue
        for r_idx, ry_rel in enumerate(ROW_Y_CENTERS):
            ntype = _classify_cell(hsv, gray, w, h, cx_rel, ry_rel, area_scale)
            if ntype is not None:
                nodes[(c_idx, r_idx)] = ntype

    # Detect directed bright-white edges between adjacent columns
    edges: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    pad_px = max(3, int(6 * h / 1600.0))
    ts = np.linspace(0.15, 0.85, 36)
    max_reg_cols = len(col_xs) - (1 if has_boss else 0)
    for c in range(max(0, len(col_xs) - 1)):
        if has_boss and boss_col is not None and c == boss_col - 1:
            for r1 in range(len(ROW_Y_CENTERS)):
                if (c, r1) in nodes:
                    edges.setdefault((c, r1), []).append((boss_col, 2))
            continue
        if c + 1 >= max_reg_cols:
            continue
        # Only attempt white edge check if horizontal column spacing is regular
        if abs((col_xs[c + 1] - col_xs[c]) - COL_PITCH_REL) > 0.045:
            continue
        for r1 in range(len(ROW_Y_CENTERS)):
            if (c, r1) not in nodes:
                continue
            x1 = int((col_xs[c] + 0.041) * w)
            y1 = int(ROW_Y_EDGES[r1] * h)
            for r2 in range(len(ROW_Y_CENTERS)):
                if (c + 1, r2) not in nodes:
                    continue
                x2 = int((col_xs[c + 1] - 0.041) * w)
                y2 = int(ROW_Y_EDGES[r2] * h)
                if x2 <= x1:
                    continue
                vals = [
                    int(gray[max(0, y - pad_px):min(h, y + pad_px + 1), max(0, x - pad_px):min(w, x + pad_px + 1)].max())
                    for x, y in zip((x1 + ts * (x2 - x1)).astype(int), (y1 + ts * (y2 - y1)).astype(int))
                ]
                bright_frac = sum(1 for v in vals if v >= 200) / float(len(vals))
                if bright_frac >= 0.70 and float(np.median(vals)) >= 210.0:
                    edges.setdefault((c, r1), []).append((c + 1, r2))

    pin_pos = _detect_pin_pos(hsv, gray, w, h, col_xs, nodes)
    return FrameParseResult(
        col_xs=col_xs,
        nodes=nodes,
        edges=edges,
        pin_pos=pin_pos,
        has_boss=has_boss,
        boss_col=boss_col,
    )


def _node_richness_merge(old_t: Optional[str], new_t: str) -> str:
    if old_t is None or old_t == new_t:
        return new_t
    priority = {
        "BOSS": 100,
        "FIRE_SHOP": 90,
        "CHAOS_SWORD": 80,
        "ELITE": 70,
        "QUESTION": 60,
        "FIRE": 55,
        "WAYPOINT": 50,
        "SWORD": 40,
    }
    return new_t if priority.get(new_t, 0) > priority.get(old_t, 0) else old_t


def _nodes_compatible(a: Optional[str], b: Optional[str]) -> int:
    if a is None and b is None:
        return 0
    if a is None or b is None:
        return -2
    if a == b:
        return 3
    if {a, b}.issubset({"FIRE", "FIRE_SHOP", "WAYPOINT"}):
        return 2
    if {a, b}.issubset({"SWORD", "CHAOS_SWORD"}):
        return 2
    return -5


def stitch_fullmap_frames(frames: List[np.ndarray]) -> FullMapDAG:
    """Stitch ordered left-to-right full-map frames into one connected global DAG."""
    if not frames:
        return FullMapDAG(nodes={}, edges={}, current_pos=(0, 0), total_cols=0, has_boss=False, created_ts=time.time())

    frames = [crop_to_16_9_viewport(f)[0] for f in frames]
    parsed = [parse_fullmap_frame(f) for f in frames]
    f0 = parsed[0]
    global_nodes: Dict[Tuple[int, int], str] = dict(f0.nodes)
    global_edges: Dict[Tuple[int, int], set] = {u: set(vs) for u, vs in f0.edges.items()}
    pin_pos = f0.pin_pos
    if pin_pos is None:
        col0_rows = sorted(r for (c, r) in global_nodes if c == 0)
        pin_pos = (0, col0_rows[0] if col0_rows else 1)

    max_col = max((c for (c, _r) in global_nodes), default=max(0, len(f0.col_xs) - 1))
    has_boss = f0.has_boss

    for k_idx in range(1, len(parsed)):
        fk = parsed[k_idx]
        if not fk.col_xs:
            continue
        fk_reg_cols = len(fk.col_xs) - (1 if fk.has_boss else 0)
        prev_img = frames[k_idx - 1]
        curr_img = frames[k_idx]
        ph, pw = prev_img.shape[:2]

        # Also estimate approximate horizontal pixel shift from prev_img -> curr_img
        est_shift_cols: Optional[float] = None
        if fk_reg_cols >= 2:
            band_prev = cv2.cvtColor(prev_img[int(0.20 * ph):int(0.80 * ph), :], cv2.COLOR_BGR2GRAY)
            templ_curr = cv2.cvtColor(curr_img[int(0.20 * ph):int(0.80 * ph), int(0.08 * pw):int(0.45 * pw)], cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(band_prev, templ_curr, cv2.TM_CCOEFF_NORMED)
            _, ncc_val, _, ml = cv2.minMaxLoc(res)
            if ncc_val >= 0.65:
                dx_rel = (ml[0] - int(0.08 * pw)) / float(pw)
                est_shift_cols = dx_rel / COL_PITCH_REL

        best_offset = max_col + 1
        best_score = -1e9
        max_overlap = min(fk_reg_cols, max_col + 1)
        for ov in range(1, max_overlap + 1):
            offset = max_col + 1 - ov
            sc = 0.0
            compared = 0
            for lc in range(ov):
                gc = offset + lc
                for r in range(len(ROW_Y_CENTERS)):
                    ga = global_nodes.get((gc, r))
                    fb = fk.nodes.get((lc, r))
                    if ga is not None or fb is not None:
                        sc += _nodes_compatible(ga, fb)
                        compared += 1
            # Bonus if visual template shift aligns closely with this offset
            if est_shift_cols is not None:
                prev_start = max_col + 1 - len(parsed[k_idx - 1].col_xs)
                implied_shift = offset - prev_start
                if abs(implied_shift - est_shift_cols) <= 0.65:
                    sc += 6.0
            norm = sc / float(max(1, compared))
            if compared > 0 and norm >= 1.2 and sc > best_score:
                best_score = sc
                best_offset = offset

        # Fallback: if no clean column overlap found, attach cleanly after max_col with neighbor bridges
        no_overlap_bridged = best_score < 0
        if no_overlap_bridged:
            best_offset = max_col + 1

        for (lc, r), ntype in fk.nodes.items():
            gc = best_offset + lc
            global_nodes[(gc, r)] = _node_richness_merge(global_nodes.get((gc, r)), ntype)

        for (u_c, u_r), vs in fk.edges.items():
            gu = (best_offset + u_c, u_r)
            for (v_c, v_r) in vs:
                global_edges.setdefault(gu, set()).add((best_offset + v_c, v_r))

        if no_overlap_bridged and max_col >= 0:
            left_nodes = [(max_col, r) for r in range(len(ROW_Y_CENTERS)) if (max_col, r) in global_nodes]
            right_nodes = [(best_offset, r) for r in range(len(ROW_Y_CENTERS)) if (best_offset, r) in global_nodes]
            for lc_node in left_nodes:
                for rc_node in right_nodes:
                    if abs(lc_node[1] - rc_node[1]) <= 1:
                        global_edges.setdefault(lc_node, set()).add(rc_node)

        if fk.has_boss:
            has_boss = True
        max_col = max(max_col, best_offset + len(fk.col_xs) - 1)

    # Normalize so current_pos sits cleanly at col 0
    pin_c, pin_r = pin_pos
    norm_nodes: Dict[Tuple[int, int], str] = {}
    for (c, r), t in global_nodes.items():
        nc = c - pin_c
        if nc >= 0:
            norm_nodes[(nc, r)] = t

    norm_edges: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for (u_c, u_r), vs in global_edges.items():
        nu_c = u_c - pin_c
        if nu_c < 0:
            continue
        dsts = sorted((v_c - pin_c, v_r) for (v_c, v_r) in vs if (v_c - pin_c) >= 0 and (v_c - pin_c, v_r) in norm_nodes)
        if dsts:
            norm_edges[(nu_c, u_r)] = dsts

    total_cols = (max((c for (c, _r) in norm_nodes), default=0) + 1)
    return FullMapDAG(
        nodes=norm_nodes,
        edges=norm_edges,
        current_pos=(0, pin_r),
        total_cols=total_cols,
        has_boss=has_boss,
        created_ts=time.time(),
    )


def solve_optimal_route(
    dag: FullMapDAG,
    node_scores: Dict[str, float],
    hp_ratio: Optional[float] = None,
    gold: int = 100,
    cards_removed: int = 0,
    allow_elite: bool = True,
    event_only: bool = False,
    gamma: float = 0.94,
) -> FullMapDAG:
    """Solve globally optimal multi-step path via Reachable-BFS + Backward Bellman DP."""
    if not dag.nodes:
        return dag

    # 1. Forward BFS from current_pos to find reachable nodes
    reachable = {dag.current_pos}
    queue = [dag.current_pos]
    while queue:
        u = queue.pop(0)
        for v in dag.edges.get(u, []):
            if v in dag.nodes and v not in reachable:
                reachable.add(v)
                queue.append(v)

    def node_reward(ntype: str) -> float:
        if ntype == "FIRE_SHOP":
            base = node_scores.get("FIRE_SHOP", 120.0)
            econ_bonus = 45.0 if (gold >= 100 and cards_removed < 3) else 15.0
            return base + econ_bonus
        if ntype == "QUESTION":
            return node_scores.get("QUESTION", 105.0)
        if ntype == "FIRE":
            base = node_scores.get("FIRE", 75.0)
            heal_bonus = 60.0 if (hp_ratio is not None and hp_ratio < 0.55) else 0.0
            return base + heal_bonus
        if ntype == "WAYPOINT":
            return 40.0
        if ntype == "SWORD":
            return node_scores.get("SWORD", 85.0)
        if ntype == "CHAOS_SWORD":
            if event_only:
                return -900.0
            if allow_elite and (hp_ratio is None or hp_ratio >= 0.65):
                return node_scores.get("SWORD", 85.0) + 35.0
            return -120.0
        if ntype == "ELITE":
            if event_only or not allow_elite:
                return -1000.0
            return 115.0 if (hp_ratio is None or hp_ratio >= 0.70) else -250.0
        if ntype == "BOSS":
            return 100.0
        return 0.0

    # 2. Backward Bellman DP over reachable nodes
    val: Dict[Tuple[int, int], float] = {}
    best_next: Dict[Tuple[int, int], Tuple[int, int]] = {}
    max_col = max((c for (c, _r) in reachable), default=0)
    for col in range(max_col, -1, -1):
        for node in sorted(n for n in reachable if n[0] == col):
            children = [v for v in dag.edges.get(node, []) if v in reachable]
            imm = 0.0 if node == dag.current_pos else node_reward(dag.nodes.get(node, ""))
            if children:
                best_child = max(children, key=lambda v: val.get(v, -1e9))
                val[node] = imm + gamma * val.get(best_child, 0.0)
                best_next[node] = best_child
            else:
                val[node] = imm

    def reconstruct(start: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = [start]
        cur = start
        seen = {cur}
        while cur in best_next and len(path) <= dag.total_cols + 2:
            nxt = best_next[cur]
            if nxt in seen:
                break
            path.append(nxt)
            seen.add(nxt)
            cur = nxt
        return path

    dag.planned_path = reconstruct(dag.current_pos)
    dag.branch_values = {}
    dag.branch_paths = {}
    for child in sorted(v for v in dag.edges.get(dag.current_pos, []) if v in reachable):
        r = child[1]
        dag.branch_values[r] = round(val.get(child, 0.0), 2)
        dag.branch_paths[r] = reconstruct(child)
    return dag


def format_dag_path(dag: FullMapDAG, path: Optional[List[Tuple[int, int]]] = None) -> str:
    seq = path if path is not None else dag.planned_path
    return " -> ".join(f"{dag.nodes.get(n, '?')}(c{n[0]}r{n[1]})" for n in seq)
