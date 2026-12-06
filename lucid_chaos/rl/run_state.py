"""
Single-Source-of-Truth Chaos Run State Machine (ChaosRunState).

Shared identically by BOTH:
  1. Headless training simulator (`ChaosMacroEnv` / Colab GPU PPO v5)
  2. Live desktop automation (`NodeDecisionEngine` / `PathPlanner` / `EconomyPlanner`)

Design principle:
  - FSM (ChaosRunState) has HIGHEST priority: tracks true party/deck/memory state
    and produces the hard legal action mask (`get_legal_mask`).
  - Masked PPO (AlphaChaos v5) optimizes across ALL legal actions in all 7 in-run
    decision phases (`MAP`, `SHOP`, `EQUIP`, `CAMP`, `EVENT`, `CARD_HERO`, `CARD_3CHOOSE`)
    using the exact same `to_obs()` encoder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Unified Phase & Action Constants (64-dim Obs, 16 Masked Actions)
# ---------------------------------------------------------------------------
PHASE_MAP = 0
PHASE_SHOP = 1
PHASE_EQUIP = 2
PHASE_CAMP = 3
PHASE_EVENT = 4
PHASE_CARD_HERO = 5
PHASE_CARD_3CHOOSE = 6
NUM_PHASES = 7

CARD_OP_REMOVE = 0
CARD_OP_COPY = 1
CARD_OP_EPIPHANY = 2

ACT_MAP_TOP = 0
ACT_MAP_MID = 1
ACT_MAP_BOT = 2

ACT_SHOP_LEAVE = 3
ACT_SHOP_REMOVE = 4
ACT_SHOP_BUY_0 = 5
ACT_SHOP_BUY_1 = 6
ACT_SHOP_EPIPHANY = 7

ACT_EQUIP_HERO_0 = 8
ACT_EQUIP_HERO_1 = 9
ACT_EQUIP_HERO_2 = 10

ACT_CAMP_REST = 11
ACT_CAMP_TRAIN = 12
ACT_CAMP_LEAVE = 13   # Also Skip (F1) / Extract (+60g) in Equip/Card phases
ACT_CAMP_EPIPHANY = 14
ACT_CAMP_MEDITATE = 15

# Phase-aliased action IDs (cleanly disambiguated by phase mask)
ACT_EVENT_OPT_0 = 11
ACT_EVENT_OPT_1 = 12
ACT_EVENT_OPT_2 = 13

ACT_CARD_0 = 0
ACT_CARD_1 = 1
ACT_CARD_2 = 2
ACT_SKIP = 13

NUM_ACTIONS = 16
OBS_DIM = 64

NODE_COMBAT = 0
NODE_ELITE = 1
NODE_EVENT = 2
NODE_SHOP = 3
NODE_CAMP = 4
NODE_BOSS = 5
NUM_NODE_TYPES = 6


@dataclass
class ChaosRunState:
    """Single-source-of-truth run FSM state shared by simulator and live bot."""

    total_layers: int = 18
    layer: int = 0
    hp: float = 1.0
    stress: float = 0.0
    gold: int = 85

    # Deck & Faint Memory (模糊記憶) state
    basic_cards: int = 9
    hero_basics: List[int] = field(default_factory=lambda: [3, 3, 3])
    hero_epis: List[int] = field(default_factory=lambda: [0, 0, 0])
    hero_copies: List[int] = field(default_factory=lambda: [0, 0, 0])
    hero_removes: List[int] = field(default_factory=lambda: [0, 0, 0])
    core_epiphanies: int = 0
    god_epiphanies: int = 0
    neutral_cards: int = 0
    cards_removed: int = 0
    cards_copied: int = 0
    hero_pts: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    pt_cap: float = 140.0

    # 3 heroes x 3 equipment slots (0=empty, 1..4=tier)
    gear: List[List[int]] = field(default_factory=lambda: [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    gear_rec_match: List[List[int]] = field(default_factory=lambda: [[0, 0, 0], [0, 0, 0], [0, 0, 0]])

    # Economy counters
    shops_visited: int = 0
    expected_total_shops: int = 3

    # Live in-run acquisition history logs (kept compact)
    equip_log: List[str] = field(default_factory=list)
    card_log: List[str] = field(default_factory=list)

    def reset(self) -> None:
        self.layer = 0
        self.hp = 1.0
        self.stress = 0.0
        self.gold = 85
        self.basic_cards = 9
        self.hero_basics = [3, 3, 3]
        self.hero_epis = [0, 0, 0]
        self.hero_copies = [0, 0, 0]
        self.hero_removes = [0, 0, 0]
        self.core_epiphanies = 0
        self.god_epiphanies = 0
        self.neutral_cards = 0
        self.cards_removed = 0
        self.cards_copied = 0
        self.hero_pts = [0.0, 0.0, 0.0]
        self.pt_cap = 140.0
        self.gear = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.gear_rec_match = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.shops_visited = 0
        self.equip_log = []
        self.card_log = []

    def sync_vitals(
        self,
        gold: Optional[int] = None,
        hp: Optional[float] = None,
        hero_pts: Optional[List[float]] = None,
        pt_cap: Optional[float] = None,
        shops_visited: Optional[int] = None,
        layer: Optional[int] = None,
    ) -> None:
        """Synchronize live economy/HP/memory-cap vitals into the single-source FSM state."""
        if gold is not None and gold >= 0:
            self.gold = int(gold)
        if hp is not None and 0.0 < hp <= 1.05:
            self.hp = max(0.05, min(1.0, float(hp)))
        if hero_pts is not None:
            for i in range(min(3, len(hero_pts))):
                self.hero_pts[i] = float(hero_pts[i])
        if pt_cap is not None and pt_cap > 0:
            self.pt_cap = float(pt_cap)
        if shops_visited is not None and shops_visited >= 0:
            self.shops_visited = int(shops_visited)
        if layer is not None and layer >= 0:
            self.layer = int(layer)

    def sync_gear_matrix(self, gear_tiers: List[List[int]]) -> None:
        """Merge observed 3x3 equipment occupancy/tier matrix without downgrading known higher tiers."""
        for h in range(min(3, len(gear_tiers))):
            for s in range(min(3, len(gear_tiers[h]))):
                obs_t = int(gear_tiers[h][s])
                if obs_t <= 0:
                    self.gear[h][s] = 0
                elif obs_t > self.gear[h][s]:
                    self.gear[h][s] = min(4, obs_t)

    def record_equip(
        self,
        hero_idx: int,
        slot_idx: int,
        tier: int,
        item_name: str = "",
        rec_match: bool = False,
    ) -> None:
        """Record an equipped gear upgrade for hero_idx (0..2) and slot_idx (0..2)."""
        if 0 <= hero_idx < 3 and 0 <= slot_idx < 3:
            self.gear[hero_idx][slot_idx] = max(1, min(4, int(tier)))
            if rec_match:
                self.gear_rec_match[hero_idx][slot_idx] = 1
            tag = item_name.strip() or f"T{tier}"
            self.equip_log.append(f"H{hero_idx + 1}S{slot_idx + 1}:{tag}")
            if len(self.equip_log) > 24:
                self.equip_log = self.equip_log[-24:]

    def record_card_remove(self, hero_idx: int = 0, card_name: str = "") -> None:
        """Record a card removal event and update per-hero Faint Memory / basic-card counters."""
        self.cards_removed += 1
        self.basic_cards = max(0, self.basic_cards - 1)
        if 0 <= hero_idx < 3:
            self.hero_removes[hero_idx] += 1
            self.hero_basics[hero_idx] = max(0, self.hero_basics[hero_idx] - 1)
        tag = card_name.strip() or f"H{max(0, hero_idx) + 1}_rem"
        self.card_log.append(f"-{tag}")
        if len(self.card_log) > 32:
            self.card_log = self.card_log[-32:]

    def record_card_copy(self, hero_idx: int = 0, card_name: str = "") -> None:
        """Record a card copy event for hero_idx (0..2)."""
        self.cards_copied += 1
        self.core_epiphanies += 1
        if 0 <= hero_idx < 3:
            self.hero_copies[hero_idx] += 1
            self.hero_epis[hero_idx] += 1
        tag = card_name.strip() or f"H{max(0, hero_idx) + 1}_copy"
        self.card_log.append(f"x2:{tag}")
        if len(self.card_log) > 32:
            self.card_log = self.card_log[-32:]

    def record_epiphany(self, is_god: bool = False, card_name: str = "") -> None:
        """Record a regular or God Epiphany upgrade."""
        self.core_epiphanies += 1
        if is_god:
            self.god_epiphanies += 1
        tag = card_name.strip() or ("神闪" if is_god else "灵光")
        self.card_log.append(f"+{tag}")
        if len(self.card_log) > 32:
            self.card_log = self.card_log[-32:]

    def summary_str(self) -> str:
        """Compact single-line diagnostic summary of the live FSM state."""
        filled = sum(1 for h in range(3) for s in range(3) if self.gear[h][s] > 0)
        pts_str = "/".join(str(int(p)) for p in self.hero_pts)
        return (
            f"金币={self.gold}g | 装备={filled}/9 | 记忆=[{pts_str}]/{int(self.pt_cap)}pt | "
            f"删牌={self.cards_removed} 复制={self.cards_copied} 灵光={self.core_epiphanies}(神{self.god_epiphanies})"
        )

    @property
    def progress_ratio(self) -> float:
        return max(0.0, min(1.0, self.layer / float(max(1, self.total_layers))))

    @property
    def remove_cost(self) -> int:
        return 50 + 35 * self.cards_removed

    @property
    def save_pt(self) -> float:
        return max(self.hero_pts) if self.hero_pts else 0.0

    @staticmethod
    def scaling_pt(count: int) -> float:
        return float((0, 10, 30, 50, 70)[min(4, max(0, count))])

    def next_remove_pt(self, hero: int = 0) -> float:
        return self.scaling_pt(self.hero_removes[hero]) + 20.0

    def next_copy_pt(self, hero: int = 0) -> float:
        return self.scaling_pt(self.hero_copies[hero]) + 10.0

    def can_spend_pt(self, hero: int, cost: float) -> bool:
        return (self.hero_pts[hero] + cost) <= self.pt_cap

    def deck_consistency(self) -> float:
        total_cards = max(4, self.basic_cards + self.core_epiphanies + self.neutral_cards + 6)
        epiphany_density = (self.core_epiphanies + 2.0) / total_cards
        bloat_penalty = 0.045 * max(0, self.basic_cards - 3) + 0.060 * self.neutral_cards
        return max(0.25, min(1.85, 0.55 + 1.65 * epiphany_density - bloat_penalty))

    def hero_gear_power(self, h: int) -> float:
        slot_weights = (
            (1.45, 0.85, 1.20),
            (1.15, 0.95, 1.15),
            (0.75, 1.25, 1.15),
        )[h]
        pwr = 0.0
        for s in range(3):
            t = self.gear[h][s]
            if t > 0:
                rec_bonus = 1.25 if self.gear_rec_match[h][s] else 1.0
                pwr += (10.0 * t + 3.0 * (t ** 1.4)) * slot_weights[s] * rec_bonus
        filled = sum(1 for s in range(3) if self.gear[h][s] > 0)
        return pwr + 6.0 * filled

    def team_power(self) -> float:
        base = 55.0
        gear_sum = sum(self.hero_gear_power(h) for h in range(3))
        epiphany_pwr = 22.0 * self.core_epiphanies + 8.0 * self.god_epiphanies
        stress_mod = 1.05 if 0.35 <= self.stress < 0.80 else (0.78 if self.stress >= 0.85 else 1.0)
        return (base + gear_sum + epiphany_pwr) * self.deck_consistency() * stress_mod

    def base_obs(self, phase: int, remaining_shops: int = 2) -> np.ndarray:
        """Encode global FSM state [0..28] + phase indicator into a 64-dim observation vector."""
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = self.progress_ratio
        obs[1] = min(1.5, remaining_shops / 4.0)
        obs[2] = min(2.0, self.gold / 300.0)
        obs[3] = max(0.0, min(1.0, self.hp))
        obs[4] = max(0.0, min(1.0, self.stress))
        obs[5] = self.basic_cards / 9.0
        obs[6] = min(1.5, self.core_epiphanies / 6.0)
        obs[7] = min(1.5, self.neutral_cards / 5.0)
        obs[8] = min(1.5, self.cards_removed / 4.0)
        obs[9] = min(1.5, self.save_pt / max(1.0, self.pt_cap))
        obs[10] = min(2.0, self.team_power() / 350.0)
        obs[11] = self.deck_consistency() / 1.5

        if 0 <= phase < 5:
            obs[12 + phase] = 1.0
        elif phase == PHASE_CARD_3CHOOSE:
            obs[57] = 1.0
        elif phase == PHASE_CARD_HERO:
            obs[58] = 1.0

        idx = 17
        for h in range(3):
            for s in range(3):
                obs[idx] = self.gear[h][s] / 4.0
                idx += 1
        for h in range(3):
            obs[idx] = sum(1 for s in range(3) if self.gear[h][s] == 0) / 3.0
            idx += 1
        obs[47] = min(1.5, self.remove_cost / 200.0)
        return obs

    @staticmethod
    def encode_card_3choose(
        obs: np.ndarray,
        cards: List[Tuple[bool, float, bool]],
        can_skip: bool = True,
    ) -> np.ndarray:
        """
        Encode up to 3 card candidates into obs[51..60] and return legal mask.
        Each card tuple: `(is_god_flash, build_score_0_to_100, is_neutral_bloat)`.
        """
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for i, (is_god, score, is_neut) in enumerate(cards[:3]):
            base = 51 + i * 3
            obs[base] = 1.0 if is_god else 0.0
            obs[base + 1] = max(0.0, min(1.5, float(score) / 80.0))
            obs[base + 2] = 1.0 if is_neut else 0.0
            mask[ACT_CARD_0 + i] = 1.0
        obs[60] = 1.0 if can_skip else 0.0
        if can_skip:
            mask[ACT_SKIP] = 1.0
        if mask.sum() < 0.5:
            mask[ACT_CARD_0] = 1.0
        return mask

    @staticmethod
    def encode_event_options(
        obs: np.ndarray,
        options: List[Tuple[bool, float, bool]],
    ) -> np.ndarray:
        """
        Encode up to 3 opening-destiny / mystery-event options into obs[51..59] and return legal mask.
        Each option tuple: `(is_remove_card_opt, reward_score_0_to_100, is_risky)`.
        """
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for i, (is_rem, score, is_risk) in enumerate(options[:3]):
            base = 51 + i * 3
            obs[base] = 1.0 if is_rem else 0.0
            obs[base + 1] = max(0.0, min(1.5, float(score) / 80.0))
            obs[base + 2] = 1.0 if is_risk else 0.0
            mask[ACT_EVENT_OPT_0 + i] = 1.0
        if mask.sum() < 0.5:
            mask[ACT_EVENT_OPT_0] = 1.0
        return mask


# Live singleton run state updated by NodeDecisionEngine / Router / PathPlanner
LIVE_RUN_STATE = ChaosRunState()
