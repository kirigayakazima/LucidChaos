"""
Self-Contained AlphaChaos v1 Macro PPO Training Script for Google Colab T4 GPU.

Features:
  - 100% self-contained single file (zero external repo imports needed on Colab)
  - Vectorized N-env parallel rollouts (default 32 envs) + CUDA-batched inference & PPO
  - Supports `--resume` from an existing `.pt` checkpoint (e.g. pulled from Google Drive)
  - Cosine LR annealing + entropy annealing (0.02 -> 0.005) for high greedy win rate
  - Periodic best-checkpoint saving + final 500-seed A/B benchmark vs Heuristic Baseline

Typical T4 GPU runtime:
  - 1M steps: ~2.5 - 4 min
  - 2M steps: ~5 - 7 min (fits inside a single 600s Colab execute_code window)

Usage:
  python colab_train_macro.py --steps 2000000 --num-envs 32 --out /content/out/rl_macro_v1.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 1. Headless Chaos Macro Environment (Exact mirror of lucid_chaos/rl/chaos_macro_env.py)
# =============================================================================
PHASE_MAP = 0
PHASE_SHOP = 1
PHASE_EQUIP = 2
PHASE_CAMP = 3
PHASE_EVENT = 4
PHASE_CARD_HERO = 5
PHASE_CARD_3CHOOSE = 6

CARD_OP_REMOVE = 0
CARD_OP_COPY = 1
CARD_OP_EPIPHANY = 2

ACT_CARD_0 = 0
ACT_CARD_1 = 1
ACT_CARD_2 = 2
ACT_SKIP = 13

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
ACT_CAMP_LEAVE = 13
ACT_CAMP_EPIPHANY = 14
ACT_CAMP_MEDITATE = 15
ACT_EVENT_SAFE = 11
ACT_EVENT_RISKY = 12
ACT_EVENT_SKIP = 13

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
class GearItem:
    slot: int
    tier: int
    price: int
    rec_hero: int
    build_score: float


class ChaosMacroEnv:
    TOTAL_LAYERS = 18
    SAVE_PT_CAP = 140.0

    def __init__(self, seed: Optional[int] = None, difficulty: float = 1.15):
        self.rng = random.Random(seed)
        self.difficulty = float(difficulty)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng.seed(seed)
        self.layer = 0
        self.done = False
        self.won = False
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
        self.save_pt = 20.0
        self.pending_card_op = CARD_OP_REMOVE
        self.return_phase_after_card = PHASE_MAP
        self.gear = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.gear_rec_match = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.map_nodes = self._generate_map()
        self.shops_visited = 0
        self.elites_cleared = 0
        self.combats_cleared = 0
        self.phase = PHASE_MAP
        self.shop_items: List[Optional[GearItem]] = [None, None]
        self.shop_can_remove = False
        self.shop_has_epiphany = False
        self.shop_epiphany_cost = 60
        self.shop_bought_count = 0
        self.camp_has_epiphany = False
        self.pending_gear: Optional[GearItem] = None
        self.return_phase_after_equip = PHASE_MAP
        self.event_has_convert_remove = False
        self.pending_3cards: List[Tuple[bool, float, bool]] = []
        self.pending_3cards_can_skip = True
        self.return_phase_after_3cards = PHASE_MAP
        self.pending_event_opts: List[Tuple[bool, float, bool]] = []
        self.event_is_opening_destiny = False
        self._spawn_opening_destiny()
        return self._get_obs(), self.get_action_mask()

    def _spawn_opening_destiny(self) -> None:
        opts = [
            (True, 75.0, False),   # Remove 1 basic card (top meta opening!)
            (False, 50.0, False),  # Gain +100g & small heal
            (False, 60.0, True),   # Risky high-tier gear / epiphany
        ]
        self.rng.shuffle(opts)
        self.pending_event_opts = opts
        self.event_is_opening_destiny = True
        self.phase = PHASE_EVENT

    def _spawn_3card_choice(self, is_neutral_reward: bool = False, return_phase: int = PHASE_MAP) -> None:
        cards: List[Tuple[bool, float, bool]] = []
        god_idx = self.rng.randint(0, 2) if (not is_neutral_reward and self.rng.random() < 0.30) else -1
        for i in range(3):
            if is_neutral_reward:
                cards.append((False, float(self.rng.randint(10, 35)), True))
            else:
                is_god = (i == god_idx)
                score = float(self.rng.randint(55, 95) if is_god else self.rng.randint(15, 78))
                cards.append((is_god, score, False))
        self.pending_3cards = cards
        self.pending_3cards_can_skip = is_neutral_reward
        self.return_phase_after_3cards = return_phase
        self.phase = PHASE_CARD_3CHOOSE

    def _generate_map(self) -> List[List[int]]:
        grid: List[List[int]] = []
        for layer in range(self.TOTAL_LAYERS):
            if layer in (8, 17):
                grid.append([NODE_BOSS, NODE_BOSS, NODE_BOSS])
                continue
            if layer in (7, 16):
                row = [NODE_CAMP, NODE_SHOP, NODE_CAMP]
                self.rng.shuffle(row)
                grid.append(row)
                continue
            if layer in (3, 12):
                row = [
                    NODE_SHOP,
                    self.rng.choice([NODE_EVENT, NODE_ELITE, NODE_COMBAT]),
                    self.rng.choice([NODE_COMBAT, NODE_EVENT, NODE_CAMP]),
                ]
                self.rng.shuffle(row)
                grid.append(row)
                continue
            row = []
            for _ in range(3):
                r = self.rng.random()
                if layer < 2:
                    node = NODE_COMBAT if r < 0.65 else NODE_EVENT
                else:
                    if r < 0.34:
                        node = NODE_COMBAT
                    elif r < 0.56:
                        node = NODE_EVENT
                    elif r < 0.74:
                        node = NODE_ELITE
                    elif r < 0.87:
                        node = NODE_CAMP
                    else:
                        node = NODE_SHOP
                row.append(node)
            grid.append(row)
        return grid

    @property
    def remove_cost(self) -> int:
        return 50 + 35 * self.cards_removed

    @staticmethod
    def _scaling_pt(count: int) -> float:
        return float((0, 10, 30, 50, 70)[min(4, max(0, count))])

    def next_remove_pt(self, hero: int = 0) -> float:
        return self._scaling_pt(self.hero_removes[hero]) + 20.0

    def next_copy_pt(self, hero: int = 0) -> float:
        return self._scaling_pt(self.hero_copies[hero]) + 10.0

    def can_spend_pt(self, hero: int, cost: float) -> bool:
        return self.hero_pts[hero] + cost <= self.SAVE_PT_CAP

    def remaining_shops_estimate(self) -> int:
        return sum(1 for lyr in range(self.layer, self.TOTAL_LAYERS) if NODE_SHOP in self.map_nodes[lyr])

    def deck_consistency(self) -> float:
        total_cards = max(4, self.basic_cards + self.core_epiphanies + self.neutral_cards + 6)
        epiphany_density = (self.core_epiphanies + 2.0) / total_cards
        bloat_penalty = 0.045 * max(0, self.basic_cards - 3) + 0.055 * self.neutral_cards
        return max(0.25, min(1.80, 0.55 + 1.65 * epiphany_density - bloat_penalty))

    def hero_gear_power(self, h: int) -> float:
        slot_weights = ((1.45, 0.85, 1.20), (0.75, 1.25, 1.15), (0.95, 1.00, 1.10))[h]
        pwr = 0.0
        for s in range(3):
            t = self.gear[h][s]
            if t > 0:
                rec_bonus = 1.22 if self.gear_rec_match[h][s] else 1.0
                pwr += (10.0 * t + 3.0 * (t ** 1.4)) * slot_weights[s] * rec_bonus
        filled = sum(1 for s in range(3) if self.gear[h][s] > 0)
        return pwr + 6.0 * filled

    def team_power(self) -> float:
        base = 55.0
        gear_sum = sum(self.hero_gear_power(h) for h in range(3))
        epiphany_pwr = 22.0 * self.core_epiphanies
        stress_mod = 1.05 if 0.35 <= self.stress < 0.80 else (0.78 if self.stress >= 0.85 else 1.0)
        return (base + gear_sum + epiphany_pwr) * self.deck_consistency() * stress_mod

    def gear_marginal_gain(self, item: GearItem, h: int) -> float:
        old_t = self.gear[h][item.slot]
        old_rec = self.gear_rec_match[h][item.slot]
        before = self.hero_gear_power(h)
        self.gear[h][item.slot] = item.tier
        self.gear_rec_match[h][item.slot] = 1 if (item.rec_hero == h or item.rec_hero == -1) else 0
        after = self.hero_gear_power(h)
        self.gear[h][item.slot] = old_t
        self.gear_rec_match[h][item.slot] = old_rec
        if h == 0 and item.slot == 0 and old_t >= 3 and item.tier < old_t:
            return -25.0
        return after - before

    def graduation_save_score(self) -> float:
        thin_score = max(0.0, min(1.0, (9 - self.basic_cards) / 5.0))
        epi_score = min(1.0, self.core_epiphanies / 6.0)
        dps_gear = sum(self.gear[0]) / 10.0
        coverage = sum(1 for h in range(3) for s in range(3) if self.gear[h][s] > 0) / 9.0
        pt_penalty = 0.25 if self.save_pt > self.SAVE_PT_CAP else 0.0
        bloat_penalty = 0.08 * self.neutral_cards
        return max(0.0, min(1.0, 0.30 * thin_score + 0.28 * epi_score + 0.24 * min(1.0, dps_gear) + 0.18 * coverage - pt_penalty - bloat_penalty))

    def _roll_gear(self, min_tier: int = 1, max_tier: int = 4, for_shop: bool = False) -> GearItem:
        progress = self.layer / float(self.TOTAL_LAYERS)
        raw_t = min_tier + int(self.rng.random() * (max_tier - min_tier + 1) * (0.55 + 0.55 * progress))
        tier = max(min_tier, min(max_tier, raw_t))
        slot = self.rng.randint(0, 2)
        rec_hero = self.rng.choice([0, 0, 1, 2, -1])
        base_price = {1: 65, 2: 105, 3: 155, 4: 210}[tier] if for_shop else 0
        price = int(base_price * self.rng.uniform(0.90, 1.12)) if for_shop else 0
        build_score = {1: 35.0, 2: 55.0, 3: 78.0, 4: 95.0}[tier] + (8.0 if rec_hero == 0 else 0.0)
        return GearItem(slot=slot, tier=tier, price=price, rec_hero=rec_hero, build_score=build_score)

    def get_action_mask(self) -> np.ndarray:
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if self.done:
            mask[ACT_MAP_TOP] = 1.0
            return mask
        if self.phase == PHASE_MAP:
            mask[ACT_MAP_TOP:ACT_MAP_BOT + 1] = 1.0
        elif self.phase == PHASE_SHOP:
            mask[ACT_SHOP_LEAVE] = 1.0
            if (
                self.shop_can_remove
                and self.basic_cards > 2
                and self.gold >= self.remove_cost
                and any(self.hero_basics[h] > 0 and self.can_spend_pt(h, self.next_remove_pt(h)) for h in range(3))
            ):
                mask[ACT_SHOP_REMOVE] = 1.0
            if self.shop_items[0] is not None and self.gold >= self.shop_items[0].price:
                mask[ACT_SHOP_BUY_0] = 1.0
            if self.shop_items[1] is not None and self.gold >= self.shop_items[1].price:
                mask[ACT_SHOP_BUY_1] = 1.0
            if (
                self.shop_has_epiphany
                and self.gold >= self.shop_epiphany_cost
                and any(self.can_spend_pt(h, 20.0) for h in range(3))
            ):
                mask[ACT_SHOP_EPIPHANY] = 1.0
        elif self.phase == PHASE_EQUIP:
            mask[ACT_EQUIP_HERO_0:ACT_EQUIP_HERO_2 + 1] = 1.0
            mask[ACT_SKIP] = 1.0
        elif self.phase == PHASE_CAMP:
            mask[ACT_CAMP_REST] = 1.0
            if self.gold >= 50:
                mask[ACT_CAMP_TRAIN] = 1.0
            mask[ACT_CAMP_LEAVE] = 1.0
            if self.camp_has_epiphany:
                mask[ACT_CAMP_EPIPHANY] = 1.0
            if self.gold >= 80:
                mask[ACT_CAMP_MEDITATE] = 1.0
        elif self.phase == PHASE_EVENT:
            mask[ACT_EVENT_SAFE:ACT_EVENT_SKIP + 1] = 1.0
        elif self.phase == PHASE_CARD_HERO:
            mask[ACT_CAMP_LEAVE] = 1.0
            for h in range(3):
                if self.pending_card_op == CARD_OP_REMOVE:
                    if self.basic_cards > 2 and self.hero_basics[h] > 0 and self.can_spend_pt(h, self.next_remove_pt(h)):
                        mask[ACT_EQUIP_HERO_0 + h] = 1.0
                elif self.pending_card_op == CARD_OP_COPY:
                    if self.can_spend_pt(h, self.next_copy_pt(h)):
                        mask[ACT_EQUIP_HERO_0 + h] = 1.0
                else:
                    if self.can_spend_pt(h, 20.0):
                        mask[ACT_EQUIP_HERO_0 + h] = 1.0
        elif self.phase == PHASE_CARD_3CHOOSE:
            for i in range(min(3, len(self.pending_3cards))):
                mask[ACT_CARD_0 + i] = 1.0
            if self.pending_3cards_can_skip:
                mask[ACT_SKIP] = 1.0
        return mask

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = self.layer / float(self.TOTAL_LAYERS)
        obs[1] = self.remaining_shops_estimate() / 4.0
        obs[2] = min(2.0, self.gold / 300.0)
        obs[3] = self.hp
        obs[4] = self.stress
        obs[5] = self.basic_cards / 9.0
        obs[6] = min(1.5, self.core_epiphanies / 6.0)
        obs[7] = min(1.5, self.neutral_cards / 5.0)
        obs[8] = min(1.5, self.cards_removed / 4.0)
        obs[9] = min(1.5, self.save_pt / self.SAVE_PT_CAP)
        obs[10] = min(2.0, self.team_power() / 350.0)
        obs[11] = self.deck_consistency() / 1.5
        if 0 <= self.phase < 5:
            obs[12 + self.phase] = 1.0
        elif self.phase == PHASE_CARD_3CHOOSE:
            obs[57] = 1.0
        elif self.phase == PHASE_CARD_HERO:
            obs[58] = 1.0
        idx = 17
        for h in range(3):
            for s in range(3):
                obs[idx] = self.gear[h][s] / 4.0
                idx += 1
        for h in range(3):
            obs[idx] = sum(1 for s in range(3) if self.gear[h][s] == 0) / 3.0
            idx += 1
        idx = 29
        if self.layer < self.TOTAL_LAYERS:
            for lane in range(3):
                obs[idx + self.map_nodes[self.layer][lane]] = 1.0
                idx += NUM_NODE_TYPES
        obs[47] = min(1.5, self.remove_cost / 200.0)
        obs[48] = 1.0 if self.shop_can_remove else 0.0
        obs[49] = 1.0 if (self.shop_has_epiphany if self.phase == PHASE_SHOP else self.camp_has_epiphany) else 0.0
        obs[50] = 1.0 if self.event_has_convert_remove else 0.0
        for i in range(2):
            it = self.shop_items[i]
            base = 51 + i * 4
            if it is not None:
                obs[base] = min(1.5, it.price / 250.0)
                obs[base + 1] = it.tier / 4.0
                obs[base + 2] = max(-0.5, min(1.5, max(self.gear_marginal_gain(it, h) for h in range(3)) / 40.0))
                obs[base + 3] = 1.0 if self.gold >= it.price else 0.0
        if self.phase == PHASE_CARD_3CHOOSE:
            for i, (is_god, sc, is_neut) in enumerate(self.pending_3cards[:3]):
                base = 51 + i * 3
                obs[base] = 1.0 if is_god else 0.0
                obs[base + 1] = min(1.5, sc / 80.0)
                obs[base + 2] = 1.0 if is_neut else 0.0
            obs[60] = 1.0 if self.pending_3cards_can_skip else 0.0
        elif self.phase == PHASE_EVENT:
            for i, (is_rem, sc, is_risk) in enumerate(self.pending_event_opts[:3]):
                base = 51 + i * 3
                obs[base] = 1.0 if is_rem else 0.0
                obs[base + 1] = min(1.5, sc / 80.0)
                obs[base + 2] = 1.0 if is_risk else 0.0
        elif self.phase == PHASE_CARD_HERO:
            obs[59] = self.pending_card_op / 2.0
            for h in range(3):
                obs[60 + h] = min(1.5, self.hero_pts[h] / self.SAVE_PT_CAP)
            obs[63] = (self.hero_basics[0] / 3.0) if self.pending_card_op == CARD_OP_REMOVE else min(1.5, self.cards_copied / 3.0)
        elif self.pending_gear is not None:
            pg = self.pending_gear
            obs[59] = pg.tier / 4.0
            obs[60] = pg.slot / 2.0
            for h in range(3):
                obs[61 + h] = max(-0.5, min(1.5, self.gear_marginal_gain(pg, h) / 40.0))
        return obs

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        if self.done:
            return self._get_obs(), 0.0, True, {"won": self.won}
        mask = self.get_action_mask()
        penalty = 0.0
        if action < 0 or action >= NUM_ACTIONS or mask[action] < 0.5:
            legal = np.flatnonzero(mask > 0.5)
            action = int(legal[0]) if len(legal) > 0 else ACT_MAP_TOP
            penalty = -0.05
        reward = penalty
        if self.phase == PHASE_MAP:
            reward += self._enter_node(self.map_nodes[self.layer][action - ACT_MAP_TOP])
        elif self.phase == PHASE_SHOP:
            if action == ACT_SHOP_LEAVE:
                self.phase = PHASE_MAP
                self._advance_layer()
            elif action == ACT_SHOP_REMOVE:
                self.gold -= self.remove_cost
                self.shop_can_remove = False
                self.pending_card_op = CARD_OP_REMOVE
                self.return_phase_after_card = PHASE_SHOP
                self.phase = PHASE_CARD_HERO
                reward += 0.04
            elif action in (ACT_SHOP_BUY_0, ACT_SHOP_BUY_1):
                slot_i = 0 if action == ACT_SHOP_BUY_0 else 1
                item = self.shop_items[slot_i]
                assert item is not None
                self.gold -= item.price
                self.shop_items[slot_i] = None
                self.shop_bought_count += 1
                self.pending_gear = item
                self.return_phase_after_equip = PHASE_SHOP
                self.phase = PHASE_EQUIP
                reward += 0.05
            elif action == ACT_SHOP_EPIPHANY:
                self.gold -= self.shop_epiphany_cost
                self.shop_has_epiphany = False
                self.pending_card_op = CARD_OP_EPIPHANY
                self.return_phase_after_card = PHASE_SHOP
                self.phase = PHASE_CARD_HERO
                reward += 0.04
        elif self.phase == PHASE_EQUIP:
            item = self.pending_gear
            assert item is not None
            if action == ACT_SKIP:
                self.gold += 60
                self.pending_gear = None
                reward += 0.08
            else:
                hero = action - ACT_EQUIP_HERO_0
                gain = self.gear_marginal_gain(item, hero)
                was_empty = self.gear[hero][item.slot] == 0
                self.gear[hero][item.slot] = item.tier
                self.gear_rec_match[hero][item.slot] = 1 if (item.rec_hero == hero or item.rec_hero == -1) else 0
                self.save_pt = max(self.save_pt, max(self.hero_pts))
                self.pending_gear = None
                reward += max(-0.20, min(0.35, gain / 120.0)) + (0.06 if was_empty else 0.0)
            if self.return_phase_after_equip == PHASE_SHOP:
                self.phase = PHASE_SHOP
            else:
                self.phase = PHASE_MAP
                self._advance_layer()
        elif self.phase == PHASE_CARD_3CHOOSE:
            if action == ACT_SKIP:
                all_neut = all(c[2] for c in self.pending_3cards)
                reward += 0.16 if all_neut else -0.05
            else:
                c_idx = max(0, min(len(self.pending_3cards) - 1, action - ACT_CARD_0))
                is_god, sc, is_neut = self.pending_3cards[c_idx]
                if is_neut:
                    self.neutral_cards += 1
                    self.hero_pts[2] = min(self.SAVE_PT_CAP, self.hero_pts[2] + 20.0)
                    reward -= 0.12
                else:
                    self.core_epiphanies += 1
                    if is_god:
                        self.god_epiphanies += 1
                        self.hero_pts[0] = min(self.SAVE_PT_CAP, self.hero_pts[0] + 20.0)
                    reward += (0.34 if is_god else 0.0) + 0.25 * (sc / 80.0)
                self.save_pt = max(self.hero_pts)
            self.phase = self.return_phase_after_3cards
            if self.phase == PHASE_MAP:
                self._advance_layer()
        elif self.phase == PHASE_CARD_HERO:
            if action != ACT_CAMP_LEAVE:
                h = max(0, min(2, action - ACT_EQUIP_HERO_0))
                if self.pending_card_op == CARD_OP_REMOVE:
                    pt_cost = self.next_remove_pt(h)
                    self.hero_basics[h] = max(0, self.hero_basics[h] - 1)
                    self.basic_cards = max(2, self.basic_cards - 1)
                    self.hero_removes[h] += 1
                    self.cards_removed += 1
                    self.hero_pts[h] += pt_cost
                    reward += 0.24 if h == 0 else 0.14
                elif self.pending_card_op == CARD_OP_COPY:
                    pt_cost = self.next_copy_pt(h)
                    self.hero_copies[h] += 1
                    self.cards_copied += 1
                    self.core_epiphanies += 1
                    self.hero_pts[h] += pt_cost
                    reward += 0.28 if h == 0 else 0.16
                else:
                    self.hero_epis[h] += 1
                    self.core_epiphanies += 1
                    self.god_epiphanies += 1
                    self.hero_pts[h] += 20.0
                    reward += 0.28 if h == 0 else 0.18
                self.save_pt = max(self.hero_pts)
            self.phase = self.return_phase_after_card
            if self.phase == PHASE_MAP:
                self._advance_layer()
        elif self.phase == PHASE_CAMP:
            if action == ACT_CAMP_EPIPHANY:
                self.camp_has_epiphany = False
                self.core_epiphanies += 1
                self.save_pt += 14.0
                reward += 0.32
                return self._get_obs(), float(reward), self.done, {"won": self.won}
            elif action == ACT_CAMP_REST:
                healed = min(1.0 - self.hp, 0.35)
                self.hp = min(1.0, self.hp + 0.35)
                self.stress = max(0.0, self.stress - 0.30)
                reward += 0.12 * healed
            elif action == ACT_CAMP_MEDITATE:
                self.gold -= 80
                stress_relieved = min(self.stress, 0.55)
                self.stress = max(0.0, self.stress - 0.55)
                self.hp = min(1.0, self.hp + 0.15)
                reward += 0.14 * stress_relieved
                if self.rng.random() < 0.25:
                    self.core_epiphanies += 1
                    self.save_pt += 12.0
                    reward += 0.15
            elif action == ACT_CAMP_TRAIN:
                self.gold -= 50
                if self.rng.random() < 0.35:
                    self.core_epiphanies += 1
                    self.save_pt += 15.0
                    reward += 0.12
                else:
                    self.neutral_cards += 1
                    self.save_pt += 22.0
                    reward -= 0.06
            self.phase = PHASE_MAP
            self._advance_layer()
        elif self.phase == PHASE_EVENT:
            opt_idx = max(0, min(len(self.pending_event_opts) - 1, action - ACT_EVENT_SAFE))
            is_rem, sc, is_risk = self.pending_event_opts[opt_idx]
            was_opening = self.event_is_opening_destiny
            self.event_is_opening_destiny = False
            if is_rem and self.basic_cards > 2:
                self.pending_card_op = CARD_OP_REMOVE
                self.return_phase_after_card = PHASE_MAP
                self.phase = PHASE_CARD_HERO
                reward += 0.10
                if was_opening:
                    self.layer = max(0, self.layer - 1)
            elif is_risk:
                if not was_opening:
                    self.hp -= 0.15 * self.difficulty
                    self.stress = min(1.0, self.stress + 0.16)
                if self.hp <= 0.0:
                    self.done = True
                    self.won = False
                    reward -= 3.0
                else:
                    self.gold += 60
                    if self.rng.random() < 0.55:
                        self._spawn_3card_choice(is_neutral_reward=False, return_phase=PHASE_MAP)
                        if was_opening:
                            self.layer = max(0, self.layer - 1)
                    else:
                        self.pending_gear = self._roll_gear(min_tier=2, max_tier=4, for_shop=False)
                        self.return_phase_after_equip = PHASE_MAP
                        self.phase = PHASE_EQUIP
                        reward += 0.12
                        if was_opening:
                            self.layer = max(0, self.layer - 1)
            else:
                self.hp = min(1.0, self.hp + 0.14)
                self.gold += (100 if was_opening else 55)
                reward += 0.09
                self.phase = PHASE_MAP
                if not was_opening:
                    self._advance_layer()
        return self._get_obs(), float(reward), self.done, {"won": self.won}

    def _enter_node(self, node: int) -> float:
        if node == NODE_SHOP:
            self.shops_visited += 1
            self.shop_can_remove = True
            self.shop_has_epiphany = (self.rng.random() < 0.65)
            self.shop_items = [
                self._roll_gear(min_tier=1, max_tier=4, for_shop=True),
                self._roll_gear(min_tier=2, max_tier=4, for_shop=True),
            ]
            self.shop_bought_count = 0
            self.phase = PHASE_SHOP
            return 0.0
        if node == NODE_CAMP:
            self.camp_has_epiphany = (self.rng.random() < 0.55)
            self.phase = PHASE_CAMP
            return 0.0
        if node == NODE_EVENT:
            has_rem = (self.rng.random() < 0.45)
            opts = [
                (has_rem, 75.0 if has_rem else 45.0, False),
                (False, 65.0, True),
                (False, 30.0, False),
            ]
            self.rng.shuffle(opts)
            self.pending_event_opts = opts
            self.event_is_opening_destiny = False
            self.phase = PHASE_EVENT
            return 0.0
        return self._resolve_combat(node)

    def _resolve_combat(self, node: int) -> float:
        progress = self.layer / float(self.TOTAL_LAYERS)
        pwr = self.team_power()
        if node == NODE_COMBAT:
            threat = (65.0 + 175.0 * progress) * self.difficulty
            dmg = max(0.03, 0.20 * (threat / max(25.0, pwr)) ** 1.35) * self.rng.uniform(0.85, 1.15)
            self.hp -= dmg
            self.stress = min(1.0, self.stress + 0.06)
            if self.hp <= 0.0:
                self.done, self.won = True, False
                return -3.0
            self.combats_cleared += 1
            self.gold += int(68 + 28 * progress)
            r_post = self.rng.random()
            if r_post < (0.24 if self.stress >= 0.35 else 0.16):
                self._spawn_3card_choice(is_neutral_reward=False, return_phase=PHASE_MAP)
                return 0.08
            if r_post < 0.40:
                self._spawn_3card_choice(is_neutral_reward=True, return_phase=PHASE_MAP)
                return 0.08
            self._advance_layer()
            return 0.08
        if node == NODE_ELITE:
            threat = (95.0 + 225.0 * progress) * self.difficulty
            dmg = max(0.07, 0.30 * (threat / max(25.0, pwr)) ** 1.40) * self.rng.uniform(0.85, 1.15)
            self.hp -= dmg
            self.stress = min(1.0, self.stress + 0.12)
            if self.hp <= 0.0:
                self.done, self.won = True, False
                return -3.0
            self.elites_cleared += 1
            self.gold += int(115 + 35 * progress)
            self.pending_gear = self._roll_gear(min_tier=2, max_tier=4, for_shop=False)
            self.return_phase_after_equip = PHASE_MAP
            self.phase = PHASE_EQUIP
            return 0.20
        is_final = (self.layer >= self.TOTAL_LAYERS - 1)
        threat = (390.0 if is_final else 215.0) * self.difficulty
        dmg = max(0.10, (0.48 if is_final else 0.36) * (threat / max(25.0, pwr)) ** 1.45) * self.rng.uniform(0.88, 1.12)
        self.hp -= dmg
        self.stress = min(1.0, self.stress + 0.16)
        if self.hp <= 0.0:
            self.done, self.won = True, False
            return -3.0
        if is_final:
            self.done, self.won = True, True
            return 5.0 + 2.5 * self.graduation_save_score()
        self.gold += 120
        self.hp = min(1.0, self.hp + 0.25)
        self.core_epiphanies += 1
        self.pending_gear = self._roll_gear(min_tier=3, max_tier=4, for_shop=False)
        self.return_phase_after_equip = PHASE_MAP
        self.phase = PHASE_EQUIP
        return 1.5

    def _advance_layer(self) -> None:
        self.layer += 1
        if self.layer >= self.TOTAL_LAYERS and not self.done:
            self.done, self.won = True, True


# =============================================================================
# 2. Entity-Centric AlphaChaosNet (Exact state_dict compatibility with local)
# =============================================================================
class AlphaChaosNet(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.hidden = hidden
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.policy_head = nn.Linear(hidden, num_actions)
        self.value_head = nn.Linear(hidden, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(obs)
        h = F.silu(h + self.res_block(h))
        logits = self.policy_head(h)
        if mask is not None:
            logits = logits.masked_fill(mask < 0.5, -1e9)
        return logits, self.value_head(h).squeeze(-1)


# =============================================================================
# 3. Vectorized GPU Masked PPO Trainer
# =============================================================================
def heuristic_policy(env: ChaosMacroEnv, mask: np.ndarray) -> int:
    if env.phase == PHASE_MAP:
        w = ({NODE_CAMP: 100, NODE_SHOP: 85, NODE_EVENT: 55, NODE_COMBAT: 25, NODE_ELITE: 10}
             if env.hp < 0.55 else {NODE_SHOP: 95, NODE_ELITE: 85, NODE_EVENT: 70, NODE_COMBAT: 45, NODE_CAMP: 40})
        return ACT_MAP_TOP + max(range(3), key=lambda l: w.get(env.map_nodes[env.layer][l], 50))
    if env.phase == PHASE_SHOP:
        if mask[ACT_SHOP_EPIPHANY] > 0.5:
            return ACT_SHOP_EPIPHANY
        if mask[ACT_SHOP_REMOVE] > 0.5 and env.cards_removed < 3:
            return ACT_SHOP_REMOVE
        rem = max(0, env.remaining_shops_estimate() - 1)
        res = min(rem, max(0, 3 - env.cards_removed)) * 120
        best_a, best_u = ACT_SHOP_LEAVE, 0.0
        for i, a in enumerate((ACT_SHOP_BUY_0, ACT_SHOP_BUY_1)):
            if mask[a] > 0.5 and env.shop_items[i] is not None:
                it = env.shop_items[i]
                u = it.build_score * (0.70 + 0.60 * (env.layer / 18.0))
                if (rem == 0 and u >= 40.0) or (env.gold - it.price >= res and u >= 55.0):
                    if u > best_u:
                        best_u, best_a = u, a
        return best_a
    if env.phase == PHASE_EQUIP:
        it = env.pending_gear
        assert it is not None
        empty = [h for h in range(3) if env.gear[h][it.slot] == 0]
        if empty:
            return ACT_EQUIP_HERO_0 + (it.rec_hero if it.rec_hero in empty else empty[0])
        return ACT_EQUIP_HERO_0 + max(range(3), key=lambda h: env.gear_marginal_gain(it, h))
    if env.phase == PHASE_CAMP:
        if mask[ACT_CAMP_EPIPHANY] > 0.5:
            return ACT_CAMP_EPIPHANY
        if env.stress >= 0.72 and env.hp >= 0.70 and mask[ACT_CAMP_MEDITATE] > 0.5:
            return ACT_CAMP_MEDITATE
        return ACT_CAMP_REST if env.hp < 0.85 or env.stress > 0.30 else ACT_CAMP_LEAVE
    if env.phase == PHASE_EVENT:
        for i, (is_rem, sc, is_risk) in enumerate(env.pending_event_opts):
            if is_rem and env.basic_cards > 2:
                return ACT_EVENT_SAFE + i
        for i, (is_rem, sc, is_risk) in enumerate(env.pending_event_opts):
            if is_risk and env.hp > 0.55:
                return ACT_EVENT_SAFE + i
        return ACT_EVENT_SAFE
    if env.phase == PHASE_CARD_3CHOOSE:
        if all(c[2] for c in env.pending_3cards) and mask[ACT_SKIP] > 0.5:
            return ACT_SKIP
        best_i = max(range(len(env.pending_3cards)), key=lambda i: (1000.0 if env.pending_3cards[i][0] else 0.0) + env.pending_3cards[i][1])
        return ACT_CARD_0 + best_i
    if env.phase == PHASE_CARD_HERO:
        legal = [h for h in range(3) if mask[ACT_EQUIP_HERO_0 + h] > 0.5]
        return (ACT_EQUIP_HERO_0 + legal[0]) if legal else ACT_CAMP_LEAVE
    return int(np.flatnonzero(mask > 0.5)[0])


@torch.no_grad()
def evaluate_net(net: AlphaChaosNet, device: torch.device, n_episodes: int = 500, difficulty: float = 1.15) -> Dict[str, float]:
    net.eval()
    wins, saves, removes, rews = 0, [], [], []
    env = ChaosMacroEnv(difficulty=difficulty)
    for ep in range(n_episodes):
        obs, mask = env.reset(seed=20000 + ep)
        done, ep_r = False, 0.0
        while not done:
            logits, _ = net(
                torch.from_numpy(obs).unsqueeze(0).to(device),
                torch.from_numpy(mask).unsqueeze(0).to(device),
            )
            act = int(torch.argmax(logits, dim=-1).item())
            obs, r, done, _ = env.step(act)
            mask = env.get_action_mask()
            ep_r += r
        wins += int(env.won)
        saves.append(env.graduation_save_score())
        removes.append(env.cards_removed)
        rews.append(ep_r)
    net.train()
    return {
        "win_rate": 100.0 * wins / max(1, n_episodes),
        "avg_save_score": 100.0 * float(np.mean(saves)),
        "avg_removes": float(np.mean(removes)),
        "avg_reward": float(np.mean(rews)),
    }


def evaluate_heuristic(n_episodes: int = 500, difficulty: float = 1.15) -> Dict[str, float]:
    wins, saves, removes, rews = 0, [], [], []
    env = ChaosMacroEnv(difficulty=difficulty)
    for ep in range(n_episodes):
        obs, mask = env.reset(seed=20000 + ep)
        done, ep_r = False, 0.0
        while not done:
            act = heuristic_policy(env, mask)
            obs, r, done, _ = env.step(act)
            mask = env.get_action_mask()
            ep_r += r
        wins += int(env.won)
        saves.append(env.graduation_save_score())
        removes.append(env.cards_removed)
        rews.append(ep_r)
    return {
        "win_rate": 100.0 * wins / max(1, n_episodes),
        "avg_save_score": 100.0 * float(np.mean(saves)),
        "avg_removes": float(np.mean(removes)),
        "avg_reward": float(np.mean(rews)),
    }


def train_vectorized(
    total_steps: int = 2_000_000,
    num_envs: int = 32,
    rollout_steps: int = 256,
    difficulty: float = 1.15,
    hidden: int = 128,
    lr: float = 3e-4,
    out_path: Path = Path("rl_macro_v1.pt"),
    resume_path: Optional[Path] = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== AlphaChaos Vectorized PPO | device={device} | envs={num_envs} | steps={total_steps:,} | diff={difficulty} ===")

    net = AlphaChaosNet(obs_dim=OBS_DIM, num_actions=NUM_ACTIONS, hidden=hidden).to(device)
    start_steps = 0
    if resume_path and resume_path.exists():
        ckpt = torch.load(str(resume_path), map_location=device, weights_only=False)
        net.load_state_dict(ckpt["state_dict"])
        start_steps = int(ckpt.get("meta", {}).get("steps", 0))
        print(f"[Resume] Loaded checkpoint from {resume_path} (prev steps={start_steps:,})")

    optimizer = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    heur_eval = evaluate_heuristic(n_episodes=500, difficulty=difficulty)
    print(f"[Baseline · Heuristic (500 seeds)] WinRate={heur_eval['win_rate']:5.1f}% | SaveScore={heur_eval['avg_save_score']:5.1f} | Removes={heur_eval['avg_removes']:.2f} | Reward={heur_eval['avg_reward']:+.2f}")

    # Domain randomization across parallel training envs: diff in [0.98, 1.28]
    # while evaluating on fixed `difficulty` (default 1.15) for apples-to-apples benchmark.
    envs = [
        ChaosMacroEnv(seed=i + 1, difficulty=0.98 + 0.30 * (i / float(max(1, num_envs - 1))))
        for i in range(num_envs)
    ]
    obs_arr = np.zeros((num_envs, OBS_DIM), dtype=np.float32)
    mask_arr = np.zeros((num_envs, NUM_ACTIONS), dtype=np.float32)
    for i, e in enumerate(envs):
        obs_arr[i], mask_arr[i] = e.reset(seed=i + 1)

    ep_seed = num_envs + 1
    batch_size = num_envs * rollout_steps
    num_updates = max(1, total_steps // batch_size)
    best_composite = -1e9
    t0 = time.perf_counter()
    steps_done = 0

    # Pre-allocate rollout tensors on CPU (transferred in one shot per update)
    b_obs = np.zeros((rollout_steps, num_envs, OBS_DIM), dtype=np.float32)
    b_masks = np.zeros((rollout_steps, num_envs, NUM_ACTIONS), dtype=np.float32)
    b_acts = np.zeros((rollout_steps, num_envs), dtype=np.int64)
    b_lps = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    b_rews = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    b_dones = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    b_vals = np.zeros((rollout_steps, num_envs), dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    for upd in range(1, num_updates + 1):
        frac = 1.0 - (upd - 1) / float(max(1, num_updates))
        cur_lr = max(5e-5, lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (1.0 - frac)))))
        cur_ent = 0.005 + 0.015 * frac
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # Collect vectorized rollout
        with torch.no_grad():
            for t in range(rollout_steps):
                b_obs[t] = obs_arr
                b_masks[t] = mask_arr
                logits, vals = net(
                    torch.from_numpy(obs_arr).to(device),
                    torch.from_numpy(mask_arr).to(device),
                )
                dist = torch.distributions.Categorical(logits=logits)
                acts_t = dist.sample()
                lps_t = dist.log_prob(acts_t)

                acts_np = acts_t.cpu().numpy()
                b_acts[t] = acts_np
                b_lps[t] = lps_t.cpu().numpy()
                b_vals[t] = vals.cpu().numpy()

                for i, e in enumerate(envs):
                    n_obs, r, done, _ = e.step(int(acts_np[i]))
                    b_rews[t, i] = r
                    b_dones[t, i] = 1.0 if done else 0.0
                    if done:
                        ep_seed += 1
                        obs_arr[i], mask_arr[i] = e.reset(seed=ep_seed)
                    else:
                        obs_arr[i] = n_obs
                        mask_arr[i] = e.get_action_mask()

            _, last_vals_t = net(torch.from_numpy(obs_arr).to(device), torch.from_numpy(mask_arr).to(device))
            last_vals = last_vals_t.cpu().numpy()

        # Vectorized GAE
        adv = np.zeros_like(b_rews)
        last_gae = np.zeros(num_envs, dtype=np.float32)
        for t in reversed(range(rollout_steps)):
            next_v = last_vals if t == rollout_steps - 1 else b_vals[t + 1]
            non_term = 1.0 - b_dones[t]
            delta = b_rews[t] + 0.99 * next_v * non_term - b_vals[t]
            last_gae = delta + 0.99 * 0.95 * non_term * last_gae
            adv[t] = last_gae
        rets = adv + b_vals

        # Flatten & transfer to GPU
        f_obs = torch.from_numpy(b_obs.reshape(-1, OBS_DIM)).to(device)
        f_masks = torch.from_numpy(b_masks.reshape(-1, NUM_ACTIONS)).to(device)
        f_acts = torch.from_numpy(b_acts.reshape(-1)).to(device)
        f_lps = torch.from_numpy(b_lps.reshape(-1)).to(device)
        f_adv = torch.from_numpy(adv.reshape(-1)).to(device)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_rets = torch.from_numpy(rets.reshape(-1)).to(device)

        mb_size = min(1024, batch_size)
        perm = torch.arange(batch_size, device=device)
        ent_val = 0.0
        for _ in range(4):
            perm = perm[torch.randperm(batch_size, device=device)]
            for s in range(0, batch_size, mb_size):
                mb = perm[s:s + mb_size]
                logits, vals = net(f_obs[mb], f_masks[mb])
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(f_acts[mb])
                entropy = dist.entropy().mean()
                ratio = torch.exp(new_lp - f_lps[mb])
                s1 = ratio * f_adv[mb]
                s2 = torch.clamp(ratio, 0.8, 1.2) * f_adv[mb]
                loss = -torch.min(s1, s2).mean() + 0.5 * F.mse_loss(vals, f_rets[mb]) - cur_ent * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()
                ent_val = float(entropy.item())

        steps_done += batch_size
        # 5 periodic checkpoints (250 seeds mid-training, 500 seeds final) to stay well under 3m MCP window
        if upd % max(1, num_updates // 5) == 0 or upd == num_updates:
            n_eval = 500 if upd == num_updates else 250
            ev = evaluate_net(net, device, n_episodes=n_eval, difficulty=difficulty)
            dt = time.perf_counter() - t0
            sps = steps_done / max(0.1, dt)
            print(
                f"[PPO @ {start_steps + steps_done:9,d} steps | {dt:5.1f}s | {sps:6.0f} sps] "
                f"WinRate={ev['win_rate']:5.1f}% | SaveScore={ev['avg_save_score']:5.1f} | "
                f"Removes={ev['avg_removes']:.2f} | Reward={ev['avg_reward']:+.2f} | ent={ent_val:.3f}"
            )
            comp = ev["win_rate"] + 0.5 * ev["avg_save_score"]
            if comp > best_composite:
                best_composite = comp
                meta = {
                    "steps": start_steps + steps_done,
                    "difficulty": difficulty,
                    "eval": ev,
                    "heuristic_baseline": heur_eval,
                }
                torch.save({
                    "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                    "obs_dim": OBS_DIM,
                    "num_actions": NUM_ACTIONS,
                    "hidden": hidden,
                    "meta": meta,
                }, str(out_path))
                metrics_path = out_path.with_suffix(".json")
                metrics_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Done] Saved best checkpoint -> {out_path} (best composite={best_composite:.1f})")


if __name__ == "__main__":
    import os
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=int(os.environ.get("RL_STEPS", "2000000")))
    p.add_argument("--num-envs", type=int, default=int(os.environ.get("RL_NUM_ENVS", "64")))
    p.add_argument("--rollout-steps", type=int, default=int(os.environ.get("RL_ROLLOUT_STEPS", "256")))
    p.add_argument("--difficulty", type=float, default=float(os.environ.get("RL_DIFFICULTY", "1.15")))
    p.add_argument("--hidden", type=int, default=int(os.environ.get("RL_HIDDEN", "128")))
    p.add_argument("--lr", type=float, default=float(os.environ.get("RL_LR", "3e-4")))
    p.add_argument("--out", type=str, default=os.environ.get("RL_OUT", "/content/out/rl_macro_v5.pt"))
    p.add_argument("--resume", type=str, default=os.environ.get("RL_RESUME", ""))
    args, _ = p.parse_known_args()
    train_vectorized(
        total_steps=args.steps,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        difficulty=args.difficulty,
        hidden=args.hidden,
        lr=args.lr,
        out_path=Path(args.out),
        resume_path=Path(args.resume) if args.resume else None,
    )
