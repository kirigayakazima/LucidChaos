"""
Headless Chaos Macro-Decision Simulator (ChaosMacroEnv).

Inspired by AlphaDefect (arXiv:2611.31076) and calibrated to Chaos Zero Nightmare
(卡厄思夢境) LV.110+ Galaxy Disaster rules:
  - 18-node DAG map (Act 1 Mid-Boss at layer 9, Act 2 Final Boss at layer 18)
  - 3-hero party: Slot 0 = Rossweisse (Main DPS), Slot 1 = Mika (Healer/Support),
    Slot 2 = Orlea (Sub/Utility)
  - 3 equipment slots per hero (Weapon / Armor / Accessory) with empty-slot vs
    upgrade marginal value and recommended-hero affinity
  - Deck thinning mechanics: basic cards (min 2 floor), core epiphanies,
    neutral-card bloat ("分数刺客"), scaling shop card-removal cost, and 140pt save cap
  - Unified 14-action masked decision space covering:
      * Map pathing (Top / Mid / Bottom with 3-node minimap lookahead)
      * Shop decisions (Leave / Remove Card / Buy Gear 1 / Buy Gear 2 / Shop Epiphany)
      * Equipment assignment (Hero 1 / Hero 2 / Hero 3)
      * Campfire (Rest / Train / Leave)
      * Mystery Event (Convert-Remove/Safe / High-Risk Epiphany / Skip)

Runs at >5,000 decisions/sec in pure Python/NumPy on CPU.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Phase & Unified Action Space Constants
# ---------------------------------------------------------------------------
PHASE_MAP = 0
PHASE_SHOP = 1
PHASE_EQUIP = 2
PHASE_CAMP = 3
PHASE_EVENT = 4
PHASE_CARD_HERO = 5
NUM_PHASES = 6

CARD_OP_REMOVE = 0
CARD_OP_COPY = 1
CARD_OP_EPIPHANY = 2

# Unified Action IDs (14 discrete actions, masked by current phase & affordability)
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

# Reuse 3 slots for EVENT via alias (phase mask disambiguates cleanly):
# In PHASE_EVENT: actions 11=Safe/Convert-Remove, 12=Risky Epiphany/Gear, 13=Skip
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
    slot: int           # 0=Weapon, 1=Armor, 2=Accessory
    tier: int           # 1=Normal, 2=Rare, 3=Epic, 4=BIS/Graduation
    price: int          # 0 if loot drop
    rec_hero: int       # 0=Rossweisse, 1=Mika, 2=Orlea, -1=Any
    build_score: float  # 0..100 intrinsic quality


class ChaosMacroEnv:
    """Fast headless macro simulator for LV.110+ Chaos runs."""

    TOTAL_LAYERS = 18
    SAVE_PT_CAP = 140.0

    def __init__(self, seed: Optional[int] = None, difficulty: float = 1.0):
        self.rng = random.Random(seed)
        self.difficulty = float(difficulty)
        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Reset & Map Generation
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng.seed(seed)

        self.layer = 0
        self.done = False
        self.won = False

        # Party state
        self.hp = 1.0
        self.stress = 0.0
        self.gold = 85

        # Deck & Save-Data state
        self.basic_cards = 9          # 3 heroes * 3 basic cards (game floor: >= 2)
        self.hero_basics = [3, 3, 3]
        self.hero_epis = [0, 0, 0]
        self.hero_copies = [0, 0, 0]
        self.hero_removes = [0, 0, 0]
        self.core_epiphanies = 0      # God/Epiphany upgrades
        self.god_epiphanies = 0       # God Epiphany count (+20pt each)
        self.neutral_cards = 0        # Bloat / save-pt cost (+20pt each)
        self.cards_removed = 0
        self.cards_copied = 0
        self.hero_pts = [0.0, 0.0, 0.0]
        self.save_pt = 20.0
        self.pending_card_op = CARD_OP_REMOVE
        self.return_phase_after_card = PHASE_MAP

        # 3 heroes x 3 equipment slots (0=empty, 1..4=tier)
        # Hero 0 = Rossweisse (Main DPS), Hero 1 = Mika (Healer), Hero 2 = Orlea (Sub)
        self.gear = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.gear_rec_match = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]

        # Generate 18-layer map (3 lanes) with guaranteed shops & camps
        self.map_nodes = self._generate_map()
        self.shops_visited = 0
        self.elites_cleared = 0
        self.combats_cleared = 0

        # Phase-specific context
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

        return self._get_obs(), self.get_action_mask()

    def _generate_map(self) -> List[List[int]]:
        """Generate an 18-layer x 3-lane roguelike map matching Chaos node distribution."""
        grid: List[List[int]] = []
        for layer in range(self.TOTAL_LAYERS):
            if layer in (8, 17):  # Layer 9 Mid-Boss, Layer 18 Final Boss
                grid.append([NODE_BOSS, NODE_BOSS, NODE_BOSS])
                continue
            if layer in (7, 16):  # Pre-Boss Camp / Shop opportunity
                row = [NODE_CAMP, NODE_SHOP, NODE_CAMP]
                self.rng.shuffle(row)
                grid.append(row)
                continue
            if layer in (3, 12):  # Mid-Act Shop guarantee on at least 1 lane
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

    # ------------------------------------------------------------------
    # Combat Power & Economy Formulas (Calibrated to Chaos Rules)
    # ------------------------------------------------------------------
    @property
    def remove_cost(self) -> int:
        return 50 + 35 * self.cards_removed

    @staticmethod
    def _scaling_pt(count: int) -> float:
        """Chaos Zero Nightmare Faint Memory scaling pt cost per action (0/10/30/50/70)."""
        return float((0, 10, 30, 50, 70)[min(4, max(0, count))])

    def next_remove_pt(self, hero: int = 0) -> float:
        return self._scaling_pt(self.hero_removes[hero]) + 20.0

    def next_copy_pt(self, hero: int = 0) -> float:
        return self._scaling_pt(self.hero_copies[hero]) + 10.0

    def can_spend_pt(self, hero: int, cost: float) -> bool:
        return self.hero_pts[hero] + cost <= self.SAVE_PT_CAP

    def remaining_shops_estimate(self) -> int:
        count = 0
        for lyr in range(self.layer, self.TOTAL_LAYERS):
            if NODE_SHOP in self.map_nodes[lyr]:
                count += 1
        return count

    def deck_consistency(self) -> float:
        """Thin deck + high epiphany density = dramatically higher DPS & survivability."""
        total_cards = max(4, self.basic_cards + self.core_epiphanies + self.neutral_cards + 6)
        epiphany_density = (self.core_epiphanies + 2.0) / total_cards
        bloat_penalty = 0.045 * max(0, self.basic_cards - 3) + 0.055 * self.neutral_cards
        return max(0.25, min(1.80, 0.55 + 1.65 * epiphany_density - bloat_penalty))

    def hero_gear_power(self, h: int) -> float:
        # Slot 0 (DPS) scales hardest with Weapon(0) & Accessory(2);
        # Slot 1 (Mika) & Slot 2 (Orlea) scale with Armor(1) & Accessory(2)
        slot_weights = (
            (1.45, 0.85, 1.20),  # Rossweisse DPS
            (0.75, 1.25, 1.15),  # Mika Healer
            (0.95, 1.00, 1.10),  # Orlea Sub
        )[h]
        pwr = 0.0
        for s in range(3):
            t = self.gear[h][s]
            if t > 0:
                rec_bonus = 1.22 if self.gear_rec_match[h][s] else 1.0
                pwr += (10.0 * t + 3.0 * (t ** 1.4)) * slot_weights[s] * rec_bonus
        # Empty-slot coverage bonus (having all 3 slots filled unlocks full synergy)
        filled = sum(1 for s in range(3) if self.gear[h][s] > 0)
        pwr += 6.0 * filled
        return pwr

    def team_power(self) -> float:
        """Combined effective combat power of the 3-hero squad."""
        base = 55.0
        gear_sum = sum(self.hero_gear_power(h) for h in range(3))
        epiphany_pwr = 22.0 * self.core_epiphanies
        # Slight Dream Mode bonus when stress is moderate, severe penalty if collapsed
        stress_mod = 1.05 if 0.35 <= self.stress < 0.80 else (0.78 if self.stress >= 0.85 else 1.0)
        return (base + gear_sum + epiphany_pwr) * self.deck_consistency() * stress_mod

    def gear_marginal_gain(self, item: GearItem, h: int) -> float:
        """Exact marginal team power gained by assigning `item` to hero `h`."""
        old_t = self.gear[h][item.slot]
        old_rec = self.gear_rec_match[h][item.slot]
        before = self.hero_gear_power(h)

        # Simulate equip
        self.gear[h][item.slot] = item.tier
        self.gear_rec_match[h][item.slot] = 1 if (item.rec_hero == h or item.rec_hero == -1) else 0
        after = self.hero_gear_power(h)

        # Restore
        self.gear[h][item.slot] = old_t
        self.gear_rec_match[h][item.slot] = old_rec

        # Protect Main DPS graduation weapon from weak replacement
        if h == 0 and item.slot == 0 and old_t >= 3 and item.tier < old_t:
            return -25.0
        return after - before

    def graduation_save_score(self) -> float:
        """0..1 score measuring how good the final Chaos Save Data (存檔) is."""
        thin_score = max(0.0, min(1.0, (9 - self.basic_cards) / 5.0))
        epi_score = min(1.0, self.core_epiphanies / 6.0)
        dps_gear = sum(self.gear[0]) / 10.0
        coverage = sum(1 for h in range(3) for s in range(3) if self.gear[h][s] > 0) / 9.0
        pt_penalty = 0.25 if self.save_pt > self.SAVE_PT_CAP else 0.0
        bloat_penalty = 0.08 * self.neutral_cards
        return max(0.0, min(1.0, 0.30 * thin_score + 0.28 * epi_score + 0.24 * min(1.0, dps_gear) + 0.18 * coverage - pt_penalty - bloat_penalty))

    def _roll_gear(self, min_tier: int = 1, max_tier: int = 4, for_shop: bool = False) -> GearItem:
        progress = self.layer / float(self.TOTAL_LAYERS)
        # Higher tier gear appears later in the run
        raw_t = min_tier + int(self.rng.random() * (max_tier - min_tier + 1) * (0.55 + 0.55 * progress))
        tier = max(min_tier, min(max_tier, raw_t))
        slot = self.rng.randint(0, 2)
        rec_hero = self.rng.choice([0, 0, 1, 2, -1])  # Slight DPS affinity in pool
        base_price = {1: 65, 2: 105, 3: 155, 4: 210}[tier] if for_shop else 0
        price = int(base_price * self.rng.uniform(0.90, 1.12)) if for_shop else 0
        build_score = {1: 35.0, 2: 55.0, 3: 78.0, 4: 95.0}[tier] + (8.0 if rec_hero == 0 else 0.0)
        return GearItem(slot=slot, tier=tier, price=price, rec_hero=rec_hero, build_score=build_score)

    # ------------------------------------------------------------------
    # Action Mask & Observation Encoding (64-dim Entity-Centric Vector)
    # ------------------------------------------------------------------
    def get_action_mask(self) -> np.ndarray:
        mask = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if self.done:
            mask[ACT_MAP_TOP] = 1.0
            return mask

        if self.phase == PHASE_MAP:
            mask[ACT_MAP_TOP] = 1.0
            mask[ACT_MAP_MID] = 1.0
            mask[ACT_MAP_BOT] = 1.0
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
            mask[ACT_EQUIP_HERO_0] = 1.0
            mask[ACT_EQUIP_HERO_1] = 1.0
            mask[ACT_EQUIP_HERO_2] = 1.0
        elif self.phase == PHASE_CAMP:
            mask[ACT_CAMP_REST] = 1.0
            if self.gold >= 50 and self.can_spend_pt(2, 20.0):
                mask[ACT_CAMP_TRAIN] = 1.0
            mask[ACT_CAMP_LEAVE] = 1.0
            if self.camp_has_epiphany and self.can_spend_pt(0, 20.0):
                mask[ACT_CAMP_EPIPHANY] = 1.0
            if self.gold >= 80:
                mask[ACT_CAMP_MEDITATE] = 1.0
        elif self.phase == PHASE_EVENT:
            mask[ACT_EVENT_SAFE] = 1.0
            mask[ACT_EVENT_RISKY] = 1.0
            mask[ACT_EVENT_SKIP] = 1.0
        elif self.phase == PHASE_CARD_HERO:
            mask[ACT_CAMP_LEAVE] = 1.0  # Skip (F1)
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
        return mask

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        # [0..11] Global run & economy features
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

        # [12..16] Phase one-hot (or obs[58]=1.0 when PHASE_CARD_HERO)
        if self.phase < 5:
            obs[12 + self.phase] = 1.0
        else:
            obs[58] = 1.0

        # [17..28] 3 heroes x 3 gear slots + empty slot ratio per hero
        idx = 17
        for h in range(3):
            for s in range(3):
                obs[idx] = self.gear[h][s] / 4.0
                idx += 1
        for h in range(3):
            obs[idx] = sum(1 for s in range(3) if self.gear[h][s] == 0) / 3.0
            idx += 1

        # [29..46] 3-lane minimap lookahead (next 3 layers: current node type one-hot + upcoming shop/elite density)
        idx = 29
        if self.layer < self.TOTAL_LAYERS:
            for lane in range(3):
                nt = self.map_nodes[self.layer][lane]
                obs[idx + nt] = 1.0
                idx += NUM_NODE_TYPES
        else:
            idx += 3 * NUM_NODE_TYPES

        # [47..63] Candidate entity features (Shop / Equip / Event)
        obs[47] = min(1.5, self.remove_cost / 200.0)
        obs[48] = 1.0 if self.shop_can_remove else 0.0
        obs[49] = 1.0 if (self.shop_has_epiphany if self.phase == PHASE_SHOP else self.camp_has_epiphany) else 0.0
        obs[50] = 1.0 if self.event_has_convert_remove else 0.0

        # Shop item 0 & 1 entity features (price, tier, best_marginal_gain)
        for i in range(2):
            it = self.shop_items[i]
            base = 51 + i * 4
            if it is not None:
                obs[base] = min(1.5, it.price / 250.0)
                obs[base + 1] = it.tier / 4.0
                obs[base + 2] = max(-0.5, min(1.5, max(self.gear_marginal_gain(it, h) for h in range(3)) / 40.0))
                obs[base + 3] = 1.0 if self.gold >= it.price else 0.0

        # Pending gear assignment OR Card-Hero (Remove/Copy/Epiphany) features [59..63]
        if self.phase == PHASE_CARD_HERO:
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

    # ------------------------------------------------------------------
    # Step Dynamics
    # ------------------------------------------------------------------
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        if self.done:
            return self._get_obs(), 0.0, True, {"won": self.won}

        mask = self.get_action_mask()
        if action < 0 or action >= NUM_ACTIONS or mask[action] < 0.5:
            # Fallback to first legal action with tiny penalty
            legal = np.flatnonzero(mask > 0.5)
            action = int(legal[0]) if len(legal) > 0 else ACT_MAP_TOP
            return self._step_legal(action, penalty=-0.05)

        return self._step_legal(action, penalty=0.0)

    def _step_legal(self, action: int, penalty: float = 0.0) -> Tuple[np.ndarray, float, bool, Dict]:
        reward = penalty
        info: Dict = {}

        if self.phase == PHASE_MAP:
            lane = action - ACT_MAP_TOP
            node = self.map_nodes[self.layer][lane]
            reward += self._enter_node(node)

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
            hero = action - ACT_EQUIP_HERO_0
            item = self.pending_gear
            assert item is not None
            gain = self.gear_marginal_gain(item, hero)
            was_empty = self.gear[hero][item.slot] == 0
            self.gear[hero][item.slot] = item.tier
            self.gear_rec_match[hero][item.slot] = 1 if (item.rec_hero == hero or item.rec_hero == -1) else 0
            self.save_pt += 4.0 * item.tier
            self.pending_gear = None
            reward += max(-0.20, min(0.35, gain / 120.0)) + (0.06 if was_empty else 0.0)
            if self.return_phase_after_equip == PHASE_SHOP:
                self.phase = PHASE_SHOP
            else:
                self.phase = PHASE_MAP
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
                    # Thinning Main DPS (0) basic cards yields highest deck consistency boost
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
                # Free glowing golden Epiphany bubble above chibi hero: does NOT consume camp rest!
                self.camp_has_epiphany = False
                self.core_epiphanies += 1
                self.god_epiphanies += 1
                self.hero_pts[0] += 20.0
                self.save_pt = max(self.hero_pts)
                reward += 0.32
                # Stay in PHASE_CAMP so hero can still rest/meditate/leave
                return self._get_obs(), float(reward), self.done, info
            elif action == ACT_CAMP_REST:
                healed = min(1.0 - self.hp, 0.35)
                self.hp = min(1.0, self.hp + 0.35)
                self.stress = max(0.0, self.stress - 0.30)
                reward += 0.12 * healed
            elif action == ACT_CAMP_MEDITATE:
                # 80g Meditate (冥想): heavy stress relief + mild heal + small epiphany polish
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
                # 50g camp training: risk of neutral card bloat vs small epiphany chance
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
            if action == ACT_EVENT_SAFE:
                if self.event_has_convert_remove and self.basic_cards > 2:
                    # Clean removal event or Treasure Vault (multi-chest gold + thin deck)
                    self.basic_cards -= 1
                    self.cards_removed += 1
                    self.save_pt += 6.0
                    self.gold += 45
                    reward += 0.26
                else:
                    # Skip card-convert bloat (F1) / take safe gold+heal
                    self.hp = min(1.0, self.hp + 0.14)
                    self.gold += 55
                    reward += 0.09
                self.phase = PHASE_MAP
                self._advance_layer()
            elif action == ACT_EVENT_RISKY:
                self.hp -= 0.15 * self.difficulty
                self.stress = min(1.0, self.stress + 0.16)
                if self.hp <= 0.0:
                    self.done = True
                    self.won = False
                    reward -= 3.0
                else:
                    # Treasure Vault / High-reward epiphany + gear + gold
                    self.gold += 60
                    if self.rng.random() < 0.55:
                        self.core_epiphanies += 1
                        self.save_pt += 14.0
                        reward += 0.24
                        self.phase = PHASE_MAP
                        self._advance_layer()
                    else:
                        self.pending_gear = self._roll_gear(min_tier=2, max_tier=4, for_shop=False)
                        self.return_phase_after_equip = PHASE_MAP
                        self.phase = PHASE_EQUIP
                        reward += 0.12
            else:
                self.phase = PHASE_MAP
                self._advance_layer()

        if self.done:
            info["won"] = self.won
            info["save_score"] = self.graduation_save_score()
            info["cards_removed"] = self.cards_removed
            info["layer"] = self.layer

        return self._get_obs(), float(reward), self.done, info

    def _enter_node(self, node: int) -> float:
        if node == NODE_SHOP:
            self.shops_visited += 1
            self.shop_can_remove = True
            self.shop_has_epiphany = (self.rng.random() < 0.65)
            self.shop_epiphany_cost = 60
            self.shop_items = [
                self._roll_gear(min_tier=1, max_tier=4, for_shop=True),
                self._roll_gear(min_tier=2, max_tier=4, for_shop=True),
            ]
            self.shop_bought_count = 0
            self.phase = PHASE_SHOP
            return 0.0

        if node == NODE_CAMP:
            # Real Galaxy Disaster campfires frequently spawn a free golden Epiphany bubble (~55%)
            self.camp_has_epiphany = (self.rng.random() < 0.55)
            self.phase = PHASE_CAMP
            return 0.0

        if node == NODE_EVENT:
            self.event_has_convert_remove = (self.rng.random() < 0.40)
            self.phase = PHASE_EVENT
            return 0.0

        # Combat / Elite / Boss resolution based on team_power vs enemy threat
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
                self.done = True
                self.won = False
                return -3.0
            self.combats_cleared += 1
            # Calibrated to real LV.110+ Galaxy Disaster gold economy (~430g Act 1, ~950g Act 2)
            self.gold += int(68 + 28 * progress)
            # Small chance of combat epiphany (boosted in Dream Mode)
            epi_prob = 0.24 if self.stress >= 0.35 else 0.16
            if self.rng.random() < epi_prob:
                self.core_epiphanies += 1
                self.save_pt += 12.0
            self._advance_layer()
            return 0.08

        if node == NODE_ELITE:
            threat = (95.0 + 225.0 * progress) * self.difficulty
            dmg = max(0.07, 0.30 * (threat / max(25.0, pwr)) ** 1.40) * self.rng.uniform(0.85, 1.15)
            self.hp -= dmg
            self.stress = min(1.0, self.stress + 0.12)
            if self.hp <= 0.0:
                self.done = True
                self.won = False
                return -3.0
            self.elites_cleared += 1
            self.gold += int(115 + 35 * progress)
            self.pending_gear = self._roll_gear(min_tier=2, max_tier=4, for_shop=False)
            self.return_phase_after_equip = PHASE_MAP
            self.phase = PHASE_EQUIP
            return 0.20

        # BOSS (Layer 9 Mid-Boss or Layer 18 Final Boss)
        is_final = (self.layer >= self.TOTAL_LAYERS - 1)
        threat = (390.0 if is_final else 215.0) * self.difficulty
        dmg = max(0.10, (0.48 if is_final else 0.36) * (threat / max(25.0, pwr)) ** 1.45) * self.rng.uniform(0.88, 1.12)
        self.hp -= dmg
        self.stress = min(1.0, self.stress + 0.16)
        if self.hp <= 0.0:
            self.done = True
            self.won = False
            return -3.0

        if is_final:
            self.done = True
            self.won = True
            save_q = self.graduation_save_score()
            return 5.0 + 2.5 * save_q
        else:
            # Mid-Boss clear reward: gold + guaranteed high-tier gear + heal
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
            self.done = True
            self.won = True
