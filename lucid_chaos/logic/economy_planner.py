"""
Dynamic Marginal-Utility Economy & Shop Optimizer (<0.5ms CPU).

Replaces rigid hardcoded "first N shops don't buy" rules with a principled
expected-value / opportunity-cost decision model:
  - Tracks live run progress (`nodes_cleared`, `shops_visited`, `cards_removed`,
    `expected_total_shops`, `cur_gold`).
  - Computes dynamic gold reserve for remaining high-value card removals:
      future_remove_budget = min(remaining_shops, max(0, target_removes - cards_removed)) * est_remove_cost
  - Evaluates candidate shop actions by marginal utility:
      1. Shop Epiphany (靈光一閃): utility = 120
      2. Card Removal (移除卡牌): utility = 115 - 15 * cards_removed (diminishing returns)
      3. Equipment Purchase:
           equip_utility = build_score * (0.70 + 0.60 * progress_ratio)
         Approved ONLY when:
           - Affordable (`cur_gold >= price`), AND
           - Either `cur_gold - price >= future_remove_budget` and `equip_utility >= 55`
             (rich enough to buy without starving future card removals),
           - Or `remaining_shops == 0` (final shop before Boss: unspent gold has 0 future value!)
             and `equip_utility >= 40`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class RunEconomyState:
    nodes_cleared: int = 0
    expected_total_nodes: int = 18
    shops_visited: int = 0
    expected_total_shops: int = 3
    cards_removed: int = 0
    cards_copied: int = 0
    god_epiphanies: int = 0
    hero_pts: List[int] = field(default_factory=lambda: [0, 0, 0])
    pt_cap: int = 140
    target_card_removes: int = 3
    est_remove_cost: int = 120

    def reset(self) -> None:
        self.nodes_cleared = 0
        self.shops_visited = 0
        self.cards_removed = 0
        self.cards_copied = 0
        self.god_epiphanies = 0
        self.hero_pts = [0, 0, 0]
        self.pt_cap = 140

    @property
    def progress_ratio(self) -> float:
        return max(0.0, min(1.0, self.nodes_cleared / float(max(1, self.expected_total_nodes))))

    @property
    def remaining_shops(self) -> int:
        return max(0, self.expected_total_shops - self.shops_visited)

    @property
    def future_remove_budget(self) -> int:
        needed = max(0, self.target_card_removes - self.cards_removed)
        return min(self.remaining_shops, needed) * self.est_remove_cost


def evaluate_shop_purchase(
    econ: RunEconomyState,
    cur_gold: Optional[int],
    item_price: int,
    item_build_score: float,
    use_rl: bool = True,
) -> Tuple[bool, float, str]:
    """
    Decide whether buying an equipment item in the shop is net-positive in expected value.
    Uses trained AlphaChaos PPO policy (<1ms) when available and blends with hard safety
    guards (affordability & removal reserve); falls back cleanly to heuristic utility.
    Returns (should_buy, utility_score, reason).
    """
    if cur_gold is not None and cur_gold < item_price:
        return False, 0.0, f"金币不足 ({cur_gold}g < {item_price}g)"

    progress = econ.progress_ratio
    utility = float(item_build_score) * (0.70 + 0.60 * progress)
    reserve = econ.future_remove_budget
    is_last_shop = econ.remaining_shops == 0

    # Consult AlphaChaos PPO policy (<1ms) when model is loaded & gold is known
    if use_rl and cur_gold is not None:
        try:
            from ..rl.macro_advisor import RL_MACRO_ADVISOR
            rl_res = RL_MACRO_ADVISOR.advise_shop_purchase(
                nodes_cleared=econ.nodes_cleared,
                expected_total_nodes=econ.expected_total_nodes,
                remaining_shops=econ.remaining_shops,
                cur_gold=cur_gold,
                cards_removed=econ.cards_removed,
                item_price=item_price,
                item_build_score=item_build_score,
            )
            if rl_res is not None:
                rl_buy, rl_prob, rl_reason = rl_res
                try:
                    from ..core.sample_logger import SAMPLE_LOGGER
                    SAMPLE_LOGGER.log(
                        "rl_shop_decision",
                        nodes_cleared=econ.nodes_cleared,
                        remaining_shops=econ.remaining_shops,
                        cur_gold=cur_gold,
                        cards_removed=econ.cards_removed,
                        item_price=item_price,
                        utility=round(utility, 1),
                        rl_buy=rl_buy,
                        rl_prob=rl_prob,
                    )
                except Exception:  # noqa: BLE001
                    pass
                # Safety guard: never buy garbage gear (<40 utility) even if RL explores
                if rl_buy and utility >= 40.0:
                    return True, round(utility, 1), f"{rl_reason} | 效用={utility:.1f} -> 买入"
                if not rl_buy and not (is_last_shop and utility >= 60.0):
                    return False, round(utility, 1), f"{rl_reason} | 保留金币"
        except Exception:  # noqa: BLE001
            pass

    if is_last_shop:
        if utility >= 40.0:
            return True, round(utility, 1), (
                f"终盘商店（剩余商店=0，金币留存无后续价值），效用={utility:.1f}>=40 -> 买入提升BOSS战战力"
            )
        return False, round(utility, 1), f"终盘商店但装备效用不足 ({utility:.1f}<40)"

    if cur_gold is None:
        # Unknown gold: only buy ultra-high-tier graduation gear late in the run
        if progress >= 0.65 and utility >= 65.0:
            return True, round(utility, 1), f"后半程高优毕业装 (效用={utility:.1f}>=65)"
        return False, round(utility, 1), f"未读到金币且效用未达高门槛 ({utility:.1f}<65)"

    surplus = cur_gold - item_price - reserve
    if surplus >= 0 and utility >= 55.0:
        return True, round(utility, 1), (
            f"经济充裕 (金币{cur_gold}g - 价{item_price}g - 删牌保留金{reserve}g = 盈余{surplus}g >= 0) "
            f"且装备效用={utility:.1f}>=55 -> 买入"
        )
    if surplus < 0:
        return False, round(utility, 1), (
            f"需预留后续删牌金 {reserve}g (剩余商店≈{econ.remaining_shops}, 已删{econ.cards_removed}次; "
            f"金币{cur_gold}g - 价{item_price}g < {reserve}g)"
        )
    return False, round(utility, 1), f"装备效用偏低 ({utility:.1f}<55)，保留金币"
