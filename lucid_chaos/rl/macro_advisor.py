"""
Live <1ms RL Macro Advisor (AlphaChaos v1 Inference Bridge).

Loads `lucid_chaos/data/rl_macro_v1.pt` (if present) and provides fast greedy
policy + value recommendations for:
  1. Shop decisions (`advise_shop_purchase`: Buy vs Reserve-for-Remove vs Leave)
  2. Equipment assignment (`advise_equip_hero`: Hero 1/2/3 slot allocation)
  3. Map pathing (`advise_map_lane`: Top / Mid / Bottom branch choice)

Gracefully returns None if weights are missing or PyTorch is unavailable so
existing heuristic planners remain 100% safe as fallback.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .chaos_macro_env import (
    ACT_CAMP_EPIPHANY,
    ACT_CAMP_LEAVE,
    ACT_CAMP_MEDITATE,
    ACT_CAMP_REST,
    ACT_CAMP_TRAIN,
    ACT_EQUIP_HERO_0,
    ACT_MAP_TOP,
    ACT_SHOP_BUY_0,
    ACT_SHOP_EPIPHANY,
    ACT_SHOP_LEAVE,
    ACT_SHOP_REMOVE,
    NODE_BOSS,
    NODE_CAMP,
    NODE_COMBAT,
    NODE_ELITE,
    NODE_EVENT,
    NODE_SHOP,
    NUM_ACTIONS,
    NUM_NODE_TYPES,
    OBS_DIM,
    PHASE_CAMP,
    PHASE_EQUIP,
    PHASE_MAP,
    PHASE_SHOP,
)

logger = logging.getLogger("RLMacroAdvisor")

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_MODEL_PATH = next(
    (
        d / name
        for d in (_DATA_DIR, _WEIGHTS_DIR)
        for name in ("rl_macro_v3.npz", "rl_macro_v3.pt", "rl_macro_v2.pt", "rl_macro_v1.pt")
        if (d / name).exists()
    ),
    _WEIGHTS_DIR / "rl_macro_v3.npz",
)


class _NumpyAlphaChaosNet:
    """Zero-dependency pure-NumPy inference engine for AlphaChaosNet (<0.05ms CPU, works in PyInstaller .exe without torch)."""

    def __init__(self, weights: Dict[str, np.ndarray], obs_dim: int, num_actions: int):
        self.w = weights
        self.obs_dim = obs_dim
        self.num_actions = num_actions

    @staticmethod
    def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        return x @ w.T + b

    @staticmethod
    def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + eps) * w + b

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def predict_probs(self, obs: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, float]:
        w = self.w
        h = self._linear(obs, w["encoder__0__weight"], w["encoder__0__bias"])
        h = self._silu(self._layernorm(h, w["encoder__1__weight"], w["encoder__1__bias"]))
        h = self._linear(h, w["encoder__3__weight"], w["encoder__3__bias"])
        h = self._silu(self._layernorm(h, w["encoder__4__weight"], w["encoder__4__bias"]))

        r = self._linear(h, w["res_block__0__weight"], w["res_block__0__bias"])
        r = self._silu(self._layernorm(r, w["res_block__1__weight"], w["res_block__1__bias"]))
        r = self._linear(r, w["res_block__3__weight"], w["res_block__3__bias"])
        r = self._layernorm(r, w["res_block__4__weight"], w["res_block__4__bias"])
        h = self._silu(h + r)

        logits = self._linear(h, w["policy_head__weight"], w["policy_head__bias"])
        val = float(self._linear(h, w["value_head__weight"], w["value_head__bias"])[0])
        logits = np.where(mask >= 0.5, logits, -1e9)
        logits = logits - logits.max()
        ex = np.exp(np.clip(logits, -50.0, 0.0)) * (mask >= 0.5)
        probs = ex / max(1e-12, float(ex.sum()))
        return probs.astype(np.float32), val


class RLMacroAdvisor:
    """Lazy-loading <0.1ms CPU inference wrapper around AlphaChaosNet (pure-NumPy .npz or PyTorch .pt)."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self._net = None
        self._meta: Dict = {}
        self._load_attempted = False

    def is_ready(self) -> bool:
        if not self._load_attempted:
            self._load_attempted = True
            if self.model_path.exists():
                try:
                    if self.model_path.suffix.lower() == ".npz":
                        import json
                        npz = np.load(str(self.model_path), allow_pickle=False)
                        info = json.loads(str(npz["__meta_json__"].item()))
                        weights = {k: npz[k] for k in npz.files if k != "__meta_json__"}
                        self._net = _NumpyAlphaChaosNet(
                            weights=weights,
                            obs_dim=int(info.get("obs_dim", OBS_DIM)),
                            num_actions=int(info.get("num_actions", NUM_ACTIONS)),
                        )
                        self._meta = info.get("meta", {})
                    else:
                        from .ppo_agent import load_checkpoint
                        self._net, self._meta = load_checkpoint(self.model_path)
                    logger.info(
                        f"【AlphaChaos RL】已加载宏决策 PPO 模型 ({self.model_path.name}, "
                        f"steps={self._meta.get('steps', '?')})"
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning(f"【AlphaChaos RL】模型加载失败，自动回退启发式规则: {e}")
                    self._net = None
        return self._net is not None

    def advise_shop_purchase(
        self,
        nodes_cleared: int,
        expected_total_nodes: int,
        remaining_shops: int,
        cur_gold: Optional[int],
        cards_removed: int,
        item_price: int,
        item_build_score: float,
        can_remove_now: bool = True,
        hp_ratio: float = 0.85,
    ) -> Optional[Tuple[bool, float, str]]:
        """
        Ask the trained PPO policy whether buying this shop equipment beats
        holding gold for card removal / leaving.
        Returns `(should_buy, buy_prob_pct, reason)` or None if RL model unavailable.
        """
        if not self.is_ready() or cur_gold is None or cur_gold < item_price:
            return None

        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = min(1.0, nodes_cleared / float(max(1, expected_total_nodes)))
        obs[1] = min(1.5, remaining_shops / 4.0)
        obs[2] = min(2.0, cur_gold / 300.0)
        obs[3] = max(0.0, min(1.0, hp_ratio))
        obs[4] = 0.25
        obs[5] = max(2, 9 - cards_removed) / 9.0
        obs[8] = min(1.5, cards_removed / 4.0)
        obs[10] = 0.65 + 0.55 * obs[0]
        obs[11] = 0.70 + 0.10 * cards_removed
        obs[12 + PHASE_SHOP] = 1.0

        est_remove_cost = 80 + 35 * cards_removed
        obs[47] = min(1.5, est_remove_cost / 200.0)
        obs[48] = 1.0 if can_remove_now else 0.0

        # Map item_build_score (0..100) to tier (1..4) and marginal gain
        est_tier = 4 if item_build_score >= 85 else (3 if item_build_score >= 70 else (2 if item_build_score >= 50 else 1))
        obs[51] = min(1.5, item_price / 250.0)
        obs[52] = est_tier / 4.0
        obs[53] = max(0.0, min(1.5, item_build_score / 85.0))
        obs[54] = 1.0

        mask = np.zeros(self._net.num_actions, dtype=np.float32)
        mask[ACT_SHOP_LEAVE] = 1.0
        mask[ACT_SHOP_BUY_0] = 1.0
        if can_remove_now and cur_gold >= est_remove_cost and cards_removed < 5:
            mask[ACT_SHOP_REMOVE] = 1.0

        probs, val = self._net.predict_probs(obs, mask)
        p_buy = float(probs[ACT_SHOP_BUY_0])
        p_rem = float(probs[ACT_SHOP_REMOVE])
        p_leave = float(probs[ACT_SHOP_LEAVE])
        should_buy = p_buy >= max(p_leave, p_rem) and p_buy >= 0.40
        reason = (
            f"AlphaChaos PPO (买={p_buy*100:.0f}% vs 删={p_rem*100:.0f}% vs 留={p_leave*100:.0f}%, V={val:.2f})"
        )
        return should_buy, round(p_buy * 100.0, 1), reason

    def advise_equip_hero(
        self,
        gear_tiers: List[List[int]],
        item_slot: int,
        item_tier: int,
        rec_hero: int = -1,
        progress_ratio: float = 0.5,
    ) -> Optional[Tuple[int, float, str]]:
        """Recommend hero index (0/1/2) for an acquired equipment piece."""
        if not self.is_ready():
            return None

        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = max(0.0, min(1.0, progress_ratio))
        obs[3] = 0.85
        obs[12 + PHASE_EQUIP] = 1.0
        idx = 17
        for h in range(3):
            for s in range(3):
                obs[idx] = gear_tiers[h][s] / 4.0
                idx += 1
        for h in range(3):
            obs[idx] = sum(1 for s in range(3) if gear_tiers[h][s] == 0) / 3.0
            idx += 1

        obs[59] = item_tier / 4.0
        obs[60] = item_slot / 2.0
        for h in range(3):
            old_t = gear_tiers[h][item_slot]
            empty_bonus = 0.35 if old_t == 0 else 0.0
            rec_bonus = 0.25 if (rec_hero == h) else 0.0
            delta = (item_tier - old_t) / 4.0 + empty_bonus + rec_bonus
            obs[61 + h] = max(-0.5, min(1.5, delta))

        mask = np.zeros(self._net.num_actions, dtype=np.float32)
        mask[ACT_EQUIP_HERO_0:ACT_EQUIP_HERO_0 + 3] = 1.0
        probs, val = self._net.predict_probs(obs, mask)
        hero_probs = probs[ACT_EQUIP_HERO_0:ACT_EQUIP_HERO_0 + 3]
        best_h = int(np.argmax(hero_probs))
        return best_h, float(hero_probs[best_h] * 100.0), (
            f"AlphaChaos PPO 装备分配 -> {best_h+1}号位 ({hero_probs[best_h]*100:.0f}%, V={val:.2f})"
        )

    def advise_map_lane(
        self,
        lane_nodes: Dict[int, str],
        hp_ratio: Optional[float] = None,
        progress_ratio: float = 0.45,
        remaining_shops: int = 2,
    ) -> Optional[Tuple[int, Dict[int, float], float, str]]:
        """Recommend reachable roguelike map lane (row 0/1/2) using trained PPO policy."""
        if not self.is_ready() or not lane_nodes:
            return None

        node_map = {
            "BATTLE": NODE_COMBAT, "COMBAT": NODE_COMBAT, "SWORD": NODE_COMBAT,
            "ELITE": NODE_ELITE, "BOSS": NODE_BOSS,
            "UNKNOWN": NODE_EVENT, "EVENT": NODE_EVENT, "QUESTION": NODE_EVENT,
            "SHOP": NODE_SHOP, "CAMP": NODE_CAMP, "FIRE": NODE_CAMP, "REST": NODE_CAMP,
        }

        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = max(0.0, min(1.0, progress_ratio))
        obs[1] = min(1.5, remaining_shops / 4.0)
        obs[2] = 0.55
        obs[3] = max(0.05, min(1.0, hp_ratio if hp_ratio is not None else 0.85))
        obs[4] = 0.25
        obs[5] = 0.70
        obs[10] = 0.65 + 0.55 * obs[0]
        obs[11] = 0.85
        obs[12 + PHASE_MAP] = 1.0

        mask = np.zeros(self._net.num_actions, dtype=np.float32)
        for lane in (0, 1, 2):
            if lane in lane_nodes:
                nt = node_map.get(str(lane_nodes[lane]).upper(), NODE_COMBAT)
                obs[29 + lane * NUM_NODE_TYPES + nt] = 1.0
                mask[ACT_MAP_TOP + lane] = 1.0

        if mask.sum() < 0.5:
            return None

        probs, val = self._net.predict_probs(obs, mask)
        lane_probs = {lane: float(probs[ACT_MAP_TOP + lane]) for lane in lane_nodes if lane in (0, 1, 2)}
        best_row = max(lane_probs.keys(), key=lambda r: lane_probs[r])
        prob_str = ", ".join(f"路{r+1}={p*100:.0f}%" for r, p in sorted(lane_probs.items()))
        reason = f"AlphaChaos PPO 选路 ({prob_str}, V={val:.2f})"
        return best_row, lane_probs, val, reason

    def advise_camp_action(
        self,
        hp_ratio: Optional[float] = None,
        cur_gold: Optional[int] = None,
        has_epiphany_bubble: bool = False,
        progress_ratio: float = 0.45,
        stress_ratio: float = 0.30,
    ) -> Optional[Tuple[str, float, str]]:
        """Recommend campfire action ('epiphany' / 'rest' / 'meditate' / 'leave') using AlphaChaos v2 PPO."""
        if not self.is_ready():
            return None

        n_act = int(self._net.num_actions)
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = max(0.0, min(1.0, progress_ratio))
        obs[2] = min(2.0, (cur_gold if cur_gold is not None else 120) / 300.0)
        obs[3] = max(0.05, min(1.0, hp_ratio if hp_ratio is not None else 0.85))
        obs[4] = max(0.0, min(1.0, stress_ratio))
        obs[12 + PHASE_CAMP] = 1.0
        obs[49] = 1.0 if has_epiphany_bubble else 0.0

        mask = np.zeros(n_act, dtype=np.float32)
        mask[ACT_CAMP_REST] = 1.0
        mask[ACT_CAMP_LEAVE] = 1.0
        if has_epiphany_bubble and n_act > ACT_CAMP_EPIPHANY:
            mask[ACT_CAMP_EPIPHANY] = 1.0
        if (cur_gold is None or cur_gold >= 80) and n_act > ACT_CAMP_MEDITATE:
            mask[ACT_CAMP_MEDITATE] = 1.0

        probs, val = self._net.predict_probs(obs, mask)
        cand_map = {
            "rest": float(probs[ACT_CAMP_REST]),
            "leave": float(probs[ACT_CAMP_LEAVE]),
        }
        if has_epiphany_bubble and n_act > ACT_CAMP_EPIPHANY:
            cand_map["epiphany"] = float(probs[ACT_CAMP_EPIPHANY])
        if (cur_gold is None or cur_gold >= 80) and n_act > ACT_CAMP_MEDITATE:
            cand_map["meditate"] = float(probs[ACT_CAMP_MEDITATE])

        best_act = max(cand_map.keys(), key=lambda k: cand_map[k])
        summary = ", ".join(f"{k}={v*100:.0f}%" for k, v in cand_map.items())
        return best_act, round(cand_map[best_act] * 100.0, 1), f"AlphaChaos PPO 营地 ({summary}, V={val:.2f})"


RL_MACRO_ADVISOR = RLMacroAdvisor()
