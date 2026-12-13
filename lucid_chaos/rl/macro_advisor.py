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
    CARD_OP_COPY,
    CARD_OP_EPIPHANY,
    CARD_OP_REMOVE,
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
    PHASE_CARD_HERO,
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
        for name in (
            # A/B 实测(400局/档): v4=76.0% > v3=75.5% > v2=73.2% > v5=39.2% > 启发式=17.8%
            # v5 的 meta(saved_eval_win=92.8) 与实测严重不符, 疑为训练中断坏档, 降优先级
            "rl_macro_v4.npz", "rl_macro_v4.pt",
            "rl_macro_v5.npz", "rl_macro_v5.pt",
            "rl_macro_v3.npz", "rl_macro_v3.pt",
            "rl_macro_v2.pt", "rl_macro_v1.pt",
        )
        if (d / name).exists()
    ),
    _WEIGHTS_DIR / "rl_macro_v4.pt",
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

        from .run_state import LIVE_RUN_STATE
        LIVE_RUN_STATE.sync_vitals(
            gold=cur_gold,
            hp=hp_ratio,
            layer=int(round(min(1.0, nodes_cleared / float(max(1, expected_total_nodes))) * LIVE_RUN_STATE.total_layers)),
        )
        obs = LIVE_RUN_STATE.base_obs(PHASE_SHOP, remaining_shops=remaining_shops)
        obs[0] = min(1.0, nodes_cleared / float(max(1, expected_total_nodes)))
        obs[5] = max(2, 9 - cards_removed) / 9.0
        obs[8] = min(1.5, cards_removed / 4.0)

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

        from .run_state import LIVE_RUN_STATE
        LIVE_RUN_STATE.sync_gear_matrix(gear_tiers)
        LIVE_RUN_STATE.sync_vitals(layer=int(round(max(0.0, min(1.0, progress_ratio)) * LIVE_RUN_STATE.total_layers)))
        obs = LIVE_RUN_STATE.base_obs(PHASE_EQUIP)
        obs[0] = max(0.0, min(1.0, progress_ratio))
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

        from .run_state import LIVE_RUN_STATE
        LIVE_RUN_STATE.sync_vitals(
            hp=hp_ratio,
            layer=int(round(max(0.0, min(1.0, progress_ratio)) * LIVE_RUN_STATE.total_layers)),
        )
        obs = LIVE_RUN_STATE.base_obs(PHASE_MAP, remaining_shops=remaining_shops)
        obs[0] = max(0.0, min(1.0, progress_ratio))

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

        from .run_state import LIVE_RUN_STATE
        LIVE_RUN_STATE.sync_vitals(
            gold=cur_gold,
            hp=hp_ratio,
            layer=int(round(max(0.0, min(1.0, progress_ratio)) * LIVE_RUN_STATE.total_layers)),
        )
        n_act = int(self._net.num_actions)
        obs = LIVE_RUN_STATE.base_obs(PHASE_CAMP)
        obs[0] = max(0.0, min(1.0, progress_ratio))
        obs[4] = max(0.0, min(1.0, stress_ratio))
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

    def advise_card_hero(
        self,
        op_type: str,
        legal_heroes: List[int],
        hero_pts: List[int],
        pt_cap: int = 140,
        progress_ratio: float = 0.5,
        cards_removed: int = 0,
        cards_copied: int = 0,
    ) -> Optional[Tuple[Optional[int], float, str]]:
        """
        FSM-constrained RL optimization for card-hero selection ('remove' / 'copy' / 'epiphany').
        `legal_heroes` contains 0-based hero indices (0/1/2) allowed by the FSM memory-cap mask.
        Returns `(chosen_hero_0_based_or_None_for_skip, prob_pct, reason)`.
        """
        if not self.is_ready():
            return None

        from .run_state import LIVE_RUN_STATE
        LIVE_RUN_STATE.sync_vitals(
            hero_pts=hero_pts,
            pt_cap=pt_cap,
            layer=int(round(max(0.0, min(1.0, progress_ratio)) * LIVE_RUN_STATE.total_layers)),
        )
        op_code = {"remove": CARD_OP_REMOVE, "copy": CARD_OP_COPY, "epiphany": CARD_OP_EPIPHANY}.get(op_type, CARD_OP_REMOVE)
        n_act = int(self._net.num_actions)
        obs = LIVE_RUN_STATE.base_obs(PHASE_CARD_HERO)
        obs[0] = max(0.0, min(1.0, progress_ratio))
        obs[8] = min(1.5, cards_removed / 4.0)
        obs[59] = op_code / 2.0
        for h in range(3):
            obs[60 + h] = min(1.5, (hero_pts[h] if h < len(hero_pts) else 0) / float(max(1, pt_cap)))
        obs[63] = min(1.5, (cards_copied if op_code == CARD_OP_COPY else max(0, 3 - cards_removed)) / 3.0)

        mask = np.zeros(n_act, dtype=np.float32)
        mask[ACT_CAMP_LEAVE] = 1.0  # Skip (F1)
        for h in legal_heroes:
            if 0 <= h <= 2:
                mask[ACT_EQUIP_HERO_0 + h] = 1.0

        probs, val = self._net.predict_probs(obs, mask)
        cands: Dict[Optional[int], float] = {None: float(probs[ACT_CAMP_LEAVE])}
        for h in legal_heroes:
            if 0 <= h <= 2:
                cands[h] = float(probs[ACT_EQUIP_HERO_0 + h])

        best = max(cands.keys(), key=lambda k: cands[k])
        lbl = "跳过(F1)" if best is None else f"{best + 1}号位"
        desc = ", ".join(("跳=" if k is None else f"{k + 1}号=") + f"{v*100:.0f}%" for k, v in cands.items())
        return best, round(cands[best] * 100.0, 1), f"AlphaChaos PPO [{op_type}] -> {lbl} ({desc}, V={val:.2f})"

    def advise_card_3choose(
        self,
        cards: List[Tuple[bool, float, bool]],
        can_skip: bool = True,
        progress_ratio: float = 0.5,
    ) -> Optional[Tuple[Optional[int], float, str]]:
        """
        PPO decision for 3-choice Epiphany / Card Reward screens.
        `cards`: list of `(is_god_flash, build_score, is_neutral_bloat)` for columns 0..2.
        Returns `(chosen_col_0_to_2_or_None_for_F1_skip, prob_pct, reason)`.
        """
        if not self.is_ready() or not cards:
            return None
        from .run_state import ACT_CARD_0, ACT_SKIP, LIVE_RUN_STATE, PHASE_CARD_3CHOOSE
        LIVE_RUN_STATE.layer = int(round(progress_ratio * LIVE_RUN_STATE.total_layers))
        obs = LIVE_RUN_STATE.base_obs(PHASE_CARD_3CHOOSE)
        mask = LIVE_RUN_STATE.encode_card_3choose(obs, cards, can_skip=can_skip)
        probs, val = self._net.predict_probs(obs, mask[: self._net.num_actions])
        cands: Dict[Optional[int], float] = {}
        for i in range(min(3, len(cards))):
            cands[i] = float(probs[ACT_CARD_0 + i])
        if can_skip and self._net.num_actions > ACT_SKIP:
            cands[None] = float(probs[ACT_SKIP])
        best = max(cands.keys(), key=lambda k: cands[k])
        lbl = "跳过(F1)" if best is None else f"第{best + 1}张卡"
        desc = ", ".join(("跳=" if k is None else f"卡{k + 1}=") + f"{v*100:.0f}%" for k, v in cands.items())
        return best, round(cands[best] * 100.0, 1), f"AlphaChaos PPO 选牌 -> {lbl} ({desc}, V={val:.2f})"

    def advise_event_option(
        self,
        options: List[Tuple[bool, float, bool]],
        hp_ratio: Optional[float] = None,
        progress_ratio: float = 0.5,
    ) -> Optional[Tuple[int, float, str]]:
        """
        PPO decision for Opening Destiny & Mystery Event multi-option screens.
        `options`: list of `(is_remove_opt, reward_score, is_risky)` for options 0..2.
        Returns `(chosen_idx_0_to_2, prob_pct, reason)`.
        """
        if not self.is_ready() or not options:
            return None
        from .run_state import ACT_EVENT_OPT_0, LIVE_RUN_STATE, PHASE_EVENT
        LIVE_RUN_STATE.layer = int(round(progress_ratio * LIVE_RUN_STATE.total_layers))
        if hp_ratio is not None:
            LIVE_RUN_STATE.hp = max(0.05, min(1.0, hp_ratio))
        obs = LIVE_RUN_STATE.base_obs(PHASE_EVENT)
        mask = LIVE_RUN_STATE.encode_event_options(obs, options)
        probs, val = self._net.predict_probs(obs, mask[: self._net.num_actions])
        cands = {i: float(probs[ACT_EVENT_OPT_0 + i]) for i in range(min(3, len(options)))}
        best = max(cands.keys(), key=lambda k: cands[k])
        desc = ", ".join(f"项{k + 1}={v*100:.0f}%" for k, v in cands.items())
        return best, round(cands[best] * 100.0, 1), f"AlphaChaos PPO 事件/命运 -> 选项{best + 1} ({desc}, V={val:.2f})"


RL_MACRO_ADVISOR = RLMacroAdvisor()
