"""
AlphaChaos v1 Macro PPO Trainer & A/B Benchmark Script.

Usage:
    python -m lucid_chaos.rl.train_macro_ppo --steps 120000 --difficulty 1.15
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np
import torch

from .chaos_macro_env import (
    ACT_CAMP_LEAVE,
    ACT_CAMP_REST,
    ACT_CAMP_TRAIN,
    ACT_EQUIP_HERO_0,
    ACT_EVENT_RISKY,
    ACT_EVENT_SAFE,
    ACT_EVENT_SKIP,
    ACT_MAP_TOP,
    ACT_SHOP_BUY_0,
    ACT_SHOP_BUY_1,
    ACT_SHOP_EPIPHANY,
    ACT_SHOP_LEAVE,
    ACT_SHOP_REMOVE,
    ChaosMacroEnv,
    NODE_CAMP,
    NODE_COMBAT,
    NODE_ELITE,
    NODE_EVENT,
    NODE_SHOP,
    PHASE_CAMP,
    PHASE_EQUIP,
    PHASE_EVENT,
    PHASE_MAP,
    PHASE_SHOP,
)
from .ppo_agent import AlphaChaosNet, MaskedPPOTrainer, RolloutBuffer, save_checkpoint

DEFAULT_WEIGHT_PATH = Path(__file__).resolve().parent.parent / "data" / "rl_macro_v1.pt"


def heuristic_baseline_policy(env: ChaosMacroEnv, obs: np.ndarray, mask: np.ndarray) -> int:
    """Faithful baseline mirroring our current rule-based economy_planner + path_planner."""
    if env.phase == PHASE_MAP:
        weights = (
            {NODE_CAMP: 100, NODE_SHOP: 85, NODE_EVENT: 55, NODE_COMBAT: 25, NODE_ELITE: 10}
            if env.hp < 0.55
            else {NODE_SHOP: 95, NODE_ELITE: 85, NODE_EVENT: 70, NODE_COMBAT: 45, NODE_CAMP: 40}
        )
        row = env.map_nodes[env.layer]
        best_lane = max(range(3), key=lambda l: weights.get(row[l], 50))
        return ACT_MAP_TOP + best_lane

    if env.phase == PHASE_SHOP:
        if mask[ACT_SHOP_EPIPHANY] > 0.5:
            return ACT_SHOP_EPIPHANY
        if mask[ACT_SHOP_REMOVE] > 0.5 and env.cards_removed < 3:
            return ACT_SHOP_REMOVE
        # Economy reserve check (mirrors economy_planner.py)
        rem_shops = max(0, env.remaining_shops_estimate() - 1)
        reserve = min(rem_shops, max(0, 3 - env.cards_removed)) * 120
        best_act = ACT_SHOP_LEAVE
        best_u = 0.0
        for i, act in enumerate((ACT_SHOP_BUY_0, ACT_SHOP_BUY_1)):
            if mask[act] > 0.5 and env.shop_items[i] is not None:
                it = env.shop_items[i]
                u = it.build_score * (0.70 + 0.60 * (env.layer / 18.0))
                if (rem_shops == 0 and u >= 40.0) or (env.gold - it.price >= reserve and u >= 55.0):
                    if u > best_u:
                        best_u = u
                        best_act = act
        return best_act

    if env.phase == PHASE_EQUIP:
        # Mirrors our 2-tier empty-slot-first + recommended hero rule
        item = env.pending_gear
        assert item is not None
        empty_heroes = [h for h in range(3) if env.gear[h][item.slot] == 0]
        if empty_heroes:
            if item.rec_hero in empty_heroes:
                return ACT_EQUIP_HERO_0 + item.rec_hero
            return ACT_EQUIP_HERO_0 + empty_heroes[0]
        best_h = max(range(3), key=lambda h: env.gear_marginal_gain(item, h))
        return ACT_EQUIP_HERO_0 + best_h

    if env.phase == PHASE_CAMP:
        return ACT_CAMP_REST if env.hp < 0.85 or env.stress > 0.30 else ACT_CAMP_LEAVE

    if env.phase == PHASE_EVENT:
        if env.event_has_convert_remove and env.basic_cards > 2:
            return ACT_EVENT_SAFE
        return ACT_EVENT_RISKY if env.hp > 0.55 else ACT_EVENT_SAFE

    return int(np.flatnonzero(mask > 0.5)[0])


def random_policy(env: ChaosMacroEnv, obs: np.ndarray, mask: np.ndarray) -> int:
    legal = np.flatnonzero(mask > 0.5)
    return int(np.random.choice(legal))


def evaluate_policy(
    policy_fn: Callable[[ChaosMacroEnv, np.ndarray, np.ndarray], int],
    n_episodes: int = 400,
    seed_offset: int = 10000,
    difficulty: float = 1.15,
) -> Dict[str, float]:
    wins = 0
    save_scores = []
    removes = []
    rewards = []
    env = ChaosMacroEnv(difficulty=difficulty)
    for ep in range(n_episodes):
        obs, mask = env.reset(seed=seed_offset + ep)
        ep_r = 0.0
        done = False
        while not done:
            act = policy_fn(env, obs, mask)
            obs, r, done, info = env.step(act)
            mask = env.get_action_mask()
            ep_r += r
        wins += 1 if env.won else 0
        save_scores.append(env.graduation_save_score())
        removes.append(env.cards_removed)
        rewards.append(ep_r)
    return {
        "win_rate": 100.0 * wins / max(1, n_episodes),
        "avg_save_score": 100.0 * float(np.mean(save_scores)),
        "avg_removes": float(np.mean(removes)),
        "avg_reward": float(np.mean(rewards)),
    }


def train(total_steps: int = 120000, difficulty: float = 1.15, save_path: Path = DEFAULT_WEIGHT_PATH) -> Dict:
    torch.manual_seed(42)
    np.random.seed(42)

    net = AlphaChaosNet(hidden=128)
    trainer = MaskedPPOTrainer(net, lr=3e-4, ent_coef=0.015, ppo_epochs=4, minibatch_size=256)

    rollout_len = 2048
    buf = RolloutBuffer(rollout_len)
    env = ChaosMacroEnv(seed=0, difficulty=difficulty)
    obs, mask = env.reset(seed=0)

    print(f"=== AlphaChaos v1 Macro PPO Training (steps={total_steps}, difficulty={difficulty}) ===")
    rand_eval = evaluate_policy(random_policy, n_episodes=300, difficulty=difficulty)
    heur_eval = evaluate_policy(heuristic_baseline_policy, n_episodes=300, difficulty=difficulty)
    print(f"[Baseline · Random   ] WinRate={rand_eval['win_rate']:5.1f}% | SaveScore={rand_eval['avg_save_score']:5.1f} | Removes={rand_eval['avg_removes']:.2f} | Reward={rand_eval['avg_reward']:+.2f}")
    print(f"[Baseline · Heuristic] WinRate={heur_eval['win_rate']:5.1f}% | SaveScore={heur_eval['avg_save_score']:5.1f} | Removes={heur_eval['avg_removes']:.2f} | Reward={heur_eval['avg_reward']:+.2f}")

    t0 = time.perf_counter()
    steps_done = 0
    best_score = -1e9
    ep_seed = 1

    while steps_done < total_steps:
        buf.reset()
        for _ in range(rollout_len):
            act, lp, val = net.act(obs, mask, deterministic=False)
            next_obs, r, done, _ = env.step(act)
            buf.add(obs, mask, act, lp, r, done, val)
            steps_done += 1
            if done:
                ep_seed += 1
                obs, mask = env.reset(seed=ep_seed)
            else:
                obs = next_obs
                mask = env.get_action_mask()

        _, _, last_val = net.act(obs, mask, deterministic=True)
        stats = trainer.update(buf, last_val)

        if steps_done % (rollout_len * 10) == 0 or steps_done >= total_steps:
            ppo_eval = evaluate_policy(
                lambda _e, o, m: net.act(o, m, deterministic=True)[0],
                n_episodes=300,
                difficulty=difficulty,
            )
            dt = time.perf_counter() - t0
            print(
                f"[PPO @ {steps_done:6d} steps | {dt:4.1f}s] "
                f"WinRate={ppo_eval['win_rate']:5.1f}% | SaveScore={ppo_eval['avg_save_score']:5.1f} | "
                f"Removes={ppo_eval['avg_removes']:.2f} | Reward={ppo_eval['avg_reward']:+.2f} | "
                f"ent={stats['entropy']:.3f}"
            )
            composite = ppo_eval["win_rate"] + 0.5 * ppo_eval["avg_save_score"]
            if composite > best_score:
                best_score = composite
                save_checkpoint(net, save_path, meta={
                    "steps": steps_done,
                    "difficulty": difficulty,
                    "eval": ppo_eval,
                    "heuristic_baseline": heur_eval,
                })

    # Benchmark CPU inference latency
    obs_b, mask_b = env.reset(seed=99999)
    t_inf0 = time.perf_counter()
    for _ in range(1000):
        net.act(obs_b, mask_b, deterministic=True)
    inf_ms = (time.perf_counter() - t_inf0)
    print(f"[Latency] 1,000 greedy CPU decisions = {inf_ms*1000:.1f} ms ({inf_ms:.3f} ms/decision)")
    print(f"[Saved] Best PPO checkpoint -> {save_path}")
    return {"random": rand_eval, "heuristic": heur_eval, "inference_ms": inf_ms}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--difficulty", type=float, default=1.15)
    args = parser.parse_args()
    train(total_steps=args.steps, difficulty=args.difficulty)
