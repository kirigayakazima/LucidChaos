"""A/B benchmark: AlphaChaos RL checkpoints vs rule-based heuristic baseline (CPU only)."""
from pathlib import Path

import numpy as np

from lucid_chaos.rl.chaos_macro_env import ChaosMacroEnv
from lucid_chaos.rl.ppo_agent import load_checkpoint
from lucid_chaos.rl.train_macro_ppo import evaluate_policy, heuristic_baseline_policy

DATA = Path("lucid_chaos/data")
CKPTS = [DATA / f"rl_macro_v{i}.pt" for i in range(1, 6)]
EPISODES = 400
DIFF = 1.15

heur = evaluate_policy(heuristic_baseline_policy, n_episodes=EPISODES, difficulty=DIFF)
print(f"[Baseline · Heuristic] WinRate={heur['win_rate']:5.1f}% | SaveScore={heur['avg_save_score']:5.1f} | Removes={heur['avg_removes']:.2f} | Reward={heur['avg_reward']:+.2f}")

import lucid_chaos.rl.chaos_macro_env as _env_mod

for p in CKPTS:
    if not p.exists():
        continue
    net, meta = load_checkpoint(p)
    if net.num_actions != _env_mod.NUM_ACTIONS:
        print(f"--- {p.name} | SKIP: ckpt actions={net.num_actions} != env actions={_env_mod.NUM_ACTIONS} (env evolved)")
        continue
    eval_meta = meta.get("eval", {})
    print(f"--- {p.name} | ckpt_meta: steps={meta.get('steps')} difficulty={meta.get('difficulty')} "
          f"saved_eval_win={eval_meta.get('win_rate')}")
    res = evaluate_policy(
        lambda _e, o, m: net.act(o, m, deterministic=True)[0],
        n_episodes=EPISODES,
        difficulty=DIFF,
    )
    print(f"  [Re-eval @diff={DIFF}] WinRate={res['win_rate']:5.1f}% | SaveScore={res['avg_save_score']:5.1f} | "
          f"Removes={res['avg_removes']:.2f} | Reward={res['avg_reward']:+.2f}")