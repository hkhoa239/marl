#!/usr/bin/env python
"""SALT under coupled dynamics (Experiment: research-gap Q4).

    python scripts/salt_coupled.py train --p 0.1 --seed 0          # SALT-Q trained on coupled experience
    python scripts/salt_coupled.py eval --workers 6                # evaluation grid

Evaluation grid: N in {7, 14, 21} x dynamics {decoupled, coupled} x noise individual
p in {0, 0.1, 0.25} x 50 eval seeds (distinct targets / starts), for:
  saltq_dec      official SALT-Q trained decoupled (pilot checkpoints, learned-cost OT)
  saltq_dec_dist same Q-policy, Manhattan-distance OT
  saltppo_dec    official SALT-PPO trained decoupled (pilot checkpoints)
  saltq_cpl      SALT-Q trained on coupled experience (this script, train)
  hung_pibt      Manhattan OT + PIBT multi-agent controller (coupling-aware reference)
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.baselines.salt_adapter.coupled import (GridConfig, NoiseConfig, evaluate_salt,  # noqa: E402
                                                rollout_hungarian_pibt, train_goal_q_multiagent_coupled)

CK = os.path.join(ROOT, "checkpoints", "salt_coupled")
OUT = os.path.join(ROOT, "results", "raw", "salt_coupled")
GRID = dict(h=11, w=30, horizon=100, goal_bonus=0.0, target_region="last_ten")


def train(p, seed, episodes):
    from salt.q_learning import QConfig
    os.makedirs(CK, exist_ok=True)
    path = os.path.join(CK, f"Q_coupled_individual_p{p}_s{seed}.npy")
    if os.path.exists(path):
        print("exists", path); return
    grid = GridConfig(rng_seed=seed, **GRID)
    qcfg = QConfig(eps_decay_episodes=max(1, episodes // 2))  # same schedule as official ensure_sep_q
    t0 = time.time()
    model, met = train_goal_q_multiagent_coupled(grid, NoiseConfig("individual", p, rng_seed=seed), 7, episodes, qcfg, seed)
    model.save(path)
    met["wall_s"] = time.time() - t0
    json.dump(met, open(path.replace(".npy", ".json"), "w"))
    print("saved", path, met)


def _find(pattern):
    g = sorted(glob.glob(pattern))
    return g[0] if g else None


def eval_job(job):
    import numpy as np
    method, p, seed, N, coupled = job
    grid = GridConfig(**GRID)
    noise = NoiseConfig("individual", p)
    rows = []
    if method == "hung_pibt":
        if not coupled:
            return []
        res = [rollout_hungarian_pibt(grid, noise, N, s) for s in range(50)]
    else:
        from salt.q_learning import GoalConditionedTabularQ
        if method in ("saltq_dec", "saltq_dec_dist"):
            f = _find(os.path.join(ROOT, f"results/raw/salt/pilot_salt/saltq__individual__p{p_str(p)}__s{seed}/*/individual/Q_sep_individual.npy"))
            if f is None:
                return []
            model, kind = GoalConditionedTabularQ.load(f), "q"
        elif method == "saltq_cpl":
            f = os.path.join(CK, f"Q_coupled_individual_p{p}_s{seed}.npy")
            if not os.path.exists(f):
                return []
            model, kind = GoalConditionedTabularQ.load(f), "q"
        elif method == "saltppo_dec":
            f = _find(os.path.join(ROOT, f"results/raw/salt/pilot_salt/saltppo__individual__p{p_str(p)}__s{seed}/*/individual/sep_policy_individual.pt"))
            if f is None:
                return []
            from salt.salt_ppo import GoalConditionedPPOPolicy
            model, kind = GoalConditionedPPOPolicy.load(f), "ppo"
        assign = "distance" if method.endswith("_dist") else "learned"
        res = evaluate_salt(model, kind, grid, noise, N, coupled, n_eval=50, assignment=assign)
    for s, r in enumerate(res):
        rows.append(dict(method=method, p=p, train_seed=seed, N=N, coupled=coupled, eval_seed=s,
                         reach=r["reach_rate"], travel=r["mean_time_to_reach_including_unreached"],
                         ot=r["terminal_ot_cost"]))
    return rows


def p_str(p):
    return {0.0: "0", 0.1: "0.1", 0.25: "0.25"}[p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["train", "eval"])
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=320_000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.part == "train":
        train(a.p, a.seed, a.episodes)
        return
    os.makedirs(OUT, exist_ok=True)
    jobs = [(m, p, s, N, c) for m in ("saltq_dec", "saltq_dec_dist", "saltppo_dec", "saltq_cpl", "hung_pibt")
            for p in (0.0, 0.1, 0.25) for s in (0, 1, 2) for N in (7, 14, 21) for c in (False, True)]
    jobs = [j for j in jobs if not (j[0] == "hung_pibt" and j[2] > 0)]
    with Pool(a.workers) as pool, open(os.path.join(OUT, "eval.jsonl"), "w") as f:
        for rows in pool.imap_unordered(eval_job, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.flush()
    print("done")


if __name__ == "__main__":
    main()
