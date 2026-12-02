#!/usr/bin/env python
"""Benchmark C: run the *official* TA-RWARE heuristic (tarware/heuristic.py) and a
random-valid-action baseline on a chosen TA-RWARE task.

The official scripts/run_heuristic.py hard-codes the extralarge task; this
runner calls the same ``heuristic_episode`` function and the same pick-rate
formula (deliveries * 3600 / (5 * episode_length)) on any registered task.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import gymnasium as gym
import numpy as np

import tarware  # noqa: F401  (registers envs)
from tarware.heuristic import heuristic_episode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def summarize(infos, ep_returns, wall):
    deliveries = sum(i["shelf_deliveries"] for i in infos)
    clashes = sum(i["clashes"] for i in infos)
    stucks = sum(i["stucks"] for i in infos)
    L = len(infos)
    return {
        "episode_length": L,
        "total_deliveries": int(deliveries),
        "overall_pick_rate": deliveries * 3600 / (5 * L),
        "global_return": float(np.sum(ep_returns)),
        "episode_returns": [float(x) for x in ep_returns],
        "total_clashes": int(clashes),
        "total_stucks": int(stucks),
        "agvs_idle_frac": float(np.mean([i["agvs_idle_time"] for i in infos])),
        "fps": L / max(wall, 1e-9),
    }


def random_valid_episode(env, seed):
    """Uniform random action among the env's own valid-action mask."""
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    infos, rets, done = [], np.zeros(env.num_agents), False
    while not done:
        masks = env.compute_valid_action_masks()
        acts = []
        for m in masks:
            valid = np.flatnonzero(m)
            acts.append(int(rng.choice(valid)) if len(valid) else 0)
        _, r, term, trunc, info = env.step(acts)
        rets += np.asarray(r, dtype=np.float64)
        infos.append(info)
        done = all(term) or all(trunc)
    return infos, rets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="tarware-tiny-3agvs-2pickers-partialobs-v1")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", default="heuristic,random")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "raw", "tarware"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    env = gym.make(a.env).unwrapped
    for pol in a.policies.split(","):
        rows = []
        for k in range(a.episodes):
            s = a.seed + k
            t0 = time.time()
            if pol == "heuristic":
                infos, _, rets = heuristic_episode(env, False, s)
            else:
                infos, rets = random_valid_episode(env, s)
            r = summarize(infos, rets, time.time() - t0)
            r.update(policy=pol, env=a.env, seed=s)
            rows.append(r)
        pr = np.array([r["overall_pick_rate"] for r in rows])
        gr = np.array([r["global_return"] for r in rows])
        print(f"{a.env} {pol:9s} pick_rate={pr.mean():.2f}±{pr.std():.2f} return={gr.mean():.2f}±{gr.std():.2f} "
              f"deliveries={np.mean([r['total_deliveries'] for r in rows]):.1f} clashes={np.mean([r['total_clashes'] for r in rows]):.1f} "
              f"stucks={np.mean([r['total_stucks'] for r in rows]):.1f} fps={np.mean([r['fps'] for r in rows]):.0f}")
        with open(os.path.join(a.out, f"{a.env}__{pol}.json"), "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
