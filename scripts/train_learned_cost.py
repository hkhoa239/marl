#!/usr/bin/env python
"""Train SALT-style tabular learned cost-to-go tables on Benchmark-B training scenarios.

    python scripts/train_learned_cost.py --episodes 5000 --seed 0
Saves checkpoints/learned_cost/lc_s<seed>.pkl (+ .json with stats).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.baselines.learned_cost import train_learned_cost  # noqa: E402
from src.data.scenarios import load_split  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=5000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
scs = load_split(os.path.join(ROOT, "datasets", "scenarios", "train.jsonl"))
rng = np.random.default_rng(a.seed)
order = rng.permutation(len(scs))
scs = [scs[i] for i in order[: a.episodes]]
t0 = time.time()
tab = train_learned_cost(scs)
out = os.path.join(ROOT, "checkpoints", "learned_cost")
os.makedirs(out, exist_ok=True)
path = os.path.join(out, f"lc_s{a.seed}.pkl")
tab.save(path)
stats = {"episodes": a.episodes, "wall_s": time.time() - t0, "maps": len(tab.J),
         "mean_excess_over_bfs": {k: float((v - 0).mean()) for k, v in []}}
excess = {}
from src.data.scenarios import map_registry  # noqa: E402
reg = map_registry()
for k, J in tab.J.items():
    D = reg[k].dist.astype(np.float32)
    vis = tab.visits[k] > 0
    excess[k] = {"visited_pairs": int(vis.sum()), "mean_excess_visited": float((J - D)[vis].mean()) if vis.any() else 0.0}
stats["per_map"] = excess
json.dump(stats, open(path.replace(".pkl", ".json"), "w"), indent=1)
print("saved", path, f"{time.time()-t0:.0f}s")
