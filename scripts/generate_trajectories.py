#!/usr/bin/env python
"""Generate offline SMDP trajectories (datasets/trajectories/<split>/<policy>/shard_XXX.npz).

    python scripts/generate_trajectories.py --splits train,val --policies random,greedy,hungarian
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.data.scenarios import load_split  # noqa: E402
from src.data.trajectories import pack_shard, rollout_record  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_mapd_eval import build_policy  # noqa: E402  (handles marl:<alg>:<seed>, salt_lc:..., sbo:...)


def work(job):
    split, pol, shard, lo, hi = job
    out = os.path.join(ROOT, "datasets", "trajectories", split, pol.replace(":", "_"), f"shard_{shard:03d}.npz")
    if os.path.exists(out):
        return f"skip {out}"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    scs = load_split(os.path.join(ROOT, "datasets", "scenarios", f"{split}.jsonl"))[lo:hi]
    if pol.startswith("marl:"):  # MARL policies were trained with n_max = 8 agents
        scs = [s for s in scs if s.n_agents <= 8]
    eps = []
    t0 = time.time()
    for sc in scs:
        p = build_policy(pol)
        recs, met = rollout_record(sc, p)
        eps.append({"scenario": sc, "policy": pol, "recs": recs, "metrics": met})
    pack_shard(eps, out)
    return f"{split}/{pol}/shard_{shard:03d}: {len(eps)} eps, {sum(len(e['recs']) for e in eps)} transitions, {time.time()-t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--policies", default="random,greedy,hungarian")
    ap.add_argument("--shard", type=int, default=250)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    jobs = []
    for split in a.splits.split(","):
        n = sum(1 for _ in open(os.path.join(ROOT, "datasets", "scenarios", f"{split}.jsonl")))
        for pol in a.policies.split(","):
            for s, lo in enumerate(range(0, n, a.shard)):
                jobs.append((split, pol, s, lo, min(n, lo + a.shard)))
    with Pool(a.workers) as p:
        for msg in p.imap_unordered(work, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
