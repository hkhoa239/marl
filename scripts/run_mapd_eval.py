#!/usr/bin/env python
"""Evaluate assignment policies on Benchmark-B scenario splits.

    python scripts/run_mapd_eval.py --exp exp3 --split id_test --limit 200 \
        --policies random,greedy,hungarian,tp,tpts --workers 6

Writes results/raw/mapd/<exp>/<split>/<policy>.jsonl (one line per episode, with
scenario metadata) and skips (policy, scenario) pairs already present.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def build_policy(name):
    from src.baselines.assignment import make_policy
    if name.startswith("marl:"):
        from src.baselines.marl_policy import load_marl_policy
        return load_marl_policy(name[5:])
    if name.startswith("salt_lc:"):
        from src.baselines.learned_cost import LearnedCostHungarian
        return LearnedCostHungarian(name.split(":", 1)[1])
    if name.startswith("sbo:"):
        # sbo:<SOLVER>:<encoding>:<Nsample>:<Ndiffuse>
        _, solver, enc, ns, nd = name.split(":")
        from src.baselines.assignment import SBOPolicy
        p = SBOPolicy(solver=solver, encoding=enc, Nsample=int(ns), Ndiffuse=int(nd), n_max=8, m_max=16)
        p.name = name
        return p
    if name.startswith("local_swap:") or name.startswith("sa_ds:"):
        base, b = name.split(":")
        p = make_policy(base, budget=int(b))
        p.name = name
        return p
    if name.startswith("exact_cpsat:"):
        p = make_policy("exact_cpsat", time_limit=float(name.split(":")[1]))
        p.name = name
        return p
    return make_policy(name)


def work(job):
    import numpy as np
    from src.data.scenarios import load_split
    from src.environments.mapd import run_episode
    split, pol_name, idxs, out_path = job
    scs = load_split(os.path.join(ROOT, "datasets", "scenarios", f"{split}.jsonl"))
    rows = []
    pol = build_policy(pol_name)
    for i in idxs:
        sc = scs[i]
        t0 = time.time()
        m = run_episode(sc, pol)
        m.update(scenario_id=sc.scenario_id, split=split, policy=pol_name, wall_s=time.time() - t0,
                 n_agents=sc.n_agents, map_name=sc.map.name, map_family=sc.map.family, map_size=sc.map.H,
                 noise_p=sc.noise_p, noise_type=sc.noise_type, load=sc.meta["load"],
                 breakdown_rate=sc.breakdown_rate, n_dyn=sc.n_dyn_obstacles, n_tasks_total=sc.n_tasks)
        if hasattr(pol, "evals") and pol.evals:
            m["evals_mean"] = float(np.mean(pol.evals))
            pol.evals = []
        rows.append(m)
    return out_path, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=25)
    a = ap.parse_args()
    n = sum(1 for _ in open(os.path.join(ROOT, "datasets", "scenarios", f"{a.split}.jsonl")))
    hi = n if a.limit is None else min(n, a.start + a.limit)
    out_dir = os.path.join(ROOT, "results", "raw", "mapd", a.exp, a.split)
    os.makedirs(out_dir, exist_ok=True)
    jobs = []
    for pol in a.policies.split(","):
        path = os.path.join(out_dir, pol.replace(":", "_").replace("/", "_") + ".jsonl")
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["scenario_id"] for l in open(path)}
        todo = [i for i in range(a.start, hi) if f"{a.split}-{i:05d}" not in done]
        for k in range(0, len(todo), a.chunk):
            jobs.append((a.split, pol, todo[k:k + a.chunk], path))
    print(f"[{a.exp}/{a.split}] {len(jobs)} chunks", flush=True)
    t0 = time.time()
    with Pool(a.workers) as p:
        for path, rows in p.imap_unordered(work, jobs):
            with open(path, "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"  {os.path.basename(path)} +{len(rows)} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
