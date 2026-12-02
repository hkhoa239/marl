#!/usr/bin/env python
"""FPO (and PPO control) robot policies on SALT's grid world; their critics are the cost-to-go.

    python scripts/run_fpo_salt.py train --algo fpo --levels 0,0.1,0.25 --seed 0      # pooled noise (R10)
    python scripts/run_fpo_salt.py train --algo ppo --levels 0.1 --seed 0 --tag check # loop check vs SALT-PPO
    python scripts/run_fpo_salt.py eval --tag fpo_pooled_s0                           # SALT's official rollouts

Outputs: results/raw/fpo_salt/<tag>/{policy.pt, curve.json, train.log, eval.jsonl}.
Evaluation: SALT's official ``rollout_separation_ppo`` (OT on -V, greedy actions, rematch every step) in the
decoupled grid and with blocking (CoupledMultiAgentGrid), N in {7, 14, 21}, p in {0, 0.1, 0.25}, 50 seeds;
the same protocol as the phase-1 SALT numbers (results/raw/salt_coupled/eval.jsonl).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "raw", "fpo_salt")
GRID = dict(h=11, w=30, horizon=100, goal_bonus=0.0, target_region="last_ten")


def part_train(a):
    from src.methods.fpo_salt import GridConfig, RLConfig, train_goal_rl
    levels = tuple(float(x) for x in a.levels.split(","))
    tag = a.tag or f"{a.algo}_{'pooled' if len(levels) > 1 else 'p' + a.levels}_s{a.seed}"
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    grid = GridConfig(rng_seed=a.seed, **GRID)
    over = json.loads(a.cfg_json) if a.cfg_json else {}
    cfg = RLConfig(algo=a.algo, noise_levels=levels, n_batches=a.batches, device=a.device, **over)
    meta = dict(tag=tag, algo=a.algo, levels=levels, seed=a.seed, batches=a.batches, agents=7, grid=GRID,
                cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()})
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    logf = open(os.path.join(d, "train.log"), "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    t0 = time.time()
    pol, curve = train_goal_rl(grid, 7, cfg, seed=a.seed, log=log, ckpt_path=os.path.join(d, "policy.pt"))
    pol.save(os.path.join(d, "policy.pt"))
    json.dump(curve, open(os.path.join(d, "curve.json"), "w"))
    log(f"TRAIN_DONE {time.time() - t0:.0f}s")


def eval_official(pol, grid, noise, N, coupled, seeds):
    """SALT's official rollout_separation_ppo (OT on -V, greedy, rematch every step) on a given seed list."""
    from src.baselines.salt_adapter.coupled import (CoupledMultiAgentGrid, MultiAgentGrid, _official_rc,
                                                    distinct_start_rows, distinct_targets)
    rc = _official_rc()
    rc.SEP_EVAL_ASSIGNMENT = "learned"
    orig = rc.MultiAgentGrid
    rc.MultiAgentGrid = CoupledMultiAgentGrid if coupled else MultiAgentGrid
    try:
        out = []
        for s in seeds:
            r = rc.rollout_separation_ppo(pol, grid, noise, N, targets=distinct_targets(s, N, grid.h, grid.w),
                                          rematch_every=1, seed=s, start_rows=distinct_start_rows(s, N, grid.h))
            out.append(r)
        return out
    finally:
        rc.MultiAgentGrid = orig


def part_val(a):
    """Validation episodes only (seeds 1000-1019): used to choose the FPO configuration."""
    import numpy as np
    from src.baselines.salt_adapter.coupled import GridConfig, NoiseConfig
    from src.methods.fpo_salt import load_policy
    d = os.path.join(OUT, a.tag)
    pol = load_policy(os.path.join(d, "policy.pt"), device="cpu")
    grid = GridConfig(**GRID)
    rows = []
    for coupled in (False, True):
        for p in (0.0, 0.1, 0.25):
            for N in (7, 14, 21):
                for s, r in zip(range(1000, 1020), eval_official(pol, grid, NoiseConfig("individual", p), N, coupled,
                                                                 range(1000, 1020))):
                    rows.append(dict(tag=a.tag, coupled=coupled, p=p, N=N, val_seed=s, reach=r["reach_rate"],
                                     travel=r["mean_time_to_reach_including_unreached"]))
    with open(os.path.join(d, "val.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for cp in (False, True):
        g = [r for r in rows if r["coupled"] == cp]
        print(a.tag, "coupled" if cp else "decoupled", f"val reach {np.mean([r['reach'] for r in g]):.3f}",
              f"travel {np.mean([r['travel'] for r in g]):.2f}", flush=True)
    print("VAL_DONE", a.tag)


def part_eval(a):
    import numpy as np
    from src.baselines.salt_adapter.coupled import GridConfig, NoiseConfig, evaluate_salt
    from src.methods.fpo_salt import load_policy
    d = os.path.join(OUT, a.tag)
    pol = load_policy(os.path.join(d, "policy.pt"), device="cpu")
    grid = GridConfig(**GRID)
    with open(os.path.join(d, "eval.jsonl"), "w") as f:
        for coupled in (False, True):
            for p in (0.0, 0.1, 0.25):
                for N in (7, 14, 21):
                    rows = evaluate_salt(pol, "ppo", grid, NoiseConfig("individual", p), N, coupled, n_eval=50)
                    for s, r in enumerate(rows):
                        f.write(json.dumps(dict(tag=a.tag, coupled=coupled, p=p, N=N, eval_seed=s,
                                                reach=r["reach_rate"],
                                                travel=r["mean_time_to_reach_including_unreached"])) + "\n")
                    print(a.tag, "coupled" if coupled else "decoupled", p, N,
                          f"reach {np.mean([r['reach_rate'] for r in rows]):.3f}",
                          f"travel {np.mean([r['mean_time_to_reach_including_unreached'] for r in rows]):.1f}", flush=True)
    print("EVAL_DONE", a.tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["train", "eval", "val"])
    ap.add_argument("--algo", default="fpo", choices=["fpo", "ppo"])
    ap.add_argument("--levels", default="0,0.1,0.25")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batches", type=int, default=5000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--cfg_json", default=None, help="RLConfig overrides, e.g. FPO++ settings")
    a = ap.parse_args()
    {"train": part_train, "eval": part_eval, "val": part_val}[a.part](a)


if __name__ == "__main__":
    main()
