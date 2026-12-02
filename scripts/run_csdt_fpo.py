#!/usr/bin/env python
"""CSDT-FPO on SALT's grid world: QAP assignment on an FPO critic's cost-to-go plus encounter delays from chains
that follow the FPO policy (src/methods/csdt_fpo.py).

    python scripts/run_csdt_fpo.py fit  --tag fpo_pooled_s0     # validation fit of p_hat and beta (pooled)
    python scripts/run_csdt_fpo.py eval --tag fpo_pooled_s0 --p 0.1   # coupled test episodes (official rollout)

Fit (validation seeds 1000-1029, N in {7, 14, 21}; no test data, no noise level given to the planner):
  candidates at t = 0: Hungarian on -V (SALT's choice), Hungarian on Manhattan distance, QAP decisions with
  preset coefficients on noise-free chains, random swaps; each realised with the greedy FPO policy, blocking and
  noise p in {0, 0.1, 0.25} (8 noise streams).  For each p_hat on a grid, NNLS of the realised total arrival
  time on [T, E_v, E_h, E_p] pooled over p (the free scale a on T converts the critic's units to steps); the
  p_hat with the smallest residual is kept and the coefficients are normalised by a, so beta = 0 is SALT's OT.
Outputs: results/raw/csdt_fpo/<tag>/{config.json, val_features.csv, val_candidates.jsonl, eval_p*.jsonl}.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "raw", "csdt_fpo")
POL = os.path.join(ROOT, "results", "raw", "fpo_salt")
GRID = dict(h=11, w=30, horizon=100, goal_bonus=0.0, target_region="last_ten")
P_HAT = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25)
PS = (0.0, 0.1, 0.25)
NS = (7, 14, 21)
VAL = range(1000, 1030)
_W = {}


def _load(tag):
    import numpy as np
    from src.methods.fpo_salt import load_policy, GridConfig
    pol = load_policy(os.path.join(POL, tag, "policy.pt"), device="cpu")
    tp = os.path.join(OUT, tag, "greedy_table.npy")
    grid = GridConfig(**GRID)
    if os.path.exists(tp):
        pol._tbl = np.load(tp); pol._tbl_key = (grid.h, grid.w, grid.horizon)
    else:
        pol._build_table(grid); np.save(tp, pol._tbl)
    return pol, grid


def _init(tag):
    import torch
    torch.set_num_threads(1)
    _W["pol"], _W["grid"] = _load(tag)


def _realise(job):
    from src.methods.csdt_fpo import realise_fixed
    N, s, cands = job
    out = []
    for p in PS:
        for lab, y in cands.items():
            out.append(dict(N=N, seed=s, p=p, label=lab, total=realise_fixed(_W["pol"], _W["grid"], p, N, s, y)))
    return out


def part_fit(a):
    import numpy as np
    import pandas as pd
    from scipy.optimize import linear_sum_assignment, nnls
    from src.baselines.salt_adapter.coupled import distinct_start_rows, distinct_targets
    from src.methods.csdt_fpo import policy_tensors
    from src.methods.csdt_sp import decide, features
    d = os.path.join(OUT, a.tag); os.makedirs(d, exist_ok=True)
    pol, grid = _load(a.tag)
    states, keys = [], []
    for N in NS:
        for s in VAL:
            tg = [tuple(z) for z in distinct_targets(s, N, grid.h, grid.w)]
            st = distinct_start_rows(s, N, grid.h)
            states.append(([(int(r), 0) for r in st], tg, [], 0)); keys.append((N, s))
    pts0 = policy_tensors(pol, grid, states, 0.0)                     # noise-free chains for candidates
    rng = np.random.default_rng(0)
    cands = {}
    for (N, s), (ag, tg, _, _), pt in zip(keys, states, pts0):
        C = np.array([[abs(x[0] - z[0]) + abs(x[1] - z[1]) for z in tg] for x in ag])
        r, c = linear_sum_assignment(C); ym = np.empty(N, int); ym[r] = c
        yh = decide(pt, 0, 0)[0]
        cs = {"hung_critic": yh, "hung_manhattan": ym}
        for k, (bv, bs, bp) in enumerate(((0.1, 4.0, 1.0), (0.1, 4.0, 4.0), (0.5, 8.0, 8.0), (0.1, 16.0, 16.0))):
            cs[f"qap{k}"] = decide(pt, bv, bs, bp=bp)[0]
        for k in range(5):
            y = yh.copy()
            for _ in range(1 + k % 3):
                i, j = rng.choice(N, 2, replace=False); y[i], y[j] = y[j], y[i]
            cs[f"swap{k}"] = y
        cands[(N, s)] = {lab: [int(v) for v in y] for lab, y in cs.items()}
    with open(os.path.join(d, "val_candidates.jsonl"), "w") as f:
        for (N, s), cs in cands.items():
            f.write(json.dumps(dict(N=N, seed=s, sols=cs)) + "\n")
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(a.tag,)) as pool:
        real = [r for rows in pool.imap_unordered(_realise, [(N, s, cs) for (N, s), cs in cands.items()]) for r in rows]
    print("realised", len(real), f"{time.time() - t0:.0f}s", flush=True)
    feats = []
    for ph in P_HAT:
        pts = policy_tensors(pol, grid, states, ph)
        for (N, s), pt in zip(keys, pts):
            for lab, y in cands[(N, s)].items():
                feats.append(dict(p_hat=ph, N=N, seed=s, label=lab, **features(pt, np.asarray(y))))
        print("features p_hat", ph, flush=True)
    df = pd.DataFrame(feats).merge(pd.DataFrame(real), on=["N", "seed", "label"])
    df.to_csv(os.path.join(d, "val_features.csv"), index=False)
    table = {}
    for ph, g in df.groupby("p_hat"):
        X = g[["T", "Ev_move", "Es", "Ep"]].values
        coef, _ = nnls(X, g.total.values)
        res = g.total.values - X @ coef
        table[float(ph)] = dict(coef=[float(x) for x in coef], rmse=float(np.sqrt((res ** 2).mean())))
        print(f"p_hat {ph:.2f} rmse {table[float(ph)]['rmse']:.2f} coef {np.round(coef, 3)}", flush=True)
    best = min(table, key=lambda k: table[k]["rmse"])
    sc, bv, bs, bp = table[best]["coef"]
    if sc <= 1e-9:
        raise SystemExit("critic scale fitted to 0: the critic does not explain realised cost")
    cfg = dict(tag=a.tag, kernel="generic", p_hat=best, scale_T=sc, beta_v=bv / sc, beta_s=bs / sc, beta_p=bp / sc,
               fit_table=table, fit_data="SALT coupled val seeds 1000-1029 x N in {7,14,21}, policy-moved robots, "
               "candidates x true p in {0,.1,.25}, 8 noise streams", frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
    print("selected", {k: cfg[k] for k in ("p_hat", "scale_T", "beta_v", "beta_s", "beta_p")}, flush=True)


def part_eval(a):
    import numpy as np
    from src.baselines.salt_adapter.coupled import NoiseConfig
    from src.methods.csdt_fpo import evaluate_csdt_fpo
    d = os.path.join(OUT, a.tag)
    fc = json.load(open(os.path.join(d, "config.json")))
    assert fc.get("frozen_at"), "config not frozen"
    pol, grid = _load(a.tag)
    p = float(a.p)
    with open(os.path.join(d, f"eval_p{a.p}.jsonl"), "w") as f:
        for N in NS:
            t0 = time.time()
            rows = evaluate_csdt_fpo(pol, fc, grid, NoiseConfig("individual", p), N, True, n_eval=50)
            for s, r in enumerate(rows):
                f.write(json.dumps(dict(tag=a.tag, method="csdt_fpo", coupled=True, p=p, N=N, eval_seed=s,
                                        reach=r["reach_rate"], travel=r["mean_time_to_reach_including_unreached"])) + "\n")
            f.flush()
            print(a.tag, p, N, f"reach {np.mean([r['reach_rate'] for r in rows]):.3f}",
                  f"travel {np.mean([r['mean_time_to_reach_including_unreached'] for r in rows]):.1f}",
                  f"{time.time() - t0:.0f}s", flush=True)
    print("EVAL_DONE", a.tag, a.p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["fit", "eval"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--p", default="0.1")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"fit": part_fit, "eval": part_eval}[a.part](a)


if __name__ == "__main__":
    main()
