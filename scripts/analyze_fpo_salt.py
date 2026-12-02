#!/usr/bin/env python
"""Compare the cost-to-go sources on SALT's grid world (test seeds 0-49, means over N and training seeds).

Rows: SALT-PPO (official checkpoints, one per noise level), PPO-pooled and FPO-pooled (our loop, one policy for all
levels; OT on the critic = SALT's assignment), CSDT-FPO (FPO critic + encounter-priced QAP), CSDT-SP (model-based
cost-to-go, packaged fair version), OT + PIBT.  Also checks our PPO loop against SALT's own PPO at p = 0.1.
Writes results/tables/fpo_salt_summary.csv and prints the tables.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])


def load():
    parts = []
    s = jl(os.path.join(RAW, "salt_coupled", "eval.jsonl"))
    s = s[s.method.isin(["saltppo_dec", "saltq_dec", "hung_pibt"])].copy()
    s["method"] = s.method.map({"saltppo_dec": "SALT-PPO (per level)", "saltq_dec": "SALT-Q (per level)",
                                "hung_pibt": "OT + PIBT"})
    parts.append(s)
    for algo, name in (("ppo_pooled", "PPO critic, OT (pooled)"), ("fpopp_pooled", "FPO critic, OT (pooled)")):
        for f in sorted(glob.glob(os.path.join(RAW, "fpo_salt", f"{algo}_s*", "eval.jsonl"))):
            d = jl(f); d["method"] = name; d["train_seed"] = int(f.split("_s")[-1].split("/")[0]); parts.append(d)
    for f in sorted(glob.glob(os.path.join(RAW, "csdt_fpo", "fpopp_pooled_s*", "eval_p*.jsonl"))):
        d = jl(f); d["method"] = "CSDT-FPO (FPO critic + QAP)"; d["train_seed"] = int(f.split("_s")[-1].split("/")[0])
        parts.append(d)
    for f, cpl in (("coupled.jsonl", True), ("decoupled.jsonl", False)):
        p = os.path.join(RAW, "csdt_fair", f)
        if os.path.exists(p):
            d = jl(p)
            d = d[d.method.isin(["csdt_fair_sp", "csdt_fair_dec"])].copy(); d["method"] = "CSDT-SP (model cost-to-go)"
            d["train_seed"] = 0; parts.append(d)
    chk = os.path.join(RAW, "fpo_salt", "ppo_p0.1_s0_check", "eval.jsonl")
    return pd.concat(parts, ignore_index=True), (jl(chk) if os.path.exists(chk) else None)


THR = (0.7, 0.8, 0.9, 0.95, 0.99)


def stable_reach_milestones(curve, thresholds=THR, window=10):
    """SALT's _stable_reach_milestones (external/SALT/gridworld/scripts/run_comparison.py): interactions at the end
    of the first window of `window` consecutive training batches whose training reach is >= threshold."""
    reach = [c["reach"] for c in curve]; inter = [c["interactions"] for c in curve]
    out = {}
    for thr in thresholds:
        k = f"{thr:.2f}"
        out[k] = np.nan
        for i in range(len(reach) - window + 1):
            if all(r >= thr for r in reach[i:i + window]):
                out[k] = inter[i + window - 1]; break
    return out


def milestones():
    rows = []
    for f in sorted(glob.glob(os.path.join(RAW, "salt", "pilot_salt", "saltppo__individual__*", "*", "comparison.json"))):
        p = float(f.split("__")[2][1:])
        for x in json.load(open(f)):
            if x.get("sep_reach_stabilization"):
                rows.append(dict(method="SALT-PPO (per level)", p=p,
                                 **{f"{t:.2f}": x["sep_reach_stabilization"].get(f"{t:.2f}", {}).get("env_interactions", np.nan)
                                    for t in THR}))
    for tag, name in (("ppo_pooled", "PPO (pooled)"), ("fpopp_pooled", "FPO (pooled)")):
        for f in sorted(glob.glob(os.path.join(RAW, "fpo_salt", f"{tag}_s*", "curve.json"))):
            rows.append(dict(method=name, p=np.nan, **stable_reach_milestones(json.load(open(f)))))
    if not rows:
        return
    m = pd.DataFrame(rows)
    print("\nTraining interactions to hold a training-reach level (SALT's rule: 10 consecutive batches; decoupled "
          "training; SALT-PPO per noise level, ours pooled):")
    print(m.groupby(["method", "p"], dropna=False)[[f"{t:.2f}" for t in THR]].mean().map(lambda v: f"{v:.2e}" if v == v else "never").to_string())


def main():
    df, chk = load()
    g = df.groupby(["method", "coupled", "p", "N", "train_seed"])[["reach", "travel"]].mean().reset_index()
    g = g.groupby(["method", "coupled", "p", "N"])[["reach", "travel"]].mean().reset_index()     # over train seeds
    rows = []
    for m, gm in g.groupby("method"):
        r = dict(method=m)
        for cpl in (False, True):
            for p in (0.0, 0.1, 0.25):
                x = gm[(gm.coupled == cpl) & np.isclose(gm.p, p)]
                tag = "cpl" if cpl else "dec"
                r[f"{tag}_reach_p{p:g}"] = 100 * x.reach.mean() if len(x) else np.nan
                r[f"{tag}_travel_p{p:g}"] = x.travel.mean() if len(x) else np.nan
                r[f"{tag}_reach_min_p{p:g}"] = 100 * x.reach.min() if len(x) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows).set_index("method")
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    t.to_csv(os.path.join(ROOT, "results", "tables", "fpo_salt_summary.csv"))
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print("Decoupled travel (all methods reach ~100%):")
    print(t[[c for c in t.columns if c.startswith("dec_travel")]].round(1).to_string())
    print("\nCoupled reach % (mean over N; min over N in brackets) and travel:")
    out = pd.DataFrame({f"reach p={p:g}": [f"{a:.1f} [{b:.1f}]" if not np.isnan(a) else "--"
                                           for a, b in zip(t[f"cpl_reach_p{p:g}"], t[f"cpl_reach_min_p{p:g}"])]
                        for p in (0.0, 0.1, 0.25)}, index=t.index)
    for p in (0.0, 0.1, 0.25):
        out[f"travel p={p:g}"] = t[f"cpl_travel_p{p:g}"].round(1)
    print(out.to_string())
    if chk is not None:
        ref = df[(df.method == "SALT-PPO (per level)") & np.isclose(df.p, 0.1)]
        print("\nLoop check at p = 0.1 (our PPO loop, seed 0 vs SALT's PPO checkpoints, test seeds 0-49):")
        for cpl in (False, True):
            a, b = chk[chk.coupled == cpl], ref[ref.coupled == cpl]
            print(f"  {'coupled' if cpl else 'decoupled'}: ours reach {100 * a.reach.mean():.1f} travel {a.travel.mean():.2f}"
                  f" | SALT-PPO reach {100 * b.reach.mean():.1f} travel {b.travel.mean():.2f}")
    milestones()


if __name__ == "__main__":
    main()
