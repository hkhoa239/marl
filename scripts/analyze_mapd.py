#!/usr/bin/env python
"""Tables + plots for Benchmark B experiments (exp2 static, exp3 dynamic, exp3b sweep, exp4 OOD, exp5 scaling).

    python scripts/analyze_mapd.py [exp2] [exp3] [sweep] [ood] [scaling]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.evaluation.aggregate import (MAIN_METRICS, load_exp, paired_delta, save_table,  # noqa: E402
                                      summary, load_jsonl)

T = os.path.join(ROOT, "results", "tables")
PL = os.path.join(ROOT, "results", "plots")
os.makedirs(T, exist_ok=True); os.makedirs(PL, exist_ok=True)


def exp2():
    raw = os.path.join(ROOT, "results", "raw", "exp2")
    df = load_jsonl([os.path.join(raw, "solve.jsonl")] + ([os.path.join(raw, "sbo.jsonl")] if os.path.exists(os.path.join(raw, "sbo.jsonl")) else []))
    df["budget"] = df["budget"].fillna(0).astype(int)
    rows = []
    for w, d in df.groupby("w_conf"):
        d = d.copy()
        best = d.groupby(["map", "n", "inst"])["obj"].transform("min")
        d["gap"] = 100 * (d.obj - best) / best.clip(lower=1)
        rows.append(d)
    df = pd.concat(rows)
    df.to_csv(os.path.join(T, "exp2_all.csv"), index=False)
    tab = df.groupby(["w_conf", "method", "budget", "n"]).agg(gap=("gap", "mean"), gap_sd=("gap", "std"),
                                                             wall=("wall_s", "median"), evals=("evals", "mean"),
                                                             dup=("dup", "mean")).reset_index()
    tab.to_csv(os.path.join(T, "exp2_gaps.csv"), index=False)
    lines = []
    for w in sorted(df.w_conf.unique()):
        t = tab[tab.w_conf == w]
        lines += [f"\n**{'J_add (additive)' if w == 0 else f'J_cpl (coupled, w_conf={w})'}** — mean gap to best-known (%), ± std over 30 instances per n; median wall time\n",
                  "| Method | Budget (evals) | n=4 | n=8 | n=16 | median wall (s), n=16 |", "|---|---|---|---|---|---|"]
        for (m, b), g in t.groupby(["method", "budget"]):
            cell = lambda n: (lambda r: f"{r.gap.values[0]:.2f} ± {r.gap_sd.values[0]:.2f}" if len(r) else "–")(g[g.n == n])
            wl = g[g.n == 16].wall.values
            lines.append(f"| {m} | {b if b else '—'} | {cell(4)} | {cell(8)} | {cell(16)} | {wl[0]:.3f} |" if len(wl) else
                         f"| {m} | {b if b else '—'} | {cell(4)} | {cell(8)} | {cell(16)} | – |")
    ex = df[(df.method == "exact_cpsat")]
    lines.append("\nCP-SAT proven-optimal fraction: " + ", ".join(
        f"w={w} n={n}: {g.proven_optimal.mean():.2f} (mean {g.wall_s.mean():.1f}s)" for (w, n), g in ex.groupby(["w_conf", "n"])))
    open(os.path.join(T, "exp2_gaps.md"), "w").write("\n".join(lines) + "\n")
    # plot: gap vs budget for sampling-based on coupled objective
    d = df[(df.w_conf > 0) & (df.budget > 0)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, n in zip(axes, [4, 8, 16]):
        for m, g in d[d.n == n].groupby("method"):
            s = g.groupby("budget")["gap"].mean()
            ax.plot(s.index, s.values, marker="o", label=m)
        for m, st in [("hungarian", "--"), ("cong_hungarian", ":"), ("exact_cpsat", "-.")]:
            v = df[(df.w_conf > 0) & (df.method == m) & (df.n == n)]["gap"].mean()
            ax.axhline(v, ls=st, color="gray", label=f"{m} ({v:.1f}%)")
        ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=1); ax.set_title(f"J_cpl, n={n}")
        ax.set_xlabel("objective evaluations"); ax.grid(alpha=.3)
    axes[0].set_ylabel("gap to best known (%)")
    axes[-1].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "exp2_gap_vs_budget.png"), dpi=130)
    # realized
    rp = os.path.join(raw, "realize.jsonl")
    if os.path.exists(rp):
        r = load_jsonl([rp])
        piv = r.pivot_table(index=["map", "n", "inst", "p", "seed"], columns="label", values="total_completion")
        rel = piv.sub(piv["hungarian"], axis=0).div(piv["hungarian"], axis=0) * 100
        rel = rel.reset_index()
        tab = rel.groupby(["n", "p"]).mean(numeric_only=True).drop(columns=["inst", "seed"], errors="ignore").round(2)
        tab.to_csv(os.path.join(T, "exp2_realized.csv"))
        cf = r.groupby(["label", "n", "p"])[["total_completion", "makespan", "unfinished", "conflicts"]].mean().round(2)
        cf.to_csv(os.path.join(T, "exp2_realized_abs.csv"))
        # surrogate vs realized correlation (per instance, across solution labels)
        sols = json.load(open(os.path.join(raw, "solutions.json")))
        open(os.path.join(T, "exp2_realized.md"), "w").write(
            "Realized total completion time relative to Hungarian (%, negative = better), mean over instances x 8 noise seeds\n\n"
            + tab.to_markdown() + "\n\nAbsolute means:\n\n" + cf.to_markdown() + "\n")
        print(tab)
    print(open(os.path.join(T, "exp2_gaps.md")).read())


def exp3(exp="exp3", split="id_test", tag="exp3_id"):
    df = load_exp(exp, split)
    if df.empty:
        print("no data", exp, split); return
    # main table: only policies evaluated on (nearly) every scenario of the split
    cov = df.groupby("policy").scenario_id.nunique()
    df = df[df.policy.isin(cov[cov >= 0.95 * cov.max()].index)]
    s = summary(df, ["policy"]).sort_values("throughput", ascending=False)
    md = save_table(s, f"{tag}_main", ["policy"], title=f"{exp}/{split}: mean ± std over scenarios")
    pd_t = paired_delta(df, "hungarian", "throughput").merge(
        paired_delta(df, "hungarian", "avg_flow_time_censored")[["policy", "d_avg_flow_time_censored", "ci"]],
        on="policy", suffixes=("_thr", "_flow"))
    pd_t = pd_t.merge(paired_delta(df, "hungarian", "deadline_miss_rate")[["policy", "d_deadline_miss_rate"]], on="policy")
    pd_t.sort_values("d_throughput").to_csv(os.path.join(T, f"{tag}_paired_vs_hungarian.csv"), index=False)
    lines = ["| policy | Δthroughput vs Hungarian (95% CI) | win-rate | Δflow time censored (95% CI) | Δmiss rate |", "|---|---|---|---|---|"]
    for _, r in pd_t.sort_values("d_throughput", ascending=False).iterrows():
        lines.append(f"| {r.policy} | {r.d_throughput:+.4f} ± {r.ci_thr:.4f} | {r.win_rate:.2f} | {r.d_avg_flow_time_censored:+.2f} ± {r.ci_flow:.2f} | {r.d_deadline_miss_rate:+.3f} |")
    open(os.path.join(T, f"{tag}_paired_vs_hungarian.md"), "w").write("\n".join(lines) + "\n")
    # breakdown by family for key metrics
    for col in ["map_family", "n_agents", "noise_type"]:
        b = df.pivot_table(index="policy", columns=col, values="throughput", aggfunc="mean").round(4)
        b.to_csv(os.path.join(T, f"{tag}_throughput_by_{col}.csv"))
    print(md); print("\n".join(lines))


def sweep():
    df = load_exp("exp3b_sweep", "sweep")
    if df.empty:
        return
    meta = {}
    for l in open(os.path.join(ROOT, "datasets", "scenarios", "sweep.jsonl")):
        d = json.loads(l)
        meta[d["scenario_id"]] = d["meta"]["sweep_id"]
    df["load"] = df["load"].astype(float)
    pols = sorted(df.policy.unique())
    # complete scenarios only
    cnt = df.groupby("scenario_id").policy.nunique()
    df = df[df.scenario_id.isin(cnt[cnt == cnt.max()].index)]
    g = df.groupby(["map_name", "n_agents", "load", "noise_p", "policy"])[
        ["throughput", "avg_flow_time_censored", "conflict_rate", "stuck_frac", "deadline_miss_rate", "completion_rate"]].mean().reset_index()
    g.to_csv(os.path.join(T, "exp3b_sweep.csv"), index=False)
    maps = sorted(df.map_name.unique())
    fig, axes = plt.subplots(len(maps), 3, figsize=(15, 3.2 * len(maps)), squeeze=False)
    show = [p for p in ["random", "greedy", "tp", "hungarian", "hungarian_noreassign", "tpts", "flow_traffic",
                        "cong_hungarian", "local_swap:2000", "salt_lc:checkpoints/learned_cost/lc_s0.pkl"] if p in pols]
    for i, mp in enumerate(maps):
        for j, load in enumerate([0.5, 1.0, 1.5]):
            ax = axes[i, j]
            sub = g[(g.map_name == mp) & (g.load == load) & (g.noise_p == 0.1)]
            ref = sub[sub.policy == "hungarian"].set_index("n_agents")["throughput"]
            for p in show:
                s = sub[sub.policy == p].set_index("n_agents")["throughput"]
                ax.plot(s.index, (s / ref - 1) * 100, marker="o", label=p.split(":")[0])
            ax.axhline(0, color="k", lw=.5)
            ax.set_title(f"{mp}, load={load}, p=0.1"); ax.set_xlabel("agents"); ax.grid(alpha=.3)
            if j == 0:
                ax.set_ylabel("throughput vs Hungarian (%)")
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "exp3b_sweep_relative_throughput.png"), dpi=120)
    # absolute conflicts / stuck vs agents
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, met in zip(axes, ["throughput", "conflict_rate", "stuck_frac"]):
        sub = g[(g.policy == "hungarian") & (g.noise_p == 0.1) & (g.load == 1.0)]
        for mp in maps:
            s = sub[sub.map_name == mp].set_index("n_agents")[met]
            ax.plot(s.index, s.values, marker="o", label=mp)
        ax.set_title(f"Hungarian, load 1.0, p=0.1: {met}"); ax.set_xlabel("agents"); ax.grid(alpha=.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "exp3b_congestion_scaling.png"), dpi=120)
    # summary table: best non-Hungarian gain per (map, n, load) at p=0.1
    rows = []
    for (mp, n, load), s in g[g.noise_p == 0.1].groupby(["map_name", "n_agents", "load"]):
        h = s[s.policy == "hungarian"].throughput.values[0]
        best = s.loc[s.throughput.idxmax()]
        rows.append(dict(map=mp, n=n, load=load, hungarian=h, best=best.policy, best_thr=best.throughput,
                         gain_pct=100 * (best.throughput / h - 1),
                         hung_stuck=s[s.policy == "hungarian"].stuck_frac.values[0],
                         hung_conf=s[s.policy == "hungarian"].conflict_rate.values[0]))
    bt = pd.DataFrame(rows)
    bt.to_csv(os.path.join(T, "exp3b_best_vs_hungarian.csv"), index=False)
    open(os.path.join(T, "exp3b_best_vs_hungarian.md"), "w").write(bt.round(4).to_markdown(index=False) + "\n")
    print(bt.round(4).to_string())


def ood():
    rows = []
    for split in ["id_test", "ood_noise", "ood_map", "ood_agents", "ood_demand"]:
        for exp in ["exp3", "exp4"]:
            df = load_exp(exp, split)
            if not df.empty:
                rows.append(df)
    if not rows:
        return
    df = pd.concat(rows)
    df = df.drop_duplicates(["scenario_id", "policy"])
    s = summary(df, ["split", "policy"], common_only=False)
    s.to_csv(os.path.join(T, "exp4_ood.csv"), index=False)
    piv = s.pivot_table(index="policy", columns="split", values="throughput").round(4)
    piv2 = s.pivot_table(index="policy", columns="split", values="avg_flow_time").round(1)
    piv3 = s.pivot_table(index="policy", columns="split", values="deadline_miss_rate").round(3)
    open(os.path.join(T, "exp4_ood.md"), "w").write(
        "Throughput (tasks/step)\n\n" + piv.to_markdown() + "\n\nAverage flow time (completed tasks)\n\n" + piv2.to_markdown()
        + "\n\nDeadline miss rate\n\n" + piv3.to_markdown() + "\n")
    # relative to hungarian per split
    rel = {}
    for split, d in df.groupby("split"):
        if "hungarian" in set(d.policy):
            pdl = paired_delta(d, "hungarian", "throughput")
            rel[split] = pdl.set_index("policy")["d_throughput"]
    rel = pd.DataFrame(rel)
    open(os.path.join(T, "exp4_ood_paired.md"), "w").write("Paired Δthroughput vs Hungarian on the same scenarios\n\n" + rel.round(4).to_markdown() + "\n")
    print(piv.to_string()); print(rel.round(4).to_string())


def scaling():
    p = os.path.join(ROOT, "results", "raw", "exp5", "scaling.jsonl")
    if not os.path.exists(p):
        return
    df = load_jsonl([p])
    g = df.groupby(["method", "n"]).agg(lat_med=("wall_s", "median"), lat_p95=("wall_s", lambda x: np.percentile(x, 95)),
                                        gap=("gap", "mean"), evals=("evals", "mean")).reset_index()
    g.to_csv(os.path.join(T, "exp5_scaling.csv"), index=False)
    open(os.path.join(T, "exp5_scaling.md"), "w").write(g.round(5).to_markdown(index=False) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for m, s in g.groupby("method"):
        axes[0].plot(s.n, s.lat_med * 1e3, marker="o", label=m)
        axes[1].plot(s.n, s.gap, marker="o", label=m)
    axes[0].set_yscale("log"); axes[0].set_xlabel("agents"); axes[0].set_ylabel("median latency (ms)")
    axes[1].set_yscale("symlog", linthresh=1); axes[1].set_xlabel("agents"); axes[1].set_ylabel("J_cpl gap to best (%)")
    for a in axes:
        a.grid(alpha=.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(PL, "exp5_scaling.png"), dpi=130)
    print(g.round(4).to_string())


if __name__ == "__main__":
    which = sys.argv[1:] or ["exp2", "exp3", "sweep", "ood", "scaling"]
    for w in which:
        {"exp2": exp2, "exp3": exp3, "sweep": sweep, "ood": ood, "scaling": scaling}[w]()
