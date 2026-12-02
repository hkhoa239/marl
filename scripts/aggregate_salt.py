#!/usr/bin/env python
"""Aggregate official-SALT grid-world runs (Benchmark A) and compare with the paper.

Reads results/raw/salt/{validate,pilot_salt,pilot_marl_r1000,final_salt}/<group>__<noise>__p<p>__s<seed>/
Outputs results/tables/salt_repro.{csv,md}, results/tables/salt_milestones.md,
        results/plots/salt_heatmaps.png, results/plots/salt_learning_curves.png
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw", "salt")
REF = json.load(open(os.path.join(ROOT, "configs", "salt_paper_reference.json")))

FILES = {"SALT-Q": "sep_q_metrics.json", "SALT-PPO": "sep_ppo_metrics.json", "MAPPO": "mappo_metrics.json",
         "IPPO": "ippo_metrics.json", "QMIX": "qmix_metrics.json", "VDN": "vdn_metrics.json"}
GROUP_METHODS = {"saltq": ["SALT-Q"], "saltppo": ["SALT-PPO"], "saltppo_r1000": ["SALT-PPO"],
                 "marl": ["MAPPO", "IPPO", "QMIX", "VDN"], "marl_r1000": ["MAPPO", "IPPO", "QMIX", "VDN"]}
BUDGET = {"saltq": "full", "saltppo": "full", "saltppo_r1000": "20%", "marl": "full", "marl_r1000": "20%"}


def collect():
    rows, curves = [], []
    for stage in ("validate", "pilot_salt", "pilot_marl_r1000", "final_salt", "pilot_marl"):
        for d in glob.glob(os.path.join(RAW, stage, "*__*__p*__s*")):
            # completed = DONE marker or the official driver's final comparison.json
            if not (os.path.exists(os.path.join(d, "DONE")) or glob.glob(os.path.join(d, "p*", "comparison.json"))):
                continue
            g, noise, p, s = re.match(r"(.+)__(.+)__p(.+)__s(\d+)$", os.path.basename(d)).groups()
            kd = glob.glob(os.path.join(d, "p*", noise))
            if not kd:
                continue
            kd = kd[0]
            comp = json.load(open(glob.glob(os.path.join(d, "p*", "comparison.json"))[0]))[0]
            for m in GROUP_METHODS[g]:
                f = os.path.join(kd, FILES[m])
                if not os.path.exists(f):
                    continue
                allr = json.load(open(f))["all_seeds"]
                rows.append(dict(stage=stage, group=g, budget=BUDGET[g], method=m, noise=noise, p=p, seed=int(s),
                                 n_eval=len(allr),
                                 reach=100 * np.mean([r["reach_rate"] for r in allr]),
                                 travel=np.mean([r["mean_time_to_reach_including_unreached"] for r in allr]),
                                 ot=np.mean([r["terminal_ot_cost"] for r in allr])))
                # training curves
                if m == "SALT-PPO":
                    tc = comp["sep_train_info_by_method"]["ppo"]["train_metrics"].get("train_curve", [])
                    ms = comp.get("sep_reach_stabilization", {})
                else:
                    key = m.lower() + "_train_by_mode"
                    tb = comp.get(key, {}).get("relative_targets", {})
                    tc = tb.get("train_curve", []) if isinstance(tb, dict) else []
                    ms = comp.get(m.lower() + "_reach_stabilization", {}) if m == "MAPPO" else {}
                if tc:
                    curves.append(dict(stage=stage, method=m, noise=noise, p=p, seed=int(s), budget=BUDGET[g],
                                       x=[c["env_interactions"] for c in tc], y=[c["reach_rate"] for c in tc],
                                       milestones=ms))
    return pd.DataFrame(rows), curves


def main():
    df, curves = collect()
    out_t = os.path.join(ROOT, "results", "tables")
    out_p = os.path.join(ROOT, "results", "plots")
    os.makedirs(out_t, exist_ok=True); os.makedirs(out_p, exist_ok=True)
    df.to_csv(os.path.join(out_t, "salt_repro_raw.csv"), index=False)
    # prefer pilot/final runs over validate when both exist
    main_df = df[df.stage != "validate"]
    agg = main_df.groupby(["method", "budget", "noise", "p"]).agg(
        seeds=("seed", "nunique"), reach=("reach", "mean"), reach_sd=("reach", "std"),
        travel=("travel", "mean"), travel_sd=("travel", "std"), ot=("ot", "mean"), ot_sd=("ot", "std")).reset_index()
    agg["paper_travel"] = [REF["travel_time"].get(m, {}).get(f"{n}|{p}") for m, n, p in zip(agg.method, agg.noise, agg.p)]
    agg["paper_reach"] = [REF["reach_pct"].get(m, {}).get(f"{n}|{p}") for m, n, p in zip(agg.method, agg.noise, agg.p)]
    agg["d_travel"] = agg.travel - agg.paper_travel
    agg.to_csv(os.path.join(out_t, "salt_repro.csv"), index=False)
    lines = ["| Method | Budget | Noise | p | Seeds | Reach % (ours) | Reach % (paper) | Travel (ours) | Travel (paper) | Δ travel | Terminal OT (ours) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {"SALT-Q": 0, "SALT-PPO": 1, "MAPPO": 2, "IPPO": 3, "QMIX": 4, "VDN": 5}
    agg = agg.sort_values(by=["method", "noise", "p"], key=lambda c: c.map(order) if c.name == "method" else c)
    for _, r in agg.iterrows():
        sd = lambda v: "" if pd.isna(v) else f" ± {v:.1f}"
        lines.append(f"| {r.method} | {r.budget} | {r.noise} | {r.p} | {r.seeds} | {r.reach:.1f}{sd(r.reach_sd)} | "
                     f"{r.paper_reach} | {r.travel:.1f}{sd(r.travel_sd)} | {r.paper_travel} | {r.d_travel:+.1f} | "
                     f"{r.ot:.2f}{sd(r.ot_sd)} |")
    md = "\n".join(lines) + "\n\n(± = std across training seeds; each seed pooled over 50 evaluation rollouts.)\n"
    open(os.path.join(out_t, "salt_repro.md"), "w").write(md)
    print(md)

    # milestones (interactions to reach-rate thresholds held 10 consecutive batches)
    ml = ["| Method | Noise | p | Seed | 70% | 90% | 95% | 99% |", "|---|---|---|---|---|---|---|---|"]
    for c in curves:
        ms = c["milestones"]
        if ms:
            f = lambda k: ("%.2e" % ms[k]["env_interactions"]) if k in ms and ms[k]["env_interactions"] == ms[k]["env_interactions"] else "–"
            ml.append(f"| {c['method']} ({c['budget']}) | {c['noise']} | {c['p']} | {c['seed']} | {f('0.70')} | {f('0.90')} | {f('0.95')} | {f('0.99')} |")
    open(os.path.join(out_t, "salt_milestones.md"), "w").write("\n".join(ml) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # learning curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, noise in zip(axes, ["individual", "local", "global"]):
        for c in curves:
            if c["noise"] != noise or c["p"] != "0.1":
                continue
            x = np.array(c["x"]); y = np.convolve(c["y"], np.ones(10) / 10, mode="same")
            ax.plot(x, y, label=f"{c['method']} s{c['seed']} ({c['budget']})", lw=1)
        ax.set_xscale("log"); ax.set_title(f"{noise} noise, p=0.1"); ax.set_xlabel("environment interactions")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("training reach rate (10-batch MA)")
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(list(uniq.values())[:12], list(uniq.keys())[:12], loc="lower center", ncol=6, fontsize=7)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(os.path.join(out_p, "salt_learning_curves.png"), dpi=130)
    # heatmap ours vs paper travel time
    meths = [m for m in ["SALT-Q", "SALT-PPO", "MAPPO", "IPPO", "QMIX", "VDN"] if m in set(agg.method)]
    cols = [(n, p) for n in ["individual", "local", "global"] for p in ["0", "0.1", "0.25"]]
    M_ours = np.full((len(meths), 9), np.nan); M_pap = np.full((len(meths), 9), np.nan)
    for i, m in enumerate(meths):
        for j, (n, p) in enumerate(cols):
            r = agg[(agg.method == m) & (agg.noise == n) & (agg.p == p)]
            if len(r):
                M_ours[i, j] = r.travel.values[0]
            M_pap[i, j] = REF["travel_time"][m][f"{n}|{p}"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.6))
    for ax, M, t in zip(axes, [M_ours, M_pap], ["ours (reproduction)", "paper Fig. 2"]):
        im = ax.imshow(M, cmap="magma_r", vmin=25, vmax=75)
        for i in range(M.shape[0]):
            for j in range(9):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                            color="white" if M[i, j] > 50 else "black")
        ax.set_yticks(range(len(meths))); ax.set_yticklabels(meths)
        ax.set_xticks(range(9)); ax.set_xticklabels([f"{n[:3]}\np={p}" for n, p in cols], fontsize=7)
        ax.set_title(f"Average travel time — {t}")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.savefig(os.path.join(out_p, "salt_heatmaps.png"), dpi=130, bbox_inches="tight")
    print("saved plots")


if __name__ == "__main__":
    main()
