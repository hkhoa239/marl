#!/usr/bin/env python
"""Learning curves of EPyMARL runs (from sacred info.json) for MAPD and TA-RWARE.

Outputs results/plots/marl_curves_<env>.png and results/tables/marl_final_<env>.md
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ENVS = {"mapd_train": ["test_return_mean", "test_throughput_mean", "test_feasible_assignment_rate_mean"],
        "tarware-tiny-3agvs-2pickers-partialobs-v1": ["test_return_mean", "test_pick_rate_mean", "test_clashes_mean"]}


def _num(v):
    """sacred serialises numpy scalars as {'py/object': 'numpy.float64', 'value': x}"""
    return v["value"] if isinstance(v, dict) else v


def load(env):
    runs = {}
    for cfgp in glob.glob(os.path.join(ROOT, "results", "raw", "epymarl", "sacred", "*", env, "*", "config.json")):
        d = os.path.dirname(cfgp)
        c = json.load(open(cfgp))
        ip = os.path.join(d, "info.json")
        if not os.path.exists(ip):
            continue
        info = json.load(open(ip))
        if "test_return_mean" not in info:
            continue
        run = json.load(open(os.path.join(d, "run.json")))
        key = (c["name"], c["seed"])
        # keep the most recent run per (alg, seed)
        if key in runs and runs[key][0] > run.get("start_time", ""):
            continue
        runs[key] = (run.get("start_time", ""), info, run.get("status"), c.get("t_max"))
    return runs


def main():
    for env, metrics in ENVS.items():
        runs = load(env)
        if not runs:
            continue
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 3.8))
        colors = {"mappo": "tab:blue", "ippo": "tab:orange", "qmix": "tab:green", "vdn": "tab:red"}
        rows = []
        for (alg, seed), (_, info, status, tmax) in sorted(runs.items()):
            for ax, m in zip(axes, metrics):
                if m in info:
                    y = np.array([_num(v) for v in info[m]], dtype=float); x = np.array(info[m + "_T"][:len(y)], dtype=float)
                    ax.plot(x, y, color=colors.get(alg), alpha=.8, label=f"{alg} s{seed}")
            rows.append((alg, seed, status, info["test_return_mean_T"][-1],
                         *[np.mean([_num(v) for v in info[m][-3:]]) if m in info else np.nan for m in metrics]))
        for ax, m in zip(axes, metrics):
            ax.set_title(m); ax.set_xlabel("env steps (MAPD: decision steps)"); ax.grid(alpha=.3)
        axes[0].legend(fontsize=7)
        tag = "mapd" if env.startswith("mapd") else "tarware"
        fig.suptitle(f"EPyMARL learning curves — {env}")
        fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "plots", f"marl_curves_{tag}.png"), dpi=120)
        lines = ["| alg | seed | status | last test step | " + " | ".join(f"{m} (last 3 evals)" for m in metrics) + " |",
                 "|" + "---|" * (4 + len(metrics))]
        for r in rows:
            lines.append("| " + " | ".join([str(r[0]), str(r[1]), str(r[2]), str(r[3])] + [f"{v:.4f}" for v in r[4:]]) + " |")
        open(os.path.join(ROOT, "results", "tables", f"marl_final_{tag}.md"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
