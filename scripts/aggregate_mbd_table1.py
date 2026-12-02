#!/usr/bin/env python
"""Compare reduced reproduction of Discrete MBD Table I with the paper (arXiv 2611.13382)."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# paper values (mean cost, already multiplied by the scale factor), N in {10, 50}, K in {10, 50}
PAPER = {
    "UIQP_N10_K10": {"Gurobi": -10.01e2, "CEM": -9.78e2, "SMC": -9.85e2, "Rounded-MBD": -9.73e2, "MBD": -9.84e2},
    "UIQP_N10_K50": {"Gurobi": -2.95e4, "CEM": -2.79e4, "SMC": -2.89e4, "Rounded-MBD": -2.48e4, "MBD": -2.89e4},
    "UIQP_N50_K10": {"Gurobi": -1.17e4, "CEM": -1.14e4, "SMC": -1.18e4, "Rounded-MBD": -0.82e4, "MBD": -1.20e4},
    "UIQP_N50_K50": {"Gurobi": -3.46e5, "CEM": -3.16e5, "SMC": -3.27e5, "Rounded-MBD": -1.67e5, "MBD": -3.54e5},
    "UPO_N10_K10": {"Gurobi": -10.01e5, "CEM": -9.71e5, "SMC": -9.59e5, "Rounded-MBD": -9.22e5, "MBD": -9.80e5},
    "UPO_N10_K50": {"Gurobi": -4.72e9, "CEM": -4.37e9, "SMC": -4.61e9, "Rounded-MBD": -3.03e9, "MBD": -4.67e9},
    "UPO_N50_K10": {"Gurobi": -2.28e6, "CEM": -2.14e6, "SMC": -2.28e6, "Rounded-MBD": -1.11e6, "MBD": -2.36e6},
    "UPO_N50_K50": {"Gurobi": -1.08e10, "CEM": -0.90e10, "SMC": -0.96e10, "Rounded-MBD": -0.23e10, "MBD": -1.12e10},
}
d = json.load(open(os.path.join(ROOT, "results", "raw", "discrete_mbd", "table1_repro.json")))
lines = ["| Problem | Method | Mean cost (ours, 10 inst.) | Mean cost (paper, 50 inst. x 5 seeds) | rank ours | rank paper | runtime CPU (s) |",
         "|---|---|---|---|---|---|---|"]
summary = []
for key in PAPER:
    if key not in d:
        continue
    ours = {m: np.mean([c for c, _ in v if c is not None]) for m, v in d[key].items()}
    rt = {m: np.mean([t for _, t in v]) for m, v in d[key].items()}
    meths = ["MBD", "CEM", "SMC", "Rounded-MBD", "SA", "LNS"]
    ro = {m: r for r, m in enumerate(sorted(meths, key=lambda m: ours[m]), 1)}
    pm = [m for m in ["MBD", "CEM", "SMC", "Rounded-MBD"]]
    rp = {m: r for r, m in enumerate(sorted(pm, key=lambda m: PAPER[key][m]), 1)}
    best_sbo = min(meths, key=lambda m: ours[m])
    summary.append((key, best_sbo, 100 * (ours["MBD"] - ours[best_sbo]) / abs(ours[best_sbo])))
    for m in meths:
        p = PAPER[key].get(m)
        lines.append(f"| {key} | {m} | {ours[m]:.4e} | {'%.3e' % p if p is not None else 'not reported'} | {ro[m]} | "
                     f"{rp.get(m, '–')} | {rt[m]:.3f} |")
lines.append("\nBest sampling-based method per problem (ours) and MBD's relative gap to it:\n")
lines.append("| Problem | best (ours) | MBD gap to best (%) |\n|---|---|---|")
for k, b, g in summary:
    lines.append(f"| {k} | {b} | {g:.2f} |")
md = "\n".join(lines) + "\n"
open(os.path.join(ROOT, "results", "tables", "mbd_table1_repro.md"), "w").write(md)
print(md)
