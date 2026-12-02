#!/usr/bin/env python
"""Figures and LaTeX table bodies for reports/icml/paper.tex, computed from the result files
(no hand-transcribed numbers).  Run from the repo root:  envs/main/bin/python reports/icml/make_assets.py

CSDT-SP here is the simulator-blind version (new_method_requirements.md, R10): it never receives the noise
level, the noise type or the simulator's noise rule.  It uses one generic noise model with one p_hat and one
set of coefficients per benchmark, fitted on pooled validation data (results/raw/csdt_fair/*_config.json).
Results of methods that read the true noise level or the true simulator are not used.
Outputs: reports/icml/figures/*.pdf, reports/icml/generated/*.tex, results/tables/csdt_fair_summary.json."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
HERE = os.path.join(ROOT, "reports", "icml")
FIG = os.path.join(HERE, "figures")
GEN = os.path.join(HERE, "generated")
TAB = os.path.join(ROOT, "results", "tables")
RAW = os.path.join(ROOT, "results", "raw")
FAIR = os.path.join(RAW, "csdt_fair")
os.makedirs(FIG, exist_ok=True); os.makedirs(GEN, exist_ok=True)

import matplotlib  # noqa: E402
matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5, "lines.markersize": 4,
    "grid.color": "#e4e3df", "grid.linewidth": 0.5,
})
# validated categorical slots (dataviz reference palette, light; all-pairs PASS for the first three)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
REF = "#52514e"          # reference line (not a categorical slot), always dashed + direct label
INK2 = "#52514e"
SUMMARY = {}


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def jl(path):
    return pd.DataFrame([json.loads(l) for l in open(path)])


def pm(m, c, d=2, sign=True):
    f = f"{{:{'+' if sign else ''}.{d}f}}"
    return f"{f.format(m)}{{\\scriptsize$\\pm${c:.{d}f}}}"


def bold_if(s, cond):
    return f"\\textbf{{{s}}}" if cond else s


def write(name, body):
    open(os.path.join(GEN, name), "w").write(body + "\n")


FM = json.load(open(os.path.join(FAIR, "mapd_config.json")))
FS = json.load(open(os.path.join(FAIR, "salt_config.json")))
assert FM.get("frozen_at") and FS.get("frozen_at"), "fair configs must be frozen before results are reported"
NT = {"none": "none", "independent": "indep.", "correlated": "zone", "global": "global"}
SETTINGS = [("none", 0.0), ("independent", 0.1), ("independent", 0.25), ("correlated", 0.1), ("correlated", 0.25),
            ("global", 0.1), ("global", 0.25)]


# ============================================================================ static
def static_pivot():
    """Realised total completion per (map, n, inst, p, noise type, seed) x method, test instances only."""
    e2 = jl(os.path.join(RAW, "exp2", "realize.jsonl")); e2["noise_type"] = np.where(e2.p > 0, "independent", "none")
    rc = jl(os.path.join(RAW, "csdt", "realize_common.jsonl"))                 # Exp.-2 labels, zone/global noise
    fa = jl(os.path.join(FAIR, "static_realize.jsonl"))                          # SPF, SPF0
    ra = jl(os.path.join(RAW, "csdt", "realize_assign.jsonl"))                   # noise-free CSDT variants
    ra = ra[ra.label.str.startswith("V1_fullpath|") | ra.label.str.startswith("V2_fluid|linear|1.0|")].copy()
    ra["label"] = np.where(ra.label.str.startswith("V1"), "wholetask", "fluid")
    r = pd.concat([e2, rc, fa, ra], ignore_index=True)
    r = r[r.inst < 100].copy()
    r["noise_type"] = np.where(r.p == 0, "none", r.noise_type)
    key = ["map", "n", "inst", "p", "noise_type", "seed"]
    r = r.drop_duplicates(subset=key + ["label"])
    return r.pivot_table(index=key, columns="label", values="total_completion")


PIV = static_pivot()


def rel_inst(g, a, b):
    """% change of a vs b, paired by seed, averaged per instance (CI over instances)."""
    d = (100 * (g[a] / g[b] - 1)).dropna()
    return d.groupby(level=["map", "inst"]).mean()


def main_static():
    rows = [("Hungarian \\citep{kuhn1955hungarian}", "hungarian"),
            ("Whole-task Hungarian", "wholetask"),
            ("Conflict QAP, CP-SAT", "exact_cpl"),
            ("Conflict QAP, MBD \\citep{lee2026discrete}", "mbd_direct_cpl"),
            ("\\method{} (ours)", "SPF")]
    lines = []
    SUMMARY["static_vs_hungarian"] = {}
    for name, lab in rows:
        cells = []
        for n in (4, 8, 16):
            g = PIV.xs(n, level="n")
            if lab == "hungarian":
                cells.append(f"\\textit{{{g['hungarian'].mean():.0f}}}")
                SUMMARY["static_vs_hungarian"].setdefault("hungarian_abs", {})[n] = float(g["hungarian"].mean())
                continue
            inst = rel_inst(g, lab, "hungarian")
            cells.append(bold_if(pm(inst.mean(), ci(inst), 1), lab == "SPF"))
            SUMMARY["static_vs_hungarian"].setdefault(lab, {})[n] = [float(inst.mean()), float(ci(inst))]
        lines.append(" & ".join([name] + cells) + r" \\")
        if lab == "hungarian":
            lines.append(r"\midrule")
    write("tab_main_static.tex", "\n".join(lines))
    for n in (4, 8, 16):                                     # interaction terms beyond whole-task Hungarian
        inst = rel_inst(PIV.xs(n, level="n"), "SPF", "wholetask")
        SUMMARY.setdefault("static_SPF_vs_wholetask", {})[n] = [float(inst.mean()), float(ci(inst))]


def static_appendix():
    """Per noise setting: CSDT-SP vs its beta = 0 version (same p_hat), and both vs Hungarian."""
    lines = []
    per = {lab: {n: [] for n in (4, 8, 16)} for lab in ("SPF0", "SPF")}
    for nt, p in SETTINGS:
        row = [NT[nt], f"{p:g}"]
        for n in (4, 8, 16):
            g = PIV.xs(n, level="n").xs((p, nt), level=("p", "noise_type"))
            inst = rel_inst(g, "SPF", "SPF0")
            row.append(bold_if(pm(inst.mean(), ci(inst)), inst.mean() + ci(inst) < 0))
            for lab in ("SPF0", "SPF"):
                per[lab][n].append(rel_inst(g, lab, "hungarian").mean())
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\midrule")
    for lab, name in (("SPF0", "SP0 vs.\\ Hungarian"), ("SPF", "\\method{} vs.\\ Hungarian")):
        lines.append(" & ".join([r"\multicolumn{2}{l}{" + name + "}"] + [f"{np.mean(per[lab][n]):+.1f}" for n in (4, 8, 16)]) + r" \\")
    write("tab_static.tex", "\n".join(lines))
    # appendix C: noise-free re-routing fluid and CSDT-SP, both vs whole-task Hungarian
    lines = []
    for lab, name in (("fluid", "Re-routing congested fluid (noise-free)"), ("SPF", "\\method{}")):
        row, sig, tot = [name], 0, 0
        for n in (4, 8, 16):
            ms = []
            for nt, p in SETTINGS:
                g = PIV.xs(n, level="n").xs((p, nt), level=("p", "noise_type"))
                inst = rel_inst(g, lab, "wholetask")
                ms.append(inst.mean()); tot += 1; sig += int(inst.mean() + ci(inst) < 0)
            row.append(f"{min(ms):+.1f} to {max(ms):+.1f}")
        row.append(f"{sig}/{tot}")
        lines.append(" & ".join(row) + r" \\")
    write("tab_reroute.tex", "\n".join(lines))


def fit_table():
    """p_hat selection on pooled validation data: RMSE and coefficients per candidate p_hat."""
    lines = []
    for ph in sorted(float(k) for k in FM["fit_table"]):
        a = FM["fit_table"][str(ph)] if str(ph) in FM["fit_table"] else FM["fit_table"][ph]
        s = FS["fit_table"][str(ph)] if str(ph) in FS["fit_table"] else FS["fit_table"][ph]
        am, sm = abs(ph - FM["p_hat"]) < 1e-9, abs(ph - FS["p_hat"]) < 1e-9
        lines.append(" & ".join([f"{ph:.2f}",
                                 bold_if(f"{a['rmse']:.1f}", am), f"{a['coef'][0]:.2f}", f"{a['coef'][1]:.2f}",
                                 bold_if(f"{s['rmse']:.1f}", sm), f"{s['coef'][0]:.2f}", f"{s['coef'][1]:.2f}",
                                 f"{s['coef'][2]:.1f}"]) + r" \\")
    write("tab_betas.tex", "\n".join(lines))
    SUMMARY["config"] = dict(mapd={k: FM[k] for k in ("kernel", "p_hat", "beta_v", "beta_s", "w_late", "frozen_at")},
                             salt={k: FS[k] for k in ("kernel", "p_hat", "beta_v", "beta_s", "beta_p", "frozen_at")})


# ============================================================================ lifelong
EP = pd.concat([jl(os.path.join(RAW, "csdt", "episode_test.jsonl")), jl(os.path.join(FAIR, "episode_test.jsonl"))],
               ignore_index=True)
EP = EP[EP.variant.isin(["hungarian", "SPF", "SPF0"])]
GROUPS = [("Overload", "ood_demand", None, None), ("Warehouse, $n{=}24$", "sweep", "warehouse", 24),
          ("Warehouse, all $n$", "sweep", "warehouse", None), ("Bottleneck, $n{=}24$", "sweep", "bottleneck", 24),
          ("Bottleneck, all $n$", "sweep", "bottleneck", None), ("Room (MovingAI)", "sweep", "movingai", None),
          ("Open", "sweep", "open", None), ("ID test", "id_test", None, None)]


def ep_table():
    out = []
    for name, split, fam, n in GROUPS:
        es = EP[EP.split == split]
        if fam:
            es = es[es.map_family == fam]
        if n:
            es = es[es.n_agents == n]
        P = {m: es.pivot_table(index="scenario_id", columns="variant", values=m).dropna()
             for m in ("throughput", "avg_flow_time_censored", "deadline_miss_rate")}
        thr = P["throughput"]
        x1 = 100 * (thr["SPF"] / thr["hungarian"] - 1)
        x2 = 100 * (thr["SPF"] / thr["SPF0"] - 1)
        x4 = P["avg_flow_time_censored"]["SPF"] - P["avg_flow_time_censored"]["hungarian"]
        x5 = 100 * (P["deadline_miss_rate"]["SPF"] - P["deadline_miss_rate"]["hungarian"])
        out.append(dict(name=name, k=len(thr), sp_h=(x1.mean(), ci(x1)), sp_sp0=(x2.mean(), ci(x2)),
                        flow=(x4.mean(), ci(x4)), miss=(x5.mean(), ci(x5))))
    lines = []
    sig = lambda t: t[0] - t[1] > 0
    neg = lambda t: t[0] + t[1] < 0
    for r in out:
        lines.append(" & ".join([r["name"], str(r["k"]),
                                 bold_if(pm(*r["sp_h"], d=1), sig(r["sp_h"])),
                                 bold_if(pm(*r["sp_sp0"], d=1), sig(r["sp_sp0"])),
                                 bold_if(pm(*r["flow"], d=1), neg(r["flow"])),
                                 bold_if(pm(*r["miss"], d=1), neg(r["miss"]))]) + r" \\")
    write("tab_episodes.tex", "\n".join(lines))
    SUMMARY["episode_groups"] = {r["name"]: {k: [float(v[0]), float(v[1])] for k, v in r.items() if isinstance(v, tuple)}
                                 | {"k": r["k"]} for r in out}
    return out


def val_lateness():
    """Lateness weight chosen on val_dyn (132 episodes): every candidate, overall and by regime."""
    v = jl(os.path.join(FAIR, "episode_val_dyn.jsonl"))
    h = jl(os.path.join(RAW, "csdt", "episode_val_dyn.jsonl"))
    h = h[h.variant == "hungarian"].set_index("scenario_id")
    lines = []
    for vn, g in sorted(v.groupby("variant"), key=lambda t: float(t[0][5:])):
        w = float(vn[5:])
        g = g.set_index("scenario_id")
        x = 100 * (g.throughput / h.loc[g.index].throughput - 1)
        cells = [f"{w:g}", pm(x.mean(), ci(x), 1)]
        for reg in ("overload", "dense_warehouse"):
            xr = x[g.regime == reg]
            cells.append(pm(xr.mean(), ci(xr), 1))
        dm = 100 * (g.deadline_miss_rate - h.loc[g.index].deadline_miss_rate)
        cells.append(pm(dm.mean(), ci(dm), 1))
        lines.append(" & ".join(bold_if(c, abs(w - FM["w_late"]) < 1e-9) if i == 0 else c for i, c in enumerate(cells)) + r" \\")
    write("tab_val_episodes.tex", "\n".join(lines))


def main_lifelong():
    P1 = {"id_test": os.path.join(RAW, "mapd", "exp3", "id_test"), "ood_demand": os.path.join(RAW, "mapd", "exp4", "ood_demand"),
          "sweep": os.path.join(RAW, "mapd", "exp3b_sweep", "sweep")}
    metrics = ("throughput", "avg_flow_time_censored", "deadline_miss_rate")
    splits = ("id_test", "ood_demand", "sweep")

    def load_policy(split, files):
        """mean over seeds per scenario, restricted to the paired test episodes"""
        ids = set(EP[(EP.split == split) & (EP.variant == "hungarian")].scenario_id)
        dfs = []
        for f in files:
            pth = os.path.join(P1[split], f)
            if os.path.exists(pth):
                d = jl(pth); dfs.append(d[d.scenario_id.isin(ids)][["scenario_id"] + list(metrics)])
        if not dfs:
            return None
        return pd.concat(dfs).groupby("scenario_id")[list(metrics)].mean()

    def mine(split, variant):
        d = EP[(EP.split == split) & (EP.variant == variant)]
        return d.set_index("scenario_id")[list(metrics)]

    seeds = lambda stem, k=3: [f"{stem}_{i}.jsonl" for i in range(k)]
    rows = [("Hungarian / OT \\citep{kuhn1955hungarian}", lambda s: mine(s, "hungarian")),
            ("Sinkhorn / entropic OT \\citep{cuturi2013sinkhorn}", lambda s: load_policy(s, ["sinkhorn.jsonl"])),
            ("Token passing \\citep{ma2017lifelong}", lambda s: load_policy(s, ["tp.jsonl"])),
            ("TPTS \\citep{ma2017lifelong}", lambda s: load_policy(s, ["tpts.jsonl"])),
            ("Flow-based assignment \\citep{zhang2025flow}", lambda s: load_policy(s, ["flow_traffic.jsonl"])),
            ("Discrete MBD on conflict QAP \\citep{lee2026discrete}", lambda s: load_policy(s, ["sbo_MBD_direct_256_20.jsonl"])),
            ("SALT learned cost \\citep{pezzetti2026salt}", lambda s: load_policy(s, [f"salt_lc_checkpoints_learned_cost_lc_s{i}.pkl.jsonl" for i in range(3)])),
            ("MAPPO \\citep{yu2022mappo}", lambda s: load_policy(s, seeds("marl_mappo"))),
            ("QMIX \\citep{rashid2018qmix}", lambda s: load_policy(s, seeds("marl_qmix"))),
            ("\\method{} (ours)", lambda s: mine(s, "SPF"))]
    H = {s: mine(s, "hungarian") for s in splits}
    lines = []
    SUMMARY["lifelong_vs_hungarian"] = {}
    for name, fn in rows:
        cells = {m: [] for m in metrics}
        for s in splits:
            d = fn(s)
            for m in metrics:
                if d is None:
                    cells[m].append("--"); continue
                j = d[[m]].merge(H[s][[m]], left_index=True, right_index=True, suffixes=("", "_h"))
                if name.startswith("Hungarian / OT"):
                    v = H[s][m].mean()
                    cells[m].append(f"\\textit{{{v:.3f}}}" if m == "throughput" else (f"\\textit{{{v:.1f}}}" if m == "avg_flow_time_censored" else f"\\textit{{{100 * v:.1f}}}"))
                    continue
                if m == "throughput":
                    x = 100 * (j[m] / j[m + "_h"] - 1)
                elif m == "deadline_miss_rate":
                    x = 100 * (j[m] - j[m + "_h"])
                else:
                    x = j[m] - j[m + "_h"]
                good = (x.mean() - ci(x) > 0) if m == "throughput" else (x.mean() + ci(x) < 0)
                v = x.mean()
                SUMMARY["lifelong_vs_hungarian"].setdefault(name.split(" \\cite")[0], {})[f"{s}:{m}"] = [float(v), float(ci(x)), int(len(x))]
                cells[m].append(bold_if("0.0" if abs(v) < 0.05 else f"{v:+.1f}", good))
        lines.append(" & ".join([name] + cells["throughput"] + cells["avg_flow_time_censored"] + cells["deadline_miss_rate"]) + r" \\")
        if name.startswith("Hungarian / OT") or name.startswith("QMIX"):
            lines.append(r"\midrule")
    write("tab_main_lifelong.tex", "\n".join(lines))


# ============================================================================ SALT
S_ = jl(os.path.join(RAW, "salt_coupled", "eval.jsonl"))
CS = pd.concat([jl(os.path.join(FAIR, "decoupled.jsonl")), jl(os.path.join(FAIR, "coupled.jsonl"))], ignore_index=True)
SA = pd.concat([S_, CS], ignore_index=True)
SA = SA.groupby(["coupled", "method", "p", "N", "eval_seed"])[["reach", "travel"]].mean().reset_index()
NAMES = {"csdt_fair_sp": "\\method{} + PIBT", "hung_pibt": "OT + PIBT", "saltppo_dec": "SALT-PPO", "saltq_dec": "SALT-Q",
         "saltq_cpl": "SALT-Q (coupled-trained)", "csdt_fair_sp0": "SP0 + PIBT", "saltq_dec_dist": "SALT-Q (distance OT)",
         "csdt_fair_dec": "CSDT ($\\beta{=}0$)"}
THR = [0.70, 0.90, 0.95, 0.99, 1.00]


def milestone(curve, thr):
    """smallest calibration interactions from which every rep holds reach >= thr at this and every larger size"""
    for i in range(len(curve)):
        if all(min(r) >= thr - 1e-12 for _, r in curve[i:]):
            return curve[i][0]
    return None


def milestones_table():
    m = jl(os.path.join(FAIR, "milestones.jsonl"))
    rows = []
    for (p, N), g in list(m.groupby(["p", "N"])) + [((p, "all"), g) for p, g in m.groupby("p")]:
        per = g.groupby(["k", "rep"]).agg(reach=("reach", "mean"), inter=("interactions", "first")).reset_index()
        curve = sorted((float(gk.inter.mean()), list(gk.reach)) for _, gk in per.groupby("k"))
        r = dict(p=p, N=str(N))
        for k, gk in per.groupby("k"):
            r[f"reach_k{k}"] = 100 * gk.reach.mean()
        for t in THR:
            r[f"m{int(round(100 * t))}"] = milestone(curve, t)
        rows.append(r)
    return m, pd.DataFrame(rows)


MS, MT = milestones_table()
PPO_MS = {}
for f in glob.glob(os.path.join(RAW, "salt", "pilot_salt", "saltppo__individual__*", "*", "comparison.json")):
    p_ = f.split("__")[2][1:]
    for x in json.load(open(f)):
        if x.get("sep_reach_stabilization"):
            PPO_MS.setdefault(p_, []).append({k: v["env_interactions"] for k, v in x["sep_reach_stabilization"].items()})


def sci(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "never"
    if v == 0:
        return "0"
    e_ = int(np.floor(np.log10(v))); mnt = v / 10 ** e_
    return f"${mnt:.1f}{{\\times}}10^{{{e_}}}$"


def sci_rng(vals):
    vals = [v for v in vals]
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in vals):
        ok = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        return "never" if not ok else f"{sci(min(ok))}--never"
    a, b = min(vals), max(vals)
    if a == b:
        return sci(a)
    ea, eb = int(np.floor(np.log10(max(a, 1)))), int(np.floor(np.log10(b)))
    if a > 0 and ea == eb:
        return f"${a / 10 ** ea:.1f}$--${b / 10 ** eb:.1f}{{\\times}}10^{{{eb}}}$"
    return f"{sci(a)}--{sci(b)}"


def salt_tables():
    lines = []
    for m in ("csdt_fair_dec", "saltppo_dec", "saltq_dec"):
        row = [NAMES[m]]
        for p in (0.0, 0.1, 0.25):
            for N in (7, 14, 21):
                g = SA[(~SA.coupled) & (SA.method == m) & np.isclose(SA.p, p) & (SA.N == N)]
                row.append(f"{g.travel.mean():.1f}")
        lines.append(" & ".join(row) + r" \\")
    write("tab_salt_dec.tex", "\n".join(lines))
    for metric, fname, fmt in (("reach", "tab_salt_cpl_reach.tex", lambda x: f"{100 * x:.1f}"),
                               ("travel", "tab_salt_cpl_travel.tex", lambda x: f"{x:.1f}")):
        lines = []
        for m in ("csdt_fair_sp", "csdt_fair_sp0", "hung_pibt", "saltppo_dec", "saltq_dec", "saltq_dec_dist", "saltq_cpl"):
            row = [NAMES[m]]
            for p in (0.0, 0.1, 0.25):
                for N in (7, 14, 21):
                    g = SA[(SA.coupled) & (SA.method == m) & np.isclose(SA.p, p) & (SA.N == N)]
                    row.append(fmt(g[metric].mean()) if len(g) else "--")
            lines.append(" & ".join(row) + r" \\")
        write(fname, "\n".join(lines))
    lines = []
    for p in ("0", "0.1", "0.25"):
        vals = [np.nanmean([x.get(t, np.nan) for x in PPO_MS[p]]) for t in ("0.70", "0.90", "0.95", "0.99")]
        r = MT[(np.isclose(MT.p, float(p))) & (MT.N == "all")].iloc[0]
        cvals = [r[f"m{t}"] for t in (70, 90, 95, 99)]
        lines.append(f"{float(p):g} & " + " & ".join(sci(x) for x in vals) + " & " + " & ".join(sci(x) for x in cvals) + r" \\")
    write("tab_milestones.tex", "\n".join(lines))
    lines = []
    for p in (0.0, 0.1, 0.25):
        for N in ("7", "14", "21"):
            r = MT[np.isclose(MT.p, p) & (MT.N == N)].iloc[0]
            lines.append(f"{p:g} & {N} & " + " & ".join(f"{r[f'reach_k{k}']:.1f}" for k in (0, 1, 2, 4, 8, 16, 64, 256)) +
                         " & " + " & ".join(sci(r[f"m{t}"]) for t in (90, 99, 100)) + r" \\")
    write("tab_milestones_full.tex", "\n".join(lines))


def main_salt():
    def val(cpl, m, p, metric):
        g = SA[(SA.coupled == cpl) & (SA.method == m) & np.isclose(SA.p, p)]
        return g[metric].mean() if len(g) else np.nan
    ppo99 = [np.nanmean([x.get("0.99", np.nan) for x in PPO_MS[p]]) for p in ("0", "0.1", "0.25")]
    cs99 = [MT[np.isclose(MT.p, p) & (MT.N == "all")].iloc[0]["m99"] for p in (0.0, 0.1, 0.25)]
    rows = [("SALT-Q \\citep{pezzetti2026salt}", "saltq_dec", "saltq_dec", "--", "never"),
            ("SALT-PPO \\citep{pezzetti2026salt}", "saltppo_dec", "saltppo_dec", sci_rng(ppo99), "never"),
            ("SALT-Q trained on coupled data", None, "saltq_cpl", "--", "never"),
            ("OT + PIBT \\citep{kuhn1955hungarian,okumura2022pibt}", None, "hung_pibt", "--", "never"),
            ("\\method{} (ours)", "csdt_fair_dec", "csdt_fair_sp", "0", sci_rng(cs99))]
    lines = []
    SUMMARY["salt"] = {}
    for name, mdec, mcpl, m99d, m99c in rows:
        c = []
        for p in (0.1, 0.25):
            c.append(f"{val(False, mdec, p, 'travel'):.1f}" if mdec else "--")
        for p in (0.0, 0.1, 0.25):
            v = val(True, mcpl, p, "reach")
            c.append(bold_if(f"{100 * v:.1f}", mcpl == "csdt_fair_sp") if not np.isnan(v) else "--")
        for p in (0.0, 0.1, 0.25):
            v = val(True, mcpl, p, "travel")
            c.append(f"{v:.1f}" if not np.isnan(v) else "--")
        c += [m99d, m99c]
        lines.append(" & ".join([name] + c) + r" \\")
        SUMMARY["salt"][mcpl] = dict(dec_travel={p: val(False, mdec, p, "travel") for p in (0.0, 0.1, 0.25)} if mdec else None,
                                     cpl_reach={p: val(True, mcpl, p, "reach") for p in (0.0, 0.1, 0.25)},
                                     cpl_reach_min=float(SA[(SA.coupled) & (SA.method == mcpl)].groupby(["p", "N"]).reach.mean().min()),
                                     cpl_travel={p: val(True, mcpl, p, "travel") for p in (0.0, 0.1, 0.25)})
        if name.startswith("OT + PIBT"):
            lines.append(r"\midrule")
    SUMMARY["salt"]["milestones_m99_csdt"] = cs99
    SUMMARY["salt"]["milestones_m99_ppo"] = ppo99
    write("tab_main_salt.tex", "\n".join(lines))


# ============================================================================ figures
def fig_occupancy():
    """Fig. 1: qualitative example (simulator-blind model; realised at independent slip 0.1)."""
    from matplotlib.colors import LinearSegmentedColormap
    from src.data.scenarios import map_registry
    from src.methods.csdt import Problem
    from src.methods.csdt_sp import SPBatch, SPConfig
    ex = json.load(open(os.path.join(FIG, "example_instance.json")))
    c0 = ex["candidates"][ex["fig_idx"]]
    M = map_registry()[ex["map"]]
    pos, pk, dl = np.array(c0["pos"]), np.array(c0["pk"]), np.array(c0["dl"])
    pr = Problem(M, 0.0, pos, pk, dl, np.full(2, 1e6), p=ex["p_hat"], noise_type="model")
    rows = [(0, int(pos[i]), int(pk[j]), int(dl[j])) for i in range(2) for j in range(2)]
    act, done, F, ET = SPBatch([pr], rows, SPConfig(kernel=ex["kernel"]), 90).forward()
    act, F = act.cpu().numpy(), F.cpu().numpy()
    grid = M.grid.astype(float)
    nbm = np.where(M.nbrs >= 0, M.nbrs, np.arange(M.n_free)[:, None])
    OPPD = [1, 0, 3, 2]
    betas = ex["beta"]

    def density(y):
        a, b_ = act[y[0]][:, :M.n_free], act[2 + y[1]][:, :M.n_free]
        dens = betas["beta_v"] * (a * b_).sum(0)
        f1, f2 = F[y[0]][:, :M.n_free], F[2 + y[1]][:, :M.n_free]
        for d in range(4):
            hd = (f1[:, :, d] * f2[:, nbm[:, d], OPPD[d]] + f2[:, :, d] * f1[:, nbm[:, d], OPPD[d]]).sum(0) * betas["beta_s"]
            np.add.at(dens, np.arange(M.n_free), 0.5 * hd)
            np.add.at(dens, nbm[:, d], 0.5 * hd)
        img = np.full(grid.shape, np.nan)
        img[M.cell_rc[:, 0], M.cell_rc[:, 1]] = dens
        return img, float(dens.sum())

    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.95))
    cmap = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    cmap.set_bad("#3a3a38")
    dd = [density(c0["y_sp0"]), density(c0["y_sp"])]
    vmax = max(np.nanmax(i) for i, _ in dd)
    Tsel = [min(c0["T"]), c0["T"][[[0, 1], [1, 0]].index(c0["y_sp"])]]
    titles = [f"SP0: travel {Tsel[0]:.1f} + delay {dd[0][1]:.1f}\\\\realised {c0['real_sp0'][0]:.1f}",
              f"CSDT-SP: travel {Tsel[1]:.1f} + delay {dd[1][1]:.1f}\\\\realised {c0['real_sp'][0]:.1f}"]
    for ax, (img, tot), ttl, y in zip(axes, dd, titles, (c0["y_sp0"], c0["y_sp"])):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        for i in range(2):
            r, cc = M.cell_rc[pos[i]]
            ax.plot(cc, r, "o", ms=5, mfc="white", mec="#0b0b0b", mew=0.8)
            ax.text(cc, r, str(i + 1), ha="center", va="center", fontsize=4.5)
            j = y[i]
            r2, c2 = M.cell_rc[pk[j]]; r3, c3 = M.cell_rc[dl[j]]
            ax.plot(c2, r2, "s", ms=4.5, mfc=ORANGE, mec="#0b0b0b", mew=0.6)
            ax.text(c2, r2, str(i + 1), ha="center", va="center", fontsize=4, color="white")
            ax.plot(c3, r3, "^", ms=5, mfc=AQUA, mec="#0b0b0b", mew=0.6)
            ax.text(c3, r3 + 0.15, str(i + 1), ha="center", va="center", fontsize=4, color="#0b0b0b")
        ax.set_title("\\shortstack{" + ttl + "}", fontsize=6.5, pad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.02, wspace=0.06)
    fig.savefig(os.path.join(FIG, "fig_occupancy.pdf")); plt.close(fig)
    res = ex["candidates"]
    SUMMARY["example"] = dict(fig_idx=ex["fig_idx"], T=c0["T"], real_sp0=c0["real_sp0"], real_sp=c0["real_sp"],
                              delay=[dd[0][1], dd[1][1]],
                              n_faster=int(sum(r["real_sp"][0] < r["real_sp0"][0] for r in res)), n=len(res),
                              gaps=[float(r["real_sp0"][0] - r["real_sp"][0]) for r in res])


def fig_salt():
    """Fig. 2: SALT coupled reach vs N (3 panels) + reach vs calibration data (4th panel)."""
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.75), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.35]))
    series = [("csdt_fair_sp", "CSDT-SP + PIBT", BLUE, "o", "-"), ("saltppo_dec", "SALT-PPO", ORANGE, "s", "-"),
              ("saltq_dec", "SALT-Q", AQUA, "^", "-"), ("hung_pibt", "OT + PIBT", REF, "D", "--")]
    for ax, p in zip(axes[:3], (0.0, 0.1, 0.25)):
        for m, name, col, mk, ls in series:
            g = SA[(SA.coupled) & (SA.method == m) & np.isclose(SA.p, p)]
            mean = g.groupby("N").reach.mean() * 100
            err = g.groupby("N").reach.apply(lambda x: ci(x) * 100)
            ax.errorbar(mean.index, mean.values, yerr=err.values, color=col, marker=mk, ls=ls, lw=1.4, ms=3.6,
                        capsize=1.5, elinewidth=0.7, label=name, mec="white", mew=0.5)
        ax.set_title(f"coupled, slip $p={p:g}$")
        ax.set_xticks([7, 14, 21]); ax.set_ylim(40, 103); ax.set_xlabel("agents $N$")
        ax.grid(axis="y")
    axes[0].set_ylabel("reach rate (\\%)")
    axes[1].legend(loc="lower left", frameon=False, handlelength=1.6, borderaxespad=0.2)
    ax = axes[3]
    pc = {0.0: "#86b6ef", 0.1: "#2a78d6", 0.25: "#104281"}
    for p in (0.0, 0.1, 0.25):
        g = MS[np.isclose(MS.p, p)]
        per = g.groupby(["k", "rep"]).agg(reach=("reach", "mean"), inter=("interactions", "first")).reset_index()
        agg = per.groupby("k").agg(r=("reach", "mean"), lo=("reach", "min"), hi=("reach", "max"), x=("inter", "mean")).reset_index()
        x = np.where(agg.x == 0, 3e3, agg.x)
        ax.plot(x, 100 * agg.r, marker="o", color=pc[p], lw=1.4, ms=3.2, label=f"CSDT-SP, $p={p:g}$", mec="white", mew=0.5)
        ax.fill_between(x, 100 * agg.lo, 100 * agg.hi, color=pc[p], alpha=0.12, lw=0)
        fin = SA[(SA.coupled) & (SA.method == "saltppo_dec") & np.isclose(SA.p, p)].reach.mean() * 100
        ax.plot([2.24e8], [fin], marker="s", color=ORANGE, ms=4, ls="none", mec="white", mew=0.5)
    ax.text(1.4e8, 96.5, "SALT-PPO,\nfull training", fontsize=6, color=INK2, ha="right", va="top")
    ax.set_xscale("log"); ax.set_ylim(40, 103); ax.set_xlim(1.5e3, 6e8)
    ax.set_xticks([3e3, 1e4, 1e5, 1e6, 1e7, 1e8]); ax.set_xticklabels(["0", "$10^4$", "$10^5$", "$10^6$", "$10^7$", "$10^8$"])
    ax.set_xlabel("interactions (calibration or training)")
    ax.set_title("reach vs.\\ data (coupled, mean over $N$)")
    ax.grid(axis="y")
    ax.legend(loc="lower left", frameon=False, handlelength=1.4, borderaxespad=0.2)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.25, wspace=0.34)
    fig.savefig(os.path.join(FIG, "fig_salt.pdf")); plt.close(fig)


def fig_episodes(EPT):
    """Fig. 3: lifelong throughput change vs Hungarian by regime (single series)."""
    lab = [r["name"] for r in EPT]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    yy = np.arange(len(EPT))[::-1]
    vals = np.array([r["sp_h"][0] for r in EPT]); errs = np.array([r["sp_h"][1] for r in EPT])
    ax.barh(yy, vals, height=0.55, color=BLUE, xerr=errs, error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor="#52514e"))
    for y_, v, e_ in zip(yy, vals, errs):            # value label right of the error bar (or of zero)
        ax.text(max(v + e_, 0) + 0.4, y_, f"{v:+.1f}", va="center", ha="left", fontsize=6.5, color="#0b0b0b")
    ax.axvline(0, color="#52514e", lw=0.6)
    ax.set_yticks(yy); ax.set_yticklabels(lab)
    ax.set_xlabel("CSDT-SP throughput vs.\\ Hungarian (\\%), 95\\% CI")
    lo = min(0, (vals - errs).min()) - 0.8; hi = (vals + errs).max() + 4.5
    ax.set_xlim(lo, hi)
    ax.grid(axis="x")
    fig.subplots_adjust(left=0.33, right=0.98, top=0.98, bottom=0.19)
    fig.savefig(os.path.join(FIG, "fig_episodes.pdf")); plt.close(fig)


if __name__ == "__main__":
    main_static(); static_appendix(); fit_table()
    EPT = ep_table(); val_lateness(); main_lifelong()
    salt_tables(); main_salt()
    fig_occupancy(); fig_salt(); fig_episodes(EPT)
    with open(os.path.join(GEN, "numbers.tex"), "w") as f:
        f.write(f"\\newcommand{{\\FitPhatMapd}}{{{FM['p_hat']:g}}}\n")
        f.write(f"\\newcommand{{\\FitPhatSalt}}{{{FS['p_hat']:g}}}\n")
    os.makedirs(TAB, exist_ok=True)
    json.dump(SUMMARY, open(os.path.join(TAB, "csdt_fair_summary.json"), "w"), indent=1, default=float)
    print("assets written:", sorted(os.listdir(GEN)), sorted(os.listdir(FIG)))
