#!/usr/bin/env python
"""Write every table / number macro used by reports/latex/benchmark_report.tex.

    python scripts/build_latex_report.py      # then: cd reports/latex && latexmk -pdf benchmark_report.tex

Reads results/raw/** and results/tables/**; writes reports/latex/generated_bench/*.tex and copies
figures to reports/latex/figure_bench/.  Missing results are rendered as \\pend (red "pending"),
so the PDF can be rebuilt at any time while experiments are still running.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "reports", "latex", "generated_bench")
FIG = os.path.join(ROOT, "reports", "latex", "figure_bench")
RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "results", "tables")
PY = os.path.join(ROOT, "envs", "main", "bin", "python")
os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
PEND = r"\pend"
MACROS = {}


def w(name, body):
    with open(os.path.join(OUT, name + ".tex"), "w") as f:
        f.write(body.rstrip() + "\n")


def f(v, p=1, pm=None, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return PEND
    s = f"{v:.{p}f}"
    if pm is not None and np.isfinite(pm):
        s += f"$_{{\\pm{pm:.{p}f}}}$"
    return s


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def macro(name, value):
    MACROS[name] = value


def jsonl(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as fh:
        return pd.DataFrame([json.loads(l) for l in fh])


# ---------------------------------------------------------------------------------------------- SALT
def salt():
    subprocess.call([PY, os.path.join(ROOT, "scripts", "aggregate_salt.py")], stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL)
    ref = json.load(open(os.path.join(ROOT, "configs", "salt_paper_reference.json")))
    p = os.path.join(TAB, "salt_repro.csv")
    df = pd.read_csv(p, dtype={"p": str}) if os.path.exists(p) else pd.DataFrame()
    cols = [(n, q) for n in ["individual", "local", "global"] for q in ["0", "0.1", "0.25"]]
    methods = [("SALT-Q", "full"), ("SALT-PPO", "full"), ("MAPPO", "20%"), ("IPPO", "20%"), ("QMIX", "20%"), ("VDN", "20%")]
    for metric, key, refkey, prec, tag in [("travel", "travel", "travel_time", 1, "travel"), ("reach", "reach", "reach_pct", 1, "reach")]:
        lines = [r"\begin{tabular}{@{}ll" + "c" * 9 + "@{}}", r"\toprule",
                 r" & & \multicolumn{3}{c}{\textbf{individual}} & \multicolumn{3}{c}{\textbf{local}} & \multicolumn{3}{c}{\textbf{global}} \\",
                 r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
                 r"\textbf{Method} & \textbf{Budget} & $p{=}0$ & $0.1$ & $0.25$ & $p{=}0$ & $0.1$ & $0.25$ & $p{=}0$ & $0.1$ & $0.25$ \\", r"\midrule"]
        for m, b in methods:
            ours, paper = [], []
            for n, q in cols:
                r = df[(df.method == m) & (df.noise == n) & (df.p == q) & (df.budget == b)] if len(df) else df
                if len(r):
                    sd = r[key + "_sd"].values[0]
                    ours.append(f(r[key].values[0], prec, sd if r.seeds.values[0] > 1 else None))
                else:
                    ours.append(PEND)
                paper.append(f"{ref[refkey][m][f'{n}|{q}']:.1f}")
            lines.append(rf"\rowcolor{{oursrow}}{m} & {esc(b)} & " + " & ".join(ours) + r" \\")
            lines.append(r"\quad\emph{paper} & full & " + " & ".join(paper) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        w(f"tab_salt_{tag}", "\n".join(lines))
    # seeds macro
    if len(df):
        s = df[df.method.isin(["SALT-Q", "SALT-PPO"])].groupby("method").seeds.min().to_dict()
        macro("saltSeedsQ", str(s.get("SALT-Q", 0))); macro("saltSeedsPPO", str(s.get("SALT-PPO", 0)))
        d = df[(df.method == "SALT-Q") & (df.budget == "full")]
        macro("saltQmaxAbsDev", f"{np.nanmax(np.abs(d.d_travel.values)):.1f}" if len(d) else PEND)
        d = df[(df.method == "SALT-PPO") & (df.budget == "full")]
        macro("saltPPOmaxAbsDev", f"{np.nanmax(np.abs(d.d_travel.values)):.1f}" if len(d) else PEND)
        macro("saltPPOcells", str(len(d)))
        macro("saltQcells", str(len(df[(df.method == 'SALT-Q') & (df.budget == 'full')])))
    else:
        for k in ["saltSeedsQ", "saltSeedsPPO", "saltQmaxAbsDev", "saltPPOmaxAbsDev", "saltPPOcells", "saltQcells"]:
            macro(k, PEND)
    # milestone table (SALT-PPO / MAPPO interactions to 99%)
    raw = pd.read_csv(os.path.join(TAB, "salt_repro_raw.csv"), dtype={"p": str}) if os.path.exists(os.path.join(TAB, "salt_repro_raw.csv")) else None


def salt_coupled():
    df = jsonl(os.path.join(RAW, "salt_coupled", "eval.jsonl"))
    names = {"saltq_dec": "SALT-Q (trained decoupled, learned-cost OT)",
             "saltq_dec_dist": "SALT-Q policy + Manhattan OT",
             "saltppo_dec": "SALT-PPO (trained decoupled)",
             "saltq_cpl": "SALT-Q trained on coupled experience",
             "hung_pibt": "Manhattan OT + PIBT (coupling-aware)"}
    lines = [r"\begin{tabular}{@{}l c ccc ccc@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{\textbf{Reach rate (\%)} $\uparrow$} & \multicolumn{3}{c}{\textbf{Travel time} $\downarrow$} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"\textbf{Method} & \textbf{Dynamics} & $N{=}7$ & $14$ & $21$ & $N{=}7$ & $14$ & $21$ \\", r"\midrule"]
    for m in ["saltq_dec", "saltq_dec_dist", "saltppo_dec", "saltq_cpl", "hung_pibt"]:
        for cpl in ([False, True] if m != "hung_pibt" else [True]):
            cells_r, cells_t = [], []
            for N in (7, 14, 21):
                g = df[(df.method == m) & (df.coupled == cpl) & (df.N == N) & (df.p == 0.1)] if len(df) else df
                if len(g):
                    per = g.groupby("train_seed")[["reach", "travel"]].mean()
                    sdr = per.reach.std() * 100 if len(per) > 1 else None
                    sdt = per.travel.std() if len(per) > 1 else None
                    cells_r.append(f(100 * g.reach.mean(), 1, sdr)); cells_t.append(f(g.travel.mean(), 1, sdt))
                else:
                    cells_r.append(PEND); cells_t.append(PEND)
            row = (names[m] if (cpl is False or m == "hung_pibt") else "") + " & " + ("coupled" if cpl else "decoupled")
            lines.append(row + " & " + " & ".join(cells_r + cells_t) + r" \\")
        lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_salt_coupled", "\n".join(lines))
    # noise effect at N=14
    lines = [r"\begin{tabular}{@{}l ccc ccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{\textbf{Reach, coupled (\%)}} & \multicolumn{3}{c}{\textbf{Travel, coupled}} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"\textbf{Method ($N{=}14$)} & $p{=}0$ & $0.1$ & $0.25$ & $p{=}0$ & $0.1$ & $0.25$ \\", r"\midrule"]
    for m in ["saltq_dec", "saltppo_dec", "hung_pibt"]:
        cr, ct = [], []
        for q in (0.0, 0.1, 0.25):
            g = df[(df.method == m) & (df.coupled == True) & (df.N == 14) & (df.p == q)] if len(df) else df
            cr.append(f(100 * g.reach.mean(), 1) if len(g) else PEND); ct.append(f(g.travel.mean(), 1) if len(g) else PEND)
        lines.append(names[m].split(" (")[0] + " & " + " & ".join(cr + ct) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_salt_coupled_noise", "\n".join(lines))
    if len(df):
        g = lambda m, c, N: 100 * df[(df.method == m) & (df.coupled == c) & (df.N == N) & (df.p == 0.1)].reach.mean()
        for N in (7, 14, 21):
            macro(f"scCpl{['','','','','','','','Seven','','','','','','','Fourteen','','','','','','','TwentyOne'][N]}", f"{g('saltq_dec', True, N):.1f}")
        macro("scPibtTwentyOne", f"{g('hung_pibt', True, 21):.1f}")
        if len(df[df.method == "saltppo_dec"]):
            macro("scPPOSeven", f"{g('saltppo_dec', True, 7):.1f}"); macro("scPPOFourteen", f"{g('saltppo_dec', True, 14):.1f}")
            macro("scPPOTwentyOne", f"{g('saltppo_dec', True, 21):.1f}")
        macro("scRetrainTwentyOne", f"{g('saltq_cpl', True, 21):.1f}")
        p0 = df[(df.method == "saltq_dec") & (df.coupled == True) & (df.N == 14) & (df.p == 0.0)].reach.mean()
        macro("scZeroNoiseFourteen", f"{100 * p0:.1f}")


# ---------------------------------------------------------------------------------------------- LifelongTA / MBD / TA-RWARE
def lifelongta():
    p = os.path.join(TAB, "lifelongta_repro.csv")
    d = pd.read_csv(p)
    names = {"greedy": "Greedy", "flow_unit": "Flow-Unit", "flow_traffic": "Flow-Traffic", "flow_avgwait": "Flow-AvgWait"}
    lines = [r"\begin{tabular}{@{}l ccc ccc ccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{\textbf{$n=200$}} & \multicolumn{3}{c}{\textbf{$n=400$}} & \multicolumn{3}{c}{\textbf{$n=600$}} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r"\textbf{Method} & ours & paper & $\Delta$ & ours & paper & $\Delta$ & ours & paper & $\Delta$ \\", r"\midrule"]
    for m in ["greedy", "flow_unit", "flow_traffic", "flow_avgwait"]:
        cells = []
        for n in (200, 400, 600):
            r = d[(d.n == n) & (d.method == m)].iloc[0]
            cells += [f"{int(r.ours):,}".replace(",", "{,}"), f"{int(r.paper):,}".replace(",", "{,}"), f"{100 * (r.ours - r.paper) / r.paper:+.1f}\\%"]
        lines.append(names[m] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_lifelongta", "\n".join(lines))
    macro("ltaMaxDev", f"{100 * np.max(np.abs((d.ours - d.paper) / d.paper)):.1f}")


def mbd_table1():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from aggregate_mbd_table1 import PAPER  # noqa
    d = json.load(open(os.path.join(RAW, "discrete_mbd", "table1_repro.json")))
    meths = ["MBD", "CEM", "SMC", "Rounded-MBD", "SA", "LNS"]
    lines = [r"\begin{tabular}{@{}l " + "r" * 6 + " r@{}}", r"\toprule",
             r"\textbf{Problem} & \textbf{MBD} & \textbf{CEM} & \textbf{SMC} & \textbf{Rounded-MBD} & \textbf{SA}$^\dagger$ & \textbf{LNS}$^\dagger$ & \textbf{MBD (paper)} \\", r"\midrule"]
    for key in PAPER:
        if key not in d:
            continue
        ours = {m: np.mean([c for c, _ in d[key][m] if c is not None]) for m in meths}
        best = min(ours.values())
        scale = 10 ** int(np.floor(np.log10(abs(best))))
        cells = []
        for m in meths:
            v = ours[m] / scale
            s = f"{v:.3f}"
            if abs(ours[m] - best) <= 1e-9 * abs(best):
                s = r"\textbf{" + s + "}"
            cells.append(s)
        prob, n, k = key.split("_")
        lines.append(f"{prob} {n[1:]}/{k[1:]} ($\\times10^{{{int(np.log10(scale))}}}$) & " + " & ".join(cells) + f" & {PAPER[key]['MBD'] / scale:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_mbd_table1", "\n".join(lines))
    # runtimes (CPU) for largest
    rt = {m: np.mean([t for _, t in d["UPO_N50_K50"][m]]) for m in meths} if "UPO_N50_K50" in d else {}
    macro("mbdCpuMBD", f"{rt.get('MBD', float('nan')):.1f}"); macro("mbdCpuSMC", f"{rt.get('SMC', float('nan')):.1f}")


def tarware():
    rows = []
    for p in sorted(glob.glob(os.path.join(RAW, "tarware", "*.json"))):
        r = json.load(open(p))
        if len(r) < 50:
            continue
        env = r[0]["env"].replace("tarware-", "").replace("-partialobs-v1", "")
        rows.append((env, r[0]["policy"], np.mean([x["overall_pick_rate"] for x in r]), np.std([x["overall_pick_rate"] for x in r]),
                     np.mean([x["global_return"] for x in r]), np.mean([x["total_deliveries"] for x in r]),
                     np.mean([x["total_clashes"] for x in r]), np.mean([x["total_stucks"] for x in r])))
    # MARL (EPyMARL) final test metrics from sacred
    marl = {}
    for cfgp in glob.glob(os.path.join(RAW, "epymarl", "sacred", "*", "tarware-tiny-3agvs-2pickers-partialobs-v1", "*", "config.json")):
        c = json.load(open(cfgp)); dd = os.path.dirname(cfgp)
        if not os.path.exists(os.path.join(dd, "info.json")):
            continue
        info = json.load(open(os.path.join(dd, "info.json")))
        run = json.load(open(os.path.join(dd, "run.json")))
        if "test_pick_rate_mean" not in info or run.get("status") != "COMPLETED":
            continue
        num = lambda v: v["value"] if isinstance(v, dict) else v  # sacred serialises numpy scalars as dicts
        last3 = lambda k: float(np.mean([num(v) for v in info[k][-3:]])) if k in info else float("nan")
        marl.setdefault(c["name"], []).append((last3("test_pick_rate_mean"), last3("test_return_mean"),
                                               info["test_pick_rate_mean_T"][-1], last3("test_clashes_mean"),
                                               last3("test_deliveries_mean")))
    lines = [r"\begin{tabular}{@{}l l c c c c c@{}}", r"\toprule",
             r"\textbf{Task} & \textbf{Policy} & \textbf{Pick rate} $\uparrow$ & \textbf{Return} $\uparrow$ & \textbf{Deliveries} & \textbf{Clashes} $\downarrow$ & \textbf{Stucks} $\downarrow$ \\", r"\midrule"]
    for env, pol, pr, prs, ret, dl, cl, st in rows:
        lines.append(f"{env} & {'official heuristic' if pol == 'heuristic' else 'random valid action'} & {pr:.2f}$_{{\\pm{prs:.2f}}}$ & {ret:.2f} & {dl:.1f} & {cl:.1f} & {st:.1f} \\\\")
    lines.append(r"\midrule")
    for alg in ["mappo", "ippo", "qmix", "vdn"]:
        if alg in marl:
            v = np.array(marl[alg])
            sd = f"$_{{\\pm{v[:, 0].std():.2f}}}$" if len(v) > 1 else ""
            lines.append(f"tiny-3agvs-2pickers & EPyMARL {alg.upper()} ({len(v)} seed{'s' if len(v) > 1 else ''}, {int(v[0, 2] / 1e6 + .5)}M steps) & {v[:, 0].mean():.2f}{sd} & {v[:, 1].mean():.2f} & {v[:, 4].mean():.1f} & {v[:, 3].mean():.1f} & -- \\\\")
        else:
            lines.append(f"tiny-3agvs-2pickers & EPyMARL {alg.upper()} & {PEND} & {PEND} & -- & -- & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_tarware", "\n".join(lines))


# ---------------------------------------------------------------------------------------------- Exp. 2
def exp2():
    subprocess.call([PY, os.path.join(ROOT, "scripts", "analyze_mapd.py"), "exp2"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    g = pd.read_csv(os.path.join(TAB, "exp2_gaps.csv"))
    gc = g[g.w_conf == 2.0]
    ga = g[g.w_conf == 0.0]
    rows = [("Random", "random", 0), ("Greedy", "greedy", 0), ("Sinkhorn OT", "sinkhorn", 0),
            ("Hungarian (exact for $J_{\\mathrm{add}}$)", "hungarian", 0), ("Congestion-aware Hungarian", "cong_hungarian", 0),
            ("Local swap (from Hungarian)", "local_swap", 102400), ("SA, domain-specific (from Hungarian)", "sa_ds", 102400),
            ("CP-SAT, 120\\,s limit", "exact_cpsat", 0), (None, None, None),
            ("MBD, direct", "sbo_MBD_direct", 102400), ("MBD, priority", "sbo_MBD_priority", 102400),
            ("CEM, direct", "sbo_CEM_direct", 102400), ("CEM, priority", "sbo_CEM_priority", 102400),
            ("SMC, direct", "sbo_SMC_direct", 102400), ("SA, direct (generic)", "sbo_SA_direct", 102400),
            ("LNS, direct", "sbo_LNS_direct", 102400)]

    def cell(df, m, b, n, col="gap"):
        r = df[(df.method == m) & (df.budget == b) & (df.n == n)]
        if not len(r):
            return PEND
        return f(r[col].values[0], 1, r[col + "_sd"].values[0] if col == "gap" else None)

    lines = [r"\begin{tabular}{@{}l c ccc cc c@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{\textbf{Gap to best, $J_{\mathrm{cpl}}$ (\%)} $\downarrow$} & \multicolumn{2}{c}{\textbf{$n{=}16$, smaller budgets}} & \textbf{Wall (s)} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
             r"\textbf{Method} & \textbf{Evals} & $n{=}4$ & $n{=}8$ & $n{=}16$ & $2{,}048$ & $16{,}384$ & $n{=}16$ \\", r"\midrule",
             r"\multicolumn{8}{@{}l}{\emph{Classical, congestion-aware, domain-specific search, exact (CPU)}} \\"]
    for lab, m, b in rows:
        if lab is None:
            lines += [r"\midrule", r"\multicolumn{8}{@{}l}{\emph{Official discrete-mbd sampling-based optimisers (GPU), uniform prior, matched budget}} \\"]
            continue
        ev = gc[(gc.method == m) & (gc.n == 16) & (gc.budget == b)].evals
        evs = ("102k" if b else ("%d" % ev.values[0] if len(ev) and ev.values[0] >= 1 else "--")) if m not in ("local_swap",) else (f"{ev.values[0]:.0f}" if len(ev) else PEND)
        if m == "exact_cpsat":
            evs = "--"
        small = [cell(gc, m, 2048, 16), cell(gc, m, 16384, 16)] if b else ["--", "--"]
        if m == "local_swap":
            small = ["(same)", "(same)"]
        wall = gc[(gc.method == m) & (gc.n == 16) & (gc.budget == b)].wall
        ws = f"{wall.values[0]:.3f}" if len(wall) else PEND
        rc = r"\rowcolor{oursrow}" if m.startswith("sbo_MBD") else ""
        lines.append(rc + f"{lab} & {evs} & {cell(gc, m, b, 4)} & {cell(gc, m, b, 8)} & {cell(gc, m, b, 16)} & {small[0]} & {small[1]} & {ws} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_exp2_gaps", "\n".join(lines))
    # additive table (short)
    lines = [r"\begin{tabular}{@{}l ccc@{}}", r"\toprule", r"\textbf{Method} & $n{=}4$ & $n{=}8$ & $n{=}16$ \\", r"\midrule"]
    for lab, m, b in [("Greedy", "greedy", 0), ("Sinkhorn OT", "sinkhorn", 0), ("Hungarian / CP-SAT", "hungarian", 0),
                      ("MBD, priority (102k)", "sbo_MBD_priority", 102400), ("MBD, direct (102k)", "sbo_MBD_direct", 102400),
                      ("SMC, direct (102k)", "sbo_SMC_direct", 102400)]:
        lines.append(f"{lab} & {cell(ga, m, b, 4)} & {cell(ga, m, b, 8)} & {cell(ga, m, b, 16)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_exp2_additive", "\n".join(lines))
    ex = jsonl(os.path.join(RAW, "exp2", "solve.jsonl"))
    e16 = ex[(ex.method == "exact_cpsat") & (ex.w_conf == 2.0) & (ex.n == 16)]
    macro("cpsatProvenSixteen", f"{100 * e16.proven_optimal.mean():.0f}")
    for m, nm in [("hungarian", "Hung"), ("cong_hungarian", "CongHung"), ("sa_ds", "SA"), ("sbo_MBD_priority", "MBDp"),
                  ("sbo_MBD_direct", "MBDd"), ("sbo_CEM_priority", "CEMp"), ("local_swap", "LS"), ("exact_cpsat", "CPSAT")]:
        b = 102400 if m in ("sa_ds", "sbo_MBD_priority", "sbo_MBD_direct", "sbo_CEM_priority", "local_swap") else 0
        r = gc[(gc.method == m) & (gc.n == 16) & (gc.budget == b)]
        macro(f"gap{nm}Sixteen", f"{r.gap.values[0]:.1f}" if len(r) else PEND)
        r = gc[(gc.method == m) & (gc.n == 8) & (gc.budget == b)]
        macro(f"gap{nm}Eight", f"{r.gap.values[0]:.1f}" if len(r) else PEND)
    # realized
    rel = pd.read_csv(os.path.join(TAB, "exp2_realized.csv")) if os.path.exists(os.path.join(TAB, "exp2_realized.csv")) else None
    corr = pd.read_csv(os.path.join(TAB, "exp2_surrogate_correlation.csv")) if os.path.exists(os.path.join(TAB, "exp2_surrogate_correlation.csv")) else None
    if rel is not None:
        labs = [("greedy", "Greedy"), ("cong_hungarian", "Congestion-aware Hungarian"), ("local_swap_cpl", "Local swap on $J_{\\mathrm{cpl}}$"),
                ("exact_cpl", "CP-SAT optimum of $J_{\\mathrm{cpl}}$"), ("mbd_direct_cpl", "MBD (direct, 102k) on $J_{\\mathrm{cpl}}$")]
        lines = [r"\begin{tabular}{@{}l ccc ccc ccc@{}}", r"\toprule",
                 r" & \multicolumn{3}{c}{\textbf{$n=4$}} & \multicolumn{3}{c}{\textbf{$n=8$}} & \multicolumn{3}{c}{\textbf{$n=16$}} \\",
                 r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
                 r"\textbf{Assignment} & $p{=}0$ & $0.1$ & $0.25$ & $p{=}0$ & $0.1$ & $0.25$ & $p{=}0$ & $0.1$ & $0.25$ \\", r"\midrule"]
        for k, lab in labs:
            cells = []
            for n in (4, 8, 16):
                for q in (0.0, 0.1, 0.25):
                    r = rel[(rel.n == n) & (rel.p == q)]
                    v = r[k].values[0] if len(r) and k in r else np.nan
                    s = f"{v:+.1f}"
                    if v < -0.5:
                        s = r"\textbf{" + s + "}"
                    cells.append(s)
            lines.append(lab + " & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        w("tab_exp2_realized", "\n".join(lines))
    if corr is not None:
        lines = [r"\begin{tabular}{@{}l ccc ccc ccc@{}}", r"\toprule",
                 r" & \multicolumn{3}{c}{\textbf{$n=4$}} & \multicolumn{3}{c}{\textbf{$n=8$}} & \multicolumn{3}{c}{\textbf{$n=16$}} \\",
                 r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
                 r"\textbf{Predictor of realized cost} & $p{=}0$ & $0.1$ & $0.25$ & $p{=}0$ & $0.1$ & $0.25$ & $p{=}0$ & $0.1$ & $0.25$ \\", r"\midrule"]
        for k, lab in [("rho_add", "$J_{\\mathrm{add}}$ (agent$\\to$pickup)"), ("rho_cpl", "$J_{\\mathrm{cpl}}$ (coupled surrogate)"),
                       ("rho_fullpath", "full path length (agent$\\to$pickup$\\to$delivery)")]:
            cells = []
            for n in (4, 8, 16):
                for q in (0.0, 0.1, 0.25):
                    r = corr[(corr.n == n) & (corr.p == q)]
                    cells.append(f"{r[k].values[0]:.2f}" if len(r) else PEND)
            lines.append(lab + " & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        w("tab_exp2_corr", "\n".join(lines))
    # delay over ideal
    dl = os.path.join(TAB, "exp2_delay_over_ideal.md")
    raw = jsonl(os.path.join(RAW, "exp2", "realize.jsonl"))
    if len(raw):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import run_exp2_static as e
        sols = json.load(open(os.path.join(RAW, "exp2", "solutions.json")))
        rows_ = []
        for (mp, n, k), gg in raw[raw.label == "hungarian"].groupby(["map", "n", "inst"]):
            M, pos, pk, dlv = e.instance(mp, int(n), int(k))
            y = np.array(sols[f"{mp}|{n}|{k}"]["0.0|hungarian|None"])
            ideal = sum(M.dist[pos[i], pk[y[i]]] + M.dist[pk[y[i]], dlv[y[i]]] for i in range(int(n)) if y[i] < len(pk))
            for q, gp in gg.groupby("p"):
                rows_.append(dict(map=mp, n=n, p=q, delay=100 * (gp.total_completion.mean() / ideal - 1)))
        dd = pd.DataFrame(rows_)
        lines = [r"\begin{tabular}{@{}l ccc@{}}", r"\toprule", r"\textbf{Instances} & $p{=}0$ & $p{=}0.1$ & $p{=}0.25$ \\", r"\midrule"]
        for n in (4, 8, 16):
            r = dd[dd.n == n].groupby("p").delay.mean()
            lines.append(f"$n={n}$ (all maps) & " + " & ".join(f"{r[q]:.1f}" for q in (0.0, 0.1, 0.25)) + r" \\")
        lines.append(r"\midrule")
        for mp in ["open-16-tr0", "warehouse-16-tr0", "bottleneck-16-tr0", "warehouse-24-ood0", "room-32-32-4"]:
            r = dd[dd["map"] == mp].groupby("p").delay.mean()
            lines.append(esc(mp) + " (all $n$) & " + " & ".join(f"{r[q]:.1f}" for q in (0.0, 0.1, 0.25)) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        w("tab_exp2_delay", "\n".join(lines))
        r16 = dd[dd.n == 16].groupby("p").delay.mean()
        macro("delaySixteenZero", f"{r16[0.0]:.1f}"); macro("delaySixteenHigh", f"{r16[0.25]:.1f}")
        r4 = dd[dd.n == 4].groupby("p").delay.mean()
        macro("delayFourZero", f"{r4[0.0]:.1f}"); macro("delayFourHigh", f"{r4[0.25]:.1f}")


# ---------------------------------------------------------------------------------------------- Exp. 3 / 3b / 4 / 5
POLNAME = {"random": "Random", "greedy": "Greedy", "tp": "Token Passing (TP)", "tpts": "TP with Task Swaps (TPTS)",
           "hungarian": "Hungarian (OT, re-solve)", "hungarian_noreassign": "Hungarian, no reassignment",
           "sinkhorn": "Sinkhorn OT", "hungarian_late": "Hungarian + lateness term", "cong_hungarian": "Congestion-aware Hungarian",
           "flow_unit": "Min-cost flow, unit (LifelongTA-style)", "flow_traffic": "Min-cost flow, traffic (LifelongTA-style)",
           "local_swap:2000": "Local swap on $J_{\\mathrm{cpl}}$ (2k)",
           "salt_lc:checkpoints/learned_cost/lc_s0.pkl": "SALT-style learned cost (s0)",
           "salt_lc:checkpoints/learned_cost/lc_s1.pkl": "SALT-style learned cost (s1)",
           "salt_lc:checkpoints/learned_cost/lc_s2.pkl": "SALT-style learned cost (s2)",
           "sa_ds:5120": "SA domain-specific (5k)", "local_swap:5120": "Local swap (5k)", "exact_cpsat:1": "CP-SAT on $J_{\\mathrm{cpl}}$ (1\\,s)",
           "sbo:MBD:direct:256:20": "MBD direct (5k, GPU)", "sbo:MBD:priority:256:20": "MBD priority (5k, GPU)",
           "sbo:CEM:direct:256:20": "CEM direct (5k, GPU)", "sbo:SA:direct:256:20": "SA generic (5k, GPU)"}
for a in ["mappo", "ippo", "qmix", "vdn"]:
    for s in range(3):
        POLNAME[f"marl:{a}:{s}"] = f"EPyMARL {a.upper()} (s{s})"


def pname(p):
    return POLNAME.get(p, esc(p))


def exp3():
    from src.evaluation.aggregate import load_exp, paired_delta, summary
    df = load_exp("exp3", "id_test")
    if df.empty:
        return
    full = df.groupby("policy").scenario_id.nunique()
    full_pols = full[full >= 500].index.tolist()
    d = df[df.policy.isin(full_pols)]
    s = summary(d, ["policy"]).set_index("policy")
    pdt = paired_delta(d, "hungarian", "throughput").set_index("policy")
    pdf = paired_delta(d, "hungarian", "avg_flow_time_censored").set_index("policy")
    order = [p for p in ["random", "greedy", "tp", "tpts", "hungarian_noreassign", "hungarian", "sinkhorn", "flow_unit", "flow_traffic",
                         "hungarian_late", "cong_hungarian", "local_swap:2000"] if p in s.index]
    order += [p for p in s.index if p.startswith("salt_lc")] + [p for p in s.index if p.startswith("marl:")]
    lines = [r"\begin{tabular}{@{}l ccccc ccc cc@{}}", r"\toprule",
             r"\textbf{Policy} & \textbf{Compl.}$\uparrow$ & \textbf{Thr.}$\uparrow$ & \textbf{Flow}$\downarrow$ & \textbf{Miss}$\downarrow$ & \textbf{Return}$\uparrow$ & \textbf{Confl.}$\downarrow$ & \textbf{Switch}$\downarrow$ & \textbf{Feas.}$\uparrow$ & \textbf{$\Delta$Thr.} & \textbf{$\Delta$Flow} \\",
             r" & & {\scriptsize task/step} & {\scriptsize steps} & & & {\scriptsize $\times10^{-3}$} & & & {\scriptsize vs Hung.} & {\scriptsize vs Hung.} \\", r"\midrule"]
    groups = {"random": "Classical / MAPD heuristics", "hungarian_late": "Congestion- and deadline-aware", "salt_lc": "Learned",
              "marl": None}
    for p in order:
        if p == "hungarian_late":
            lines.append(r"\midrule")
        if p.startswith("salt_lc") and not any(o.startswith("salt_lc") for o in order[:order.index(p)]):
            lines.append(r"\midrule")
        if p.startswith("marl") and not any(o.startswith("marl") for o in order[:order.index(p)]):
            lines.append(r"\midrule")
        r = s.loc[p]
        dthr = pdt.loc[p] if p in pdt.index else None
        dflow = pdf.loc[p] if p in pdf.index else None
        dt = "--" if p == "hungarian" else f"{dthr.d_throughput * 1e3:+.1f}$_{{\\pm{dthr.ci * 1e3:.1f}}}$"
        dfl = "--" if p == "hungarian" else f"{dflow.d_avg_flow_time_censored:+.2f}$_{{\\pm{dflow.ci:.2f}}}$"
        rc = r"\rowcolor{rowgray}" if p == "hungarian" else ""
        lines.append(rc + f"{pname(p)} & {r.completion_rate:.3f} & {r.throughput:.4f} & {r.avg_flow_time:.1f} & {r.deadline_miss_rate:.3f} & {r['return']:.1f} & {1e3 * r.conflict_rate:.2f} & {r.switch_rate:.2f} & {r.feasible_assignment_rate:.2f} & {dt} & {dfl} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_exp3_id", "\n".join(lines))
    macro("idTp", f"{pdf.loc['tp'].d_avg_flow_time_censored:.1f}" if "tp" in pdf.index else PEND)
    macro("idNoReassign", f"{pdf.loc['hungarian_noreassign'].d_avg_flow_time_censored:.1f}" if "hungarian_noreassign" in pdf.index else PEND)
    macro("idFlowTraffic", f"{pdf.loc['flow_traffic'].d_avg_flow_time_censored:.2f}" if "flow_traffic" in pdf.index else PEND)
    # subset (200) table: search / SBO / exact in the loop
    sub_pols = [p for p in df.policy.unique() if p.startswith("sbo:") or p.startswith("sa_ds") or p.startswith("exact") or p == "local_swap:5120"]
    ids = df[df.policy.isin(sub_pols)].scenario_id.unique()
    lines = [r"\begin{tabular}{@{}l c ccc cc@{}}", r"\toprule",
             r"\textbf{Policy (same scenarios)} & \textbf{n} & \textbf{Thr.}$\uparrow$ & \textbf{Flow}$\downarrow$ & \textbf{Miss}$\downarrow$ & \textbf{$\Delta$Flow vs Hung.} & \textbf{Latency mean / P95 (ms)} \\", r"\midrule"]
    if len(ids):
        sd = df[df.scenario_id.isin(ids)]
        common = sd.groupby("scenario_id").policy.nunique()
        for p in ["hungarian", "cong_hungarian", "local_swap:2000"] + sorted(sub_pols):
            g = sd[sd.policy == p]
            if not len(g):
                continue
            both = sd[sd.policy.isin([p, "hungarian"])].pivot_table(index="scenario_id", columns="policy", values="avg_flow_time_censored").dropna()
            dlt = (both[p] - both["hungarian"]) if p != "hungarian" else None
            ds = "--" if dlt is None else f"{dlt.mean():+.2f}$_{{\\pm{1.96 * dlt.std(ddof=1) / np.sqrt(len(dlt)):.2f}}}$"
            lines.append(f"{pname(p)} & {len(g)} & {g.throughput.mean():.4f} & {g.avg_flow_time.mean():.1f} & {g.deadline_miss_rate.mean():.3f} & {ds} & {g.latency_mean_ms.mean():.1f} / {g.latency_p95_ms.mean():.0f} \\\\")
    else:
        lines.append(r"\multicolumn{7}{c}{\pend} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_exp3_search", "\n".join(lines))


def sweep():
    from src.evaluation.aggregate import load_exp
    df = load_exp("exp3b_sweep", "sweep")
    if df.empty:
        w("tab_sweep", r"\pend"); return
    cnt = df.groupby("scenario_id").policy.nunique()
    df = df[df.scenario_id.isin(cnt[cnt == cnt.max()].index)]
    # paired relative throughput vs Hungarian, pooled over repetitions and noise levels (18 scenarios / cell)
    rows = []
    for (mp, n, load), g in df.groupby(["map_name", "n_agents", "load"]):
        piv = g.pivot_table(index="scenario_id", columns="policy", values="throughput")
        h = g[g.policy == "hungarian"]
        for pol in piv.columns:
            if pol == "hungarian":
                continue
            d = (piv[pol] - piv["hungarian"]) / piv["hungarian"] * 100
            rows.append(dict(map=mp, n=n, load=load, policy=pol, mean=d.mean(), ci=1.96 * d.std(ddof=1) / np.sqrt(len(d)),
                             k=len(d), h_thr=h.throughput.mean(), h_stuck=h.stuck_frac.mean(), h_conf=h.conflict_rate.mean()))
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(TAB, "exp3b_paired_vs_hungarian.csv"), index=False)
    lines = [r"\begin{tabular}{@{}l c ccc l c c@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{\textbf{Hungarian}} & \multicolumn{3}{c}{\textbf{Best other policy (paired, pooled over $p$)}} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"\textbf{Map} & \textbf{Agents} & Thr. & Stuck (\%) & Confl.\ ($10^{-3}$) & policy & $\Delta$Thr.\ (\%) & sig. \\", r"\midrule"]
    for mp in ["open-16-tr0", "warehouse-16-tr0", "bottleneck-16-tr0", "room-32-32-4"]:
        for n in (4, 8, 16, 24):
            s_ = r[(r["map"] == mp) & (r.n == n) & (r.load == 1.5)]
            if not len(s_):
                continue
            b = s_.sort_values("mean").iloc[-1]
            sig = r"$\checkmark$" if b["mean"] - b["ci"] > 0 else ""
            lines.append(f"{esc(mp) if n == 4 else ''} & {n} & {b.h_thr:.3f} & {100 * b.h_stuck:.2f} & {1e3 * b.h_conf:.1f} & "
                         f"{pname(b.policy).split(' (')[0]} & {b['mean']:+.1f}$_{{\\pm{b.ci:.1f}}}$ & {sig} \\\\")
        lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_sweep", "\n".join(lines))
    macro("sweepScenarios", str(df.scenario_id.nunique()))
    better = r[r["mean"] - r.ci > 0]; worse = r[r["mean"] + r.ci < 0]
    macro("sweepTests", str(len(r))); macro("sweepSigBetter", str(len(better)))
    macro("sweepSigBetterMax", f"{better['mean'].max():.1f}" if len(better) else "0")
    wc = worse.groupby("policy").size().to_dict()
    for pol, nm in [("cong_hungarian", "Cong"), ("local_swap:2000", "LS"), ("greedy", "Greedy"), ("tp", "TP")]:
        macro(f"sweepWorse{nm}", str(wc.get(pol, 0)))


def ood():
    from src.evaluation.aggregate import load_exp, paired_delta
    parts = []
    for split in ["id_test", "ood_noise", "ood_map", "ood_agents", "ood_demand"]:
        for exp in ["exp3", "exp4"]:
            d = load_exp(exp, split)
            if not d.empty:
                parts.append(d)
    df = pd.concat(parts).drop_duplicates(["scenario_id", "policy"]) if parts else pd.DataFrame()
    pols = ["random", "greedy", "tp", "tpts", "hungarian", "sinkhorn", "flow_unit", "flow_traffic", "cong_hungarian",
            "local_swap:2000", "salt_lc:checkpoints/learned_cost/lc_s0.pkl", "marl:mappo:0", "marl:ippo:0"]
    splits = [("id_test", "ID test"), ("ood_noise", "OOD noise"), ("ood_map", "OOD map"), ("ood_agents", "OOD agents"), ("ood_demand", "OOD demand")]
    lines = [r"\begin{tabular}{@{}l " + "c" * 5 + " " + "c" * 5 + "@{}}", r"\toprule",
             r" & \multicolumn{5}{c}{\textbf{Throughput (task/step)} $\uparrow$} & \multicolumn{5}{c}{\textbf{Deadline miss rate} $\downarrow$} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
             r"\textbf{Policy} & " + " & ".join(s for _, s in splits) + " & " + " & ".join(s for _, s in splits) + r" \\", r"\midrule"]
    for p in pols:
        c1, c2 = [], []
        for sp, _ in splits:
            g = df[(df.policy == p) & (df.split == sp)] if len(df) else df
            n_exp = {"id_test": 500}.get(sp, 200)
            if p.startswith("marl") and sp == "ood_agents":
                c1.append("n/a"); c2.append("n/a"); continue
            if p in ("cong_hungarian", "local_swap:2000") and sp == "ood_agents":
                c1.append("n/r"); c2.append("n/r"); continue
            if len(g) >= 0.95 * n_exp:
                c1.append(f"{g.throughput.mean():.3f}"); c2.append(f"{g.deadline_miss_rate.mean():.3f}")
            else:
                c1.append(PEND); c2.append(PEND)
        lines.append(pname(p) + " & " + " & ".join(c1 + c2) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_ood", "\n".join(lines))
    # relative degradation vs ID (Hungarian-normalised)
    lines = [r"\begin{tabular}{@{}l cccc@{}}", r"\toprule",
             r"\textbf{Policy} & OOD noise & OOD map & OOD agents & OOD demand \\", r"\midrule"]
    for p in pols:
        cells = []
        for sp, _ in splits[1:]:
            d = df[df.split == sp] if len(df) else df
            if len(d) and p in set(d.policy) and "hungarian" in set(d.policy) and len(d[d.policy == p]) >= 190:
                pdl = paired_delta(d[d.policy.isin([p, "hungarian"])], "hungarian", "avg_flow_time_censored").set_index("policy")
                cells.append("--" if p == "hungarian" else f"{pdl.loc[p].d_avg_flow_time_censored:+.2f}")
            else:
                cells.append("n/a" if (p.startswith("marl") and sp == "ood_agents") else
                             "n/r" if (p in ("cong_hungarian", "local_swap:2000") and sp == "ood_agents") else PEND)
        lines.append(pname(p) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_ood_paired", "\n".join(lines))


def scaling():
    df = jsonl(os.path.join(RAW, "exp5", "scaling.jsonl"))
    if df.empty:
        return
    meths = [("hungarian", "Hungarian"), ("sinkhorn", "Sinkhorn"), ("greedy", "Greedy"), ("cong_hungarian", "Cong.-aware Hungarian"),
             ("local_swap_10k", "Local swap ($\\le$10k)"), ("sa_ds_10k", "SA domain-spec.\\ (10k)"),
             ("sbo_MBD_direct_10k", "MBD direct (10k)"), ("sbo_CEM_direct_10k", "CEM direct (10k)"),
             ("sbo_SA_direct_10k", "SA generic (10k)"), ("exact_cpsat_60s", "CP-SAT (60\\,s)")]
    ns = [4, 8, 16, 32, 64]
    lines = [r"\begin{tabular}{@{}l " + "c" * 5 + " " + "c" * 4 + "@{}}", r"\toprule",
             r" & \multicolumn{5}{c}{\textbf{Median latency (ms), CPU, 1 thread}} & \multicolumn{4}{c}{\textbf{Gap to best $J_{\mathrm{cpl}}$ (\%)}} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-10}",
             r"\textbf{Method} & $n{=}4$ & 8 & 16 & 32 & 64$^\ddagger$ & $n{=}4$ & 8 & 16 & 32 \\", r"\midrule"]
    for m, lab in meths:
        lat, gap = [], []
        for n in ns:
            g = df[(df.method == m) & (df.n == n)]
            lat.append(f"{1e3 * g.wall_s.median():.1f}" if len(g) else "--")
        for n in ns[:4]:
            g = df[(df.method == m) & (df.n == n)]
            gap.append(f"{g.gap.mean():.1f}" if len(g) else "--")
        lines.append(lab + " & " + " & ".join(lat + gap) + r" \\")
    b = df.groupby("n").build_s.median()
    lines.append(r"\midrule")
    lines.append(r"\emph{building $J_{\mathrm{cpl}}$ (pairwise conflicts)} & " + " & ".join(f"{1e3 * b[n]:.0f}" if n in b and n <= 32 else "--" for n in ns) + r" & \multicolumn{4}{c}{} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_scaling", "\n".join(lines))


def marl_mapd():
    from src.evaluation.aggregate import load_exp
    df = load_exp("exp3", "id_test")
    lines = [r"\begin{tabular}{@{}l c ccc cc@{}}", r"\toprule",
             r"\textbf{Policy} & \textbf{Seeds} & \textbf{Thr.}$\uparrow$ & \textbf{Flow}$\downarrow$ & \textbf{Miss}$\downarrow$ & \textbf{Feasible assign.}$\uparrow$ & \textbf{Switch}$\downarrow$ \\", r"\midrule"]
    for base in ["hungarian", "tpts"]:
        g = df[df.policy == base]
        if len(g):
            lines.append(f"{pname(base)} & -- & {g.throughput.mean():.4f} & {g.avg_flow_time.mean():.1f} & {g.deadline_miss_rate.mean():.3f} & {g.feasible_assignment_rate.mean():.2f} & {g.switch_rate.mean():.2f} \\\\")
    lines.append(r"\midrule")
    for a in ["mappo", "ippo", "qmix", "vdn"]:
        gs = [df[df.policy == f"marl:{a}:{s}"] for s in range(3)]
        gs = [g for g in gs if len(g) >= 450]
        if not gs:
            lines.append(f"EPyMARL {a.upper()} & 0 & {PEND} & {PEND} & {PEND} & {PEND} & {PEND} \\\\"); continue
        m = lambda k: np.array([g[k].mean() for g in gs])
        fmt = lambda k, p: f"{m(k).mean():.{p}f}" + (f"$_{{\\pm{m(k).std(ddof=1):.{p}f}}}$" if len(gs) > 1 else "")
        lines.append(f"EPyMARL {a.upper()} & {len(gs)} & {fmt('throughput', 4)} & {fmt('avg_flow_time', 1)} & {fmt('deadline_miss_rate', 3)} & {fmt('feasible_assignment_rate', 2)} & {fmt('switch_rate', 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("tab_marl_mapd", "\n".join(lines))


def figures():
    src = os.path.join(ROOT, "results", "plots")
    for fn in ["salt_heatmaps.png", "salt_learning_curves.png", "exp2_gap_vs_budget.png", "exp3b_sweep_relative_throughput.png",
               "exp3b_congestion_scaling.png", "exp5_scaling.png", "fail_mapd_deadlock.png", "fail_salt_coupled.png",
               "fail_exp2_bottleneck.png", "marl_curves_mapd.png", "marl_curves_tarware.png"]:
        p = os.path.join(src, fn)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(FIG, fn))
    # map gallery for the benchmark section
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from src.data.scenarios import map_registry
        reg = map_registry()
        names = ["open-16-tr2", "bottleneck-16-tr1", "warehouse-16-tr0", "dynamic-12-tr0", "warehouse-24-ood0",
                 "room-32-32-4", "maze-32-32-4", "warehouse-10-20-10-2-1_crop0_12_32x32"]
        fig, axes = plt.subplots(1, len(names), figsize=(2.0 * len(names), 2.3))
        for ax, nm in zip(axes, names):
            M = reg[nm]
            img = np.ones((M.H, M.W, 3))
            img[M.grid == 1] = [0.25, 0.25, 0.25]
            rc = M.cell_rc
            pk, dl = set(M.pickup_cells.tolist()), set(M.delivery_cells.tolist())
            if M.family in ("bottleneck", "warehouse") or nm.startswith("warehouse"):
                for c in pk:
                    img[rc[c][0], rc[c][1]] = [0.65, 0.82, 1.0]
                for c in dl:
                    img[rc[c][0], rc[c][1]] = [1.0, 0.75, 0.55]
            ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(nm.replace("_crop0_12_32x32", " (crop)").replace("warehouse-10-20-10-2-1", "MovingAI warehouse"), fontsize=6.5)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "maps.png"), dpi=170)
    except Exception as ex:  # pragma: no cover
        print("map gallery failed", ex)


def main():
    for fn in (salt, salt_coupled, lifelongta, mbd_table1, tarware, exp2, exp3, sweep, ood, scaling, marl_mapd, figures):
        try:
            fn()
        except Exception as ex:
            import traceback
            traceback.print_exc()
            print("FAILED", fn.__name__, ex)
    with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
        for k, v in sorted(MACROS.items()):
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
