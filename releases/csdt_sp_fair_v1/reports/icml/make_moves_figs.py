#!/usr/bin/env python
"""Appendix figures: how CSDT-SP's robots move, next to Hungarian, on the three benchmark types.

Instances are chosen by fixed rules (stated in the captions), not by visual appeal:
  static   : the n=16 test instance with the median CSDT-SP gain at independent slip p=0.1 (noise seed 0 shown;
             realised means over the 8 seeds reported)
CSDT-SP is the simulator-blind version (results/raw/csdt_fair/*_config.json): it never reads the noise level.
  lifelong : the bottleneck sweep episode with 24 robots whose throughput gain is closest to that regime's median
  SALT     : coupled grid world, N=21, p=0, evaluation seed 0
Run from the repo root:  envs/main/bin/python reports/icml/make_moves_figs.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
FIG = os.path.join(ROOT, "reports", "icml", "figures")
RAW = os.path.join(ROOT, "results", "raw")

import matplotlib  # noqa: E402
matplotlib.use("pgf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif",
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False,
})
BLUE, ORANGE, RED, INK2 = "#2a78d6", "#eb6834", "#e34948", "#52514e"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SEQ.set_bad("#3a3a38")


def jl(p):
    return pd.DataFrame([json.loads(l) for l in open(p)])


# ----------------------------------------------------------------------------- recording helpers
def run_env(env, decide_fn, horizon):
    """Step a MAPDEnv, recording visits, waits of working robots and deliveries.  decide_fn(env) -> policy."""
    M = env.map
    visits = np.zeros(M.n_free); waits = np.zeros(M.n_free); deliv_t = []
    while env.t < horizon:
        pos0 = env.pos.copy()
        out = env.step(decide_fn(env))
        act = env._last_active
        goals = env._last_goals
        moved = env.pos != pos0
        np.add.at(visits, env.pos, 1)
        w = act & (~moved) & (pos0 != goals)
        np.add.at(waits, pos0[w], 1)
        deliv_t += [env.t] * len(out["delivered"])
        if decide_fn.__dict__.get("stop") and decide_fn.stop(env):
            break
    return visits, waits, np.array(deliv_t)


def to_img(M, vec):
    img = np.full(M.grid.shape, np.nan)
    img[M.cell_rc[:, 0], M.cell_rc[:, 1]] = vec
    return img


def draw_heat(ax, M, visits, waits, title, vmax):
    ax.imshow(to_img(M, visits), cmap=SEQ, vmin=0, vmax=vmax, interpolation="nearest")
    idx = np.where(waits > 0)[0]
    if len(idx):
        rc = M.cell_rc[idx]
        ax.scatter(rc[:, 1], rc[:, 0], s=2.5 + 9 * np.sqrt(waits[idx] / waits.max()), facecolors="none",
                   edgecolors=RED, linewidths=0.6)
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ============================================================================= 1) static
def fig_static():
    import run_exp2_static as e
    from src.environments.mapd import MAPDEnv, Scenario, DONE
    P = 0.1
    spr = jl(os.path.join(RAW, "csdt_fair", "static_realize.jsonl"))
    rv = jl(os.path.join(RAW, "exp2", "realize.jsonl"))
    sp = spr[(spr.label == "SPF") & (spr.n == 16) & (spr.inst < 100) & np.isclose(spr.p, P) & (spr.noise_type == "independent")]
    hu = rv[(rv.label == "hungarian") & (rv.n == 16) & np.isclose(rv.p, P)]
    a = sp.groupby(["map", "inst"]).total_completion.mean(); b = hu.groupby(["map", "inst"]).total_completion.mean()
    gain = (100 * (a / b - 1)).dropna()
    med = gain.median()
    (mp, k) = (gain - med).abs().idxmin()
    n = 16
    sols = json.load(open(os.path.join(RAW, "exp2", "solutions.json")))[f"{mp}|{n}|{k}"]
    y_h = sols["0.0|hungarian|None"]
    asg = jl(os.path.join(RAW, "csdt_fair", "static_assign.jsonl"))
    y_s = asg[(asg["set"] == "test") & (asg.variant == "SPF") & (asg["map"] == mp) & (asg.n == n) & (asg.inst == k)].iloc[0].y
    M, pos, pk, dl = e.instance(mp, n, k)
    m = len(pk); cap = int(4 * M.dist.max())

    def simulate(y, s=0):
        sc = Scenario(f"exp2-{mp}-{n}-{k}", "exp2", 10_000 * k + 100 * s + int(P * 100), M, n, np.asarray(pos), np.asarray(pk),
                      np.asarray(dl), np.zeros(m, int), np.full(m, 10 ** 6), horizon=cap, noise_p=P, noise_type="independent",
                      decision_period=0)
        env = MAPDEnv(sc)
        prop = {i: int(y[i]) for i in range(n) if y[i] < m}
        first = [True]

        def pol(v):
            if first[0]:
                first[0] = False; return prop
            return {}
        assigned = [y[i] for i in range(n) if y[i] < m]

        def dfn(env_):
            return pol
        dfn.stop = lambda env_: all(env_.task_status[t] == DONE for t in assigned)
        vis, wai, _ = run_env(env, dfn, cap)
        ct = sorted(env.task_done_t[t] if env.task_status[t] == DONE else cap for t in assigned)
        return vis, wai, np.array(ct)

    (vh, wh, cth), (vs, ws, cts) = simulate(y_h), simulate(y_s)
    vmax = max(vh.max(), vs.max())
    fig = plt.figure(figsize=(6.6, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.12)
    ax0, ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    draw_heat(ax0, M, vh, wh, f"Hungarian: total {b[(mp, k)]:.0f} steps\\\\(mean of 8 seeds); waits {int(wh.sum())}".replace("\\\\", "; "), vmax)
    draw_heat(ax1, M, vs, ws, f"CSDT-SP: total {a[(mp, k)]:.0f} steps; waits {int(ws.sum())}", vmax)
    ax0.set_title(f"Hungarian: total {b[(mp, k)]:.0f}, waits {int(wh.sum())}", fontsize=7.5, pad=3)
    ax1.set_title(f"CSDT-SP: total {a[(mp, k)]:.0f}, waits {int(ws.sum())}", fontsize=7.5, pad=3)
    q = np.arange(1, len(cth) + 1) / len(cth)
    ax2.step(cth, q, where="post", color=INK2, ls="--", lw=1.3, label="Hungarian")
    ax2.step(cts, q, where="post", color=BLUE, lw=1.6, label="CSDT-SP")
    ax2.set_xlabel("task completion time (steps)"); ax2.set_ylabel("fraction of tasks done")
    ax2.grid(color="#e4e3df", lw=0.5); ax2.legend(frameon=False, loc="lower right")
    ax2.set_title("completion times (noise seed 0)", fontsize=7.5, pad=3)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.17)
    fig.savefig(os.path.join(FIG, "fig_moves_static.pdf")); plt.close(fig)
    return dict(map=mp, inst=int(k), median_gain=float(med), gain=float(gain[(mp, k)]), hung=float(b[(mp, k)]), sp=float(a[(mp, k)]),
                waits_h=int(wh.sum()), waits_s=int(ws.sum()))


# ============================================================================= 2) lifelong
def fig_lifelong():
    from src.data.scenarios import map_registry, scenario_from_dict
    from src.environments.mapd import MAPDEnv
    from src.baselines.assignment import HungarianPolicy
    from src.evaluation.oracle import decision_view
    from src.methods.csdt_policy import make_decider
    e = pd.concat([jl(os.path.join(RAW, "csdt", "episode_test.jsonl")), jl(os.path.join(RAW, "csdt_fair", "episode_test.jsonl"))])
    e = e[e.variant.isin(["hungarian", "SPF"])].copy()
    e["variant"] = e.variant.replace({"SPF": "SP"})
    b = e[(e.split == "sweep") & (e.map_family == "bottleneck") & (e.n_agents == 24)]
    p = b.pivot_table(index="scenario_id", columns="variant", values="throughput")
    gain = 100 * (p.SP / p.hungarian - 1); med = gain.median(); sid = (gain - med).abs().idxmin()
    d = None
    for l in open(os.path.join(ROOT, "datasets", "scenarios", "sweep.jsonl")):
        x = json.loads(l)
        if x["scenario_id"] == sid:
            d = x; break
    sc = scenario_from_dict(d, map_registry())
    M = sc.map
    hp = HungarianPolicy(); hp.reset(sc)
    vh, wh, dh = run_env(MAPDEnv(sc), lambda env: hp, sc.horizon)
    dec = make_decider({"kind": "sp_fair"}, ROOT)
    pcs = {}

    def sp_fn(env):
        if env.is_decision_point():
            prop = dec([decision_view(env)], [sc], pcs)[0]
            return lambda v: prop
        return lambda v: {}
    vs, ws, ds = run_env(MAPDEnv(sc), sp_fn, sc.horizon)
    vmax = max(vh.max(), vs.max())
    fig = plt.figure(figsize=(6.6, 2.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.12)
    ax0, ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    draw_heat(ax0, M, vh, wh, f"Hungarian: {len(dh)} deliveries, waits {int(wh.sum())}", vmax)
    draw_heat(ax1, M, vs, ws, f"CSDT-SP: {len(ds)} deliveries, waits {int(ws.sum())}", vmax)
    t = np.arange(sc.horizon + 1)
    ax2.plot(t, [np.sum(dh <= x) for x in t], color=INK2, ls="--", lw=1.3, label="Hungarian")
    ax2.plot(t, [np.sum(ds <= x) for x in t], color=BLUE, lw=1.6, label="CSDT-SP")
    ax2.set_xlabel("time step"); ax2.set_ylabel("cumulative deliveries")
    ax2.grid(color="#e4e3df", lw=0.5); ax2.legend(frameon=False, loc="upper left")
    ax2.set_title("deliveries over the episode", fontsize=7.5, pad=3)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.17)
    fig.savefig(os.path.join(FIG, "fig_moves_lifelong.pdf")); plt.close(fig)
    return dict(scenario=sid, n=int(sc.n_agents), p=float(sc.noise_p), load=sc.meta.get("load"), median_gain=float(med),
                gain=float(gain[sid]), deliv_h=int(len(dh)), deliv_s=int(len(ds)), waits_h=int(wh.sum()), waits_s=int(ws.sum()))


# ============================================================================= 3) SALT coupled grid world
def fig_salt():
    from src.methods.csdt_salt import CoupledEpisode, GridConfig, NoiseConfig
    from src.methods.csdt_sp import SPConfig, _pair_tensors, decide
    grid = GridConfig(h=11, w=30, horizon=100, goal_bonus=0.0, target_region="last_ten")
    fc = json.load(open(os.path.join(RAW, "csdt_fair", "salt_config.json")))
    N, P, SEED = 21, 0.0, 0

    def run(method):
        ep = CoupledEpisode(grid, NoiseConfig("individual", P), N, SEED)
        traj = [list(ep.pos)]
        while not ep.done():
            if method == "manhattan":
                ep.assign_manhattan()
            else:
                pr = ep.problem(p_model=fc["p_hat"]); pt = _pair_tensors([pr], SPConfig(kernel=fc["kernel"]))[0]
                ep.assign_y(decide(pt, fc["beta_v"], fc["beta_s"], bp=fc["beta_p"])[0])
            ep.step(); traj.append(list(ep.pos))
        return ep, np.array(traj)

    res = {m: run(m) for m in ("manhattan", "sp")}
    fig = plt.figure(figsize=(6.6, 3.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.15, 1], hspace=0.38, wspace=0.18)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
    axc = fig.add_subplot(gs[:, 1])
    cmap = plt.get_cmap("Blues")
    stats = {}
    for ax, (m, name, col, mk) in zip(axs, (("manhattan", "OT + PIBT", ORANGE, "s"), ("sp", "CSDT-SP + PIBT", BLUE, "o"))):
        ep, tr = res[m]
        ax.set_xlim(-0.5, grid.w - 0.5); ax.set_ylim(grid.h - 0.5, -0.5); ax.set_aspect("equal")
        ax.add_patch(plt.Rectangle((grid.w - 10.5, -0.5), 10, grid.h, color="#f1f0ec", lw=0))
        for z in ep.targets:
            ax.plot(z[1], z[0], "s", ms=4.2, mfc="none", mec="#a3a29c", mew=0.6)
        for i in range(N):
            arr = ep.arrival[i]
            c = cmap(0.35 + 0.6 * (arr / grid.horizon)) if arr else RED
            ax.plot(tr[:, i, 1], tr[:, i, 0], color=c, lw=0.7, alpha=0.9)
            fr, fc = tr[-1, i]
            if arr:
                ax.plot(fc, fr, "o", ms=3.2, color=c, mec="white", mew=0.4)
            else:
                ax.plot(fc, fr, "x", ms=4.5, color=RED, mew=1.2)
        reached = sum(ep.reached)
        travel = np.mean([a if a else grid.horizon for a in ep.arrival])
        ax.set_title(f"{name}: {reached}/{N} reached, mean travel {travel:.1f}", fontsize=7.5, pad=3)
        ax.set_xticks([0, 10, 20, 29]); ax.set_yticks([0, 5, 10]); ax.tick_params(length=2)
        stats[m] = dict(reached=int(reached), travel=float(travel))
        cols_ = [ep.targets[[tuple(t) for t in ep.targets].index(tuple(tr[-1, i]))][1] if ep.arrival[i] else None for i in range(N)]
        xs = [ep.goals[i][1] for i in range(N)]
        ys = [ep.arrival[i] if ep.arrival[i] else grid.horizon for i in range(N)]
        axc.scatter(xs, ys, s=14, marker=mk, facecolors=col, edgecolors="white", linewidths=0.4, label=name, zorder=3)
    axc.set_xlabel("target column (deeper $\\rightarrow$)"); axc.set_ylabel("arrival time (100 = never)")
    axc.set_title("arrival time vs.\\ target depth", fontsize=7.5, pad=3)
    axc.grid(color="#e4e3df", lw=0.5); axc.legend(frameon=False, loc="center", fontsize=6.5)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.93, bottom=0.12)
    fig.savefig(os.path.join(FIG, "fig_moves_salt.pdf")); plt.close(fig)
    return stats


if __name__ == "__main__":
    info = dict(static=fig_static(), lifelong=fig_lifelong(), salt=fig_salt())
    json.dump(info, open(os.path.join(FIG, "moves_info.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
