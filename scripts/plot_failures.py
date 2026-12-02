#!/usr/bin/env python
"""Failure-case visualisations.

  results/plots/fail_mapd_deadlock.png       stuck agents in a Benchmark-B episode (Hungarian + PIBT)
  results/plots/fail_salt_coupled.png        SALT-Q (decoupled-trained) final configuration under blocking
  results/plots/fail_exp2_bottleneck.png     Hungarian vs coupled-optimal assignment paths (Exp. 2)
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PL = os.path.join(ROOT, "results", "plots")


def draw_map(ax, M):
    ax.imshow(M.grid, cmap="Greys", vmin=0, vmax=1.5, origin="upper")
    ax.set_xticks([]); ax.set_yticks([])


def mapd_deadlock():
    from src.data.scenarios import load_split
    from src.environments.mapd import MAPDEnv
    from src.baselines.assignment import make_policy
    scs = load_split(os.path.join(ROOT, "datasets", "scenarios", "id_test.jsonl"), limit=200)
    for sc in scs:
        env = MAPDEnv(sc)
        pol = make_policy("hungarian"); pol.reset(sc)
        snap = None
        while env.t < sc.horizon:
            env.step(pol)
            if env._stuck_flag.sum() >= 2 and snap is None:
                snap = dict(t=env.t, pos=env.pos.copy(), goals=env.goals(), stuck=env._stuck_flag.copy(),
                            dyn=env.dyn.copy(), disabled=(env.disabled_until > env.t).copy(), carrying=env.carrying.copy())
        if snap is None:
            continue
        M = sc.map
        fig, ax = plt.subplots(figsize=(6, 6))
        draw_map(ax, M)
        rc = M.cell_rc
        for d in snap["dyn"]:
            ax.add_patch(plt.Rectangle((rc[d][1] - .5, rc[d][0] - .5), 1, 1, color="orange", alpha=.8))
        for i, (p, g) in enumerate(zip(snap["pos"], snap["goals"])):
            col = "red" if snap["stuck"][i] else ("purple" if snap["disabled"][i] else ("tab:blue" if snap["carrying"][i] >= 0 else "tab:green"))
            ax.plot(rc[p][1], rc[p][0], "o", color=col, ms=11)
            ax.text(rc[p][1], rc[p][0], str(i), color="white", ha="center", va="center", fontsize=7)
            if g != p:
                ax.annotate("", xy=(rc[g][1], rc[g][0]), xytext=(rc[p][1], rc[p][0]),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1, alpha=.6))
        ax.set_title(f"{sc.scenario_id} ({M.name}), t={snap['t']}\nred = stuck >=20 steps, purple = broken down, "
                     f"orange = dynamic obstacle", fontsize=8)
        fig.savefig(os.path.join(PL, "fail_mapd_deadlock.png"), dpi=130, bbox_inches="tight")
        print("deadlock example:", sc.scenario_id, M.name, "t", snap["t"])
        return


def salt_coupled():
    from src.baselines.salt_adapter.coupled import (GridConfig, NoiseConfig, CoupledMultiAgentGrid, _official_rc,
                                                    distinct_targets, distinct_start_rows)
    from salt.q_learning import GoalConditionedTabularQ
    f = sorted(glob.glob(os.path.join(ROOT, "results/raw/salt/pilot_salt/saltq__individual__p0.1__s0/*/individual/Q_sep_individual.npy")))
    if not f:
        return
    q = GoalConditionedTabularQ.load(f[0])
    rc = _official_rc()
    rc.SEP_EVAL_ASSIGNMENT = "learned"
    grid = GridConfig(h=11, w=30, horizon=100, goal_bonus=0.0, target_region="last_ten")
    noise = NoiseConfig("individual", 0.1)
    N = 14
    best = None
    for s in range(50):
        targets = distinct_targets(s, N, 11, 30)
        starts = distinct_start_rows(s, N, 11)
        orig = rc.MultiAgentGrid
        rc.MultiAgentGrid = CoupledMultiAgentGrid
        r = rc.rollout_separation(q, grid, noise, N, targets=targets, rematch_every=1, seed=s, start_rows=starts)
        rc.MultiAgentGrid = orig
        if best is None or r["reach_rate"] < best[1]["reach_rate"]:
            best = (s, r)
    s, r = best
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_xlim(-.5, 29.5); ax.set_ylim(10.5, -.5); ax.set_aspect("equal")
    ax.axvspan(19.5, 29.5, color="khaki", alpha=.3)
    for t in r["targets"]:
        ax.plot(t[1], t[0], "s", mfc="none", mec="k", ms=12)
    arr = r["arrival_times"]
    for i, traj in enumerate(r["trajectories"]):
        tr = np.array(traj)
        col = "tab:green" if arr[i] is not None else "red"
        ax.plot(tr[:, 1], tr[:, 0], "-", color=col, alpha=.4, lw=1)
        ax.plot(tr[-1, 1], tr[-1, 0], "o", color=col, ms=8)
    ax.set_title(f"SALT-Q (trained decoupled) under physical blocking, N={N}, individual p=0.1, eval seed {s}: "
                 f"reach {100 * r['reach_rate']:.0f}%\nsquares = targets, green = reached (frozen, becomes obstacle), "
                 f"red = never reached", fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(os.path.join(PL, "fail_salt_coupled.png"), dpi=130, bbox_inches="tight")
    print("salt coupled example seed", s, r["reach_rate"])


def exp2_bottleneck():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import run_exp2_static as e
    sols = json.load(open(os.path.join(ROOT, "results", "raw", "exp2", "solutions.json")))
    best_key, best_gap = None, -1
    for key, d in sols.items():
        if not key.startswith("bottleneck"):
            continue
        mp, n, k = key.split("|")
        if int(n) != 8:
            continue
        prob, _ = e.build(mp, int(n), int(k), 2.0)
        gh = prob.j_cpl(np.array(d["0.0|hungarian|None"])); ge = prob.j_cpl(np.array(d["2.0|exact_cpsat|None"]))
        if gh - ge > best_gap:
            best_key, best_gap = key, gh - ge
    mp, n, k = best_key.split("|")
    prob, (M, pos, pk, dl) = e.build(mp, int(n), int(k), 2.0)
    d = sols[best_key]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    for ax, (lab, key) in zip(axes, [("Hungarian (optimal for J_add)", "0.0|hungarian|None"),
                                      ("CP-SAT optimum of J_cpl", "2.0|exact_cpsat|None")]):
        y = np.array(d[key])
        draw_map(ax, M)
        rc = M.cell_rc
        occ = {}
        for i in range(prob.n):
            if y[i] >= prob.m:
                continue
            path = prob.paths[i, y[i]]
            path = path[path >= 0]
            for t, c in enumerate(path):
                occ.setdefault((int(c)), []).append(i)
            ax.plot(rc[path][:, 1], rc[path][:, 0], "-", lw=1.5, alpha=.7)
            ax.plot(rc[path[0]][1], rc[path[0]][0], "o", color="k", ms=5)
        hot = [c for c, l in occ.items() if len(set(l)) >= 3]
        for c in hot:
            ax.add_patch(plt.Rectangle((rc[c][1] - .5, rc[c][0] - .5), 1, 1, color="red", alpha=.25))
        ax.set_title(f"{lab}\nJ_add={prob.j_add(y) - max(0, prob.n - prob.m) * 1e3:.0f}  J_cpl={prob.j_cpl(y) - max(0, prob.n - prob.m) * 1e3:.0f}", fontsize=9)
    fig.suptitle(f"Exp. 2 instance {best_key}: shortest timed paths (agent -> pickup -> delivery); red = cells used by >=3 agents", fontsize=9)
    fig.savefig(os.path.join(PL, "fail_exp2_bottleneck.png"), dpi=130, bbox_inches="tight")
    print("exp2 example", best_key, "gap", best_gap)


if __name__ == "__main__":
    os.makedirs(PL, exist_ok=True)
    for f in (mapd_deadlock, salt_coupled, exp2_bottleneck):
        try:
            f()
        except Exception as ex:  # keep going; report
            print("FAILED", f.__name__, repr(ex))
