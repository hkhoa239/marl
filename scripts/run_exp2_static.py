#!/usr/bin/env python
"""Experiment 2: additive vs coupled assignment costs on static instances.

Instances: maps {open-16, bottleneck-16, warehouse-16, warehouse-24, room-32-32-4}
x n in {4, 8, 12} agents x m = 1.5n tasks x K instances (random positions/tasks).
Objectives: J_add (w_conf=0) and J_cpl (w_conf=2).
Methods: random, greedy, sinkhorn, hungarian (exact for J_add), cong_hungarian,
local_swap / sa_ds (warm-started, budget-limited), official discrete-mbd SBO solvers
(MBD, CEM, SA, SMC, LNS; direct and priority encodings) at matched budgets, and
CP-SAT exact (time-limited; proven-optimal flag recorded).
Realized cost: selected solutions are executed in the MAPD simulator (PIBT +
noise) from the static state, 8 noise seeds x p in {0, .1, .25}; we record the
total completion time of assigned tasks (unfinished -> cap) and conflicts.

    python scripts/run_exp2_static.py --part solve --workers 4
    python scripts/run_exp2_static.py --part realize --workers 6
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "raw", "exp2")

MAPS = ["open-16-tr0", "bottleneck-16-tr0", "warehouse-16-tr0", "warehouse-24-ood0", "room-32-32-4"]
NS = [4, 8, 16]
K_INST = 6
W_CONF = [0.0, 2.0]
BUDGETS = [(128, 16), (512, 32), (2048, 50)]   # Nsample x Ndiffuse = 2048, 16384, 102400
SBO = [("MBD", "direct"), ("MBD", "priority"), ("CEM", "direct"), ("CEM", "priority"),
       ("SA", "direct"), ("SMC", "direct"), ("LNS", "direct")]


def instance(map_name, n, k):
    import zlib
    import numpy as np
    from src.data.scenarios import map_registry
    M = map_registry()[map_name]
    # deterministic across processes (built-in hash() of str is salted per process)
    rng = np.random.default_rng(zlib.crc32(f"{map_name}|{n}|{k}".encode()))
    m = int(round(1.5 * n))
    pos = rng.choice(M.n_free, n, replace=False)
    pk = rng.choice(M.pickup_cells, m)
    dl = rng.choice(M.delivery_cells, m)
    for j in range(m):
        while dl[j] == pk[j]:
            dl[j] = rng.choice(M.delivery_cells)
    return M, pos, pk, dl


def build(map_name, n, k, w):
    from src.planning import coupled_cost as cc
    M, pos, pk, dl = instance(map_name, n, k)
    W = 80 if M.H >= 32 else 48
    deadline = [10 ** 6] * len(pk)  # no lateness term in Exp. 2
    return cc.build_problem(M, 0, list(range(n)), pos, list(range(len(pk))), pk, dl, deadline, W=W,
                            w_conf=w, w_late=0.0), (M, pos, pk, dl)


def offset(prob):
    from src.planning.coupled_cost import IDLE_COST
    return max(0, prob.n - prob.m) * IDLE_COST


def solve_job(args):
    import numpy as np
    from src.planning import coupled_cost as cc
    map_name, n, k = args
    rows, sols = [], {}
    for w in W_CONF:
        prob, _ = build(map_name, n, k, w)
        coupled = w > 0
        rng = np.random.default_rng(k)
        base = dict(map=map_name, n=n, m=prob.m, inst=k, w_conf=w)

        def rec(method, y, evals, wall, budget=None, extra=None):
            r = dict(base, method=method, budget=budget, evals=int(evals), wall_s=wall,
                     obj=prob.objective(y, coupled) - offset(prob), j_add=prob.j_add(y) - offset(prob),
                     j_cpl=prob.j_cpl(y) - offset(prob), dup=prob.dup(y), y=[int(v) for v in y])
            if extra:
                r.update(extra)
            rows.append(r)
            sols[(w, method, budget)] = [int(v) for v in y]

        t = time.perf_counter(); y = rng.permutation(np.r_[np.arange(prob.m), np.full(max(0, prob.n - prob.m), prob.m)])[: prob.n]
        rec("random", y, 1, time.perf_counter() - t)
        t = time.perf_counter()
        D = prob.C[:, :prob.m].copy(); yg = np.full(prob.n, prob.m)
        for _ in range(min(prob.n, prob.m)):
            i, j = np.unravel_index(np.argmin(D), D.shape); yg[i] = j; D[i, :] = np.inf; D[:, j] = np.inf
        rec("greedy", yg, 1, time.perf_counter() - t)
        t = time.perf_counter(); y = cc.sinkhorn_assign(prob); rec("sinkhorn", y, 1, time.perf_counter() - t)
        t = time.perf_counter(); yh = cc.hungarian(prob); rec("hungarian", yh, 1, time.perf_counter() - t)
        t = time.perf_counter(); y, ev = cc.congestion_hungarian(prob); rec("cong_hungarian", y, ev, time.perf_counter() - t)
        for ns, nd in BUDGETS:
            B = ns * nd
            t = time.perf_counter(); y, ev = cc.local_swap_search(prob, yh, B, coupled); rec("local_swap", y, ev, time.perf_counter() - t, B)
            t = time.perf_counter(); y, ev = cc.simulated_annealing(prob, yh, B, rng, coupled=coupled); rec("sa_ds", y, ev, time.perf_counter() - t, B)
        # exact
        t = time.perf_counter()
        y, v, opt = cc.exact_cpsat(prob, coupled, time_limit=120.0)
        rec("exact_cpsat", y, 0, time.perf_counter() - t, extra={"proven_optimal": bool(opt)})
    return rows, sols


def sbo_job(args):
    """All SBO configs for one (n) group so that each JIT shape compiles once per process."""
    import numpy as np
    from src.baselines.mbd_adapter import padded_solver, pad_problem
    n, items = args
    rows = []
    m_max = int(round(1.5 * n))
    for solver, enc in SBO:
        for ns, nd in BUDGETS:
            fn = padded_solver(solver, n, m_max, ns, nd, enc)
            warm = True
            for (map_name, k, w) in items:
                prob, _ = build(map_name, n, k, w)
                coupled = w > 0
                P = pad_problem(prob, n, m_max)
                if warm:  # exclude JIT compilation from timing
                    fn(*P, prob.w_conf, 0); warm = False
                t = time.perf_counter()
                y = fn(*P, prob.w_conf, k)[: prob.n]
                wall = time.perf_counter() - t
                y = np.where(y >= prob.m, prob.m, y)
                rows.append(dict(map=map_name, n=n, m=prob.m, inst=k, w_conf=w, method=f"sbo_{solver}_{enc}",
                                 budget=ns * nd, evals=ns * nd, wall_s=wall,
                                 obj=prob.objective(y, coupled) - offset(prob), j_add=prob.j_add(y) - offset(prob),
                                 j_cpl=prob.j_cpl(y) - offset(prob), dup=prob.dup(y), y=[int(v) for v in y]))
    return rows


def realize_job(args):
    """Execute fixed assignments in the simulator. args = (map, n, k, {label: y})."""
    import numpy as np
    from src.environments.mapd import MAPDEnv, Scenario, DONE
    map_name, n, k, sols = args
    M, pos, pk, dl = instance(map_name, n, k)
    m = len(pk)
    cap = int(4 * M.dist.max())
    rows = []
    for p in (0.0, 0.1, 0.25):
        for s in range(8):
            for label, y in sols.items():
                sc = Scenario(f"exp2-{map_name}-{n}-{k}", "exp2", 10_000 * k + 100 * s + int(p * 100), M, n,
                              np.asarray(pos), np.asarray(pk), np.asarray(dl), np.zeros(m, int), np.full(m, 10 ** 6),
                              horizon=cap, noise_p=p, noise_type="independent" if p > 0 else "none",
                              decision_period=0)
                env = MAPDEnv(sc)
                prop = {i: int(y[i]) for i in range(n) if y[i] < m}
                first = [True]

                def pol(v):
                    if first[0]:
                        first[0] = False
                        return prop
                    return {}
                assigned = [y[i] for i in range(n) if y[i] < m]
                while env.t < cap:
                    env.step(pol)
                    if all(env.task_status[t] == DONE for t in assigned):
                        break
                ct = [env.task_done_t[t] if env.task_status[t] == DONE else cap for t in assigned]
                rows.append(dict(map=map_name, n=n, inst=k, p=p, seed=s, label=label,
                                 total_completion=float(np.sum(ct)), makespan=float(np.max(ct)) if ct else 0.0,
                                 unfinished=int(sum(c == cap for c in ct)), conflicts=int(env.n_conflicts)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["solve", "sbo", "realize"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    insts = [(mp, n, k) for mp in MAPS for n in NS for k in range(K_INST)]
    if a.part == "solve":
        path = os.path.join(OUT, "solve.jsonl")
        allsols = {}
        with Pool(a.workers) as p, open(path, "w") as f:
            for (rows, sols), inst in zip(p.imap(solve_job, insts), insts):
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                allsols["|".join(map(str, inst))] = {f"{w}|{m}|{b}": y for (w, m, b), y in sols.items()}
                print("solved", inst, flush=True)
        json.dump(allsols, open(os.path.join(OUT, "solutions.json"), "w"))
    elif a.part == "sbo":
        path = os.path.join(OUT, "sbo.jsonl")
        groups = []
        for n in NS:
            items = [(mp, k, w) for mp in MAPS for k in range(K_INST) for w in W_CONF]
            # split each n-group into chunks for parallelism (each chunk compiles its own shapes)
            ch = max(1, len(items) // 2)
            for i in range(0, len(items), ch):
                groups.append((n, items[i:i + ch]))
        with Pool(a.workers) as p, open(path, "w") as f:
            for rows in p.imap_unordered(sbo_job, groups):
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                print("sbo group done", len(rows), flush=True)
    else:
        sols = json.load(open(os.path.join(OUT, "solutions.json")))
        sbo = {}
        sbo_path = os.path.join(OUT, "sbo.jsonl")
        if os.path.exists(sbo_path):
            for l in open(sbo_path):
                r = json.loads(l)
                if r["method"] == "sbo_MBD_direct" and r["budget"] == 102400 and r["w_conf"] == 2.0:
                    sbo[f"{r['map']}|{r['n']}|{r['inst']}"] = r["y"]
        jobs = []
        for key, d in sols.items():
            mp, n, k = key.split("|")
            pick = {"hungarian": d["0.0|hungarian|None"], "cong_hungarian": d["2.0|cong_hungarian|None"],
                    "local_swap_cpl": d["2.0|local_swap|102400"], "exact_cpl": d["2.0|exact_cpsat|None"],
                    "greedy": d["0.0|greedy|None"], "random": d["0.0|random|None"]}
            if key in sbo:
                pick["mbd_direct_cpl"] = sbo[key]
            jobs.append((mp, int(n), int(k), pick))
        path = os.path.join(OUT, "realize.jsonl")
        with Pool(a.workers) as p, open(path, "w") as f:
            for rows in p.imap_unordered(realize_job, jobs):
                for r in rows:
                    f.write(json.dumps(r) + "\n")
                f.flush()
        print("realize done")


if __name__ == "__main__":
    main()
