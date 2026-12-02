#!/usr/bin/env python
"""Experiment 5: computational efficiency and scalability of assignment solvers.

Static instances on room-32-32-4 and open-32 (ood pool) with n in {4, 8, 16, 32, 64} agents, m = 1.5n
tasks, 8 instances per n.  Coupled objective J_cpl (w_conf=2, tau=2) for n <= 32; for n = 64 only
additive-cost methods are run (building the pairwise matrix is O((nm)^2)).  Sampling-based solvers
get a matched budget of 10,240 evaluations (256 x 40).  All methods run sequentially in ONE process
(pinned with taskset by the caller) so latencies are comparable with each other; JIT compilation
is excluded (warm-up call per shape).  Also records problem-construction time separately.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "raw", "exp5")


def main():
    from src.data.scenarios import map_registry
    from src.planning import coupled_cost as cc
    from src.baselines.mbd_adapter import padded_solver, pad_problem
    os.makedirs(OUT, exist_ok=True)
    reg = map_registry()
    maps = ["room-32-32-4", "open-32-ood0"]
    f = open(os.path.join(OUT, "scaling.jsonl"), "w")
    for n in [4, 8, 16, 32, 64]:
        m = int(round(1.5 * n))
        coupled = n <= 32
        fns = {}
        if coupled:
            for s, enc in [("MBD", "direct"), ("CEM", "direct"), ("SA", "direct")]:
                fns[f"sbo_{s}_{enc}"] = padded_solver(s, n, m, 256, 40, enc)
        warmed = set()
        for mp in maps:
            M = reg[mp]
            for k in range(4):
                rng = np.random.default_rng(1000 * n + k)
                pos = rng.choice(M.n_free, n, replace=False)
                pk = rng.choice(M.pickup_cells, m); dl = rng.choice(M.delivery_cells, m)
                dl = np.where(dl == pk, (dl + 1) % M.n_free, dl)
                t0 = time.perf_counter()
                prob = cc.build_problem(M, 0, np.arange(n), pos, np.arange(m), pk, dl, np.full(m, 10 ** 6), W=80,
                                        w_conf=2.0 if coupled else 0.0, w_late=0.0)
                build = time.perf_counter() - t0
                res = {}

                def run(name, fn):
                    t = time.perf_counter(); y, ev = fn(); res[name] = (y, time.perf_counter() - t, ev)

                run("hungarian", lambda: (cc.hungarian(prob), 1))
                run("sinkhorn", lambda: (cc.sinkhorn_assign(prob), 1))

                def greedy():
                    D = prob.C[:, :m].copy(); y = np.full(n, m)
                    for _ in range(min(n, m)):
                        i, j = np.unravel_index(np.argmin(D), D.shape); y[i] = j; D[i, :] = np.inf; D[:, j] = np.inf
                    return y, 1
                run("greedy", greedy)
                if coupled:
                    run("cong_hungarian", lambda: cc.congestion_hungarian(prob))
                    y0 = res["hungarian"][0]
                    run("local_swap_10k", lambda: cc.local_swap_search(prob, y0, 10240))
                    run("sa_ds_10k", lambda: cc.simulated_annealing(prob, y0, 10240, np.random.default_rng(k)))
                    P = pad_problem(prob, n, m)
                    for name, fn in fns.items():
                        if name not in warmed:
                            fn(*P, prob.w_conf, 0); warmed.add(name)
                        def sbo(fn=fn):
                            y = fn(*P, prob.w_conf, k)[:n]
                            return np.where(y >= m, m, y), 10240
                        run(name + "_10k", sbo)
                    if n <= 16:
                        run("exact_cpsat_60s", lambda: (cc.exact_cpsat(prob, True, 60.0)[0], 0))
                best = min(prob.objective(y, coupled) for y, _, _ in res.values() if y is not None)
                for name, (y, wall, ev) in res.items():
                    if y is None:
                        continue
                    v = prob.objective(y, coupled)
                    f.write(json.dumps(dict(map=mp, n=n, m=m, inst=k, method=name, wall_s=wall, evals=ev, build_s=build,
                                            coupled=coupled, obj=v, gap=100 * (v - best) / max(best - max(0, n - m) * cc.IDLE_COST, 1))) + "\n")
                f.flush()
                print(n, mp, k, {kk: round(vv[1], 4) for kk, vv in res.items()}, flush=True)
    f.close()


if __name__ == "__main__":
    main()
