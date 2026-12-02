#!/usr/bin/env python
"""Simulator-blind CSDT-SP: the fair protocol of new_method_requirements.md.

The planner never receives the noise level, the noise type or the simulator's noise rule.  It uses one
generic noise model (an action fails w.p. p_hat and is replaced by a uniformly random action among the
five, stay included) with ONE p_hat and ONE set of encounter coefficients per benchmark, fitted on
validation data pooled over all validation noise conditions, like a learned baseline trained on a pooled
training set.  The lateness term is chosen on validation episodes.  The config is frozen (timestamped)
before any test run; the test parts refuse to run on an unfrozen config.

Parts (outputs in results/raw/csdt_fair/):
  fit             MAPD static val (inst 100-105, candidates and realised costs of results/raw/csdt/):
                  features at each p_hat of P_HAT, pooled NNLS of (beta_v, beta_s), p_hat = argmin SSE
                  -> mapd_config.json (unfrozen)
  static_assign   val + test static instances: SPF (fitted betas) and SPF0 (beta = 0) at p_hat; one
                  decision per instance (it does not depend on the true noise) -> static_assign.jsonl
  static_realize  realise them on the Exp.-2 seeds (paired with Hungarian etc.) -> static_realize.jsonl
  select_late     val_dyn episodes (episode_val_dyn.jsonl, run by csdt_fair_chain.sh for each w_late):
                  w_late = argmax mean throughput ratio vs Hungarian; freezes mapd_config.json
  salt_fit        SALT coupled grid, val seeds 1000-1029: noise-blind candidates (p = 0 model), realised
                  under every val noise level (8 noise seeds), features at each p_hat, pooled NNLS of
                  (beta_v, beta_s, beta_p), p_hat = argmin SSE -> salt_config.json (frozen)
  salt_decoupled  official decoupled env, eval seeds 0-49, noisy-time Hungarian at p_hat -> decoupled.jsonl
  salt_coupled    coupled env, eval seeds 0-49: SPF / SPF0 + PIBT -> coupled.jsonl
  salt_milestones calibration-size study: subsample k pooled val rows, refit p_hat and betas on them,
                  evaluate coupled reach on eval seeds 0-19 -> milestones.jsonl
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(ROOT, "results", "raw", "csdt_fair")
OLD = os.path.join(ROOT, "results", "raw", "csdt")
P_HAT = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25)
KERNEL = "generic"
PS = (0.0, 0.1, 0.25)
SETTINGS_TEST = [(p, "independent") for p in PS] + [(p, nt) for p in (0.1, 0.25) for nt in ("correlated", "global")]
SALT_GRID = dict(h=11, w=30, horizon=100, goal_bonus=0.0, target_region="last_ten")
SALT_NS = (7, 14, 21)
SALT_VAL = range(1000, 1030)
NOISE_REPS = 8


def _jl(path):
    return [json.loads(l) for l in open(path)]


def _nnls_select(df, cols, target="real"):
    """Pooled NNLS per p_hat; returns (best p_hat, coefficients, table of SSE per p_hat)."""
    import numpy as np
    from scipy.optimize import nnls
    table = {}
    for ph, g in df.groupby("p_hat"):
        c, _ = nnls(g[cols].values, (g[target] - g["T"]).values)
        res = g[target] - g["T"] - g[cols].values @ c
        table[float(ph)] = dict(coef=[float(x) for x in c], sse=float((res ** 2).sum()), n=int(len(g)),
                                rmse=float(np.sqrt((res ** 2).mean())))
    best = min(table, key=lambda k: table[k]["sse"])
    return best, table[best]["coef"], table


# ----------------------------------------------------------------------------- MAPD (static + lifelong)
def part_fit(a):
    import numpy as np
    import pandas as pd
    import run_csdt_exp as X
    from src.methods.csdt_sp import SPConfig, _pair_tensors, objective
    cand = {tuple(r["key"]): r["sols"] for r in _jl(os.path.join(OLD, "val_candidates.jsonl"))}
    real = pd.DataFrame(_jl(os.path.join(OLD, "realize_val.jsonl")))
    means = real.groupby(["map", "n", "inst", "p", "label"]).total_completion.mean()
    keys = sorted(cand)
    rows = []
    for ph in P_HAT:
        probs = [X.make_problem(mp, n, k, ph, "model") for (mp, n, k) in keys]
        pts = _pair_tensors(probs, SPConfig(kernel=KERNEL))
        for key, pr, pt in zip(keys, probs, pts):
            m = len(pr.task_p)
            for lab, y in cand[key].items():
                y = np.minimum(np.asarray(y), m)
                T, ev, es = objective(pt, y, 1, 1, parts=True)
                for p in PS:                                  # pooled over the true validation noise levels
                    rows.append(dict(p_hat=ph, map=key[0], n=key[1], inst=key[2], p=p, label=lab, T=float(T),
                                     Ev=float(ev), Es=float(es), real=float(means.loc[(key[0], key[1], key[2], p, lab)])))
        print("features p_hat", ph, flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    df.to_csv(os.path.join(OUT, "mapd_val_features.csv"), index=False)
    best, coef, table = _nnls_select(df, ["Ev", "Es"])
    cfg = dict(benchmark="mapd", kernel=KERNEL, p_hat=best, beta_v=coef[0], beta_s=coef[1], w_late=None,
               fit_table=table, fit_data="static val inst 100-105, candidates x true p in {0,.1,.25} (independent)",
               frozen_at=None)
    json.dump(cfg, open(os.path.join(OUT, "mapd_config.json"), "w"), indent=1)
    for ph, t in table.items():
        print(f"p_hat {ph:.2f}  rmse {t['rmse']:.3f}  coef {np.round(t['coef'], 3)}", flush=True)
    print("selected p_hat", best, "beta", coef, flush=True)


def _mapd_cfg(require_frozen=False):
    c = json.load(open(os.path.join(OUT, "mapd_config.json")))
    if require_frozen and not c.get("frozen_at"):
        raise SystemExit("mapd_config.json is not frozen: run select_late on validation first")
    return c


def part_static_assign(a):
    import run_csdt_exp as X
    from src.methods.csdt_sp import SPConfig, _pair_tensors, decide
    c = _mapd_cfg()
    with open(os.path.join(OUT, "static_assign.jsonl"), "w") as f:
        for set_name in ("val", "test"):
            keys = X.all_instances(set_name == "val")
            probs = [X.make_problem(mp, n, k, c["p_hat"], "model") for (mp, n, k) in keys]
            t = time.time()
            pts = _pair_tensors(probs, SPConfig(kernel=c["kernel"]))
            tt = (time.time() - t) / len(probs)
            for vname, (bv, bs) in (("SPF", (c["beta_v"], c["beta_s"])), ("SPF0", (0.0, 0.0))):
                for key, pt in zip(keys, pts):
                    t1 = time.time()
                    y, info = decide(pt, bv, bs)
                    f.write(json.dumps(dict(set=set_name, variant=vname, map=key[0], n=key[1], inst=key[2],
                                            y=[int(v) for v in y], src=info["src"], tensor_s=tt,
                                            decide_s=time.time() - t1, p_hat=c["p_hat"], beta_v=bv, beta_s=bs)) + "\n")
            print("static assign", set_name, len(keys), f"{time.time() - t:.1f}s", flush=True)


def part_static_realize(a):
    import run_csdt_exp as X
    rows = _jl(os.path.join(OUT, "static_assign.jsonl"))
    jobs = {}
    for r in rows:
        jobs.setdefault((r["set"], r["map"], r["n"], r["inst"]), {})[r["variant"]] = r["y"]
    jl = []
    for (st, mp, n, k), sols in sorted(jobs.items()):
        if st == "val":
            jl.append((mp, n, k, sols, list(PS), ["independent"]))
        else:
            jl.append((mp, n, k, sols, list(PS), ["independent"]))
            jl.append((mp, n, k, sols, [0.1, 0.25], ["correlated", "global"]))
    print("realize jobs", len(jl), flush=True)
    with Pool(a.workers) as pool, open(os.path.join(OUT, "static_realize.jsonl"), "w") as f:
        for out in pool.imap_unordered(X._realize_job, jl):
            for r in out:
                f.write(json.dumps(r) + "\n")
            f.flush()


def part_select_late(a):
    import numpy as np
    import pandas as pd
    c = _mapd_cfg()
    ep = pd.DataFrame(_jl(os.path.join(OUT, "episode_val_dyn.jsonl")))
    hung = pd.DataFrame([r for r in _jl(os.path.join(OLD, "episode_val_dyn.jsonl")) if r["variant"] == "hungarian"])
    h = hung.set_index("scenario_id").throughput
    scores = {}
    for v, g in ep.groupby("variant"):
        if not v.startswith("SPF_l"):
            continue
        g = g.set_index("scenario_id")
        ratio = 100 * (g.throughput / h.loc[g.index] - 1)
        scores[float(v[5:])] = dict(thr_pct=float(ratio.mean()), ci=float(1.96 * ratio.std(ddof=1) / np.sqrt(len(ratio))),
                                    n=int(len(ratio)))
    best = max(scores, key=lambda w: scores[w]["thr_pct"])
    for w, s in sorted(scores.items()):
        print(f"w_late {w}: throughput {s['thr_pct']:+.2f} +- {s['ci']:.2f} % vs Hungarian (val_dyn, n={s['n']})")
    c["w_late"] = best
    c["late_selection"] = dict(criterion="mean per-episode throughput change vs Hungarian on val_dyn",
                               scores={str(k): v for k, v in scores.items()})
    c["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(c, open(os.path.join(OUT, "mapd_config.json"), "w"), indent=1)
    print("selected w_late", best, "-> config frozen", c["frozen_at"])


# ----------------------------------------------------------------------------- SALT benchmark
def _salt_cands(ep, pt0, rng):
    """Noise-blind calibration candidates: Manhattan Hungarian, p = 0 model decisions, random swaps."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from src.methods.csdt_sp import decide
    n = ep.N
    act, free_t = ep.decision_sets()
    C = np.array([[abs(ep.pos[i][0] - z[0]) + abs(ep.pos[i][1] - z[1]) for z in free_t] for i in act])
    r, c = linear_sum_assignment(C)
    yh = np.empty(n, int); yh[r] = c
    cands = {"hung_manhattan": yh, "sp0_det": decide(pt0, 0, 0)[0]}
    for bv, bs, bp in ((0.1, 4.0, 1.0), (0.1, 4.0, 4.0), (0.5, 8.0, 8.0), (0.1, 16.0, 16.0)):
        cands[f"spdet_{bv}_{bs}_{bp}"] = decide(pt0, bv, bs, bp=bp)[0]
    for k in range(5):
        y = yh.copy()
        for _ in range(1 + k % 3):
            i, j = rng.choice(n, 2, replace=False); y[i], y[j] = y[j], y[i]
        cands[f"swap{k}"] = y
    return cands


def _salt_realize(a):
    import numpy as np
    from src.methods.csdt_salt import CoupledEpisode, GridConfig, NoiseConfig
    N, s, cands = a
    grid = GridConfig(**SALT_GRID)
    out = []
    for p in PS:
        for lab, y in cands.items():
            tot = []
            for r in range(NOISE_REPS):
                ep = CoupledEpisode(grid, NoiseConfig("individual", p), N, s, noise_seed=900_000 + 1000 * s + r)
                ep.assign_y(np.asarray(y))
                while not ep.done():
                    ep.step()
                tot.append(sum(x if x is not None else grid.horizon for x in ep.arrival))
            out.append(dict(p=p, N=N, seed=s, label=lab, total=float(np.mean(tot))))
    return out


def part_salt_fit(a):
    import numpy as np
    import pandas as pd
    from src.methods.csdt_salt import CoupledEpisode, GridConfig, NoiseConfig
    from src.methods.csdt_sp import SPConfig, _pair_tensors, features
    os.makedirs(OUT, exist_ok=True)
    grid = GridConfig(**SALT_GRID)
    eps = [CoupledEpisode(grid, NoiseConfig("individual", 0.0), N, s) for N in SALT_NS for s in SALT_VAL]
    pts0 = _pair_tensors([e.problem(p_model=0.0) for e in eps], SPConfig(kernel=KERNEL))
    jobs, cands = [], {}
    for e, pt in zip(eps, pts0):
        c = _salt_cands(e, pt, np.random.default_rng(e.seed * 31 + e.N))
        cands[(e.N, e.seed)] = c
        jobs.append((e.N, e.seed, {k: [int(v) for v in y] for k, y in c.items()}))
    with open(os.path.join(OUT, "salt_val_candidates.jsonl"), "w") as f:
        for N, s, c in jobs:
            f.write(json.dumps(dict(N=N, seed=s, sols=c)) + "\n")
    t = time.time()
    with Pool(a.workers) as pool:
        real = [r for rows in pool.imap_unordered(_salt_realize, jobs) for r in rows]
    print("realised", len(real), f"{time.time() - t:.0f}s", flush=True)
    feats = []
    for ph in P_HAT:
        pts = _pair_tensors([e.problem(p_model=ph) for e in eps], SPConfig(kernel=KERNEL))
        for e, pt in zip(eps, pts):
            for lab, y in cands[(e.N, e.seed)].items():
                feats.append(dict(p_hat=ph, N=e.N, seed=e.seed, label=lab, **features(pt, np.asarray(y))))
        print("features p_hat", ph, flush=True)
    df = pd.DataFrame(feats).merge(pd.DataFrame(real), on=["N", "seed", "label"])     # x true p (pooled)
    df.to_csv(os.path.join(OUT, "salt_val_features.csv"), index=False)
    best, coef, table = _nnls_select(df, ["Ev_move", "Es", "Ep"], target="total")
    cfg = dict(benchmark="salt", kernel=KERNEL, p_hat=best, beta_v=coef[0], beta_s=coef[1], beta_p=coef[2],
               fit_table=table, fit_data="SALT coupled val seeds 1000-1029 x N in {7,14,21}, noise-blind candidates "
               "x true p in {0,.1,.25}, 8 noise seeds each", frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(cfg, open(os.path.join(OUT, "salt_config.json"), "w"), indent=1)
    for ph, tb in table.items():
        print(f"p_hat {ph:.2f}  rmse {tb['rmse']:.3f}  coef {np.round(tb['coef'], 3)}", flush=True)
    print("selected p_hat", best, "beta", coef, flush=True)


def _salt_cfg():
    c = json.load(open(os.path.join(OUT, "salt_config.json")))
    assert c.get("frozen_at"), "salt_config.json not frozen"
    return c


def _salt_dec_job(a):
    from src.methods.csdt_salt import GridConfig, NoiseConfig, rollout_decoupled
    p, N, ph = a
    grid = GridConfig(**SALT_GRID)
    out = []
    for s in range(50):
        r = rollout_decoupled(grid, NoiseConfig("individual", p), N, s, cost="noisy", p_model=ph, kernel=KERNEL)
        out.append(dict(method="csdt_fair_dec", p=p, N=N, coupled=False, eval_seed=s, reach=r["reach_rate"],
                        travel=r["mean_time_to_reach_including_unreached"]))
    return out


def part_salt_decoupled(a):
    c = _salt_cfg()
    jobs = [(p, N, c["p_hat"]) for p in PS for N in SALT_NS]
    with Pool(a.workers) as pool, open(os.path.join(OUT, "decoupled.jsonl"), "w") as f:
        for rows in pool.imap_unordered(_salt_dec_job, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print("salt decoupled done", flush=True)


def part_salt_coupled(a):
    from src.methods.csdt_salt import GridConfig, NoiseConfig, run_coupled_batch
    c = _salt_cfg()
    grid = GridConfig(**SALT_GRID)
    specs = [(NoiseConfig("individual", p), N, s) for p in PS for N in SALT_NS for s in range(50)]
    with open(os.path.join(OUT, "coupled.jsonl"), "w") as f:
        for method in ("sp", "sp0"):
            t0 = time.time()
            for b0 in range(0, len(specs), 150):
                sp = specs[b0:b0 + 150]
                res = run_coupled_batch(grid, sp, method, fair=c)
                for (nz, N, s), r in zip(sp, res):
                    f.write(json.dumps(dict(method="csdt_fair_" + method, p=nz.p, N=N, coupled=True, eval_seed=s,
                                            reach=r["reach_rate"], travel=r["mean_time_to_reach_including_unreached"],
                                            blocked=r["blocked"])) + "\n")
                f.flush()
                print("salt coupled", method, b0 + len(sp), "/", len(specs), f"{time.time() - t0:.0f}s", flush=True)


def part_salt_milestones(a):
    import numpy as np
    import pandas as pd
    from src.methods.csdt_salt import GridConfig, NoiseConfig, run_coupled_batch
    df = pd.read_csv(os.path.join(OUT, "salt_val_features.csv"))
    grid = GridConfig(**SALT_GRID)
    base = df[df.p_hat == P_HAT[0]].reset_index(drop=True)          # one row per (instance, candidate, true p)
    KS, REPS = [0, 1, 2, 4, 8, 16, 64, 256], 2
    out = open(os.path.join(OUT, "milestones.jsonl"), "w")
    for k in KS:
        for rep in range(REPS if k > 0 else 1):
            if k == 0:
                fc, inter = dict(p_hat=0.0, kernel=KERNEL, beta_v=0.0, beta_s=0.0, beta_p=0.0), 0
            else:
                idx = base.sample(n=k, random_state=1000 * rep + k)[["N", "seed", "label", "p"]]
                sub = df.merge(idx, on=["N", "seed", "label", "p"])
                ph, coef, _ = _nnls_select(sub, ["Ev_move", "Es", "Ep"], target="total")
                fc = dict(p_hat=ph, kernel=KERNEL, beta_v=coef[0], beta_s=coef[1], beta_p=coef[2])
                inter = int((NOISE_REPS * idx.N * grid.horizon).sum())
            specs = [(NoiseConfig("individual", p), N, s) for p in PS for N in SALT_NS for s in range(20)]
            t0 = time.time()
            res = run_coupled_batch(grid, specs, "sp", fair=fc)
            for (nz, N, s), r in zip(specs, res):
                out.write(json.dumps(dict(p=nz.p, k=k, rep=rep, p_hat=fc["p_hat"],
                                          beta=[fc["beta_v"], fc["beta_s"], fc["beta_p"]], interactions=inter, N=N,
                                          eval_seed=s, reach=r["reach_rate"],
                                          travel=r["mean_time_to_reach_including_unreached"])) + "\n")
            out.flush()
            print("milestone k", k, "rep", rep, "p_hat", fc["p_hat"], f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["fit", "static_assign", "static_realize", "select_late", "salt_fit",
                                     "salt_decoupled", "salt_coupled", "salt_milestones"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"fit": part_fit, "static_assign": part_static_assign, "static_realize": part_static_realize,
     "select_late": part_select_late, "salt_fit": part_salt_fit, "salt_decoupled": part_salt_decoupled,
     "salt_coupled": part_salt_coupled, "salt_milestones": part_salt_milestones}[a.part](a)


if __name__ == "__main__":
    main()
