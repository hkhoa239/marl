#!/usr/bin/env python
"""CSDT experiments on the static instances and whole lifelong episodes (paper: reports/icml/paper.tex).

Parts (run in this order; outputs in results/raw/csdt/):
  realize_val    val instances (Exp.-2 generator, inst 100..105), candidate set, realised cost under
                 independent noise p in {0, .1, .25}, 8 seeds                       [CPU workers]
  realize_common test instances, the Exp.-2 labels, zone-correlated and global noise p in {.1, .25}
                                                                                    [CPU workers]
  calib          predicted cost of every candidate, noise-free CSDT variants (V0/V1/V2)        [GPU]
  assign         noise-free CSDT assignments (V0 OT, V1 whole-task Hungarian, V2 re-routing fluid)  [GPU]
  realize_assign realise them with the Exp.-2 seeds (paired with Hungarian)              [CPU workers]
  episode        whole lifelong episodes for a given --variant_json (e.g. the simulator-blind CSDT-SP,
                 {"kind": "sp_fair"}; see scripts/csdt_fair_chain.sh)                      [GPU]
No variant here reads the scenario's noise level (new_method_requirements.md, R10); the variants that did
were removed on 2026-12-02.

    python scripts/run_csdt_exp.py --part realize_val --workers 12
"""
import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
OUT = os.path.join(ROOT, "results", "raw", "csdt")

VAL_INST = list(range(100, 106))
PS = (0.0, 0.1, 0.25)
SEEDS = 8
TEST_LABELS = ["hungarian", "cong_hungarian", "local_swap_cpl", "exact_cpl", "greedy", "mbd_direct_cpl"]
BETAS = {"linear": [0.5, 1.0, 2.0, 4.0, 8.0], "mm1": [0.25, 0.5, 1.0]}
# test configuration of the noise-free re-routing fluid: the best V2 on its own validation results
# (realize_assign.jsonl, inst 100-105: linear beta 1.0, +0.06% vs whole-task Hungarian)
TEST_FLUID = {"form": "linear", "beta": 1.0}


# ----------------------------------------------------------------------------- simulation
def realize(map_name, n, k, sols, ps, noise_types):
    """Same protocol and seeds as scripts/run_exp2_static.py::realize_job (paired with its rows)."""
    import numpy as np
    from src.environments.mapd import MAPDEnv, Scenario, DONE
    import run_exp2_static as e
    M, pos, pk, dl = e.instance(map_name, n, k)
    m = len(pk)
    cap = int(4 * M.dist.max())
    rows = []
    for nt in noise_types:
        for p in ps:
            for s in range(SEEDS):
                for label, y in sols.items():
                    sc = Scenario(f"exp2-{map_name}-{n}-{k}", "exp2", 10_000 * k + 100 * s + int(p * 100), M, n,
                                  np.asarray(pos), np.asarray(pk), np.asarray(dl), np.zeros(m, int), np.full(m, 10 ** 6),
                                  horizon=cap, noise_p=p, noise_type=nt if p > 0 else "none", decision_period=0)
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
                    rows.append(dict(map=map_name, n=n, inst=k, p=p, noise_type=nt if p > 0 else "none", seed=s,
                                     label=label, total_completion=float(np.sum(ct)), makespan=float(np.max(ct)),
                                     unfinished=int(sum(c == cap for c in ct)), conflicts=int(env.n_conflicts)))
    return rows


def _realize_job(a):
    return realize(*a)


def val_candidates(map_name, n, k):
    import numpy as np
    from src.planning import coupled_cost as cc
    import run_exp2_static as e
    prob, (M, pos, pk, dl) = e.build(map_name, n, k, 2.0)
    m = prob.m
    yh = cc.hungarian(prob)
    d = M.dist
    Cfp = prob.C.copy()
    Cfp[:, :m] = d[np.asarray(pos)[:, None], np.asarray(pk)[None, :]] + d[pk, dl][None, :]
    sols = {"hungarian": yh, "hung_fullpath": cc.hungarian(prob, Cfp)}
    D = prob.C[:, :m].copy(); yg = np.full(prob.n, m)
    for _ in range(min(prob.n, m)):
        i, j = np.unravel_index(np.argmin(D), D.shape); yg[i] = j; D[i, :] = np.inf; D[:, j] = np.inf
    sols["greedy"] = yg
    sols["cong_hungarian"] = cc.congestion_hungarian(prob)[0]
    sols["local_swap_cpl"] = cc.local_swap_search(prob, yh, 16384, True)[0]
    rng = np.random.default_rng(zlib.crc32(f"val|{map_name}|{n}|{k}".encode()))
    for r in range(2):
        y = yh.copy()
        if rng.random() < 0.5:
            a, b = rng.choice(prob.n, 2, replace=False); y[a], y[b] = y[b], y[a]
        else:
            a = rng.integers(prob.n); free = [j for j in range(m) if j not in set(y.tolist())]
            y[a] = free[rng.integers(len(free))]
        sols[f"perturb{r}"] = y
    return {k_: [int(v) for v in y] for k_, y in sols.items()}


def test_candidates():
    """{(map,n,k): {label: y}} for the Exp.-2 labels (same as the original surrogate-correlation table)."""
    sols = json.load(open(os.path.join(ROOT, "results", "raw", "exp2", "solutions.json")))
    sbo = {}
    for l in open(os.path.join(ROOT, "results", "raw", "exp2", "sbo.jsonl")):
        x = json.loads(l)
        if x["method"] == "sbo_MBD_direct" and x["budget"] == 102400 and x["w_conf"] == 2.0:
            sbo[f"{x['map']}|{x['n']}|{x['inst']}"] = x["y"]
    keymap = {"hungarian": "0.0|hungarian|None", "cong_hungarian": "2.0|cong_hungarian|None",
              "local_swap_cpl": "2.0|local_swap|102400", "exact_cpl": "2.0|exact_cpsat|None",
              "greedy": "0.0|greedy|None"}
    out = {}
    for key, d in sols.items():
        mp, n, k = key.split("|")
        c = {lab: d[km] for lab, km in keymap.items()}
        if key in sbo:
            c["mbd_direct_cpl"] = sbo[key]
        out[(mp, int(n), int(k))] = c
    return out


def all_instances(val: bool):
    import run_exp2_static as e
    ks = VAL_INST if val else list(range(e.K_INST))
    return [(mp, n, k) for mp in e.MAPS for n in e.NS for k in ks]


# ----------------------------------------------------------------------------- CSDT variants
def variants(beta, form="linear"):
    from src.methods.csdt import CSDTConfig
    return {
        "V0_ot": CSDTConfig(beta=0.0, noise=False, whole_task=False),
        "V1_fullpath": CSDTConfig(beta=0.0, noise=False),
        "V2_fluid": CSDTConfig(beta=beta, form=form, noise=False),
    }


def make_problem(mp, n, k, p, nt):
    import numpy as np
    import run_exp2_static as e
    from src.methods.csdt import Problem
    M, pos, pk, dl = e.instance(mp, n, k)
    return Problem(M, 0.0, np.asarray(pos), np.asarray(pk), np.asarray(dl), np.full(len(pk), 1e6),
                   p=p, noise_type=nt if p > 0 else "none")


def part_calib(a):
    """Predicted cost of each candidate: variants x beta grid x (p, noise type) x {val, test}."""
    import numpy as np
    from dataclasses import replace
    from src.methods.csdt import predict_cost
    os.makedirs(OUT, exist_ok=True)
    cand_val = {tuple(json.loads(l)["key"]): json.loads(l)["sols"] for l in open(os.path.join(OUT, "val_candidates.jsonl"))}
    cand_test = test_candidates()
    path = os.path.join(OUT, "calib.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["set"], r["variant"], r["form"], r["beta"], r["p"], r["noise_type"]))
    pcs = {}
    settings = [(p, "independent") for p in PS] + [(p, nt) for p in (0.1, 0.25) for nt in ("correlated", "global")]
    selc = TEST_FLUID
    grid = {selc["form"]: [selc["beta"]]} if a.set == "test" else BETAS
    with open(path, "a") as f:
        for set_name, cands in (("val", cand_val), ("test", cand_test)):
            if set_name != a.set:
                continue
            keys = sorted(cands)
            for form, betas in grid.items():
                for beta in betas:
                    for vname, cfg in variants(beta, form).items():
                        if cfg.beta == 0 and (form != list(grid)[0] or beta != betas[0]):
                            continue  # beta-free variants: once
                        for p, nt in settings:
                            if set_name == "test" and cfg.beta > 0 and beta != selc["beta"] and nt != "independent":
                                continue
                            if set_name == "val" and nt != "independent":
                                continue
                            if not cfg.noise and cfg.beta == 0 and (p, nt) != (0.0, "independent"):
                                continue  # p-independent prediction: compute once
                            if vname == "V2_fluid" and (p, nt) != (0.0, "independent"):
                                continue
                            tag = (set_name, vname, form, beta if cfg.beta > 0 else 0.0, p, nt)
                            if tag in done:
                                continue
                            t = time.time()
                            probs = [make_problem(mp, n, k, p, nt) for (mp, n, k) in keys]
                            labs = [sorted(cands[key]) for key in keys]
                            ys = [[np.asarray(cands[key][l]) for l in ls] for key, ls in zip(keys, labs)]
                            for pr, yy in zip(probs, ys):
                                m = len(pr.task_p)
                                for y in yy:
                                    y[y >= m] = m
                            pred = predict_cost(probs, ys, cfg, pcs)
                            for key, ls, pv in zip(keys, labs, pred):
                                f.write(json.dumps(dict(set=set_name, variant=vname, form=form, beta=tag[3], p=p,
                                                        noise_type=nt, map=key[0], n=key[1], inst=key[2],
                                                        labels=ls, pred_hard=pv[:, 0].tolist(),
                                                        pred_soft=pv[:, 1].tolist())) + "\n")
                            f.flush()
                            print("calib", tag, f"{time.time() - t:.1f}s", flush=True)


def part_assign(a):
    """CSDT assignments on val (beta grid) and test (all variants)."""
    import numpy as np
    from src.methods.csdt import solve_assign
    path = os.path.join(OUT, "assign.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["set"], r["variant"], r["form"], r["beta"], r["p"], r["noise_type"]))
    pcs = {}
    settings = [(p, "independent") for p in PS] + [(p, nt) for p in (0.1, 0.25) for nt in ("correlated", "global")]
    with open(path, "a") as f:
        grid = {TEST_FLUID["form"]: [TEST_FLUID["beta"]]} if a.set == "test" else BETAS
        for set_name in (a.set,):
            keys = all_instances(set_name == "val")
            for form, betas in grid.items():
                for beta in betas:
                    for vname, cfg in variants(beta, form).items():
                        if cfg.beta == 0 and beta != betas[0]:
                            continue
                        if set_name == "val" and vname == "V0_ot":
                            continue
                        if set_name == "val" and cfg.beta == 0 and form != "linear":
                            continue
                        for p, nt in settings:
                            if not cfg.noise and (p, nt) != (0.0, "independent"):
                                continue
                            if set_name == "val" and nt != "independent":
                                continue
                            tag = (set_name, vname, form, beta if cfg.beta > 0 else 0.0, p, nt)
                            if tag in done:
                                continue
                            t = time.time()
                            probs = [make_problem(mp, n, k, p, nt) for (mp, n, k) in keys]
                            res = solve_assign(probs, cfg, pcs)
                            for key, r in zip(keys, res):
                                f.write(json.dumps(dict(set=set_name, variant=vname, form=form, beta=tag[3], p=p,
                                                        noise_type=nt, map=key[0], n=key[1], inst=key[2],
                                                        y=[int(v) for v in r["y"]], solve_s=r["solve_s"], H=r["H"])) + "\n")
                            f.flush()
                            print("assign", tag, f"{time.time() - t:.1f}s", flush=True)


def part_realize_assign(a):
    """Realise each distinct CSDT assignment (per instance, p, noise type) with the Exp.-2 seeds."""
    rows = [json.loads(l) for l in open(os.path.join(OUT, "assign.jsonl"))]
    path = os.path.join(OUT, "realize_assign.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["map"], r["n"], r["inst"], r["p"], r["noise_type"], r["label"]))
    jobs = {}
    for r in rows:
        # variants without noise are realised at every (p, type) of the realised setting grid
        settings = [(r["p"], r["noise_type"])]
        if r["p"] == 0.0 and r["noise_type"] == "independent":
            settings = [(p, "independent") for p in PS]
            if r["set"] == "test":
                settings += [(p, nt) for p in (0.1, 0.25) for nt in ("correlated", "global")]
        for p, nt in settings:
            label = f"{r['variant']}|{r['form']}|{r['beta']}|{r['p']}|{r['noise_type']}"
            ntr = nt if p > 0 else "none"
            if (r["map"], r["n"], r["inst"], p, ntr, label) in done:
                continue
            jobs.setdefault((r["map"], r["n"], r["inst"], p, nt), {})[label] = r["y"]
    # val: also the candidate set is already realised (realize_val); test Hungarian rows come from Exp. 2
    # (independent) and realize_common (correlated/global).
    jl = [(mp, n, k, sols, [p], [nt]) for (mp, n, k, p, nt), sols in jobs.items()]
    print("realize_assign jobs", len(jl), flush=True)
    with Pool(a.workers) as pool, open(path, "a") as f:
        for out in pool.imap_unordered(_realize_job, jl):
            for r in out:
                f.write(json.dumps(r) + "\n")
            f.flush()


# ----------------------------------------------------------------------------- whole episodes
def part_episode(a):
    """CSDT as the assignment policy for whole episodes (lockstep batch, one GPU solve per step for all
    episodes at a decision point).  Scenarios = those of the oracle episode study, so the Hungarian and
    rollout-oracle results of results/raw/oracle/episode_<split>.jsonl are paired (same scenario/noise)."""
    import numpy as np
    from src.data.scenarios import map_registry, scenario_from_dict
    from src.environments.mapd import MAPDEnv
    from src.baselines.assignment import HungarianPolicy
    from src.evaluation.oracle import decision_view
    from src.methods.csdt import CSDTConfig
    from src.methods.csdt_policy import csdt_proposals
    if not a.variant_json:
        raise SystemExit('--variant_json is required, e.g. {"SPF": {"kind": "sp_fair"}}')
    vcfg = json.loads(a.variant_json)
    vnames = a.variants.split(",")
    reg = map_registry()
    path = os.path.join(OUT, a.episode_out)
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l); done.add((r["variant"], r["scenario_id"]))
    for split in a.splits.split(","):
        orc = os.path.join(ROOT, "results", "raw", "oracle", f"episode_{split}.jsonl")
        if os.path.exists(orc):
            ids = [json.loads(l)["scenario_id"] for l in open(orc)]
        else:
            ids = [json.loads(l)["scenario_id"] for l in open(os.path.join(ROOT, "datasets", "scenarios", f"{split}.jsonl"))]
        lines = {}
        with open(os.path.join(ROOT, "datasets", "scenarios", f"{split}.jsonl")) as fh:
            for l in fh:
                d = json.loads(l)
                lines[d["scenario_id"]] = d
        if split == "sweep" and a.families:
            fam = set(a.families.split(","))
            ids = [i for i in ids if reg[lines[i]["map_name"]].family in fam] if "map_name" in lines[ids[0]] else ids
        if a.limit:
            ids = ids[: a.limit]
        for vname in vnames:
            from src.methods.csdt_policy import make_decider
            cfg = make_decider(vcfg[vname], ROOT) if vname != "hungarian" else None
            todo = [i for i in ids if (vname, i) not in done]
            for b0 in range(0, len(todo), a.batch):
                bid = todo[b0:b0 + a.batch]
                scs = [scenario_from_dict(lines[i], reg) for i in bid]
                if split == "sweep" and a.families:
                    keep = [k for k, sc in enumerate(scs) if sc.map.family in set(a.families.split(","))]
                    scs = [scs[k] for k in keep]; bid = [bid[k] for k in keep]
                if not scs:
                    continue
                envs = [MAPDEnv(sc) for sc in scs]
                from src.evaluation.travel import TravelTracker
                trk = [TravelTracker(e) for e in envs]
                hp = HungarianPolicy()
                pcs, ncalls, nchg, tsolve = {}, 0, 0, 0.0
                t0 = time.time()
                while True:
                    act = [k for k, e in enumerate(envs) if e.t < e.sc.horizon]
                    if not act:
                        break
                    dec = [k for k in act if envs[k].is_decision_point()]
                    props = {}
                    if dec and cfg is not None:
                        views = [decision_view(envs[k]) for k in dec]
                        ts = time.time()
                        pr = cfg(views, [scs[k] for k in dec], pcs)
                        tsolve += time.time() - ts
                        for k, v, p_ in zip(dec, views, pr):
                            props[k] = p_
                            hp.reset(scs[k])
                            ncalls += 1
                            nchg += int(p_ != hp(v))
                    for k in act:
                        trk[k].before()
                        if cfg is None:
                            hp.reset(scs[k]); envs[k].step(hp)
                        else:
                            envs[k].step((lambda pp: (lambda v: pp))(props.get(k, {})))
                        trk[k].after()
                with open(path, "a") as f:
                    for i, sc, e, tr in zip(bid, scs, envs, trk):
                        m = e.metrics()
                        rec = dict(variant=vname, split=split, scenario_id=i, n_agents=sc.n_agents, map_name=sc.map.name,
                                   map_family=sc.map.family, load=sc.meta.get("load"), noise_p=sc.noise_p,
                                   noise_type=sc.noise_type, regime=sc.meta.get("regime"),
                                   config=vcfg.get(vname))
                        for k_ in ("throughput", "avg_flow_time_censored", "deadline_miss_rate", "return",
                                   "completion_rate", "conflict_rate", "stuck_frac"):
                            rec[k_] = m[k_]
                        rec["frac_changed_vs_hungarian"] = nchg / max(ncalls, 1)
                        rec["solve_s_per_decision"] = tsolve / max(ncalls, 1)
                        rec.update(tr.summary())
                        f.write(json.dumps(rec) + "\n")
                print("episode", split, vname, b0 + len(bid), "/", len(todo), f"{time.time() - t0:.0f}s",
                      f"solve/dec {tsolve / max(ncalls, 1):.3f}s", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["realize_val", "realize_common", "calib", "assign", "realize_assign", "episode"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--splits", default="ood_demand,sweep,id_test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--set", default="val", choices=["val", "test"])
    ap.add_argument("--variants", default="hungarian,SPF")
    ap.add_argument("--families", default=None, help="sweep only: comma list of map families")
    ap.add_argument("--variant_json", default=None, help='{"name": spec} for make_decider (required for --part episode)')
    ap.add_argument("--episode_out", default="episode.jsonl")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.part == "realize_val":
        insts = all_instances(True)
        with Pool(a.workers) as pool:
            cands = pool.starmap(val_candidates, insts)
        with open(os.path.join(OUT, "val_candidates.jsonl"), "w") as f:
            for key, c in zip(insts, cands):
                f.write(json.dumps(dict(key=list(key), sols=c)) + "\n")
        jobs = [(mp, n, k, c, PS, ["independent"]) for (mp, n, k), c in zip(insts, cands)]
        with Pool(a.workers) as pool, open(os.path.join(OUT, "realize_val.jsonl"), "w") as f:
            for out in pool.imap_unordered(_realize_job, jobs):
                for r in out:
                    f.write(json.dumps(r) + "\n")
                f.flush()
    elif a.part == "realize_common":
        cands = test_candidates()
        jobs = [(mp, n, k, c, (0.1, 0.25), ["correlated", "global"]) for (mp, n, k), c in sorted(cands.items())]
        with Pool(a.workers) as pool, open(os.path.join(OUT, "realize_common.jsonl"), "w") as f:
            for out in pool.imap_unordered(_realize_job, jobs):
                for r in out:
                    f.write(json.dumps(r) + "\n")
                f.flush()
    elif a.part == "calib":
        part_calib(a)
    elif a.part == "assign":
        part_assign(a)
    elif a.part == "realize_assign":
        part_realize_assign(a)
    elif a.part == "episode":
        part_episode(a)


if __name__ == "__main__":
    main()
