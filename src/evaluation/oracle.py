"""Oracle bounds on what an assignment layer can gain over Hungarian (requirements doc §4).

Decision-level oracles (per snapshot state x at a decision epoch t0 reached by the Hungarian policy):
  * candidates  Y = {y_1..y_K}: Hungarian (base), heuristic variants and local / random feasible
                perturbations, all generated from the exact decision-time view;
  * value       V[k, m] = return over t0..t0+H-1 when y_k is applied at t0 and Hungarian is used at all
                later decision epochs, under noise draw m (streams re-seeded for t >= t0+1, identical
                across candidates -> common random numbers);
  * clairvoyant best-of-K  G_cv = mean_m [max_k V[k,m] - V[h,m]]          (knows the noise; upper bound
                                                                          for any policy over Y)
  * expected-value best-of-K (cross-fitted)  select k* on draws S1, evaluate on disjoint draws S2 and
                vice versa; G_ev = mean of the two held-out gains   (achievable by a perfect expected-cost
                model restricted to Y, with finite-sample selection noise)
Episode-level bound:
  * rollout policy: at every decision epoch evaluate K' candidates with M' rollouts of H' steps
                (Hungarian continuation, CRN) and apply the best mean; run whole episodes.  Gain in
                throughput / flow vs. Hungarian on the same scenario is directly comparable to Exp. 3.
All bounds are restricted to the candidate set, i.e. they are lower bounds on the unrestricted oracle.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.baselines.assignment import (CongestionHungarianPolicy, GreedyPolicy, HungarianPolicy,
                                      MinCostFlowPolicy, TokenPassingPolicy, TPTSPolicy)
from src.environments.mapd import MAPDEnv, OPEN, AssignmentView, Scenario


# ----------------------------------------------------------------------------- candidates
def _hung(v: AssignmentView, cost: str) -> Dict[int, int]:
    av = np.where(v.agent_available)[0]
    ot = v.open_tasks
    if len(av) == 0:
        return {}
    if len(ot) == 0:
        return {int(a): -1 for a in av}
    d = v.dist
    C = d[v.agent_pos[av][:, None], v.task_pickup[ot][None, :]].astype(float)
    if cost in ("fullpath", "fullpath_late"):
        C = C + d[v.task_pickup[ot], v.task_delivery[ot]][None, :]
    if cost in ("late", "fullpath_late"):
        dq = d[v.task_pickup[ot], v.task_delivery[ot]][None, :]
        dp = d[v.agent_pos[av][:, None], v.task_pickup[ot][None, :]]
        C = C + 0.5 * np.maximum(0, v.t + dp + dq - v.task_deadline[ot][None, :])
    r, c = linear_sum_assignment(C)
    out = {int(a): -1 for a in av}
    for i, j in zip(r, c):
        out[int(av[i])] = int(ot[j])
    return out


def _canon(v: AssignmentView, prop: Dict[int, int]) -> Tuple:
    """Full assignment of available agents after applying prop on top of current assignments."""
    av = np.where(v.agent_available)[0]
    cur = {int(a): int(v.agent_assigned[a]) for a in av}
    cur.update({int(a): int(t) for a, t in prop.items() if a in cur})
    return tuple(cur[int(a)] for a in av)


def generate_candidates(v: AssignmentView, sc: Scenario, rng: np.random.Generator, n_local: int = 12,
                        n_random: int = 4) -> Tuple[List[str], List[Dict[int, int]]]:
    names, props, seen = [], [], set()

    def add(name, prop):
        if prop is None:
            return
        key = _canon(v, prop)
        if key in seen:
            return
        seen.add(key)
        names.append(name)
        props.append(prop)

    base = _hung(v, "dist")
    add("hungarian", base)
    for c in ("fullpath", "late", "fullpath_late"):
        add(f"hung_{c}", _hung(v, c))
    for name, pol in [("flow_traffic", MinCostFlowPolicy(traffic=True)), ("greedy", GreedyPolicy()),
                      ("tpts", TPTSPolicy()), ("tp", TokenPassingPolicy()),
                      ("cong_hungarian", CongestionHungarianPolicy())]:
        try:
            pol.reset(sc)
            add(name, pol(v))
        except Exception:
            pass
    add("keep", {})  # keep current assignments (no re-decision)
    av = [int(a) for a in np.where(v.agent_available)[0]]
    ot = [int(t) for t in v.open_tasks]
    # local perturbations of Hungarian: swap two agents' tasks, or move one agent to another open task
    for _ in range(4 * n_local):
        if len([n for n in names if n.startswith("local")]) >= n_local or len(av) == 0:
            break
        p = dict(base)
        if len(av) >= 2 and rng.random() < 0.5:
            a, b = rng.choice(av, 2, replace=False)
            p[int(a)], p[int(b)] = p.get(int(b), -1), p.get(int(a), -1)
        else:
            a = int(rng.choice(av))
            free = [t for t in ot if t not in p.values()] + [-1]
            p[a] = int(free[rng.integers(len(free))])
        add(f"local{len(names)}", p)
    # random feasible assignments
    for _ in range(4 * n_random):
        if len([n for n in names if n.startswith("random")]) >= n_random or len(av) == 0:
            break
        tasks = list(rng.permutation(ot))[: len(av)]
        perm = list(rng.permutation(av))
        p = {a: -1 for a in av}
        for a, t in zip(perm, tasks):
            p[int(a)] = int(t)
        add(f"random{len(names)}", p)
    return names, props


# ----------------------------------------------------------------------------- rollouts
def decision_view(env: MAPDEnv) -> Optional[AssignmentView]:
    """The exact AssignmentView the policy would receive at the current decision epoch."""
    box = {}

    def cap(v):
        box["v"] = v
        return {}

    env.clone().step(cap)
    return box.get("v")


def rollout_value(env: MAPDEnv, prop: Dict[int, int], seed: int, H: int,
                  base: HungarianPolicy) -> Tuple[float, int, float]:
    """Apply prop at the current decision epoch, then the base policy; return (return over H steps,
    deliveries, completion-time sum of tasks delivered in the window)."""
    e = env.clone().reseed_future(seed, env.t + 1)
    first = [True]

    def pol(v):
        if first[0]:
            first[0] = False
            return {a: t for a, t in prop.items() if v.agent_available[a] and (t < 0 or v.task_status[t] == OPEN)}
        return base(v)

    R, D, CT = 0.0, 0, 0.0
    t_end = min(env.sc.horizon, env.t + H)
    while e.t < t_end:
        out = e.step(pol)
        R += out["reward"]
        D += len(out["delivered"])
        for tk in out["delivered"]:
            CT += e.task_done_t[tk] - env.sc.task_release[tk]
    return R, D, CT


def evaluate_snapshot(env: MAPDEnv, sc: Scenario, H: int = 50, M: int = 16, seed: int = 0,
                      n_local: int = 12, n_random: int = 4) -> Optional[Dict]:
    v = decision_view(env)
    if v is None or not v.agent_available.any() or len(v.open_tasks) == 0:
        return None
    rng = np.random.default_rng([seed, env.t, 7])
    names, props = generate_candidates(v, sc, rng, n_local, n_random)
    base = HungarianPolicy()
    base.reset(sc)
    K = len(props)
    V = np.zeros((K, M)); D = np.zeros((K, M)); CT = np.zeros((K, M))
    for m in range(M):
        s = 1_000_003 * (seed + 1) + 7919 * env.t + m
        for k, p in enumerate(props):
            V[k, m], D[k, m], CT[k, m] = rollout_value(env, p, s, H, base)
    h = 0
    half = M // 2
    S1, S2 = np.arange(half), np.arange(half, M)
    ev, evd = [], []
    for a, b in ((S1, S2), (S2, S1)):
        ks = int(np.argmax(V[:, a].mean(1)))
        ev.append(float((V[ks, b] - V[h, b]).mean()))
        evd.append(float((D[ks, b] - D[h, b]).mean()))
    return {
        "t": int(env.t), "K": K, "M": M, "H": H,
        "n_available": int(v.agent_available.sum()), "n_open": int(len(v.open_tasks)),
        "candidates": names,
        "V_mean": V.mean(1).tolist(), "D_mean": D.mean(1).tolist(),
        "base_return": float(V[h].mean()), "base_deliv": float(D[h].mean()),
        "gain_clairvoyant": float((V.max(0) - V[h]).mean()),
        "gain_clairvoyant_deliv": float((D.max(0) - D[h]).mean()),
        "gain_ev_crossfit": float(np.mean(ev)),
        "gain_ev_crossfit_deliv": float(np.mean(evd)),
        "base_return_sd": float(V[h].std(ddof=1)),
        "gain_ev_insample": float(V.mean(1).max() - V[h].mean()),
        "best_ev_name": names[int(np.argmax(V.mean(1)))],
        "frac_draws_base_best": float((V.argmax(0) == h).mean()),
        "spread_random_minus_base": float(np.mean([V[k].mean() - V[h].mean() for k, n in enumerate(names) if n.startswith("random")]) if any(n.startswith("random") for n in names) else np.nan),
    }


def snapshot_times(sc: Scenario, n_snap: int, warmup: int = 20, seed: int = 0, H: int = 50) -> List[int]:
    """Decision epochs to snapshot along the Hungarian trajectory (spread over [warmup, horizon-H])."""
    env = MAPDEnv(sc)
    pol = HungarianPolicy(); pol.reset(sc)
    times = []
    while env.t < sc.horizon - H:
        if env.t >= warmup and env.is_decision_point():
            times.append(env.t)
        env.step(pol)
    if not times:
        return []
    idx = np.linspace(0, len(times) - 1, min(n_snap, len(times))).round().astype(int)
    return sorted(set(times[i] for i in idx))


def decision_oracle_for_scenario(sc: Scenario, n_snap: int = 3, H: int = 50, M: int = 16,
                                 seed: int = 0) -> List[Dict]:
    targets = set(snapshot_times(sc, n_snap, H=H, seed=seed))
    env = MAPDEnv(sc)
    pol = HungarianPolicy(); pol.reset(sc)
    out = []
    while env.t < sc.horizon - H and targets:
        if env.t in targets and env.is_decision_point():
            r = evaluate_snapshot(env, sc, H=H, M=M, seed=seed)
            targets.discard(env.t)
            if r is not None:
                out.append(r)
        env.step(pol)
    return out


# ----------------------------------------------------------------------------- episode-level rollout policy
class RolloutPolicy:
    """At each decision epoch: candidates -> M rollouts of H steps (Hungarian continuation, CRN) -> best mean.
    Needs a handle on the live env (set by run_rollout_episode)."""
    name = "rollout_oracle"

    def __init__(self, H: int = 30, M: int = 4, n_local: int = 6, n_random: int = 0, seed: int = 0):
        self.H, self.M, self.n_local, self.n_random, self.seed = H, M, n_local, n_random, seed
        self.env: Optional[MAPDEnv] = None
        self.n_changed = 0
        self.n_calls = 0

    def reset(self, sc: Scenario):
        self.sc = sc
        self.base = HungarianPolicy(); self.base.reset(sc)
        self.rng = np.random.default_rng([self.seed, 99])

    def __call__(self, v: AssignmentView) -> Dict[int, int]:
        self.n_calls += 1
        names, props = generate_candidates(v, self.sc, self.rng, self.n_local, self.n_random)
        if len(props) == 1:
            return props[0]
        # the live env is mid-step (decision inside step); rebuild the pre-decision state from the view:
        # we evaluate from a clone taken *before* this step by run_rollout_episode
        env0 = self.env
        vals = np.zeros(len(props))
        for m in range(self.M):
            s = 7_000_003 * (self.seed + 1) + 7919 * env0.t + m
            for k, p in enumerate(props):
                vals[k] += rollout_value(env0, p, s, self.H, self.base)[0]
        k = int(np.argmax(vals))
        if k != 0:
            self.n_changed += 1
        return props[k]


def run_rollout_episode(sc: Scenario, H: int = 30, M: int = 4, n_local: int = 6, seed: int = 0) -> Dict:
    env = MAPDEnv(sc)
    pol = RolloutPolicy(H=H, M=M, n_local=n_local, seed=seed)
    pol.reset(sc)
    while env.t < sc.horizon:
        if env.is_decision_point():
            pol.env = env.clone()  # pre-step state for rollouts (same stream prefix as the live step)
        env.step(pol)
    m = env.metrics()
    m["frac_decisions_changed"] = pol.n_changed / max(pol.n_calls, 1)
    return m
