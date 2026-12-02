"""Additive vs. coupled assignment objectives (Experiment 2 and search-based policies).

Decision variables: y in {0..m}^n, y_i = task index for agent i (m = idle),
with no two agents on the same real task.

  J_add(y) = sum_i C[i, y_i]
      C[i, j] = d(a_i, p_j) + w_late * max(0, t + d(a_i, p_j) + d(p_j, q_j) - deadline_j)
      C[i, m] = idle cost (only matters when tasks remain unserved)
  J_cpl(y) = J_add(y) + w_conf * ( sum_{i<k} P[i, y_i, k, y_k] + sum_i F[i, y_i] )
      P = number of space-time vertex/swap conflicts between the deterministic
          shortest timed paths a_i -> p_j -> q_j and a_k -> p_l -> q_l over a
          window of W steps; F = conflicts with the fixed paths of agents that
          are not part of the decision (e.g. carrying agents).

J_add is a linear assignment problem (Hungarian is exact).  J_cpl is a
quadratic (QAP-like) assignment problem; exact solutions are obtained by
enumeration (tiny) or CP-SAT (small/medium).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.environments.maps import GridMap
from src.planning.paths import PathCache, timed_path

DUP_PENALTY = 1e4
IDLE_COST = 1e3


@dataclass
class AssignmentProblem:
    agents: np.ndarray          # agent ids (global) in decision set, len n
    tasks: np.ndarray           # task ids (global) in decision set, len m
    C: np.ndarray               # (n, m+1)
    P: np.ndarray               # (n, m+1, n, m+1) symmetric, zero for same agent
    F: np.ndarray               # (n, m+1)
    w_conf: float
    paths: Optional[np.ndarray] = None   # (n, m+1, W+1)

    @property
    def n(self):
        return len(self.agents)

    @property
    def m(self):
        return len(self.tasks)

    def j_add(self, y: np.ndarray) -> float:
        y = np.asarray(y)
        return float(self.C[np.arange(self.n), y].sum())

    def j_cpl(self, y: np.ndarray) -> float:
        y = np.asarray(y)
        idx = np.arange(self.n)
        pair = self.P[idx[:, None], y[:, None], idx[None, :], y[None, :]].sum() / 2.0
        return self.j_add(y) + self.w_conf * float(pair + self.F[idx, y].sum())

    def dup(self, y: np.ndarray) -> int:
        real = np.asarray(y)[np.asarray(y) < self.m]
        return int(len(real) - len(set(real.tolist())))

    def objective(self, y: np.ndarray, coupled: bool = True) -> float:
        base = self.j_cpl(y) if coupled else self.j_add(y)
        return base + DUP_PENALTY * self.dup(y)


def _conflict_counts(paths: np.ndarray, owner: np.ndarray, tau: int = 0) -> Dict[Tuple[int, int], int]:
    """paths: (N, W+1) cells (-1 = absent). Returns {(a,b): count} for a<b with owner[a]!=owner[b].

    Counts (i) vertex coincidences, (ii) swaps, and (iii) if tau > 0, *near* coincidences:
    a at cell c at time t and b at the same cell at time t' with 0 < t - t' <= tau
    (following / head-on blocking in corridors that the controller must resolve by waiting).
    """
    N, T = paths.shape
    out: Dict[Tuple[int, int], int] = {}
    hist: List[Dict[int, List[int]]] = []
    for t in range(1, T):
        col = paths[:, t]
        prev = paths[:, t - 1]
        buckets: Dict[int, List[int]] = {}
        for a in np.where(col >= 0)[0]:
            buckets.setdefault(int(col[a]), []).append(int(a))
        for lst in buckets.values():
            if len(lst) > 1:
                for a, b in itertools.combinations(lst, 2):
                    if owner[a] != owner[b]:
                        out[(a, b)] = out.get((a, b), 0) + 1
        if tau > 0:
            for old in hist[-tau:]:
                for c, lst in buckets.items():
                    for b in old.get(c, ()):
                        for a in lst:
                            if owner[a] != owner[b] and paths[b, t] != c:  # b has left c (else vertex/stay)
                                k = (min(a, b), max(a, b))
                                out[k] = out.get(k, 0) + 1
            hist.append(buckets)
        # swaps: a goes u->v, b goes v->u
        edges: Dict[Tuple[int, int], List[int]] = {}
        mv = np.where((col >= 0) & (prev >= 0) & (col != prev))[0]
        for a in mv:
            edges.setdefault((int(prev[a]), int(col[a])), []).append(int(a))
        for (u, v), lst in edges.items():
            if u < v and (v, u) in edges:
                for a in lst:
                    for b in edges[(v, u)]:
                        if owner[a] != owner[b]:
                            k = (min(a, b), max(a, b))
                            out[k] = out.get(k, 0) + 1
    return out


def build_problem(m: GridMap, t: int, agent_ids: np.ndarray, agent_pos: np.ndarray,
                  task_ids: np.ndarray, pickup: np.ndarray, delivery: np.ndarray,
                  deadline: np.ndarray, fixed_paths: List[np.ndarray] = (),
                  W: int = 40, w_conf: float = 1.0, w_late: float = 0.5,
                  idle_cost: Optional[float] = None, pc: Optional[PathCache] = None,
                  truncate_at_end: bool = True, tau: int = 2) -> AssignmentProblem:
    """agent_pos/pickup/delivery/deadline are aligned with agent_ids/task_ids."""
    n, k = len(agent_ids), len(task_ids)
    d = m.dist
    pc = pc or PathCache(m)
    C = np.zeros((n, k + 1))
    if k:
        dp = d[np.asarray(agent_pos)[:, None], np.asarray(pickup)[None, :]].astype(float)
        dq = d[np.asarray(pickup), np.asarray(delivery)].astype(float)
        late = np.maximum(0.0, t + dp + dq[None, :] - np.asarray(deadline)[None, :])
        C[:, :k] = dp + w_late * late
    if idle_cost is None:
        # Large constant: any optimum assigns min(n, k) pairs (standard rectangular
        # assignment semantics).  The forced offset max(0, n-k)*IDLE_COST is identical
        # for all sensible solutions and is removed when reporting objective values.
        idle_cost = IDLE_COST
    C[:, k] = idle_cost
    paths = np.full((n, k + 1, W + 1), -1, dtype=np.int64)
    for i in range(n):
        for j in range(k):
            tp = timed_path(pc, agent_pos[i], [int(pickup[j]), int(delivery[j])], W)
            if truncate_at_end:
                L = int(d[agent_pos[i], pickup[j]] + d[pickup[j], delivery[j]])
                if L < W:
                    tp[L + 1:] = -1
            paths[i, j] = tp
        paths[i, k] = agent_pos[i]  # idle agent stays put
    flat = paths.reshape(n * (k + 1), W + 1)
    owner = np.repeat(np.arange(n), k + 1)
    P = np.zeros((n, k + 1, n, k + 1))
    for (a, b), c in _conflict_counts(flat, owner, tau).items():
        i, j = divmod(a, k + 1)
        i2, j2 = divmod(b, k + 1)
        P[i, j, i2, j2] += c
        P[i2, j2, i, j] += c
    F = np.zeros((n, k + 1))
    if len(fixed_paths):
        fp = np.stack([np.asarray(p[:W + 1]) for p in fixed_paths])
        allp = np.concatenate([flat, fp], axis=0)
        own = np.concatenate([owner, n + np.arange(len(fp))])
        for (a, b), c in _conflict_counts(allp, own, tau).items():
            if a < len(flat) <= b:
                i, j = divmod(a, k + 1)
                F[i, j] += c
    return AssignmentProblem(np.asarray(agent_ids), np.asarray(task_ids), C, P, F, w_conf, paths)


# ----------------------------------------------------------------------------- solvers
def hungarian(prob: AssignmentProblem, cost: Optional[np.ndarray] = None) -> np.ndarray:
    """Exact minimiser of a linear cost over feasible assignments (idle allowed)."""
    n, m = prob.n, prob.m
    C = prob.C if cost is None else cost
    # columns: m real tasks + n idle copies
    big = np.concatenate([C[:, :m], np.repeat(C[:, m:m + 1], n, axis=1)], axis=1)
    r, c = linear_sum_assignment(big)
    y = np.full(n, m, dtype=np.int64)
    for i, j in zip(r, c):
        y[i] = j if j < m else m
    return y


def congestion_hungarian(prob: AssignmentProblem, iters: int = 5) -> Tuple[np.ndarray, int]:
    """Iterated Hungarian on linearised coupled cost: C + w * (P . y_{-i} + F)."""
    y = hungarian(prob)
    evals = 1
    best, best_v = y, prob.j_cpl(y)
    idx = np.arange(prob.n)
    for _ in range(iters):
        lin = prob.C + prob.w_conf * (prob.P[:, :, idx, y].sum(axis=2) + prob.F)
        y2 = hungarian(prob, lin)
        v = prob.j_cpl(y2)
        evals += 1
        if v < best_v - 1e-9:
            best, best_v = y2, v
        if np.array_equal(y2, y):
            break
        y = y2
    return best, evals


def local_swap_search(prob: AssignmentProblem, y0: np.ndarray, budget: int = 10_000,
                      coupled: bool = True, rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, int]:
    """First-improvement 2-exchange: swap tasks of two agents, or move an agent to an
    unused task / idle. Each candidate move = one objective evaluation."""
    y = np.asarray(y0).copy()
    v = prob.objective(y, coupled)
    evals = 1
    n, m = prob.n, prob.m
    improved = True
    while improved and evals < budget:
        improved = False
        moves = [("swap", i, k) for i in range(n) for k in range(i + 1, n)]
        moves += [("move", i, j) for i in range(n) for j in range(m + 1)]
        if rng is not None:
            rng.shuffle(moves)
        for kind, i, x in moves:
            if evals >= budget:
                break
            y2 = y.copy()
            if kind == "swap":
                if y2[i] == y2[x]:
                    continue
                y2[i], y2[x] = y2[x], y2[i]
            else:
                if y2[i] == x or (x < m and x in y2):
                    continue
                y2[i] = x
            v2 = prob.objective(y2, coupled)
            evals += 1
            if v2 < v - 1e-9:
                y, v = y2, v2
                improved = True
    return y, evals


def simulated_annealing(prob: AssignmentProblem, y0: np.ndarray, budget: int, rng: np.random.Generator,
                        T0: Optional[float] = None, coupled: bool = True) -> Tuple[np.ndarray, int]:
    """Domain-specific SA on feasible assignments (swap / move neighbourhood), geometric cooling."""
    y = np.asarray(y0).copy()
    v = prob.objective(y, coupled)
    best, best_v = y.copy(), v
    n, m = prob.n, prob.m
    T0 = T0 if T0 is not None else max(1.0, 0.1 * abs(v) / max(n, 1))
    for e in range(1, budget):
        T = T0 * (1e-3) ** (e / budget)
        y2 = y.copy()
        if rng.random() < 0.5 and n > 1:
            i, k = rng.choice(n, 2, replace=False)
            y2[i], y2[k] = y2[k], y2[i]
        else:
            i = rng.integers(n)
            free = [j for j in range(m) if j not in y2] + [m]
            y2[i] = free[rng.integers(len(free))]
        v2 = prob.objective(y2, coupled)
        if v2 <= v or rng.random() < np.exp(-(v2 - v) / T):
            y, v = y2, v2
            if v < best_v:
                best, best_v = y.copy(), v
    return best, budget


def exact_enumeration(prob: AssignmentProblem, coupled: bool = True, limit: int = 2_000_000) -> Tuple[np.ndarray, float, int]:
    """Enumerate all feasible assignments (agents -> distinct tasks or idle)."""
    n, m = prob.n, prob.m
    best, best_v, cnt = None, np.inf, 0
    choices = list(range(m)) + [m] * n

    def rec(i, used, y):
        nonlocal best, best_v, cnt
        if cnt > limit:
            raise RuntimeError("enumeration limit")
        if i == n:
            cnt += 1
            v = prob.objective(np.array(y), coupled)
            if v < best_v:
                best_v, best = v, np.array(y)
            return
        for j in range(m + 1):
            if j < m and j in used:
                continue
            y.append(j)
            if j < m:
                used.add(j)
            rec(i + 1, used, y)
            y.pop()
            if j < m:
                used.discard(j)

    rec(0, set(), [])
    return best, best_v, cnt


def exact_cpsat(prob: AssignmentProblem, coupled: bool = True, time_limit: float = 60.0,
                scale: float = 100.0, workers: int = 1) -> Tuple[np.ndarray, float, bool]:
    """CP-SAT with boolean x_ij and AND-linearised pairwise terms. Returns (y, value, proven_optimal)."""
    from ortools.sat.python import cp_model
    n, m = prob.n, prob.m
    md = cp_model.CpModel()
    x = {(i, j): md.NewBoolVar(f"x{i}_{j}") for i in range(n) for j in range(m + 1)}
    for i in range(n):
        md.AddExactlyOne([x[i, j] for j in range(m + 1)])
    for j in range(m):
        md.AddAtMostOne([x[i, j] for i in range(n)])
    obj = []
    for i in range(n):
        for j in range(m + 1):
            c = prob.C[i, j] + (prob.w_conf * prob.F[i, j] if coupled else 0.0)
            obj.append(int(round(c * scale)) * x[i, j])
    if coupled and prob.w_conf > 0:
        for i in range(n):
            for k in range(i + 1, n):
                sub = prob.P[i, :, k, :]
                for j, l in zip(*np.nonzero(sub)):
                    if j == l and j < m:
                        continue
                    z = md.NewBoolVar("")
                    md.AddBoolAnd([x[i, j], x[k, l]]).OnlyEnforceIf(z)
                    md.AddBoolOr([x[i, j].Not(), x[k, l].Not()]).OnlyEnforceIf(z.Not())
                    obj.append(int(round(prob.w_conf * sub[j, l] * scale)) * z)
    md.Minimize(sum(obj))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    st = s.Solve(md)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, np.inf, False
    y = np.array([max(range(m + 1), key=lambda j: s.Value(x[i, j])) for i in range(n)])
    return y, prob.objective(y, coupled), st == cp_model.OPTIMAL


def sinkhorn_assign(prob: AssignmentProblem, eps_rel: float = 0.05, iters: int = 200) -> np.ndarray:
    """Entropic OT (log-domain Sinkhorn) on the additive cost with uniform marginals over
    a square padded problem, followed by greedy rounding of the transport plan."""
    n, m = prob.n, prob.m
    N = max(n, m)
    C = np.full((N, N), prob.C[:, m].max() if m else 0.0)
    C[:n, :m] = prob.C[:, :m]
    if n < N:
        C[n:, :] = 0.0
    eps = eps_rel * max(np.median(C), 1e-6)
    f = np.zeros(N); g = np.zeros(N)
    logmu = -np.log(N)
    for _ in range(iters):
        f = eps * (logmu - _lse((g[None, :] - C) / eps, axis=1))
        g = eps * (logmu - _lse((f[:, None] - C) / eps, axis=0))
    Pl = (f[:, None] + g[None, :] - C) / eps
    order = np.dstack(np.unravel_index(np.argsort(-Pl, axis=None), Pl.shape))[0]
    y = np.full(n, m, dtype=np.int64)
    ua, ut = set(), set()
    for i, j in order:
        if i in ua or j in ut:
            continue
        ua.add(i); ut.add(j)
        if i < n:
            y[i] = j if j < m else m
        if len(ua) == N:
            break
    return y


def _lse(a, axis):
    mx = a.max(axis=axis, keepdims=True)
    return (mx + np.log(np.exp(a - mx).sum(axis=axis, keepdims=True))).squeeze(axis)


# ----------------------------------------------------------------------------- JAX encodings
def jax_objectives(prob: AssignmentProblem, coupled: bool = True, encoding: str = "direct", levels: Optional[int] = None):
    """Return (cost_fn, N, K, decode_fn) for the official discrete-mbd solvers.

    direct  : N = n vars, K = m+1 values; duplicates penalised by DUP_PENALTY.
    priority: N = n*m vars, K = levels (default m) priority levels; decoded by
              greedily assigning (agent, task) pairs in ascending priority level,
              ties by flat index (the paper's priority-based encoding, adapted to
              single-task agents).  Unmatched agents stay idle.
    """
    import jax
    import jax.numpy as jnp

    n, m = prob.n, prob.m
    C = jnp.asarray(prob.C, dtype=jnp.float32)
    P = jnp.asarray(prob.P, dtype=jnp.float32)
    F = jnp.asarray(prob.F, dtype=jnp.float32)
    w = float(prob.w_conf) if coupled else 0.0
    ar = jnp.arange(n)

    def j_of_y(y):
        add = C[ar, y].sum()
        if w == 0.0:
            return add
        Pi = P[ar, y]                      # (n, n, m+1)
        pair = Pi[ar[:, None], ar[None, :], y[None, :]].sum() / 2.0
        return add + w * (pair + F[ar, y].sum())

    if encoding == "direct":
        def cost_fn(x):
            y = jnp.argmax(x, axis=-1) if x.ndim == 2 else x
            onehot = jax.nn.one_hot(y, m + 1)[:, :m].sum(0)
            ndup = jnp.maximum(onehot - 1.0, 0.0).sum()
            return j_of_y(y) + DUP_PENALTY * ndup

        def decode(x):
            return np.asarray(jnp.argmax(x, axis=-1) if x.ndim == 2 else x)
        return cost_fn, n, m + 1, decode

    if encoding == "priority":
        L = levels or max(m, 2)

        def decode_j(x):
            lv = jnp.argmax(x, axis=-1) if x.ndim == 2 else x   # (n*m,)
            key = lv * (n * m) + jnp.arange(n * m)
            order = jnp.argsort(key)

            def body(carry, idx):
                au, tu, y = carry
                i, j = idx // m, idx % m
                ok = (~au[i]) & (~tu[j])
                au = au.at[i].set(au[i] | ok)
                tu = tu.at[j].set(tu[j] | ok)
                y = y.at[i].set(jnp.where(ok, j, y[i]))
                return (au, tu, y), None

            init = (jnp.zeros(n, bool), jnp.zeros(m, bool), jnp.full(n, m, dtype=jnp.int32))
            (_, _, y), _ = jax.lax.scan(body, init, order)
            return y

        def cost_fn(x):
            return j_of_y(decode_j(x))

        def decode(x):
            return np.asarray(decode_j(jnp.asarray(x)))
        return cost_fn, n * m, L, decode
    raise ValueError(encoding)
