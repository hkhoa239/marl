"""Assignment policies for Benchmark B (all share the PIBT low-level controller).

Every policy maps an ``AssignmentView`` to {agent_id: task_id or -1}.
Provenance labels (see reports/benchmark_report.md):
  random, greedy, hungarian, sinkhorn         independent implementations
  cong_hungarian                              independent (iterated linearisation of J_cpl)
  flow_unit, flow_traffic                     adaptation of LifelongTA's map-embedded
                                              min-cost flow (Zhang et al. 2025) to Python/OR-Tools
  tp, tpts                                    assignment rules of Token Passing / TP with Task
                                              Swaps (Ma et al. 2017) on the shared controller
  local_swap, sa_ds                           domain-specific search, warm-started from Hungarian
  mbd, cem, sa_sbo                            official discrete-mbd solvers (JAX) on J_cpl
  exact_cpsat                                 CP-SAT optimum of J_cpl (small instances)
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.environments.mapd import AssignmentView, Scenario
from src.planning import coupled_cost as cc
from src.planning.paths import PathCache, timed_path


class Policy:
    name = "base"
    reassign = False

    def reset(self, scenario: Scenario):
        self.pc = PathCache(scenario.map)

    def decision_sets(self, v: AssignmentView):
        avail = np.where(v.agent_available)[0]
        if self.reassign:
            agents = avail
            tasks = v.open_tasks
        else:
            agents = avail[v.agent_assigned[avail] < 0]
            tasks = v.open_tasks[v.task_assigned_agent[v.open_tasks] < 0]
        return agents, tasks

    def __call__(self, v: AssignmentView) -> Dict[int, int]:
        raise NotImplementedError


def _y_to_map(agents, tasks, y) -> Dict[int, int]:
    m = len(tasks)
    return {int(a): (int(tasks[j]) if j < m else -1) for a, j in zip(agents, y)}


# ----------------------------------------------------------------------------- classical
class RandomPolicy(Policy):
    name = "random"

    def __call__(self, v):
        agents, tasks = self.decision_sets(v)
        if len(agents) == 0 or len(tasks) == 0:
            return {}
        tasks = v.rng.permutation(tasks)
        agents = v.rng.permutation(agents)
        return {int(a): int(t) for a, t in zip(agents, tasks)}


class GreedyPolicy(Policy):
    """Repeatedly match the globally closest (agent, pickup) pair."""
    name = "greedy"

    def __call__(self, v):
        agents, tasks = self.decision_sets(v)
        if len(agents) == 0 or len(tasks) == 0:
            return {}
        D = v.dist[v.agent_pos[agents][:, None], v.task_pickup[tasks][None, :]].astype(float)
        out = {}
        for _ in range(min(len(agents), len(tasks))):
            i, j = np.unravel_index(np.argmin(D), D.shape)
            out[int(agents[i])] = int(tasks[j])
            D[i, :] = np.inf
            D[:, j] = np.inf
        return out


class HungarianPolicy(Policy):
    """Optimal transport with uniform marginals == min-cost bipartite matching on d(agent, pickup)."""
    name = "hungarian"

    def __init__(self, reassign: bool = True, w_late: float = 0.0):
        self.reassign = reassign
        self.w_late = w_late
        if not reassign:
            self.name = "hungarian_noreassign"

    def cost(self, v, agents, tasks):
        dp = v.dist[v.agent_pos[agents][:, None], v.task_pickup[tasks][None, :]].astype(float)
        if self.w_late:
            dq = v.dist[v.task_pickup[tasks], v.task_delivery[tasks]].astype(float)
            dp = dp + self.w_late * np.maximum(0, v.t + dp + dq[None] - v.task_deadline[tasks][None])
        return dp

    def __call__(self, v):
        from scipy.optimize import linear_sum_assignment
        agents, tasks = self.decision_sets(v)
        if len(agents) == 0:
            return {}
        if len(tasks) == 0:
            return {int(a): -1 for a in agents}
        C = self.cost(v, agents, tasks)
        r, c = linear_sum_assignment(C)
        out = {int(a): -1 for a in agents}
        for i, j in zip(r, c):
            out[int(agents[i])] = int(tasks[j])
        return out


class SinkhornPolicy(HungarianPolicy):
    name = "sinkhorn"

    def __init__(self, eps_rel: float = 0.05, iters: int = 200):
        super().__init__(reassign=True)
        self.name = "sinkhorn"
        self.eps_rel, self.iters = eps_rel, iters

    def __call__(self, v):
        agents, tasks = self.decision_sets(v)
        if len(agents) == 0:
            return {}
        if len(tasks) == 0:
            return {int(a): -1 for a in agents}
        C = self.cost(v, agents, tasks)
        prob = cc.AssignmentProblem(agents, tasks, np.concatenate([C, np.full((len(agents), 1), C.max() * 2)], 1),
                                    np.zeros((len(agents), len(tasks) + 1, len(agents), len(tasks) + 1)),
                                    np.zeros((len(agents), len(tasks) + 1)), 0.0)
        y = cc.sinkhorn_assign(prob, self.eps_rel, self.iters)
        return _y_to_map(agents, tasks, y)


# ----------------------------------------------------------------------------- coupled-cost family
class _CoupledBase(Policy):
    reassign = True

    def __init__(self, w_conf: float = 1.0, w_late: float = 0.5, W: int = 40, max_tasks: int = 24):
        self.w_conf, self.w_late, self.W, self.max_tasks = w_conf, w_late, W, max_tasks
        self.evals: List[int] = []

    def problem(self, v):
        agents, tasks = self.decision_sets(v)
        if len(tasks) > self.max_tasks:  # keep the closest tasks (bounded decision size)
            dmin = v.dist[v.task_pickup[tasks][:, None], v.agent_pos[agents][None, :]].min(1)
            tasks = tasks[np.argsort(dmin, kind="stable")[: self.max_tasks]]
        carriers = np.where((v.agent_carrying >= 0))[0]
        fixed = [timed_path(self.pc, v.agent_pos[a], [int(v.task_delivery[v.agent_carrying[a]])], self.W)
                 for a in carriers]
        prob = cc.build_problem(v.map, v.t, agents, v.agent_pos[agents], tasks, v.task_pickup[tasks],
                                v.task_delivery[tasks], v.task_deadline[tasks], fixed, W=self.W,
                                w_conf=self.w_conf, w_late=self.w_late, pc=self.pc)
        return prob

    def __call__(self, v):
        agents, _ = self.decision_sets(v)
        if len(agents) == 0:
            return {}
        if len(v.open_tasks) == 0:
            return {int(a): -1 for a in agents}
        prob = self.problem(v)
        y, ev = self.solve(prob, v)
        self.evals.append(ev)
        return _y_to_map(prob.agents, prob.tasks, y)

    def solve(self, prob, v):
        raise NotImplementedError


class CoupledHungarianPolicy(_CoupledBase):
    """Hungarian on the additive part of J_cpl (incl. lateness term) — OT baseline on the same objective."""
    name = "hungarian_late"

    def solve(self, prob, v):
        return cc.hungarian(prob), 1


class CongestionHungarianPolicy(_CoupledBase):
    name = "cong_hungarian"

    def solve(self, prob, v):
        return cc.congestion_hungarian(prob, iters=5)


class LocalSwapPolicy(_CoupledBase):
    name = "local_swap"

    def __init__(self, budget: int = 2000, **kw):
        super().__init__(**kw)
        self.budget = budget

    def solve(self, prob, v):
        y0 = cc.hungarian(prob)
        return cc.local_swap_search(prob, y0, self.budget)


class SAPolicy(_CoupledBase):
    name = "sa_ds"

    def __init__(self, budget: int = 2000, **kw):
        super().__init__(**kw)
        self.budget = budget

    def solve(self, prob, v):
        y0 = cc.hungarian(prob)
        return cc.simulated_annealing(prob, y0, self.budget, v.rng)


class ExactPolicy(_CoupledBase):
    name = "exact_cpsat"

    def __init__(self, time_limit: float = 5.0, **kw):
        super().__init__(**kw)
        self.time_limit = time_limit

    def solve(self, prob, v):
        y, val, opt = cc.exact_cpsat(prob, True, self.time_limit)
        if y is None:
            return cc.hungarian(prob), 1
        return y, 1


class SBOPolicy(_CoupledBase):
    """Official discrete-mbd solvers (MBD / CEM / SA / SMC / LNS) on padded fixed-shape problems."""

    def __init__(self, solver: str = "MBD", Nsample: int = 256, Ndiffuse: int = 50, encoding: str = "direct",
                 n_max: int = 8, m_max: int = 16, seed: int = 0, **kw):
        kw.setdefault("max_tasks", m_max)
        super().__init__(**kw)
        self.solver, self.Nsample, self.Ndiffuse = solver, Nsample, Ndiffuse
        self.encoding, self.n_max, self.m_max, self.seed = encoding, n_max, m_max, seed
        self.name = f"{solver.lower()}_{encoding}_B{Nsample * Ndiffuse}"
        self._fn = None
        self._calls = 0

    def _compile(self):
        from src.baselines.mbd_adapter import padded_solver
        self._fn = padded_solver(self.solver, self.n_max, self.m_max, self.Nsample, self.Ndiffuse, self.encoding)

    def solve(self, prob, v):
        if self._fn is None:
            self._compile()
        from src.baselines.mbd_adapter import pad_problem
        if prob.n > self.n_max or prob.m > self.m_max:
            return cc.hungarian(prob), 1
        Cp, Pp, Fp = pad_problem(prob, self.n_max, self.m_max)
        self._calls += 1
        y_pad = self._fn(Cp, Pp, Fp, np.float32(prob.w_conf), self.seed * 100003 + self._calls)
        y = np.asarray(y_pad)[: prob.n]
        y = np.where(y >= self.m_max, prob.m, y)
        y = np.where(y >= prob.m, prob.m, y)
        if prob.dup(y) > 0:  # repair (should be rare): fall back to Hungarian
            y = cc.hungarian(prob)
        return y, self.Nsample * self.Ndiffuse


# ----------------------------------------------------------------------------- min-cost flow (LifelongTA-style)
class MinCostFlowPolicy(Policy):
    """Map-embedded min-cost flow (LifelongTA, Zhang et al. 2025), Python/OR-Tools adaptation.

    Nodes = free cells + source + sink.  source -> agent cells (cap = #agents there),
    grid arcs u->v with cost 1 (unit) or 1 + lam * traffic(v) (traffic), task pickup
    cells -> sink (cap = #tasks there).  Required flow = min(#agents, #tasks).
    Traffic = number of other agents' remaining shortest-path visits per cell
    (carrying agents' paths to delivery + current positions), i.e. a planner-free
    analogue of LifelongTA's 'Flow-Traffic' estimate.  Convex congestion on the
    flow's own arcs is modelled with ``n_pieces`` parallel arcs of increasing cost.
    The flow is decomposed into agent->task paths.
    """

    reassign = True

    def __init__(self, traffic: bool = False, lam: float = 1.0, n_pieces: int = 3, scale: int = 10):
        self.traffic, self.lam, self.n_pieces, self.scale = traffic, lam, n_pieces, scale
        self.name = "flow_traffic" if traffic else "flow_unit"

    def __call__(self, v):
        from ortools.graph.python import min_cost_flow
        agents, tasks = self.decision_sets(v)
        if len(agents) == 0:
            return {}
        if len(tasks) == 0:
            return {int(a): -1 for a in agents}
        M = v.map
        nf = M.n_free
        S, T = nf, nf + 1
        traffic = np.zeros(nf)
        if self.traffic:
            for a in np.where(v.agent_carrying >= 0)[0]:
                p = self.pc.get(int(v.agent_pos[a]), int(v.task_delivery[v.agent_carrying[a]]))
                np.add.at(traffic, p, 1.0)
            np.add.at(traffic, v.agent_pos, 1.0)
        f = min(len(agents), len(tasks))
        smcf = min_cost_flow.SimpleMinCostFlow()
        tails, heads, caps, costs = [], [], [], []
        pieces = self.n_pieces if self.traffic else 1
        for u in range(nf):
            for w in M.nbr_lists[u]:
                base = self.scale * (1.0 + self.lam * traffic[w])
                for k in range(pieces):
                    tails.append(u); heads.append(w); caps.append(1 if pieces > 1 and k < pieces - 1 else f)
                    costs.append(int(round(base + self.scale * self.lam * k)))
        ac = {}
        for a in agents:
            ac[int(v.agent_pos[a])] = ac.get(int(v.agent_pos[a]), 0) + 1
        for c, k in ac.items():
            tails.append(S); heads.append(c); caps.append(k); costs.append(0)
        tc = {}
        for t in tasks:
            tc[int(v.task_pickup[t])] = tc.get(int(v.task_pickup[t]), 0) + 1
        for c, k in tc.items():
            tails.append(c); heads.append(T); caps.append(k); costs.append(0)
        arcs = smcf.add_arcs_with_capacity_and_unit_cost(np.array(tails), np.array(heads), np.array(caps), np.array(costs))
        sup = np.zeros(nf + 2, dtype=np.int64)
        sup[S], sup[T] = f, -f
        smcf.set_nodes_supplies(np.arange(nf + 2), sup)
        st = smcf.solve()
        if st != smcf.OPTIMAL:
            return HungarianPolicy()(v)
        flow = smcf.flows(arcs)
        # residual flow graph over cells for decomposition
        out_flow: Dict[int, Dict[int, int]] = {}
        for k in np.nonzero(flow)[0]:
            u, w = int(tails[k]), int(heads[k])
            out_flow.setdefault(u, {})
            out_flow[u][w] = out_flow[u].get(w, 0) + int(flow[k])
        task_at: Dict[int, List[int]] = {}
        for t in tasks:
            task_at.setdefault(int(v.task_pickup[t]), []).append(int(t))
        result = {int(a): -1 for a in agents}
        # agents sorted by id for determinism; follow positive-flow arcs to the sink
        for a in agents:
            c = int(v.agent_pos[a])
            if out_flow.get(S, {}).get(c, 0) <= 0:
                continue
            out_flow[S][c] -= 1
            cur, steps = c, 0
            while steps < 4 * nf:
                nxt = out_flow.get(cur, {})
                if nxt.get(T, 0) > 0 and task_at.get(cur):
                    nxt[T] -= 1
                    result[int(a)] = task_at[cur].pop()
                    break
                moved = False
                for w, q in nxt.items():
                    if w != T and q > 0:
                        nxt[w] -= 1
                        cur = w
                        moved = True
                        break
                if not moved:
                    break
                steps += 1
        return result


# ----------------------------------------------------------------------------- Token passing family
class TokenPassingPolicy(Policy):
    """TP assignment rule (Ma et al. 2017): free agents, in token order (longest-idle
    first, then id), take the open unassigned task with the smallest h-value
    (distance to pickup) whose pickup/delivery is not the endpoint of another
    agent's current path.  No reassignment.  Paths come from the shared controller."""
    name = "tp"
    reassign = False

    def __call__(self, v):
        agents, tasks = self.decision_sets(v)
        if len(agents) == 0 or len(tasks) == 0:
            return {}
        endpoints = set(v.agent_goal[(v.agent_carrying >= 0) | (v.agent_assigned >= 0)].tolist())
        out, taken = {}, set()
        for a in agents:
            cand = [t for t in tasks if t not in taken and int(v.task_pickup[t]) not in endpoints
                    and int(v.task_delivery[t]) not in endpoints]
            if not cand:
                continue
            d = v.dist[v.agent_pos[a], v.task_pickup[cand]]
            t = int(cand[int(np.argmin(d))])
            out[int(a)] = t
            taken.add(t)
            endpoints.add(int(v.task_pickup[t])); endpoints.add(int(v.task_delivery[t]))
        return out


class TPTSPolicy(Policy):
    """TP with Task Swaps (Ma et al. 2017): a free agent may take a task already assigned
    to (but not yet picked up by) another agent if it reaches the pickup strictly
    earlier; the displaced agent then re-enters the token queue."""
    name = "tpts"
    reassign = True

    def __call__(self, v):
        avail = [int(a) for a in np.where(v.agent_available)[0]]
        if not avail or len(v.open_tasks) == 0:
            return {}
        owner = {int(t): int(v.task_assigned_agent[t]) for t in v.open_tasks}
        assign = {a: int(v.agent_assigned[a]) for a in avail}
        queue = [a for a in avail if assign[a] < 0] + [a for a in avail if assign[a] >= 0]
        seen = 0
        while queue and seen < 10 * len(avail) + 10:
            a = queue.pop(0)
            seen += 1
            best, best_d = assign[a], (v.dist[v.agent_pos[a], v.task_pickup[assign[a]]] if assign[a] >= 0 else np.inf)
            for t in v.open_tasks:
                t = int(t)
                d = v.dist[v.agent_pos[a], v.task_pickup[t]]
                o = owner.get(t, -1)
                if o >= 0 and o != a:
                    if o not in assign:  # owner not available for re-decision
                        continue
                    if d >= v.dist[v.agent_pos[o], v.task_pickup[t]]:
                        continue
                if d < best_d:
                    best, best_d = t, d
            if best != assign[a]:
                if assign[a] >= 0:
                    owner[assign[a]] = -1
                o = owner.get(best, -1)
                if o >= 0 and o != a:
                    assign[o] = -1
                    queue.append(o)
                owner[best] = a
                assign[a] = best
        return assign


def make_policy(name: str, **kw) -> Policy:
    table = {
        "random": RandomPolicy, "greedy": GreedyPolicy, "hungarian": HungarianPolicy,
        "sinkhorn": SinkhornPolicy, "hungarian_late": CoupledHungarianPolicy,
        "cong_hungarian": CongestionHungarianPolicy, "local_swap": LocalSwapPolicy,
        "sa_ds": SAPolicy, "exact_cpsat": ExactPolicy, "tp": TokenPassingPolicy,
        "tpts": TPTSPolicy,
    }
    if name == "hungarian_noreassign":
        return HungarianPolicy(reassign=False)
    if name == "flow_unit":
        return MinCostFlowPolicy(traffic=False)
    if name == "flow_traffic":
        return MinCostFlowPolicy(traffic=True)
    if name.startswith("sbo:"):
        _, solver, enc = name.split(":")[:3]
        return SBOPolicy(solver=solver, encoding=enc, **kw)
    return table[name](**kw)
