"""CSDT-SP on SALT's grid-world benchmark (official SALT code untouched; adapters only).

Same targets, start rows, noise streams and metrics as the phase-1 SALT evaluation
(scripts/salt_coupled.py): targets = distinct_targets(seed), starts = distinct_start_rows(seed) (or the
official random rows when N > h), noise NoiseModel(kind, p, rng_seed=seed + 10_000), rematching of unreached
agents to the targets not occupied by reached agents at every step (as SALT with rematch_every=1).
Metrics: reach rate and mean time-to-reach with unreached agents counted at the horizon.

The planner never reads the environment's noise level, noise type or noise rule: it uses the generic
kernel with its own p_hat and coefficients, fitted once on pooled validation data
(results/raw/csdt_fair/salt_config.json, scripts/run_csdt_fair.py).

  * decoupled (official MultiAgentGrid, no interaction):  CSDT-SP reduces to beta = 0, i.e. Hungarian on
    expected travel times under the planner's own noise model (value iteration), with the value-iteration
    greedy action as controller.
  * coupled (CoupledMultiAgentGrid semantics: blocking, arrived agents freeze on their targets):
    CSDT-SP assignment (encounter-priced QAP, frozen agents as stationary background)
    + the same PIBT controller and noise/blocking code as rollout_hungarian_pibt (OT + PIBT reference).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.baselines.salt_adapter.coupled import (ACTIONS, CoupledMultiAgentGrid, GridConfig, MultiAgentGrid,  # noqa: F401
                                                NoiseConfig, NoiseModel, clamp, distinct_start_rows,
                                                distinct_targets, resolve_blocking)
from src.environments.maps import GridMap
from src.methods.csdt import Problem, noisy_time
from src.methods.csdt_sp import SPConfig, _pair_tensors, decide
from src.planning.pibt import pibt_step

_MAPS: Dict = {}


def salt_map(grid: GridConfig) -> GridMap:
    key = (grid.h, grid.w)
    if key not in _MAPS:
        _MAPS[key] = GridMap(f"salt-{grid.h}x{grid.w}", "open", np.zeros((grid.h, grid.w), dtype=np.uint8))
    return _MAPS[key]


def _cell(M, p):
    return int(M.rc2cell[p[0], p[1]])


# ----------------------------------------------------------------------------- decoupled (official env)
def rollout_decoupled(grid: GridConfig, noise: NoiseConfig, N: int, seed: int, cost: str = "noisy",
                      p_model: Optional[float] = None, kernel: str = "generic") -> Dict:
    """Official MultiAgentGrid; Hungarian (cost = expected noisy time | manhattan) rematched every step;
    controller = value-iteration greedy move toward the assigned target.
    p_model / kernel: the planner's own noise model (fitted p_hat, generic kernel).  The environment's true
    noise level is never an input to the planner."""
    if cost == "noisy" and p_model is None:
        raise ValueError("p_model (the planner's own noise parameter) is required; the true noise level is not an input")
    from dataclasses import replace
    M = salt_map(grid)
    targets = distinct_targets(seed, N, grid.h, grid.w)
    starts = distinct_start_rows(seed, N, grid.h)
    env = MultiAgentGrid(replace(grid, rng_seed=seed), NoiseConfig(noise.kind, noise.p, rng_seed=seed + 10_000),
                         n_agents=N, targets=targets)
    env.reset(start_rows=starts)
    tc = [_cell(M, z) for z in targets]
    pn = 0.0 if p_model is None else float(p_model)
    V = noisy_time(M, pn, tc, kernel)                                    # (N targets, cells)
    nb = np.where(M.nbrs >= 0, M.nbrs, np.arange(M.n_free)[:, None])
    arrival = [None] * N
    for t in range(grid.horizon):
        act = [i for i in range(N) if not env.reached[i]]
        if not act:
            break
        taken = {tuple(env.pos[i]) for i in range(N) if env.reached[i]}
        free = [k for k, z in enumerate(targets) if tuple(z) not in taken]
        if len(free) < len(act):
            free = list(range(N))
        C = np.array([[V[k, _cell(M, env.pos[i])] if cost == "noisy" else
                       abs(env.pos[i][0] - targets[k][0]) + abs(env.pos[i][1] - targets[k][1]) for k in free] for i in act])
        r, c = linear_sum_assignment(C)
        goal_k = {}
        for a_, b_ in zip(r, c):
            env.goals[act[a_]] = targets[free[b_]]
            goal_k[act[a_]] = free[b_]
        actions = []
        for i in range(N):
            if env.reached[i]:
                actions.append(4); continue
            x = _cell(M, env.pos[i])
            k = goal_k[i]
            Vk = V[k]
            if kernel == "generic":
                Q = (1 - pn) * Vk[nb[x]] + pn * 0.2 * (Vk[x] + Vk[nb[x]].sum())
            else:
                Q = (1 - pn) * Vk[nb[x]] + pn * 0.25 * (Vk[x] + Vk[nb[x]].sum() - Vk[nb[x]])
            actions.append(int(np.argmin(Q)))        # ACTIONS 0..3 = up, down, left, right = MOVES order
        step = env.step(actions)
        for i, nr in enumerate(step["newly_reached"]):
            if nr and arrival[i] is None:
                arrival[i] = t + 1
    rh = [a if a is not None else grid.horizon for a in arrival]
    return {"reach_rate": sum(env.reached) / N, "mean_time_to_reach_including_unreached": float(np.mean(rh))}


# ----------------------------------------------------------------------------- coupled (PIBT controller)
class CoupledEpisode:
    """Exact re-implementation of rollout_hungarian_pibt with a pluggable assignment step."""

    def __init__(self, grid: GridConfig, noise: NoiseConfig, N: int, seed: int, noise_seed: Optional[int] = None):
        """noise_seed: extra noise realisations for the same instance (default: the evaluation stream)."""
        self.grid, self.noise, self.N, self.seed = grid, noise, N, seed
        self.M = salt_map(grid)
        self.targets = distinct_targets(seed, N, grid.h, grid.w)
        starts = distinct_start_rows(seed, N, grid.h)
        rng = np.random.default_rng(seed)
        if starts is None:
            starts = [int(x) for x in rng.integers(0, grid.h, size=N)]
        ns = seed + 10_000 if noise_seed is None else noise_seed
        self.nm = NoiseModel(NoiseConfig(noise.kind, noise.p, rng_seed=ns), n_actions=5)
        self.pos = [(r, 0) for r in starts]
        self.reached = [False] * N
        self.arrival = [None] * N
        self.tie = np.random.default_rng(seed + 1 if noise_seed is None else noise_seed + 1)
        self.blocked_total = 0
        self.goals = list(self.pos)
        self.t = 0

    def done(self):
        return self.t >= self.grid.horizon or all(self.reached)

    def decision_sets(self):
        act = [i for i in range(self.N) if not self.reached[i]]
        taken = {self.pos[i] for i in range(self.N) if self.reached[i]}
        free_t = [z for z in self.targets if z not in taken]
        return act, free_t

    def problem(self, p_model: float) -> Optional[Problem]:
        """p_model: the planner's own noise parameter (the environment's true level is never read)."""
        act, free_t = self.decision_sets()
        if not act:
            return None
        M = self.M
        tc = np.array([_cell(M, z) for z in free_t])
        bg = [np.array([_cell(M, self.pos[i])]) for i in range(self.N) if self.reached[i]]
        return Problem(M, float(self.t), np.array([_cell(M, self.pos[i]) for i in act]), tc, tc.copy(),
                       np.full(len(tc), 1e9), p=float(p_model), noise_type="model", bg_paths=bg)

    def assign_manhattan(self):
        act, free_t = self.decision_sets()
        C = np.array([[abs(self.pos[i][0] - z[0]) + abs(self.pos[i][1] - z[1]) for z in free_t] for i in act])
        r, c = linear_sum_assignment(C)
        for a, b in zip(r, c):
            self.goals[act[a]] = free_t[b]

    def assign_y(self, y):
        act, free_t = self.decision_sets()
        for i, j in zip(act, y):
            if j < len(free_t):
                self.goals[i] = free_t[j]

    def step(self):
        grid, M, N = self.grid, self.M, self.N
        pos, reached = self.pos, self.reached
        cell = lambda p: _cell(M, p)
        P = [cell(p) for p in pos]
        G = [cell(self.goals[i]) if not reached[i] else P[i] for i in range(N)]
        nxt = pibt_step(P, G, [float(not reached[i]) + 1e-3 * i for i in range(N)], M.dist, M.nbr_lists,
                        reached, set(), self.tie.random(M.n_free))
        self.nm.reset_timestep()
        intended = []
        for i in range(N):
            if reached[i]:
                intended.append(pos[i]); continue
            nr, nc = M.cell_rc[nxt[i]]
            d = (int(nr) - pos[i][0], int(nc) - pos[i][1])
            a = [k for k, v in ACTIONS.items() if v == d][0]
            a_exec = self.nm.apply(a, t=self.t, s=pos[i], agent_id=i)
            dr, dc = ACTIONS[int(a_exec)]
            intended.append((clamp(pos[i][0] + dr, 0, grid.h - 1), clamp(pos[i][1] + dc, 0, grid.w - 1)))
        pos2, bl = resolve_blocking(pos, intended)
        self.blocked_total += bl
        self.pos = pos2
        for i in range(N):
            if not reached[i] and self.pos[i] == self.goals[i]:
                reached[i] = True
                self.arrival[i] = self.t + 1
        self.t += 1

    def result(self) -> Dict:
        rh = [a if a is not None else self.grid.horizon for a in self.arrival]
        return {"reach_rate": sum(self.reached) / self.N, "mean_time_to_reach_including_unreached": float(np.mean(rh)),
                "blocked": self.blocked_total}


def run_coupled_batch(grid: GridConfig, specs: Sequence[tuple], method: str, fair: Optional[Dict] = None,
                      sp_cfg: Optional[SPConfig] = None) -> List[Dict]:
    """Lockstep run of coupled episodes; specs = [(noise, N, seed)].  method: 'manhattan' | 'sp' | 'sp0'.
    fair (required for 'sp' / 'sp0'): {"p_hat", "kernel", "beta_v", "beta_s", "beta_p"}, the same model and
    coefficients for every episode whatever its true noise.  One batched GPU solve per step for all episodes."""
    if method != "manhattan" and fair is None:
        raise ValueError("CSDT-SP needs its fitted config (fair); the true noise level is not an input")
    eps = [CoupledEpisode(grid, nz, N, s) for (nz, N, s) in specs]
    for k, e in enumerate(eps):
        e.k = k
    cfg = sp_cfg or SPConfig(kernel=fair["kernel"] if fair else "generic")
    pm = float(fair["p_hat"]) if fair else 0.0
    while True:
        live = [e for e in eps if not e.done()]
        if not live:
            break
        if method == "manhattan":
            for e in live:
                e.assign_manhattan()
        else:
            probs = [e.problem(p_model=pm) for e in live]
            inter = method == "sp"
            pts = _pair_tensors(probs, cfg, interactions=inter)
            for e, pr, pt in zip(live, probs, pts):
                if method == "sp":
                    bv, bs, bp = fair["beta_v"], fair["beta_s"], fair["beta_p"]
                    y, _ = decide(pt, bv, bs, bp=bp)
                else:
                    y, _ = decide(pt, 0.0, 0.0)
                e.assign_y(y)
        for e in live:
            e.step()
    return [e.result() for e in eps]
