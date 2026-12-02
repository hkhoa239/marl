"""SALT-style learned cost-to-go for Benchmark B (adaptation of SALT's separation principle).

SALT learns a target-conditioned cost-to-go j(s, z) with single-agent RL and uses
it as the transport cost of the OT assignment.  In Benchmark B the low-level
controller is fixed (shared PIBT), so the analogue is *policy evaluation* of
j(s, z) = expected number of steps for an agent at cell s to reach cell z under
the shared controller, *in multi-agent traffic with execution noise*:

    j(s, z) <- j(s, z) + alpha * (1 + [z not reached] * j(s', z) - j(s, z))

learned with TD(0) from per-step agent transitions on training scenarios, one
table per map (tabular, like SALT-Q), initialised at the BFS distance so only the
excess delay (congestion, noise, dynamic obstacles) is learned.  Data are
collected on-policy: Hungarian on the current j with epsilon-random assignments
(epsilon 0.5 -> 0.05), mirroring SALT's training scheme.

LearnedCostHungarian uses C[i, j] = j(a_i, p_j) (same structure as HungarianPolicy).
Unseen maps fall back to BFS distance (tabular j does not transfer).
"""
from __future__ import annotations

import os
import pickle
from typing import Dict, List

import numpy as np

from src.baselines.assignment import HungarianPolicy, RandomPolicy
from src.environments.mapd import MAPDEnv, RewardWeights, Scenario

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class LearnedCostTable:
    def __init__(self):
        self.J: Dict[str, np.ndarray] = {}
        self.visits: Dict[str, np.ndarray] = {}

    def table(self, m):
        if m.name not in self.J:
            self.J[m.name] = m.dist.astype(np.float32).copy()
            self.visits[m.name] = np.zeros(m.dist.shape, dtype=np.int32)
        return self.J[m.name]

    def get(self, m, s, z):
        if m.name in self.J:
            return self.J[m.name][s, z]
        return m.dist[s, z].astype(np.float32)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"J": self.J, "visits": self.visits}, f)

    @staticmethod
    def load(path):
        t = LearnedCostTable()
        with open(path, "rb") as f:
            d = pickle.load(f)
        t.J, t.visits = d["J"], d["visits"]
        return t


class LearnedCostHungarian(HungarianPolicy):
    def __init__(self, table_or_path, eps: float = 0.0):
        super().__init__(reassign=True)
        self.tab = LearnedCostTable.load(table_or_path) if isinstance(table_or_path, str) else table_or_path
        self.eps = eps
        self.name = "salt_learned_cost"
        self._rand = RandomPolicy()

    def cost(self, v, agents, tasks):
        m = v.map
        if m.name in self.tab.J:
            return self.tab.J[m.name][v.agent_pos[agents][:, None], v.task_pickup[tasks][None, :]].astype(float)
        return super().cost(v, agents, tasks)

    def __call__(self, v):
        if self.eps > 0 and v.rng.random() < self.eps:
            return self._rand(v)
        return super().__call__(v)


def train_learned_cost(scenarios: List[Scenario], alpha0: float = 0.25, alpha1: float = 0.02,
                       eps0: float = 0.5, eps1: float = 0.05, log_every: int = 500) -> LearnedCostTable:
    tab = LearnedCostTable()
    E = len(scenarios)
    for e, sc in enumerate(scenarios):
        frac = e / max(1, E - 1)
        alpha = alpha0 + (alpha1 - alpha0) * min(1.0, frac / 0.5)
        eps = eps0 * (eps1 / eps0) ** min(1.0, frac / 0.5)
        pol = LearnedCostHungarian(tab, eps=eps)
        pol.reset(sc)
        env = MAPDEnv(sc, RewardWeights())
        J = tab.table(sc.map)
        V = tab.visits[sc.map.name]
        while env.t < sc.horizon:
            s0 = env.pos.copy()
            env.step(pol)
            # goals *after* the decision of this step = targets the agents moved towards
            g = env._last_goals if hasattr(env, "_last_goals") else None
            if g is None:
                continue
            s1 = env.pos
            act = env._last_active
            for i in np.where(act)[0]:
                s, z, s2 = s0[i], g[i], s1[i]
                reached = s2 == z
                target = 1.0 + (0.0 if reached else J[s2, z])
                J[s, z] += alpha * (target - J[s, z])
                V[s, z] += 1
        if log_every and (e + 1) % log_every == 0:
            print(f"[learned-cost] {e+1}/{E} alpha={alpha:.3f} eps={eps:.3f}", flush=True)
    return tab
