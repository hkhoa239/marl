"""MARL (EPyMARL) interface to Benchmark B.

* One MARL step = one decision point (semi-MDP): the joint action is applied as an
  assignment proposal, then the simulator runs (shared PIBT controller, noise,
  disruptions) until the next decision point; the team reward is the sum of
  rewards over the interval.
* Action of agent i: 0 = keep current assignment; k in 1..K = take the k-th
  nearest open task (by distance to pickup).  Actions are masked to 0 for
  carrying / disabled / padded agents and to existing slots.  Two agents
  choosing the same task are resolved by the simulator's validator (closest
  wins) and counted against the feasible-assignment rate.
* Agents are padded to ``n_max`` (fixed team size required by EPyMARL);
  scenarios with more than ``n_max`` agents are excluded from training.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np

from src.environments.mapd import MAPDEnv, OPEN, RewardWeights, Scenario

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OWN, SLOT, GLOB = 10, 12, 3


def obs_dim(K: int) -> int:
    return OWN + SLOT * K + GLOB


def slot_tasks(env: MAPDEnv, i: int, K: int) -> np.ndarray:
    ot = env.open_tasks()
    if len(ot) == 0:
        return ot
    d = env.dist[env.pos[i], env.sc.task_pickup[ot]]
    return ot[np.argsort(d, kind="stable")[:K]]


def featurize(env: MAPDEnv, n_max: int, K: int):
    """Returns obs (n_max, obs_dim), avail (n_max, K+1), slots list."""
    sc, M = env.sc, env.map
    H, W = M.H, M.W
    D = float(env.dist.max())
    T = float(sc.horizon)
    n = sc.n_agents
    rc = M.cell_rc
    obs = np.zeros((n_max, obs_dim(K)), dtype=np.float32)
    avail = np.zeros((n_max, K + 1), dtype=np.int64)
    avail[:, 0] = 1
    goals = env.goals()
    av = env.available_agents()
    dis = env.disabled_until > env.t
    ot = env.open_tasks()
    pos_rc = rc[env.pos]
    slots = []
    for i in range(n):
        r, c = pos_rc[i]
        g = rc[goals[i]]
        o = obs[i]
        o[:OWN] = [r / H, c / W, av[i], env.carrying[i] >= 0, dis[i], env.assigned[i] >= 0,
                   (g[0] - r) / H, (g[1] - c) / W, env.dist[env.pos[i], goals[i]] / D, env.t / T]
        st = slot_tasks(env, i, K)
        slots.append(st)
        for k, tk in enumerate(st):
            p, q = sc.task_pickup[tk], sc.task_delivery[tk]
            pr, qr = rc[p], rc[q]
            owner = env.task_agent[tk]
            base = OWN + SLOT * k
            o[base:base + SLOT] = [1.0, (pr[0] - r) / H, (pr[1] - c) / W, env.dist[env.pos[i], p] / D,
                                   (qr[0] - pr[0]) / H, (qr[1] - pr[1]) / W, env.dist[p, q] / D,
                                   (sc.task_deadline[tk] - env.t) / T, (env.t - sc.task_release[tk]) / T,
                                   owner == i, owner >= 0 and owner != i,
                                   env.dist[env.pos[owner], p] / D if owner >= 0 else 0.0]
            if av[i]:
                avail[i, k + 1] = 1
        dens = np.sum(np.abs(pos_rc[:, 0] - r) + np.abs(pos_rc[:, 1] - c) <= 3) - 1
        o[OWN + SLOT * K:] = [len(ot) / (2 * n_max), av.sum() / n_max, dens / n_max]
    return obs, avail, slots


def proposal_from_actions(env: MAPDEnv, actions, slots) -> Dict[int, int]:
    prop = {}
    for i, a in enumerate(actions[: env.sc.n_agents]):
        a = int(a)
        if a > 0 and a - 1 < len(slots[i]):
            prop[i] = int(slots[i][a - 1])
    return prop


class MAPDMarlInterface:
    def __init__(self, split: str = "train", horizon: int = 200, seed: int = 0, max_tasks: int = 8,
                 n_max: int = 8, dataset_dir: Optional[str] = None, eval_mode: bool = False,
                 limit: Optional[int] = None, **kw):
        from src.data.scenarios import map_registry, scenario_from_dict
        self._from_dict = scenario_from_dict
        self.maps = map_registry()
        dd = dataset_dir or os.path.join(ROOT, "datasets", "scenarios")
        with open(os.path.join(dd, f"{split}.jsonl")) as f:
            rows = [json.loads(l) for l in f]
        rows = [r for r in rows if r["n_agents"] <= n_max and r["horizon"] <= horizon]
        if limit:
            rows = rows[:limit]
        self.rows = rows
        self.K, self.n_max = max_tasks, n_max
        self.n_agents = n_max
        self.n_actions = max_tasks + 1
        self.obs_dim = obs_dim(max_tasks)
        self.state_dim = self.obs_dim * n_max
        self.eval_mode = eval_mode
        self.rng = np.random.default_rng(seed)
        self.counter = seed if eval_mode else 0
        self.env: Optional[MAPDEnv] = None

    def _next_scenario(self) -> Scenario:
        if self.eval_mode:
            r = self.rows[self.counter % len(self.rows)]
            self.counter += 1
        else:
            r = self.rows[int(self.rng.integers(len(self.rows)))]
        return self._from_dict(r, self.maps)

    def _obs(self):
        o, av, self.slots = featurize(self.env, self.n_max, self.K)
        self._o, self._av = o, av
        return [x for x in o]

    def reset(self):
        self.env = MAPDEnv(self._next_scenario(), RewardWeights())
        return self._obs()

    def step(self, actions):
        env = self.env
        prop = proposal_from_actions(env, actions, self.slots)

        def pol(v):
            return {a: t for a, t in prop.items() if v.agent_available[a] and v.task_status[t] == OPEN}

        rew = 0.0
        out = env.step(pol)
        rew += out["reward"]
        while env.t < env.sc.horizon and not env.is_decision_point():
            rew += env.step(None)["reward"]
        done = env.t >= env.sc.horizon
        info = {}
        if done:
            m = env.metrics()
            info = {"episode_limit": True}
            for k in ("completion_rate", "throughput", "avg_flow_time_censored", "deadline_miss_rate",
                      "conflict_rate", "stuck_frac", "switch_rate", "feasible_assignment_rate",
                      "tasks_completed", "return"):
                info[k] = float(m[k])
        return self._obs(), [rew / self.n_max] * self.n_max, done, info

    def state(self):
        return self._o.reshape(-1).astype(np.float32)

    def avail_actions(self):
        return [list(r) for r in self._av]
