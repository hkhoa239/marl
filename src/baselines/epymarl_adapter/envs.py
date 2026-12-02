"""EPyMARL ``MultiAgentEnv`` adapters (kept outside external/epymarl).

* ``TarwareEnv``: TA-RWARE with (i) gymnasium-style reset, (ii) the env's own
  ``compute_valid_action_masks()`` exposed as EPyMARL avail-actions (the stock
  ``gymma`` wrapper marks every action as available), (iii) episode-level
  scalar metrics in the terminal ``info`` (EPyMARL sums terminal infos).
* ``MAPDEnv``: our Benchmark-B simulator (src/environments/mapd.py) exposed
  with the assignment-level action space used by the MARL baselines.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from envs.multiagentenv import MultiAgentEnv  # noqa: E402  (EPyMARL module)


class TarwareEnv(MultiAgentEnv):
    def __init__(self, key, time_limit=500, seed=0, common_reward=True,
                 reward_scalarisation="sum", **kwargs):
        import gymnasium as gym
        import tarware  # noqa: F401
        self._env = gym.make(key).unwrapped
        self.n_agents = self._env.num_agents
        self.episode_limit = time_limit
        self._seed = seed
        self._episode = 0
        self.common_reward = common_reward
        self.agg = (lambda r: float(np.sum(r))) if reward_scalarisation == "sum" else (lambda r: float(np.mean(r)))
        self.obs_dim = max(int(np.prod(s.shape)) for s in self._env.observation_space)
        self.n_actions = max(int(s.n) for s in self._env.action_space)
        self._obs = None
        self._t = 0
        self._stats = {}

    def _pad(self, obs):
        return [np.pad(np.asarray(o, dtype=np.float32).ravel(), (0, self.obs_dim - np.size(o))) for o in obs]

    def reset(self, seed=None, options=None):
        s = self._seed * 100_000 + self._episode if seed is None else seed
        self._episode += 1
        self._obs = self._pad(self._env.reset(seed=int(s)))
        self._t = 0
        self._stats = dict(deliveries=0, clashes=0, stucks=0)
        return self._obs, {}

    def step(self, actions):
        actions = [int(a) for a in actions]
        obs, r, term, trunc, info = self._env.step(actions)
        self._obs = self._pad(obs)
        self._t += 1
        self._stats["deliveries"] += info["shelf_deliveries"]
        self._stats["clashes"] += info["clashes"]
        self._stats["stucks"] += info["stucks"]
        done = bool(all(term) or all(trunc) or self._t >= self.episode_limit)
        out = {}
        if done:
            out = {
                "episode_limit": True,  # TA-RWARE only ends on the step limit
                "deliveries": float(self._stats["deliveries"]),
                "pick_rate": self._stats["deliveries"] * 3600.0 / (5 * self._t),
                "clashes": float(self._stats["clashes"]),
                "stucks": float(self._stats["stucks"]),
            }
        rew = self.agg(r) if self.common_reward else [float(x) for x in r]
        return self._obs, rew, done, False, out

    def get_obs(self):
        return self._obs

    def get_obs_agent(self, i):
        return self._obs[i]

    def get_obs_size(self):
        return self.obs_dim

    def get_state(self):
        return np.concatenate(self._obs).astype(np.float32)

    def get_state_size(self):
        return self.obs_dim * self.n_agents

    def get_avail_actions(self):
        m = self._env.compute_valid_action_masks().astype(np.int64)
        # guarantee at least one valid action (NOOP=0 is always executable)
        m[:, 0] = np.where(m.sum(1) == 0, 1, m[:, 0])
        return [list(row) for row in m]

    def get_avail_agent_actions(self, i):
        return self.get_avail_actions()[i]

    def get_total_actions(self):
        return self.n_actions

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()

    def seed(self, seed=None):
        self._seed = seed

    def save_replay(self):
        pass

    def get_stats(self):
        return {}


class MAPDEnv(MultiAgentEnv):
    """Assignment-level MARL interface to the Benchmark-B MAPD simulator.

    Each agent's discrete action selects a slot in the visible task list
    (``max_tasks`` slots) or 'no-op/keep current task'.  Low-level motion is
    executed by the shared reservation-based planner, identical to the one used
    by the assignment baselines.  Observation/state construction lives in
    ``src.environments.mapd_marl`` so that the same features are used by any
    learned method.
    """

    def __init__(self, scenario_split="train", time_limit=200, seed=0, common_reward=True,
                 reward_scalarisation="sum", max_tasks=16, dataset_dir=None, **kwargs):
        from src.environments.mapd_marl import MAPDMarlInterface
        self.iface = MAPDMarlInterface(split=scenario_split, horizon=time_limit, seed=seed,
                                       max_tasks=max_tasks, dataset_dir=dataset_dir, **kwargs)
        self.n_agents = self.iface.n_agents
        self.episode_limit = time_limit
        self.common_reward = common_reward
        self._obs = None

    def reset(self, seed=None, options=None):
        self._obs = self.iface.reset()
        return self._obs, {}

    def step(self, actions):
        obs, rew, done, info = self.iface.step([int(a) for a in actions])
        self._obs = obs
        r = float(np.sum(rew)) if self.common_reward else [float(x) for x in rew]
        return obs, r, done, False, info

    def get_obs(self):
        return self._obs

    def get_obs_agent(self, i):
        return self._obs[i]

    def get_obs_size(self):
        return self.iface.obs_dim

    def get_state(self):
        return self.iface.state()

    def get_state_size(self):
        return self.iface.state_dim

    def get_avail_actions(self):
        return self.iface.avail_actions()

    def get_avail_agent_actions(self, i):
        return self.iface.avail_actions()[i]

    def get_total_actions(self):
        return self.iface.n_actions

    def render(self):
        pass

    def close(self):
        pass

    def seed(self, seed=None):
        pass

    def save_replay(self):
        pass

    def get_stats(self):
        return {}
