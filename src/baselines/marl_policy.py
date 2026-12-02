"""Run EPyMARL-trained agents (MAPPO/IPPO/QMIX/VDN on Benchmark B) inside our evaluation harness.

The official EPyMARL ``RNNAgent`` (external/epymarl/src/modules/agents/rnn_agent.py)
is rebuilt from the sacred run config and loaded from ``agent.th``.  Inputs are
constructed exactly as in EPyMARL's BasicMAC: obs (src.environments.mapd_marl.featurize)
[+ last action one-hot] [+ agent-id one-hot].  Test-mode action selection is greedy
over available actions (soft_policies with test_greedy / epsilon_greedy with
evaluation_epsilon = 0).  The GRU hidden state is carried across decision points.

Note: in training, observations are computed at the end of the previous interval;
in the harness the policy is queried inside env.step after that step's disruption
draw — a minor timing difference that only matters if a breakdown starts exactly
at a decision step (the proposal is then validated/repaired by the simulator).
"""
from __future__ import annotations

import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

from src.baselines.assignment import Policy
from src.environments.mapd_marl import featurize, proposal_from_actions, obs_dim

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EPY = os.path.join(ROOT, "external", "epymarl", "src")
RES = os.path.join(ROOT, "results", "raw", "epymarl")


class _ViewEnv:
    """Duck-typed MAPDEnv built from an AssignmentView (only what featurize needs)."""

    def __init__(self, v, n_agents):
        self.map, self.dist, self.t = v.map, v.dist, v.t
        self.pos, self.carrying, self.assigned = v.agent_pos, v.agent_carrying, v.agent_assigned
        self.task_agent = v.task_assigned_agent
        self.disabled_until = np.where(v.agent_disabled, v.t + 1, 0)
        self._avail, self._goal, self._open = v.agent_available, v.agent_goal, v.open_tasks
        self.sc = SimpleNamespace(task_pickup=v.task_pickup, task_delivery=v.task_delivery,
                                  task_deadline=v.task_deadline, task_release=v.task_release,
                                  horizon=v.horizon, n_agents=n_agents)

    def goals(self):
        return self._goal

    def available_agents(self):
        return self._avail

    def open_tasks(self):
        return self._open


class MARLPolicy(Policy):
    reassign = True

    def __init__(self, model_dir: str, cfg: dict, name: str):
        if EPY not in sys.path:
            sys.path.insert(0, EPY)
        from modules.agents.rnn_agent import RNNAgent
        self.cfg = cfg
        self.name = name
        self.K = int(cfg["env_args"].get("max_tasks", 8))
        self.n_max = int(cfg["env_args"].get("n_max", 8))
        self.n_actions = self.K + 1
        inp = obs_dim(self.K) + (self.n_actions if cfg.get("obs_last_action") else 0) + \
            (self.n_max if cfg.get("obs_agent_id") else 0)
        args = SimpleNamespace(hidden_dim=cfg["hidden_dim"], use_rnn=cfg.get("use_rnn", True), n_actions=self.n_actions)
        self.agent = RNNAgent(inp, args)
        self.agent.load_state_dict(torch.load(os.path.join(model_dir, "agent.th"), map_location="cpu", weights_only=True))
        self.agent.eval()
        self.n_params = sum(p.numel() for p in self.agent.parameters())

    def reset(self, scenario):
        super().reset(scenario)
        self.h = self.agent.init_hidden().expand(self.n_max, -1).clone()
        self.last = np.zeros((self.n_max, self.n_actions), dtype=np.float32)
        self.n_real = scenario.n_agents

    def __call__(self, v):
        if self.n_real > self.n_max:
            raise RuntimeError("MARL policy trained for n_max agents; scenario has more")
        env = _ViewEnv(v, self.n_real)
        obs, avail, slots = featurize(env, self.n_max, self.K)
        parts = [obs]
        if self.cfg.get("obs_last_action"):
            parts.append(self.last)
        if self.cfg.get("obs_agent_id"):
            parts.append(np.eye(self.n_max, dtype=np.float32))
        x = torch.from_numpy(np.concatenate(parts, axis=1))
        with torch.no_grad():
            q, self.h = self.agent(x, self.h)
        q = q.numpy()
        q[avail == 0] = -1e10
        acts = q.argmax(1)
        self.last = np.eye(self.n_actions, dtype=np.float32)[acts]
        return proposal_from_actions(env, acts, slots)


def find_run(alg: str, seed: int, env_key: str = "mapd_train"):
    runs = []
    for cfgp in glob.glob(os.path.join(RES, "sacred", alg, env_key, "*", "config.json")):
        c = json.load(open(cfgp))
        if c.get("seed") == seed:
            runs.append((os.path.getmtime(cfgp), cfgp, c))
    if not runs:
        raise FileNotFoundError(f"no sacred run for {alg} seed {seed}")
    _, cfgp, c = sorted(runs)[-1]
    models = sorted(glob.glob(os.path.join(RES, "models", f"{alg}_seed{seed}_*")), key=os.path.getmtime)
    # EPyMARL names model dirs '<alg>_seed<s>_<env key>_<time>'; MAPD has no gym key -> 'None'
    tag = "_None_" if env_key.startswith("mapd") else env_key
    models = [m for m in models if tag in os.path.basename(m)]
    if not models:
        raise FileNotFoundError(f"no model dir for {alg} seed {seed}")
    md = models[-1]
    steps = sorted((int(s) for s in os.listdir(md) if s.isdigit()))
    return os.path.join(md, str(steps[-1])), c, steps[-1]


def load_marl_policy(spec: str) -> MARLPolicy:
    """spec = '<alg>:<seed>' e.g. 'mappo:0'."""
    alg, seed = spec.split(":")
    md, cfg, step = find_run(alg, int(seed))
    p = MARLPolicy(md, cfg, f"marl_{alg}_s{seed}")
    p.trained_steps = step
    return p
