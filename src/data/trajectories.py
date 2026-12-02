"""Offline trajectory recording for Benchmark B (semi-MDP transitions at decision points).

One record per decision point k of an episode:
  scenario_id, seed, policy, t_k, duration (= t_{k+1} - t_k), map_name
  agent state     pos (n,), pos_rc (n,2), carrying (n,), disabled (n,), available (n,)
  task state      task_status (m,) at t_k, task_assigned_agent (m,)
  assignments     assign_prev (n,), assign_new (n,)   (task id or -1)
  action mask     mask (n, m) bool = available_i & task_j open   (packed bits on disk)
  reward          reward (sum over the interval), reward components (5,)
  next state      next_pos, next_carrying, next_task_status, next_assign  (state at t_{k+1})
  termination     truncated (horizon reached at t_{k+1}), terminated (always False)
Static per-episode data (task table, agent starts, map grid) is stored once per episode.
Policies see only AssignmentView at t_k (no future arrivals / noise), so records contain
no future information beyond what the 'next state' field explicitly represents.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

from src.environments.mapd import MAPDEnv, OPEN, RewardWeights, Scenario

RCOMP = ["deliver", "pickup", "late", "conflict", "waiting"]


class EpisodeRecorder:
    def __init__(self, sc: Scenario, policy_name: str):
        self.sc, self.policy_name = sc, policy_name
        self.recs: List[Dict] = []
        self._pending = None

    def _state(self, env: MAPDEnv):
        return dict(pos=env.pos.copy(), carrying=env.carrying.copy(), task_status=env.task_status.copy(),
                    assign=env.assigned.copy())

    def before_decision(self, env: MAPDEnv):
        self._close(env, truncated=False)
        avail = env.available_agents()
        self._pending = dict(
            t=env.t, pos=env.pos.copy(), carrying=env.carrying.copy(),
            disabled=(env.disabled_until > env.t), available=avail.copy(),
            task_status=env.task_status.copy(), task_agent=env.task_agent.copy(),
            assign_prev=env.assigned.copy(),
            mask=np.outer(avail, env.task_status == OPEN),
            reward=0.0, rcomp=np.zeros(len(RCOMP)))

    def after_decision(self, env: MAPDEnv):
        if self._pending is not None:
            self._pending["assign_new"] = env.assigned.copy()

    def after_step(self, out: Dict):
        if self._pending is not None:
            self._pending["reward"] += out["reward"]
            self._pending["rcomp"] += np.array([out["reward_components"][k] for k in RCOMP])

    def _close(self, env: MAPDEnv, truncated: bool):
        p = self._pending
        if p is None:
            return
        p["duration"] = env.t - p["t"]
        s = self._state(env)
        p.update(next_pos=s["pos"], next_carrying=s["carrying"], next_task_status=s["task_status"],
                 next_assign=s["assign"], truncated=truncated)
        self.recs.append(p)
        self._pending = None

    def finish(self, env: MAPDEnv):
        self._close(env, truncated=True)


def rollout_record(sc: Scenario, policy, weights=RewardWeights()):
    """Run one episode, recording a transition at every decision point."""
    env = MAPDEnv(sc, weights)
    policy.reset(sc)
    rec = EpisodeRecorder(sc, getattr(policy, "name", "policy"))
    while env.t < sc.horizon:
        # reproduce MAPDEnv.step's decision logic: decision happens inside step
        will_decide = env.is_decision_point()
        if will_decide:
            rec.before_decision(env)
        # wrap policy to capture the post-decision assignment
        out = env.step(policy)
        if will_decide:
            rec.after_decision(env)
        rec.after_step(out)
    rec.finish(env)
    return rec.recs, env.metrics()


def pack_shard(episodes: List[Dict], path: str):
    """episodes: list of {"scenario": Scenario, "policy": str, "recs": [...], "metrics": {...}}"""
    n_max = max(e["scenario"].n_agents for e in episodes)
    m_max = max(e["scenario"].n_tasks for e in episodes)
    D = sum(len(e["recs"]) for e in episodes)
    A = lambda shape, fill, dt: np.full(shape, fill, dtype=dt)
    arr = {
        "ep": A(D, -1, np.int32), "t": A(D, 0, np.int32), "duration": A(D, 0, np.int32),
        "pos": A((D, n_max), -1, np.int32), "carrying": A((D, n_max), -1, np.int32),
        "disabled": A((D, n_max), 0, np.bool_), "available": A((D, n_max), 0, np.bool_),
        "task_status": A((D, m_max), -1, np.int8), "task_agent": A((D, m_max), -1, np.int16),
        "assign_prev": A((D, n_max), -1, np.int32), "assign_new": A((D, n_max), -1, np.int32),
        "reward": A(D, 0, np.float32), "rcomp": A((D, len(RCOMP)), 0, np.float32),
        "next_pos": A((D, n_max), -1, np.int32), "next_carrying": A((D, n_max), -1, np.int32),
        "next_task_status": A((D, m_max), -1, np.int8), "next_assign": A((D, n_max), -1, np.int32),
        "truncated": A(D, 0, np.bool_), "terminated": A(D, 0, np.bool_),
    }
    masks = []
    ep_meta = []
    k = 0
    for ei, e in enumerate(episodes):
        sc = e["scenario"]
        n, m = sc.n_agents, sc.n_tasks
        for r in e["recs"]:
            arr["ep"][k] = ei; arr["t"][k] = r["t"]; arr["duration"][k] = r["duration"]
            for key in ("pos", "carrying", "assign_prev", "assign_new", "next_pos", "next_carrying", "next_assign"):
                arr[key][k, :n] = r[key]
            arr["disabled"][k, :n] = r["disabled"]; arr["available"][k, :n] = r["available"]
            arr["task_status"][k, :m] = r["task_status"]; arr["task_agent"][k, :m] = r["task_agent"]
            arr["next_task_status"][k, :m] = r["next_task_status"]
            arr["reward"][k] = r["reward"]; arr["rcomp"][k] = r["rcomp"]
            arr["truncated"][k] = r["truncated"]
            mk = np.zeros((n_max, m_max), dtype=bool); mk[:n, :m] = r["mask"]
            masks.append(np.packbits(mk.reshape(-1)))
            k += 1
        ep_meta.append(dict(scenario_id=sc.scenario_id, seed=sc.seed, split=sc.split, policy=e["policy"],
                            map_name=sc.map.name, map_digest=sc.map.digest(), n_agents=n, n_tasks=m,
                            horizon=sc.horizon, metrics={kk: v for kk, v in e["metrics"].items()}))
    arr["mask_packed"] = np.stack(masks) if masks else np.zeros((0, 1), np.uint8)
    # static per-episode tables
    E = len(episodes)
    tp = A((E, m_max), -1, np.int32); tq = A((E, m_max), -1, np.int32)
    tr = A((E, m_max), -1, np.int32); td = A((E, m_max), -1, np.int32); st = A((E, n_max), -1, np.int32)
    for ei, e in enumerate(episodes):
        sc = e["scenario"]
        tp[ei, :sc.n_tasks] = sc.task_pickup; tq[ei, :sc.n_tasks] = sc.task_delivery
        tr[ei, :sc.n_tasks] = sc.task_release; td[ei, :sc.n_tasks] = sc.task_deadline
        st[ei, :sc.n_agents] = sc.agent_starts
    arr.update(task_pickup=tp, task_delivery=tq, task_release=tr, task_deadline=td, agent_starts=st,
               n_max=np.int32(n_max), m_max=np.int32(m_max))
    np.savez_compressed(path, **arr)
    with open(path.replace(".npz", ".meta.json"), "w") as f:
        json.dump(ep_meta, f)
