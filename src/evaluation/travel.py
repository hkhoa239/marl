"""Passive per-task travel-time decomposition for MAPD episodes (does not change simulator semantics).

For every delivered task j, with the agent that finally served it:
    wait      = t_assign - release           (until the serving agent was (last) assigned to j)
    approach  = t_pick   - t_assign          ideal: d(agent position at t_assign, p_j)
    carry     = t_done   - t_pick            ideal: d(p_j, q_j)
    travel    = approach + carry             travel delay = travel - ideal (congestion + noise + yielding)
    flow      = t_done - release = wait + travel
Unambiguous under reassignment (used for the headline):
    empty leg = t_pick - t_free              ideal: d(position when the serving agent became free, p_j)
    cycle     = t_done - t_free = empty leg + carry       ideal: d(free position, p_j) + d(p_j, q_j)
  where t_free is the serving agent's previous delivery time (or 0); cycle delay = cycle - ideal
  (detours from reassignment, idling, congestion, noise).  In saturated regimes throughput ~ n / cycle.
Usage: tr = TravelTracker(env); before each env.step: tr.before(); after: tr.after(); tr.summary().
"""
from __future__ import annotations

import numpy as np

from src.environments.mapd import DONE


class TravelTracker:
    def __init__(self, env):
        self.env = env
        m = env.sc.n_tasks
        self.assign_t = np.full(m, -1, np.int64)
        self.assign_agent = np.full(m, -1, np.int64)
        self.assign_d = np.zeros(m)
        n = env.sc.n_agents
        self.free_t = np.zeros(n, np.int64)
        self.free_pos = env.pos.copy()
        self.task_free_t = np.full(m, -1, np.int64)
        self.task_free_d = np.zeros(m)

    def before(self):
        e = self.env
        self._t = e.t
        self._pos = e.pos.copy()
        self._assigned = e.assigned.copy()
        self._carrying = e.carrying.copy()

    def after(self):
        e = self.env
        d = e.dist
        P = e.sc.task_pickup
        new = np.where((e.assigned >= 0) & (e.assigned != self._assigned))[0]
        for a in new:
            j = int(e.assigned[a])
            self.assign_t[j] = self._t
            self.assign_agent[j] = a
            self.assign_d[j] = d[self._pos[a], P[j]]
        # assigned and picked up within the same step (assignment already cleared at pickup)
        picked = np.where(e.task_pick_t == e.t)[0]
        for j in picked:
            holder = np.where(e.carrying == j)[0]
            if len(holder) == 0:
                continue
            a = int(holder[0])
            if self.assign_agent[j] != a:
                self.assign_t[j] = self._t
                self.assign_agent[j] = a
                self.assign_d[j] = d[self._pos[a], P[j]]
            self.task_free_t[j] = self.free_t[a]
            self.task_free_d[j] = d[self.free_pos[a], P[j]]
        # deliveries: the carrying agent becomes free at its delivery cell
        for j in np.where(e.task_done_t == e.t)[0]:
            holder = np.where(self._carrying == j)[0]
            if len(holder):
                a = int(holder[0])
                self.free_t[a] = e.t
                self.free_pos[a] = e.pos[a]

    def summary(self) -> dict:
        e = self.env
        sc = e.sc
        done = np.where((e.task_status == DONE) & (self.assign_t >= 0) & (self.task_free_t >= 0))[0]
        if len(done) == 0:
            return {}
        wait = self.assign_t[done] - sc.task_release[done]
        appr = e.task_pick_t[done] - self.assign_t[done]
        carry = e.task_done_t[done] - e.task_pick_t[done]
        i_appr = self.assign_d[done]
        i_carry = e.dist[sc.task_pickup[done], sc.task_delivery[done]].astype(float)
        travel = appr + carry
        ideal = i_appr + i_carry
        return {
            "tt_n": int(len(done)),
            "tt_wait": float(wait.mean()),
            "tt_approach": float(appr.mean()), "tt_approach_ideal": float(i_appr.mean()),
            "tt_carry": float(carry.mean()), "tt_carry_ideal": float(i_carry.mean()),
            "tt_travel": float(travel.mean()), "tt_travel_ideal": float(ideal.mean()),
            "tt_travel_delay": float((travel - ideal).mean()),
            "tt_travel_delay_ratio": float((travel - ideal).sum() / max(ideal.sum(), 1e-9)),
            "tt_carry_delay": float((carry - i_carry).mean()),
            "tt_total_travel": float(travel.sum()),
            "tt_empty": float((e.task_pick_t[done] - self.task_free_t[done]).mean()),
            "tt_empty_ideal": float(self.task_free_d[done].mean()),
            "tt_cycle": float((e.task_done_t[done] - self.task_free_t[done]).mean()),
            "tt_cycle_ideal": float((self.task_free_d[done] + i_carry).mean()),
            "tt_cycle_delay": float(((e.task_done_t[done] - self.task_free_t[done]) - self.task_free_d[done] - i_carry).mean()),
        }
