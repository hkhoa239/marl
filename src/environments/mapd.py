"""Benchmark B: lightweight stochastic dynamic Multi-Agent Pickup and Delivery.

One environment step (time t -> t+1):
  1. release tasks with release == t;
  2. agent disruptions (breakdowns) start/stop; a broken agent that has not
     yet picked up its task loses the assignment (task returns to the pool);
  3. dynamic obstacles take one random-walk step (never onto agents);
  4. if this is a decision point, the assignment policy is queried; its output
     is validated (only open tasks, only available agents, no duplicates) and
     repaired if needed;
  5. goals: delivery cell if carrying, pickup cell if assigned, else stay;
  6. the shared PIBT controller plans a collision-free joint move;
  7. execution noise (independent / zone-correlated / global): a failing agent
     either stalls or slips to a random neighbour;
  8. conflicts created by noise are resolved by cancelling moves (fixpoint);
     each cancelled move caused by another agent counts as an attempted conflict;
  9. pickups/deliveries happen on arrival (pickup strictly before delivery);
 10. deadline misses are registered; rewards and metrics are accumulated.

All stochastic streams (task arrivals, noise, breakdowns, obstacle motion,
planner tie-breaks) are pre-drawn from the scenario seed and indexed by
(t, agent), so every method faces the same disturbance realisation (common
random numbers) and nothing about the future is exposed to policies.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from src.environments.maps import GridMap
from src.planning.pibt import pibt_step

# task status codes
UNRELEASED, OPEN, PICKED, DONE = 0, 1, 2, 3


@dataclass
class RewardWeights:
    deliver: float = 1.0      # + per delivered task
    pickup: float = 0.0       # + per pickup (shaping; 0 by default)
    late: float = 0.5         # - per task whose deadline passes undelivered
    conflict: float = 0.01    # - per attempted conflict
    waiting: float = 0.01     # - per released-but-undelivered task per step


@dataclass
class Scenario:
    scenario_id: str
    split: str
    seed: int
    map: GridMap
    n_agents: int
    agent_starts: np.ndarray            # (n,) free-cell idx
    task_pickup: np.ndarray             # (m,)
    task_delivery: np.ndarray
    task_release: np.ndarray
    task_deadline: np.ndarray
    horizon: int = 200
    noise_p: float = 0.0
    noise_type: str = "independent"     # none | independent | correlated | global
    slip_frac: float = 0.5              # P(slip | failure); else stall
    zone_size: int = 4
    breakdown_rate: float = 0.0         # per agent-step
    breakdown_duration: int = 20
    n_dyn_obstacles: int = 0
    dyn_starts: Optional[np.ndarray] = None
    decision_period: int = 10           # periodic re-decision (event-triggered otherwise)
    meta: Dict = field(default_factory=dict)

    @property
    def n_tasks(self) -> int:
        return len(self.task_pickup)


@dataclass
class AssignmentView:
    """Everything an assignment policy may observe at a decision point."""
    t: int
    horizon: int
    map: GridMap
    dist: np.ndarray
    agent_pos: np.ndarray
    agent_carrying: np.ndarray
    agent_assigned: np.ndarray
    agent_available: np.ndarray
    agent_disabled: np.ndarray
    agent_goal: np.ndarray
    open_tasks: np.ndarray
    task_pickup: np.ndarray
    task_delivery: np.ndarray
    task_release: np.ndarray
    task_deadline: np.ndarray
    task_status: np.ndarray
    task_assigned_agent: np.ndarray
    dyn_obstacles: np.ndarray
    rng: np.random.Generator             # no noise level here: policies must not read it (R10)


class MAPDEnv:
    def __init__(self, scenario: Scenario, weights: RewardWeights = RewardWeights(),
                 stuck_window: int = 20, record: bool = False):
        self.sc = scenario
        self.w = weights
        self.map = scenario.map
        self.dist = self.map.dist
        self.nbr = self.map.nbr_lists
        self.stuck_window = stuck_window
        self.record = record
        self.reset()

    # ------------------------------------------------------------------
    def _draw_streams(self):
        sc, T, n = self.sc, self.sc.horizon, self.sc.n_agents
        ss = np.random.SeedSequence([sc.seed, 7919])
        s_noise, s_brk, s_dyn, s_tie, s_pol = ss.spawn(5)
        rn = np.random.default_rng(s_noise)
        self.U_fail = rn.random((T, n))
        self.U_slip = rn.random((T, n))
        self.slip_dir = rn.integers(0, 4, size=(T, n))
        n_zones = int(np.ceil(self.map.H / sc.zone_size) * np.ceil(self.map.W / sc.zone_size))
        self.U_zone = rn.random((T, n_zones))
        self.U_glob = rn.random(T)
        rb = np.random.default_rng(s_brk)
        self.U_brk = rb.random((T, n))
        rd = np.random.default_rng(s_dyn)
        self.dyn_dir = rd.integers(0, 5, size=(T, max(1, sc.n_dyn_obstacles)))
        self.tie_rng = np.random.default_rng(s_tie)
        self.policy_rng = np.random.default_rng(s_pol)
        zc = int(np.ceil(self.map.W / sc.zone_size))
        rc = self.map.cell_rc
        self.cell_zone = (rc[:, 0] // sc.zone_size) * zc + (rc[:, 1] // sc.zone_size)

    def reset(self):
        sc = self.sc
        n, m = sc.n_agents, sc.n_tasks
        self._draw_streams()
        self.t = 0
        self.pos = sc.agent_starts.astype(np.int64).copy()
        assert len(set(self.pos.tolist())) == n, "agent starts must be distinct"
        self.carrying = -np.ones(n, dtype=np.int64)
        self.assigned = -np.ones(n, dtype=np.int64)
        self.disabled_until = np.zeros(n, dtype=np.int64)
        self.prio_elapsed = np.zeros(n, dtype=np.float64)
        self.prio_eps = (np.arange(n) + 1) / (n + 1) * 1e-3
        self.last_move_t = np.zeros(n, dtype=np.int64)
        self.task_status = np.full(m, UNRELEASED, dtype=np.int64)
        self.task_agent = -np.ones(m, dtype=np.int64)
        self.task_pick_t = -np.ones(m, dtype=np.int64)
        self.task_done_t = -np.ones(m, dtype=np.int64)
        self.task_missed = np.zeros(m, dtype=bool)
        self.task_ever_assigned = np.zeros(m, dtype=bool)
        self.dyn = (sc.dyn_starts.astype(np.int64).copy() if sc.n_dyn_obstacles > 0
                    else np.zeros(0, dtype=np.int64))
        self.ep_reward = 0.0
        self.reward_comp = {k: 0.0 for k in ("deliver", "pickup", "late", "conflict", "waiting")}
        self.n_conflicts = 0
        self.n_moves_attempted = 0
        self.n_agent_steps = 0
        self.n_stuck_agent_steps = 0
        self.deadlock_events = 0
        self._stuck_flag = np.zeros(n, dtype=bool)
        self.n_switches = 0
        self.n_decisions = 0
        self.n_infeasible_decisions = 0
        self.n_violations = 0
        self.assign_latency: List[float] = []
        self.newly_freed = True
        self.released_flag = True
        self.trace: List[Dict] = []
        self._release()
        return self

    # ------------------------------------------------------------------ snapshots (oracle / rollouts)
    _STATE_ARRAYS = ("pos", "carrying", "assigned", "disabled_until", "prio_elapsed", "last_move_t",
                     "task_status", "task_agent", "task_pick_t", "task_done_t", "task_missed",
                     "task_ever_assigned", "dyn", "_stuck_flag")

    def clone(self) -> "MAPDEnv":
        """Independent copy of the episode state at the current time.

        Mutable state is copied; the scenario, map, distance matrix and the pre-drawn
        disturbance streams are shared (read-only; ``reseed_future`` replaces them with
        new arrays instead of writing into them)."""
        import copy
        new = MAPDEnv.__new__(MAPDEnv)
        new.__dict__.update(self.__dict__)
        for k in self._STATE_ARRAYS:
            new.__dict__[k] = getattr(self, k).copy()
        new.reward_comp = dict(self.reward_comp)
        new.assign_latency = list(self.assign_latency)
        new.trace = []
        new.record = False
        new.tie_rng = copy.deepcopy(self.tie_rng)
        new.policy_rng = copy.deepcopy(self.policy_rng)
        return new

    def reseed_future(self, seed: int, t_from: Optional[int] = None) -> "MAPDEnv":
        """Redraw every stochastic stream (noise, breakdowns, obstacle moves, tie-breaks,
        policy randomness) for steps t >= t_from (default: current t) from ``seed``.
        Steps before t_from keep their original draws, so a decision context at t_from-1
        is identical across reseeds (common random numbers across candidates)."""
        t0 = self.t if t_from is None else t_from
        T = self.sc.horizon
        if t0 >= T:
            return self
        rn = np.random.default_rng([int(seed), 104729])
        k = T - t0

        def redraw(name, sampler):
            a = getattr(self, name).copy()
            a[t0:] = sampler(a[t0:].shape)
            setattr(self, name, a)

        redraw("U_fail", rn.random)
        redraw("U_slip", rn.random)
        redraw("slip_dir", lambda s: rn.integers(0, 4, size=s))
        redraw("U_zone", rn.random)
        redraw("U_glob", rn.random)
        redraw("U_brk", rn.random)
        redraw("dyn_dir", lambda s: rn.integers(0, 5, size=s))
        self.tie_rng = np.random.default_rng([int(seed), 1299709])
        self.policy_rng = np.random.default_rng([int(seed), 15485863])
        return self

    # ------------------------------------------------------------------
    def _release(self):
        new = np.where((self.task_status == UNRELEASED) & (self.sc.task_release <= self.t))[0]
        if len(new):
            self.task_status[new] = OPEN
            self.released_flag = True

    def open_tasks(self) -> np.ndarray:
        return np.where(self.task_status == OPEN)[0]

    def available_agents(self) -> np.ndarray:
        return (self.carrying < 0) & (self.disabled_until <= self.t)

    def goals(self) -> np.ndarray:
        g = self.pos.copy()
        c = self.carrying >= 0
        g[c] = self.sc.task_delivery[self.carrying[c]]
        a = (~c) & (self.assigned >= 0)
        g[a] = self.sc.task_pickup[self.assigned[a]]
        return g

    def view(self) -> AssignmentView:
        return AssignmentView(
            t=self.t, horizon=self.sc.horizon, map=self.map, dist=self.dist,
            agent_pos=self.pos.copy(), agent_carrying=self.carrying.copy(),
            agent_assigned=self.assigned.copy(), agent_available=self.available_agents(),
            agent_disabled=self.disabled_until > self.t, agent_goal=self.goals(),
            open_tasks=self.open_tasks(), task_pickup=self.sc.task_pickup,
            task_delivery=self.sc.task_delivery, task_release=self.sc.task_release,
            task_deadline=self.sc.task_deadline, task_status=self.task_status.copy(),
            task_assigned_agent=self.task_agent.copy(), dyn_obstacles=self.dyn.copy(),
            rng=self.policy_rng)

    def is_decision_point(self) -> bool:
        if self.newly_freed or self.released_flag:
            return True
        return self.sc.decision_period > 0 and self.t % self.sc.decision_period == 0

    # ------------------------------------------------------------------
    def apply_assignment(self, proposal: Dict[int, int]) -> Dict[str, int]:
        """Validate + apply {agent: task or -1}. Returns violation counts."""
        avail = self.available_agents()
        viol = {"bad_agent": 0, "bad_task": 0, "duplicate": 0}
        new_assigned = self.assigned.copy()
        for a, tk in proposal.items():
            a, tk = int(a), int(tk)
            if a < 0 or a >= self.sc.n_agents or not avail[a]:
                viol["bad_agent"] += 1
                continue
            if tk >= 0 and (tk >= self.sc.n_tasks or self.task_status[tk] != OPEN):
                viol["bad_task"] += 1
                continue
            new_assigned[a] = tk
        # duplicates: keep the agent closest to the pickup, others keep old assignment if still unique
        tasks = new_assigned[new_assigned >= 0]
        if len(tasks) != len(set(tasks.tolist())):
            for tk in set(tasks.tolist()):
                holders = np.where(new_assigned == tk)[0]
                if len(holders) > 1:
                    viol["duplicate"] += len(holders) - 1
                    d = self.dist[self.sc.task_pickup[tk], self.pos[holders]]
                    keep = holders[int(np.argmin(d))]
                    for h in holders:
                        if h != keep:
                            new_assigned[h] = -1
        # switching accounting
        for a in range(self.sc.n_agents):
            old, new = self.assigned[a], new_assigned[a]
            if old >= 0 and old != new:
                self.n_switches += 1
        self.assigned = new_assigned
        self.task_agent[:] = -1
        idx = np.where(self.assigned >= 0)[0]
        self.task_agent[self.assigned[idx]] = idx
        self.task_ever_assigned[self.assigned[idx]] = True
        cidx = np.where(self.carrying >= 0)[0]
        self.task_agent[self.carrying[cidx]] = cidx
        nv = sum(viol.values())
        self.n_decisions += 1
        self.n_violations += nv
        if nv:
            self.n_infeasible_decisions += 1
        return viol

    # ------------------------------------------------------------------
    def _noise_fail(self, t: int) -> np.ndarray:
        sc, n = self.sc, self.sc.n_agents
        p = sc.noise_p
        if sc.noise_type == "none" or p <= 0:
            return np.zeros(n, dtype=bool)
        if sc.noise_type == "independent":
            return self.U_fail[t] < p
        if sc.noise_type == "correlated":
            return self.U_zone[t][self.cell_zone[self.pos]] < p
        if sc.noise_type == "global":
            return np.full(n, self.U_glob[t] < p)
        raise ValueError(sc.noise_type)

    def _move_dyn(self, t: int):
        if len(self.dyn) == 0:
            return
        occ = set(self.pos.tolist())
        cur = set(self.dyn.tolist())
        for k in range(len(self.dyn)):
            d = int(self.dyn_dir[t, k])
            if d == 4:
                continue
            c2 = int(self.map.nbrs[self.dyn[k], d])
            if c2 >= 0 and c2 not in occ and c2 not in cur:
                cur.discard(int(self.dyn[k])); cur.add(c2)
                self.dyn[k] = c2

    def step(self, policy: Optional[Callable[[AssignmentView], Dict[int, int]]] = None) -> Dict:
        sc, t, n = self.sc, self.t, self.sc.n_agents
        assert t < sc.horizon
        r_comp = {k: 0.0 for k in self.reward_comp}

        # 2. disruptions
        for a in range(n):
            if self.disabled_until[a] == t and t > 0:
                self.newly_freed = True  # recovered
            if self.disabled_until[a] <= t and sc.breakdown_rate > 0 and self.U_brk[t, a] < sc.breakdown_rate:
                self.disabled_until[a] = t + sc.breakdown_duration
                if self.assigned[a] >= 0 and self.carrying[a] < 0:
                    self.task_agent[self.assigned[a]] = -1
                    self.assigned[a] = -1
        # 3. dynamic obstacles
        self._move_dyn(t)

        # 4. decision
        decided = False
        if policy is not None and self.is_decision_point():
            v = self.view()
            t0 = time.perf_counter()
            prop = policy(v)
            self.assign_latency.append(time.perf_counter() - t0)
            prev = self.assigned.copy()
            viol = self.apply_assignment(prop)
            decided = True
            self.newly_freed = False
            self.released_flag = False
        # 5-6. plan
        goals = self.goals()
        has_goal = goals != self.pos
        disabled = self.disabled_until > t
        # exposed for learners that need the goal each agent was driven towards this step
        self._last_goals = goals
        self._last_active = has_goal & ~disabled
        prio = self.prio_elapsed + self.prio_eps + has_goal.astype(float) * 1e3
        tiebreak = self.tie_rng.random(self.map.n_free)
        planned = pibt_step(self.pos, goals, prio, self.dist, self.nbr, disabled,
                            set(self.dyn.tolist()), tiebreak)
        planned = np.asarray(planned, dtype=np.int64)
        # 7. noise
        moving = planned != self.pos
        fail = self._noise_fail(t) & moving & (~disabled)
        exe = planned.copy()
        if fail.any():
            for a in np.where(fail)[0]:
                if self.U_slip[t, a] < sc.slip_frac:
                    c2 = int(self.map.nbrs[self.pos[a], self.slip_dir[t, a]])
                    exe[a] = c2 if c2 >= 0 else self.pos[a]
                else:
                    exe[a] = self.pos[a]
        # 8. conflict resolution (fixpoint)
        dynset = set(self.dyn.tolist())
        cancelled_by_agent = np.zeros(n, dtype=bool)
        for a in range(n):
            if exe[a] != self.pos[a] and exe[a] in dynset:
                exe[a] = self.pos[a]
        changed = True
        while changed:
            changed = False
            target_count: Dict[int, List[int]] = {}
            for a in range(n):
                target_count.setdefault(int(exe[a]), []).append(a)
            stay_cells = {int(self.pos[a]) for a in range(n) if exe[a] == self.pos[a]}
            where_now = {int(self.pos[a]): a for a in range(n)}
            for a in range(n):
                if exe[a] == self.pos[a]:
                    continue
                c = int(exe[a])
                bad = False
                if len(target_count[c]) > 1:
                    # keep highest-priority mover only if no one stays there
                    movers = [b for b in target_count[c] if exe[b] != self.pos[b]]
                    if c in stay_cells or a != max(movers, key=lambda b: prio[b]):
                        bad = True
                elif c in stay_cells:
                    bad = True
                else:
                    b = where_now.get(c, -1)
                    if b >= 0 and exe[b] == self.pos[a]:
                        bad = True  # swap
                if bad:
                    exe[a] = self.pos[a]
                    cancelled_by_agent[a] = True
                    changed = True
        n_conf = int(cancelled_by_agent.sum())
        self.n_conflicts += n_conf
        self.n_moves_attempted += int(moving.sum())
        r_comp["conflict"] -= self.w.conflict * n_conf

        # apply moves
        moved = exe != self.pos
        self.pos = exe
        self.last_move_t[moved] = t + 1
        # 9. pickups / deliveries
        delivered_now, picked_now = [], []
        for a in range(n):
            if disabled[a]:
                continue
            if self.carrying[a] >= 0:
                tk = self.carrying[a]
                if self.pos[a] == sc.task_delivery[tk]:
                    self.task_status[tk] = DONE
                    self.task_done_t[tk] = t + 1
                    self.task_agent[tk] = -1
                    self.carrying[a] = -1
                    self.prio_elapsed[a] = 0
                    self.newly_freed = True
                    delivered_now.append(int(tk))
            elif self.assigned[a] >= 0:
                tk = self.assigned[a]
                if self.pos[a] == sc.task_pickup[tk] and self.task_status[tk] == OPEN:
                    self.task_status[tk] = PICKED
                    self.task_pick_t[tk] = t + 1
                    self.carrying[a] = tk
                    self.assigned[a] = -1
                    self.prio_elapsed[a] = 0
                    picked_now.append(int(tk))
                    # agent at pickup cell that is also the delivery cell is impossible (pickup != delivery)
        r_comp["deliver"] += self.w.deliver * len(delivered_now)
        r_comp["pickup"] += self.w.pickup * len(picked_now)
        # priorities: elapsed time without reaching goal
        g2 = self.goals()
        self.prio_elapsed[g2 != self.pos] += 1
        # stuck / deadlock accounting
        active = (g2 != self.pos) & (self.disabled_until <= t)
        stuck = active & ((t + 1 - self.last_move_t) >= self.stuck_window)
        self.n_stuck_agent_steps += int(stuck.sum())
        self.n_agent_steps += n
        newly_stuck = stuck & ~self._stuck_flag
        self.deadlock_events += int(newly_stuck.sum())
        self._stuck_flag = stuck
        # 10. deadlines (deadline is the last step at which delivery is on time)
        t1 = t + 1
        late = np.where((self.task_status != DONE) & (self.task_status != UNRELEASED)
                        & (~self.task_missed) & (sc.task_deadline < t1))[0]
        if len(late):
            self.task_missed[late] = True
            r_comp["late"] -= self.w.late * len(late)
        backlog = int(((self.task_status == OPEN) | (self.task_status == PICKED)).sum())
        r_comp["waiting"] -= self.w.waiting * backlog

        rew = sum(r_comp.values())
        self.ep_reward += rew
        for k, v in r_comp.items():
            self.reward_comp[k] += v
        if self.record:
            self.trace.append({"t": t, "pos": self.pos.tolist(), "planned": planned.tolist(),
                               "decided": decided, "delivered": delivered_now})
        self.t = t1
        self._release()
        done = self.t >= sc.horizon
        return {"reward": rew, "reward_components": r_comp, "done": done, "decided": decided,
                "delivered": delivered_now, "picked": picked_now, "conflicts": n_conf}

    # ------------------------------------------------------------------
    def metrics(self) -> Dict[str, float]:
        sc = self.sc
        T = self.t
        released = self.task_status != UNRELEASED
        done = self.task_status == DONE
        n_rel = int(released.sum())
        n_done = int(done.sum())
        flow = (self.task_done_t[done] - sc.task_release[done]).astype(float)
        cens = np.where(done, self.task_done_t - sc.task_release, T - sc.task_release)[released].astype(float)
        due = released & (sc.task_deadline < T)
        on_time = done & (self.task_done_t <= sc.task_deadline)
        n_due = int(due.sum())
        miss = int((due & ~on_time).sum())
        lat = np.array(self.assign_latency) if self.assign_latency else np.zeros(1)
        return {
            "tasks_released": n_rel,
            "tasks_completed": n_done,
            "completion_rate": n_done / max(n_rel, 1),
            "throughput": n_done / max(T, 1),
            "avg_flow_time": float(flow.mean()) if len(flow) else float("nan"),
            "avg_flow_time_censored": float(cens.mean()) if len(cens) else float("nan"),
            "deadline_miss_rate": miss / max(n_due, 1),
            "return": float(self.ep_reward),
            **{f"r_{k}": float(v) for k, v in self.reward_comp.items()},
            "conflict_rate": self.n_conflicts / max(self.n_moves_attempted, 1),
            "conflicts": int(self.n_conflicts),
            "stuck_frac": self.n_stuck_agent_steps / max(self.n_agent_steps, 1),
            "deadlock_events": int(self.deadlock_events),
            "deadlock": float(self.deadlock_events > 0),
            "switch_rate": self.n_switches / max(int(self.task_ever_assigned.sum()), 1),
            "feasible_assignment_rate": 1.0 - self.n_infeasible_decisions / max(self.n_decisions, 1),
            "n_decisions": int(self.n_decisions),
            "latency_mean_ms": float(lat.mean() * 1e3),
            "latency_p95_ms": float(np.percentile(lat, 95) * 1e3),
        }


def run_episode(scenario: Scenario, policy, weights: RewardWeights = RewardWeights(),
                record: bool = False) -> Dict:
    env = MAPDEnv(scenario, weights, record=record)
    if hasattr(policy, "reset"):
        policy.reset(scenario)
    while env.t < scenario.horizon:
        env.step(policy)
    m = env.metrics()
    if record:
        m["trace"] = env.trace
    return m
