"""SALT under *coupled* agent dynamics (adaptation; official code is not modified).

SALT's theory assumes decoupled individual dynamics: in the official grid world
agents may share cells and never interact.  Here we keep the official grid,
noise model, targets, rollout functions and trained checkpoints, and only swap
``MultiAgentGrid`` for ``CoupledMultiAgentGrid`` in which

  * an agent cannot enter a cell occupied by a staying agent (incl. agents that
    reached their target and froze there — they become obstacles);
  * if several agents try to enter the same cell, only the lowest-index one moves;
  * head-on swaps are blocked;
resolution is iterated to a fixpoint (same rule as Benchmark B).

Also provided:
  * ``train_goal_q_multiagent_coupled``: copy of the official
    ``salt.q_learning.train_goal_q_multiagent`` with the same collision rule
    inserted into the batched transition (so the learned cost-to-go is trained
    on coupled experience);
  * ``rollout_hungarian_pibt``: OT (Hungarian on Manhattan distance, rematched
    every step like SALT) + the PIBT multi-agent controller used in Benchmark B,
    as an explicitly coupling-aware reference.
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SALT_DIR = os.path.join(ROOT, "external", "SALT", "gridworld")
for p in (SALT_DIR, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from salt.env import ACTIONS, GridConfig, MultiAgentGrid, clamp, target_col_lo  # noqa: E402
from salt.noise import NoiseConfig, NoiseModel  # noqa: E402

Pos = Tuple[int, int]


def resolve_blocking(pos: List[Pos], nxt: List[Pos]) -> Tuple[List[Pos], int]:
    """Iterated cancellation of moves into occupied/contested cells and swaps."""
    nxt = list(nxt)
    n = len(pos)
    blocked = 0
    changed = True
    while changed:
        changed = False
        stay = {pos[i] for i in range(n) if nxt[i] == pos[i]}
        movers: Dict[Pos, List[int]] = {}
        for i in range(n):
            if nxt[i] != pos[i]:
                movers.setdefault(nxt[i], []).append(i)
        where = {}
        for i in range(n):
            where.setdefault(pos[i], []).append(i)
        for i in range(n):
            if nxt[i] == pos[i]:
                continue
            c = nxt[i]
            bad = c in stay or i != min(movers[c])
            if not bad:
                for j in where.get(c, []):
                    if j != i and nxt[j] == pos[i]:
                        bad = True
                        break
            if bad:
                nxt[i] = pos[i]
                blocked += 1
                changed = True
    return nxt, blocked


class CoupledMultiAgentGrid(MultiAgentGrid):
    """Official MultiAgentGrid with physical blocking between agents."""

    def reset(self, *, start_rows=None):
        super().reset(start_rows=start_rows)
        self.blocked_total = 0

    def step(self, actions):
        assert len(actions) == self.n_agents
        self.noise_model.reset_timestep()
        intended, exec_actions = [], []
        for i, (s, a) in enumerate(zip(self.pos, actions)):
            if self.reached[i]:
                intended.append(s); exec_actions.append(4)
                continue
            a_exec = self.noise_model.apply(int(a), t=self.t, s=s, agent_id=i)
            exec_actions.append(int(a_exec))
            dr, dc = ACTIONS[int(a_exec)]
            intended.append((clamp(s[0] + dr, 0, self.grid.h - 1), clamp(s[1] + dc, 0, self.grid.w - 1)))
        nxt, blocked = resolve_blocking(list(self.pos), intended)
        self.blocked_total += blocked
        newly = []
        n_active = 0
        for i in range(self.n_agents):
            if self.reached[i]:
                newly.append(False)
                continue
            n_active += 1
            if nxt[i] == tuple(self.goals[i]):
                self.reached[i] = True
                newly.append(True)
            else:
                newly.append(False)
        self.pos = nxt
        self.t += 1
        done = self.t >= self.grid.horizon
        nj = sum(newly)
        step_cost = float(self.grid.step_cost) * (n_active - nj) - float(self.grid.goal_bonus) * nj
        return {"t": self.t, "pos": list(self.pos), "exec_actions": exec_actions, "step_cost": step_cost,
                "done": done, "collision_cost": 0.0, "newly_reached": newly, "reached": list(self.reached),
                "blocked": blocked}


def distinct_targets(seed: int, n: int, h: int, w: int, region: str = "last_ten") -> List[Pos]:
    """Official _sample_targets stream, with duplicate cells resampled (needed under blocking)."""
    rng = np.random.default_rng(seed + 50_000)
    col_lo = max(0, w - 10) if region == "last_ten" else (max(0, w // 2) if region == "last_half" else 0)
    out, seen = [], set()
    while len(out) < n:
        r, c = int(rng.integers(0, h)), int(rng.integers(col_lo, w))
        if (r, c) not in seen:
            seen.add((r, c)); out.append((r, c))
    return out


def distinct_start_rows(seed: int, n: int, h: int) -> Optional[List[int]]:
    """Agents start in column 0; with n <= h use distinct rows (else None = official random rows)."""
    if n > h:
        return None
    rng = np.random.default_rng(seed + 70_000)
    return [int(x) for x in rng.choice(h, n, replace=False)]


def evaluate_salt(model, kind: str, grid: GridConfig, noise: NoiseConfig, N: int, coupled: bool,
                  n_eval: int = 50, assignment: str = "learned", rematch_every: int = 1) -> List[Dict]:
    """Run the *official* SALT rollout functions, with the grid class swapped if coupled."""
    import importlib
    import runpy
    rc = _official_rc()
    rc.SEP_EVAL_ASSIGNMENT = assignment
    orig = rc.MultiAgentGrid
    rc.MultiAgentGrid = CoupledMultiAgentGrid if coupled else MultiAgentGrid
    try:
        out = []
        for s in range(n_eval):
            targets = distinct_targets(s, N, grid.h, grid.w)
            starts = distinct_start_rows(s, N, grid.h)
            fn = rc.rollout_separation if kind == "q" else rc.rollout_separation_ppo
            r = fn(model, grid, noise, N, targets=targets, rematch_every=rematch_every, seed=s, start_rows=starts)
            out.append({k: r[k] for k in ("reach_rate", "mean_time_to_reach_including_unreached",
                                          "terminal_ot_cost", "target_coverage", "total_cost")})
        return out
    finally:
        rc.MultiAgentGrid = orig


_RC = None


def _official_rc():
    """Import external/SALT/gridworld/scripts/run_comparison.py as a module (with compat shim)."""
    global _RC
    if _RC is None:
        import importlib.util
        from src.baselines.salt_adapter import compat
        compat.apply()
        spec = importlib.util.spec_from_file_location("salt_run_comparison",
                                                      os.path.join(SALT_DIR, "scripts", "run_comparison.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RC = mod
    return _RC


# ------------------------------------------------------------------ coupled training (adapted copy)
_ACTIONS_ARR = np.array([(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)], dtype=np.int32)


def train_goal_q_multiagent_coupled(grid: GridConfig, noise_cfg: NoiseConfig, n_agents: int, episodes: int,
                                    qcfg, seed: int = 0, print_every: int = 50_000):
    """Official train_goal_q_multiagent with blocking inserted after the noisy transition."""
    from scipy.optimize import linear_sum_assignment
    from salt.q_learning import GoalConditionedTabularQ, epsilon_by_episode
    rng = np.random.default_rng(seed)
    noise = NoiseModel(noise_cfg, n_actions=len(ACTIONS))
    model = GoalConditionedTabularQ(grid.h, grid.w, n_actions=len(ACTIONS))
    n_act = len(ACTIONS)
    alpha, gamma = np.float32(qcfg.alpha), np.float32(qcfg.gamma)
    M, H = n_agents, grid.horizon
    step_c, bonus_c = np.float32(grid.step_cost), np.float32(grid.goal_bonus)
    reach_hist = []
    for ep in range(episodes):
        eps = epsilon_by_episode(ep, qcfg)
        pos_r = rng.integers(0, grid.h, size=M).astype(np.int32)
        pos_c = np.zeros(M, dtype=np.int32)
        tgt_r = rng.integers(0, grid.h, size=M).astype(np.int32)
        tgt_c = rng.integers(target_col_lo(grid), grid.w, size=M).astype(np.int32)
        if rng.random() < eps:
            perm = rng.permutation(M); goal_r, goal_c = tgt_r[perm], tgt_c[perm]
        else:
            C = np.min(model.Q[pos_r[:, None], pos_c[:, None], tgt_r[None, :], tgt_c[None, :], :], axis=-1)
            _, ci = linear_sum_assignment(C); goal_r, goal_c = tgt_r[ci], tgt_c[ci]
        reached = np.zeros(M, dtype=bool)
        for t in range(H):
            active = ~reached
            if not active.any():
                break
            noise.reset_timestep()
            idx = np.where(active)[0]
            sr, sc_, zr, zc = pos_r[idx], pos_c[idx], goal_r[idx], goal_c[idx]
            best = np.argmin(model.Q[sr, sc_, zr, zc, :], axis=1).astype(np.int32)
            rand_a = rng.integers(0, n_act, size=len(idx)).astype(np.int32)
            actions = np.where(rng.random(len(idx)) < eps, rand_a, best)
            exec_a = noise.apply_batch(actions, t=t, pos_r=sr, pos_c=sc_, agent_ids=idx)
            new_r = np.clip(sr + _ACTIONS_ARR[exec_a, 0], 0, grid.h - 1).astype(np.int32)
            new_c = np.clip(sc_ + _ACTIONS_ARR[exec_a, 1], 0, grid.w - 1).astype(np.int32)
            # --- coupling (only change w.r.t. the official function) ---
            all_pos = [(int(pos_r[i]), int(pos_c[i])) for i in range(M)]
            all_nxt = list(all_pos)
            for k, i in enumerate(idx):
                all_nxt[i] = (int(new_r[k]), int(new_c[k]))
            res, _ = resolve_blocking(all_pos, all_nxt)
            new_r = np.array([res[i][0] for i in idx], dtype=np.int32)
            new_c = np.array([res[i][1] for i in idx], dtype=np.int32)
            # -----------------------------------------------------------
            just = (new_r == zr) & (new_c == zc)
            last = t == H - 1
            costs = np.full(len(idx), step_c)
            costs[just] = -bonus_c
            if last:
                miss = ~just
                costs[miss] = step_c + (np.abs(new_r[miss] - zr[miss]) + np.abs(new_c[miss] - zc[miss])).astype(np.float32)
            done = just | last
            q_cur = model.Q[sr, sc_, zr, zc, actions]
            q_nxt = np.min(model.Q[new_r, new_c, zr, zc, :], axis=-1)
            td = costs + np.where(done, np.float32(0), gamma * q_nxt)
            np.add.at(model.Q, (sr, sc_, zr, zc, actions), alpha * (td - q_cur))
            pos_r[idx], pos_c[idx] = new_r, new_c
            reached[idx[just]] = True
        reach_hist.append(float(reached.mean()))
        if (ep + 1) % print_every == 0:
            print(f"[coupled-train] ep {ep+1}/{episodes} eps={eps:.3f} reach(avg500)={np.mean(reach_hist[-500:]):.3f}", flush=True)
    return model, {"episodes": episodes, "reach_last_500": float(np.mean(reach_hist[-500:]))}


# ------------------------------------------------------------------ explicitly coupled reference
def rollout_hungarian_pibt(grid: GridConfig, noise: NoiseConfig, N: int, seed: int) -> Dict:
    """OT (Manhattan Hungarian, rematched each step among unreached agents / free targets)
    + PIBT joint moves; noise applied to planned moves via the official NoiseModel."""
    from scipy.optimize import linear_sum_assignment
    from src.environments.maps import GridMap
    from src.planning.pibt import pibt_step
    M = GridMap("salt", "open", np.zeros((grid.h, grid.w), dtype=np.uint8))
    targets = distinct_targets(seed, N, grid.h, grid.w)
    starts = distinct_start_rows(seed, N, grid.h)
    rng = np.random.default_rng(seed)
    if starts is None:
        starts = [int(x) for x in rng.integers(0, grid.h, size=N)]
    nm = NoiseModel(NoiseConfig(noise.kind, noise.p, rng_seed=seed + 10_000), n_actions=5)
    pos = [(r, 0) for r in starts]
    reached = [False] * N
    arrival = [None] * N
    tie = np.random.default_rng(seed + 1)
    blocked_total = 0
    goals = list(pos)
    for t in range(grid.horizon):
        act = [i for i in range(N) if not reached[i]]
        if not act:
            break
        taken = {pos[i] for i in range(N) if reached[i]}
        free_t = [z for z in targets if z not in taken]
        C = np.array([[abs(pos[i][0] - z[0]) + abs(pos[i][1] - z[1]) for z in free_t] for i in act])
        r, c = linear_sum_assignment(C)
        for a, b in zip(r, c):
            goals[act[a]] = free_t[b]
        cell = lambda p: int(M.rc2cell[p[0], p[1]])
        P = [cell(p) for p in pos]
        G = [cell(goals[i]) if not reached[i] else P[i] for i in range(N)]
        nxt = pibt_step(P, G, [float(not reached[i]) + 1e-3 * i for i in range(N)], M.dist, M.nbr_lists,
                        reached, set(), tie.random(M.n_free))
        nm.reset_timestep()
        intended = []
        for i in range(N):
            if reached[i]:
                intended.append(pos[i]); continue
            nr, nc = M.cell_rc[nxt[i]]
            d = (int(nr) - pos[i][0], int(nc) - pos[i][1])
            a = [k for k, v in ACTIONS.items() if v == d][0]
            a_exec = nm.apply(a, t=t, s=pos[i], agent_id=i)
            dr, dc = ACTIONS[int(a_exec)]
            intended.append((clamp(pos[i][0] + dr, 0, grid.h - 1), clamp(pos[i][1] + dc, 0, grid.w - 1)))
        pos2, bl = resolve_blocking(pos, intended)
        blocked_total += bl
        pos = pos2
        for i in range(N):
            if not reached[i] and pos[i] == goals[i]:
                reached[i] = True
                arrival[i] = t + 1
    from salt.matching import terminal_ot_cost
    rh = [a if a is not None else grid.horizon for a in arrival]
    return {"reach_rate": sum(reached) / N, "mean_time_to_reach_including_unreached": float(np.mean(rh)),
            "terminal_ot_cost": terminal_ot_cost(pos, targets), "blocked": blocked_total}
