"""CSDT-FPO: CSDT-SP's encounter-priced assignment with a reinforcement-learned cost-to-go, on SALT's grid.

Robots move by a goal-conditioned FPO policy (src/methods/fpo_salt.py, greedy actions). For every
robot-target pair:
  * cost-to-go T_ij = -V(s_i, z_j, t) from the policy's critic (SALT's transport cost);
  * a chain that follows the policy's greedy action at every (cell, target, time), with the planner's generic
    noise rule (failure w.p. p_hat -> uniformly random action among the five), gives the occupancy and flux
    from which the same-cell, head-on and parked-robot encounter tensors are computed (csdt_sp._pair_tensors).
The assignment minimises sum_i T_{i y_i} + sum encounter delays (QAP, Frank-Wolfe + local search). With
beta = 0 it is exactly SALT's OT assignment on -V. p_hat and the coefficients are fitted once, on validation
data pooled over noise levels; the planner never reads the environment's noise level (R10).

Evaluation runs SALT's official ``rollout_separation_ppo`` (greedy policy, rematch every step, same noise
streams and blocking) with only the assignment function replaced.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.methods.csdt import Problem
from src.methods.csdt_sp import SPBatch, SPConfig, _pair_tensors, decide
from src.methods.csdt_salt import salt_map


class PolicyBatch(SPBatch):
    """SPBatch whose routing masks are the policy's greedy moves at (cell, goal, t0 + s) instead of
    shortest-path directions.  A greedy 'stay' leaves the mass in place."""

    def __init__(self, probs, rows, cfg, H, group_ids, tbl: np.ndarray, t0s: Sequence[int]):
        super().__init__(probs, rows, cfg, H)
        dev = self.dev
        M = probs[0].M
        h, w, _, _, T = tbl.shape
        self.T_tbl = T
        self.tb = torch.as_tensor(tbl.reshape(h * w, h * w, T), device=dev)                    # int8 [cell, goal, t]
        self.cells = torch.as_tensor(M.cell_rc[:, 0] * w + M.cell_rc[:, 1], device=dev)
        self.gq0 = torch.as_tensor([int(M.cell_rc[r[2], 0] * w + M.cell_rc[r[2], 1]) for r in rows], device=dev)
        self.gq1 = torch.as_tensor([int(M.cell_rc[r[3], 0] * w + M.cell_rc[r[3], 1]) for r in rows], device=dev)
        self.same_goal = bool(torch.equal(self.gq0, self.gq1))
        self.t0 = torch.as_tensor([int(t0s[r[0]]) for r in rows], device=dev)

    def _mask(self, gq, s):
        """(R, Vm, 4) one-hot of the greedy move at (cell, goal, t0 + s); a greedy stay gives a zero row."""
        tt = torch.clamp(self.t0 + s, max=self.T_tbl - 1)
        a = self.tb[self.cells[None, :], gq[:, None], tt[:, None]].long()                      # (R, n)
        out = torch.zeros((self.R, self.Vm, 4), device=self.dev)
        n = a.shape[1]
        out[:, :n].scatter_(2, a.clamp(max=3).unsqueeze(-1), (a < 4).float().unsqueeze(-1))
        return out

    def forward(self):
        R, Vm, H = self.R, self.Vm, self.H
        ar = torch.arange(R, device=self.dev)
        p = self.p[:, None]
        rho0 = torch.zeros((R, Vm), device=self.dev); rho1 = torch.zeros_like(rho0)
        rho0[ar, self.x0] = 1.0
        a = rho0[ar, self.tp].clone(); rho0[ar, self.tp] -= a; rho1[ar, self.tp] += a
        done = torch.zeros(R, device=self.dev)
        dd = rho1[ar, self.tq].clone(); rho1[ar, self.tq] -= dd; done += dd
        acts, dones, Fs = [rho0 + rho1], [done.clone()], []
        ET = torch.zeros(R, device=self.dev)
        for s in range(1, H + 1):
            m0 = self._mask(self.gq0, s - 1)
            m1 = m0 if self.same_goal else self._mask(self.gq1, s - 1)
            rho0, F0 = self._step(rho0, m0, p)
            rho1, F1 = self._step(rho1, m1, p)
            a = rho0[ar, self.tp].clone(); rho0[ar, self.tp] -= a; rho1[ar, self.tp] += a
            dd = rho1[ar, self.tq].clone(); rho1[ar, self.tq] -= dd
            done = done + dd
            ET += s * dd
            acts.append(rho0 + rho1); dones.append(done.clone()); Fs.append(F0 + F1)
        ET += H * (1 - done)                       # not used: T comes from the critic
        return torch.stack(acts, 1), torch.stack(dones, 1), torch.stack(Fs, 1), ET


def critic_cost(policy, agents: Sequence, targets: Sequence, t: int, grid) -> np.ndarray:
    """(n, m) SALT transport cost -V(s_i, z_j, t) from the policy's critic."""
    h1, w1, hw = max(1, grid.h - 1), max(1, grid.w - 1), max(1, (grid.h - 1) + (grid.w - 1))
    obs = np.array([[s[0] / h1, s[1] / w1, z[0] / h1, z[1] / w1, t / max(1, grid.horizon - 1),
                     (abs(s[0] - z[0]) + abs(s[1] - z[1])) / hw] for s in agents for z in targets], np.float32)
    dev = next(policy.critic.parameters()).device
    with torch.no_grad():
        v = policy.critic(torch.as_tensor(obs, device=dev)).cpu().numpy()
    return -v.reshape(len(agents), len(targets)).astype(np.float64)


def state_problem(grid, agents, targets, frozen, t, p_hat) -> Problem:
    M = salt_map(grid)
    cell = lambda z: int(M.rc2cell[z[0], z[1]])
    tc = np.array([cell(z) for z in targets])
    return Problem(M, float(t), np.array([cell(s) for s in agents]), tc, tc.copy(), np.full(len(tc), 1e9),
                   p=float(p_hat), noise_type="model", bg_paths=[np.array([cell(z)]) for z in frozen])


def policy_tensors(policy, grid, states: Sequence[tuple], p_hat: float, interactions: bool = True) -> List[Dict]:
    """states: [(agents, targets, frozen, t)].  Encounter tensors from policy-following chains, T from the critic."""
    policy.act_greedy((0, 0), (0, grid.w - 1), 0, grid)                         # builds the greedy table
    tbl = policy._tbl
    probs = [state_problem(grid, a, z, f, t, p_hat) for (a, z, f, t) in states]
    t0s = [int(t) for (_, _, _, t) in states]
    cfg = SPConfig(kernel="generic")
    hz = [max(1, min(cfg.H_max, grid.horizon - t)) for t in t0s]
    factory = lambda sub, rows, c, H, ch: PolicyBatch(sub, rows, c, H, ch, tbl, [t0s[g] for g in ch])
    pts = _pair_tensors(probs, cfg, interactions=interactions, batch_factory=factory, horizons=hz)
    for pt, (a, z, f, t) in zip(pts, states):
        pt["T"] = critic_cost(policy, a, z, t, grid)
    return pts


def qap_assign(policy, grid, agents, targets, frozen, t, fc: Dict) -> List:
    """Targets for the active robots: QAP on critic cost-to-go + encounter delays (fc: fitted config)."""
    bv, bs, bp = fc["beta_v"], fc["beta_s"], fc["beta_p"]
    inter = (bv > 0 or bs > 0 or bp > 0)
    pt = policy_tensors(policy, grid, [(agents, targets, frozen, t)], fc["p_hat"], interactions=inter)[0]
    if inter:
        y, _ = decide(pt, bv, bs, bp=bp)
    else:
        y, _ = decide(pt, 0.0, 0.0)
    m = len(targets)
    C = pt["T"]
    return [targets[int(j)] if j < m else targets[int(np.argmin(C[i]))] for i, j in enumerate(y)]


# ----------------------------------------------------------------------------- evaluation (official rollout)
def evaluate_csdt_fpo(policy, fc: Dict, grid, noise, N: int, coupled: bool, n_eval: int = 50,
                      seeds: Optional[Sequence[int]] = None) -> List[Dict]:
    """SALT's official rollout_separation_ppo with the assignment replaced by qap_assign (frozen robots are
    the targets no longer offered, i.e. occupied by robots that arrived)."""
    from src.baselines.salt_adapter.coupled import (CoupledMultiAgentGrid, MultiAgentGrid, _official_rc,
                                                    distinct_start_rows, distinct_targets)
    rc = _official_rc()
    orig_grid, orig_assign = rc.MultiAgentGrid, rc._sep_assign
    rc.MultiAgentGrid = CoupledMultiAgentGrid if coupled else MultiAgentGrid
    full = {"targets": []}

    def assign(model, pos, targets, t, g):
        avail = {tuple(z) for z in targets}
        frozen = [tuple(z) for z in full["targets"] if tuple(z) not in avail]
        out = qap_assign(policy, g, [tuple(p) for p in pos], [tuple(z) for z in targets], frozen, t, fc)
        return [tuple(z) for z in out]
    rc._sep_assign = assign
    try:
        out = []
        for s in (seeds if seeds is not None else range(n_eval)):
            targets = distinct_targets(s, N, grid.h, grid.w)
            full["targets"] = [tuple(z) for z in targets]
            starts = distinct_start_rows(s, N, grid.h)
            r = rc.rollout_separation_ppo(policy, grid, noise, N, targets=targets, rematch_every=1, seed=s,
                                          start_rows=starts)
            out.append({k: r[k] for k in ("reach_rate", "mean_time_to_reach_including_unreached")})
        return out
    finally:
        rc.MultiAgentGrid, rc._sep_assign = orig_grid, orig_assign


# ----------------------------------------------------------------------------- calibration realisations
def realise_fixed(policy, grid, p: float, N: int, seed: int, goals_idx: Sequence[int], reps: int = 8,
                  coupled: bool = True) -> float:
    """Mean total arrival time (unreached at the horizon) of a fixed initial assignment, robots moved by the
    greedy policy with SALT's noise and blocking; noise streams 900000 + 1000 * seed + r (as CSDT-SP's fit)."""
    from dataclasses import replace
    from src.baselines.salt_adapter.coupled import (CoupledMultiAgentGrid, MultiAgentGrid, NoiseConfig,
                                                    distinct_start_rows, distinct_targets)
    targets = distinct_targets(seed, N, grid.h, grid.w)
    starts = distinct_start_rows(seed, N, grid.h)
    tot = []
    for r in range(reps):
        cls = CoupledMultiAgentGrid if coupled else MultiAgentGrid
        env = cls(replace(grid, rng_seed=seed), NoiseConfig("individual", p, rng_seed=900_000 + 1000 * seed + r),
                  n_agents=N, targets=targets)
        env.reset(start_rows=starts)
        env.goals = [tuple(targets[int(j)]) for j in goals_idx]
        arr = [None] * N
        for t in range(grid.horizon):
            acts = [4 if env.reached[i] else policy.act_greedy(tuple(env.pos[i]), env.goals[i], t, grid)
                    for i in range(N)]
            st = env.step(acts)
            for i, nr in enumerate(st["newly_reached"]):
                if nr and arr[i] is None:
                    arr[i] = t + 1
            if all(env.reached):
                break
        tot.append(sum(a if a is not None else grid.horizon for a in arr))
    return float(np.mean(tot))
