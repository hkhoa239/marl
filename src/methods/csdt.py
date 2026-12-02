"""Congested Stochastic Dynamic Transport (CSDT) — batched GPU solver.

Formulation: reports/icml/paper.tex, appendix C.  Finite-N version used here:

* every agent i is its own commodity (row) on the time-expanded graph (horizon H); rows of the
  same decision problem form a *group* and interact only through congestion prices and the
  task-capacity duals lambda_j (sum_i P_i(j) <= 1);
* graph Fokker-Planck dynamics: an intended move fails w.p. p (stall 1/2, slip to a uniformly
  random direction 1/2, blocked slip = stay) — the benchmark's execution-noise kernel;
* congestion potential Phi = beta * int phi, priced on the occupancy of the *other* agents
  (self-interaction removed, which matters at N = 4..24):
      vertex price  w_i(s,x)     = beta * phi(O_{-i}(s,x))         (+ 1/2 beta phi'' Var: Jensen)
      swap price    sw_i(s,x,d)  = beta_swap * beta * F_{-i}(s, nb(x,d), opp(d))   (head-on)
      phi(r) = r ("linear": potential = beta * E[# pairwise encounters], a stochastic J_cpl)
      phi(r) = r/(1-r) ("mm1": capacity-1 queue), linearly extended above r_max;
* common (zone / global) noise: exact gradient of 1/2 Phi'' Var_common w.r.t. the plan, a move
  price built from the zone-resolved success-minus-failure occupancy of the other agents;
* solver: soft-Bellman backward / Fokker-Planck forward (entropic eps, eps-scaling), fictitious
  play on occupancy and flux (2/(k+2) averaging), Sinkhorn-type dual ascent on lambda (warm
  started at the duals of the interaction-free assignment LP);
* decision: hard-min (eps=0) backward per (agent, task) under the converged prices gives the
  expected cost C_ij of agent i serving task j (congestion- and noise-aware); Hungarian on C.
  With beta = 0, p = 0 this is exactly whole-task Hungarian (Prop. 3), see tests/test_csdt.py.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.environments.maps import GridMap
from src.planning.paths import PathCache

NOISE_CODE = {"none": 0, "independent": 1, "correlated": 2, "global": 3}
OPP = [1, 0, 3, 2]          # MOVES = up, down, left, right
INF = float("inf")


@dataclass
class CSDTConfig:
    H: Optional[int] = None     # None = automatic from distances
    H_max: int = 128
    beta: float = 1.0
    beta_swap: float = 1.0      # swap price multiplier (relative to beta)
    form: str = "linear"        # linear | mm1
    r_max: float = 0.8
    eps: float = 0.3
    eps0: float = 3.0
    anneal: float = 0.85
    iters: int = 40
    w_late: float = 0.5
    noise: bool = True          # use the problem's slip probability in the dynamics
    jensen: bool = False        # common-noise variance correction
    whole_task: bool = True     # g_j = completion time (+ lateness); False = pickup arrival time
    park_after: bool = True     # agents stay at the delivery cell after finishing
    device: str = "cuda"
    row_budget: float = 3e7     # max rows*Vm*(H+1)*4 per GPU chunk (padded shape)


@dataclass
class Problem:
    """One decision: available agents, open tasks, background occupancy (other agents)."""
    M: GridMap
    t0: float
    agent_cells: np.ndarray
    task_p: np.ndarray
    task_q: np.ndarray
    task_deadline: np.ndarray
    p: float = 0.0
    noise_type: str = "none"
    zone_size: int = 4
    bg_paths: List[np.ndarray] = field(default_factory=list)   # cell per step from t0 (last cell persists)


# ----------------------------------------------------------------------------- congestion law
def _phi(r, cfg):
    if cfg.form == "linear":
        return r
    rm = cfg.r_max
    rc = torch.clamp(r, max=rm)
    return rc / (1 - rc) + torch.clamp(r - rm, min=0) / (1 - rm) ** 2


def _dphi(r, cfg):
    if cfg.form == "linear":
        return torch.ones_like(r)
    rc = torch.clamp(r, max=cfg.r_max)
    return 1.0 / (1 - rc) ** 2


def _ddphi(r, cfg):
    if cfg.form == "linear":
        return torch.zeros_like(r)
    return torch.where(r < cfg.r_max, 2.0 / (1 - torch.clamp(r, max=cfg.r_max)) ** 3, torch.zeros_like(r))


def _softmin(x, eps, dim):
    return -eps * torch.logsumexp(-x / eps, dim=dim)


# ----------------------------------------------------------------------------- noisy travel times
_TT_CACHE: Dict = {}


def noisy_time(M: GridMap, p: float, targets: Sequence[int], kernel: str = "mapd") -> np.ndarray:
    """Expected first-passage time T(x -> q) under the execution-noise kernel with the optimal policy;
    stationary value iteration, one row per target.  p = 0 gives the BFS distance.
      kernel "mapd": an intended move fails w.p. p -> stall 1/2, slip to a uniform direction 1/2
                     (the benchmark simulator);  blocked = stay
      kernel "salt": w.p. p the action is replaced by a uniformly random *different* action among
                     {up, down, left, right, stay} (SALT's NoiseModel); moving off-grid = stay
      kernel "generic": w.p. p the action is replaced by a uniformly random action among the five
                     (stay included); blocked / off-grid = stay.  Not tied to either simulator: the
                     simulator-blind CSDT-SP uses it with a fitted p_hat."""
    targets = [int(q) for q in targets]
    out = np.zeros((len(targets), M.n_free), np.float64)
    key = lambda q: (M.name, round(p, 6), q, kernel)
    todo = [k for k, q in enumerate(targets) if key(q) not in _TT_CACHE]
    if todo:
        if p <= 0:
            for k in todo:
                _TT_CACHE[key(targets[k])] = M.dist[:, targets[k]].astype(np.float64)
        else:
            qs = np.array([targets[k] for k in todo])
            n = M.n_free
            nb = np.where(M.nbrs >= 0, M.nbrs, np.arange(n)[:, None])
            valid = M.nbrs >= 0
            V = M.dist[:, qs].T.astype(np.float64) / (1 - p)
            for _ in range(3000):
                Vnb = V[:, nb]                                            # (Q, n, 4)
                if kernel == "salt":
                    # slip: 1/4 stay, 1/4 each of the three other directions
                    Q = (1 - p) * Vnb + p * 0.25 * (V[:, :, None] + Vnb.sum(-1, keepdims=True) - Vnb)
                elif kernel == "generic":
                    # failure: uniform over the five actions (stay + 4 moves; blocked = stay)
                    Q = (1 - p) * Vnb + p * 0.2 * (V[:, :, None] + Vnb.sum(-1, keepdims=True))
                else:
                    Q = (1 - p) * Vnb + p * (0.5 * V[:, :, None] + 0.125 * Vnb.sum(-1, keepdims=True))
                Q = np.where(valid[None] if kernel != "salt" else np.ones_like(valid)[None], Q, np.inf)
                Vn = 1.0 + Q.min(-1)
                Vn[np.arange(len(qs)), qs] = 0.0
                if np.abs(Vn - V).max() < 1e-6:
                    V = Vn
                    break
                V = Vn
            for k, row in zip(todo, V):
                _TT_CACHE[key(targets[k])] = row
    for k, q in enumerate(targets):
        out[k] = _TT_CACHE[key(q)]
    return out


# ----------------------------------------------------------------------------- batch
def auto_horizon(pr: Problem, cfg: CSDTConfig) -> int:
    if cfg.H is not None:
        return int(cfg.H)
    d = pr.M.dist
    if len(pr.task_p) == 0 or len(pr.agent_cells) == 0:
        return 8
    dap = d[np.asarray(pr.agent_cells)[:, None], np.asarray(pr.task_p)[None, :]].max()
    dpq = d[pr.task_p, pr.task_q].max() if cfg.whole_task else 0
    slow = 1.0 / max(0.5, 1 - (pr.p if cfg.noise else 0.0))
    return int(min(cfg.H_max, math.ceil(1.15 * slow * dap + 0.5 * dpq) + 8))


class Batch:
    """rows: list of (group, agent_cell, task_local_idx array).  groups: list of Problems."""

    def __init__(self, groups: Sequence[Problem], rows: Sequence[Tuple[int, int, np.ndarray]], H: int,
                 cfg: CSDTConfig, pcs: Dict):
        dev = self.dev = torch.device(cfg.device)
        self.H, self.R, self.G = H, len(rows), len(groups)
        Vm = self.Vm = max(pr.M.n_free for pr in groups)
        Jm = self.Jm = max(1, max(len(t) for _, _, t in rows))
        self.Jg = max(1, max(len(pr.task_p) for pr in groups))
        paths, Tpq, Tx = {}, {}, {}
        Lm = 1
        for gi, pr in enumerate(groups):
            pc = pcs.setdefault(pr.M.name, PathCache(pr.M))
            pn = pr.p if cfg.noise else 0.0
            m = len(pr.task_p)
            if m:
                Tq = noisy_time(pr.M, pn, pr.task_q)                          # (m, n): x -> q_j
                Tx[gi] = noisy_time(pr.M, pn, pr.task_p)                      # (m, n): x -> p_j
            for j in range(m):
                if cfg.whole_task:
                    pth = np.asarray(pc.get(int(pr.task_p[j]), int(pr.task_q[j])))
                    T = float(Tq[j, pr.task_p[j]])
                    L = len(pth) - 1
                    K = int(math.ceil(T - 1e-9))
                    # time-dilated carry path: expected progress L/T cells per step
                    idx = np.minimum(L, np.floor(np.arange(K + 1) * (L / max(T, 1e-9)) + 1e-9).astype(int)) if L > 0 else np.zeros(1, int)
                    pth = pth[idx]
                else:
                    pth, T = np.asarray([int(pr.task_p[j])]), 0.0
                paths[(gi, j)] = pth
                Tpq[(gi, j)] = T
                Lm = max(Lm, len(pth))
        self.Lm = Lm
        R = self.R
        # group-level
        zone = np.zeros((self.G, Vm), np.int64)
        Z = 1
        bg = np.zeros((self.G, H + 1, Vm), np.float32)          # all background occupancy
        bga = np.zeros((self.G, H + 1, Vm), np.float32)         # background agents still working (moving)
        pg = np.zeros(self.G, np.float32)
        common = np.zeros(self.G, bool)
        for gi, pr in enumerate(groups):
            M = pr.M
            n = M.n_free
            if pr.noise_type != "global":
                zs = pr.zone_size
                zc = int(math.ceil(M.W / zs))
                zone[gi, :n] = (M.cell_rc[:, 0] // zs) * zc + (M.cell_rc[:, 1] // zs)
            Z = max(Z, int(zone[gi, :n].max()) + 1)
            pg[gi] = pr.p if cfg.noise else 0.0
            common[gi] = cfg.noise and pr.p > 0 and NOISE_CODE[pr.noise_type] >= 2
            for pth in pr.bg_paths:
                pth = np.asarray(pth)
                idx = np.minimum(np.arange(H + 1), len(pth) - 1)
                np.add.at(bg[gi], (np.arange(H + 1), pth[idx]), 1.0)
                if len(pth) > 1:   # carrying agent: active until it reaches its delivery cell
                    act = np.arange(H + 1) < len(pth)
                    np.add.at(bga[gi], (np.arange(H + 1)[act], pth[idx][act]), 1.0)
        self.Z = Z
        # row-level
        nb = np.tile(np.arange(Vm)[None, :, None], (R, 1, 4))
        mv = np.zeros((R, Vm, 4), bool)
        cv = np.zeros((R, Vm), bool)
        x0 = np.zeros(R, np.int64)
        gidx = np.zeros(R, np.int64)
        tp = np.zeros((R, Jm), np.int64); tq = np.zeros((R, Jm), np.int64); tm = np.zeros((R, Jm), bool)
        tg = np.zeros((R, Jm), np.int64); tdq = np.zeros((R, Jm), np.float32)
        tdl = np.full((R, Jm), 1e9, np.float32); tL = np.zeros((R, Jm), np.int64)
        tpath = np.zeros((R, Jm, Lm), np.int64); tpm = np.zeros((R, Jm, Lm), bool)
        dpk = np.zeros((R, Jm, Vm), np.float32)
        t0 = np.zeros(R, np.float32)
        for r, (gi, cell, tl) in enumerate(rows):
            pr = groups[gi]; M = pr.M; n = M.n_free
            raw = M.nbrs
            ok = raw >= 0
            nb[r, :n] = np.where(ok, raw, np.arange(n)[:, None])
            mv[r, :n] = ok
            cv[r, :n] = True
            x0[r] = cell; gidx[r] = gi; t0[r] = pr.t0
            for k, j in enumerate(tl):
                tp[r, k] = pr.task_p[j]; tq[r, k] = pr.task_q[j]; tm[r, k] = True; tg[r, k] = j
                tdq[r, k] = Tpq[(gi, j)]
                tdl[r, k] = pr.task_deadline[j]
                pth = paths[(gi, j)]
                tpath[r, k, :len(pth)] = pth; tpm[r, k, :len(pth)] = True
                tL[r, k] = len(pth) - 1
                dpk[r, k, :n] = Tx[gi][j]
        T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
        L = torch.long
        self.nb, self.mv, self.cv = T(nb, L), T(mv, torch.bool), T(cv, torch.bool)
        self.x0, self.gidx = T(x0, L), T(gidx, L)
        self.tp, self.tq, self.tm, self.tg = T(tp, L), T(tq, L), T(tm, torch.bool), T(tg, L)
        self.tdq, self.tdl, self.tL = T(tdq), T(tdl), T(tL, L)
        self.tpath, self.tpm = T(tpath, L), T(tpm, torch.bool)
        self.dpk = T(dpk)
        self.t0 = T(t0)
        self.zone = T(zone, L)[self.gidx]                  # (R, Vm)
        self.bg = T(bg)
        self.bga = T(bga)
        self.pg = T(pg)
        self.p = self.pg[self.gidx]                         # (R,)
        self.common_g = T(common, torch.bool)
        self.common = self.common_g[self.gidx]
        self.any_common = bool(common.any()) and cfg.jensen
        # task cost g (R, H+1, Jm)
        s = torch.arange(H + 1, device=dev, dtype=torch.float32)
        arr = self.t0[:, None, None] + s[None, :, None]
        g = arr + self.tdq[:, None, :]
        if cfg.whole_task:
            g = g + cfg.w_late * torch.clamp(g - self.tdl[:, None, :], min=0)
        self.g = torch.where(self.tm[:, None, :], g, torch.full_like(g, INF))
        # terminal per task: mass still travelling at H needs the expected noisy time to p_j, then to q_j
        tarr = self.t0[:, None, None] + H + self.dpk + self.tdq[:, :, None]
        if cfg.whole_task:
            tarr = tarr + cfg.w_late * torch.clamp(tarr - self.tdl[:, :, None], min=0)
        self.h_task = torch.where(self.tm[:, :, None], tarr, torch.full_like(tarr, INF))   # (R, Jm, Vm)
        h = self.h_task.min(1).values
        self.h = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
        hm = torch.where(self.cv, self.h, torch.zeros_like(self.h)).max(1).values
        self.c_idle = hm + 10.0 * (1 + cfg.w_late)                                        # (R,)
        # carry scatter indices: absorbed at s -> (s+k, path[k]) for 1<=k<=L; parked at q from s+L+1
        si = torch.arange(H + 1, device=dev)
        ki = torch.arange(Lm, device=dev)
        tt = si[:, None] + ki[None, :]                                                       # (H+1, Lm)
        self.c_valid = ((tt <= H) & (ki >= 1))[None, :, None, :] & self.tpm[:, None, :, :]   # (R,H+1,Jm,Lm)
        self.c_flat = (torch.clamp(tt, max=H)[None, :, None, :] * Vm + self.tpath[:, None, :, :])
        pt = si[None, :, None] + self.tL[:, None, :] + 1                                     # (R,H+1,Jm)
        self.park_valid = (pt <= H) & self.tm[:, None, :] & cfg.park_after
        self.park_flat = torch.clamp(pt, max=H) * Vm + self.tq[:, None, :]
        self.park_t = torch.clamp(pt, max=H + 1)
        # flattened index of (nb(x,d), opp(d)) for head-on (swap) gathers
        opp = torch.tensor(OPP, device=dev)
        self.swap_idx = (self.nb * 4 + opp[None, None, :]).reshape(R, -1)

    def gsum(self, x):
        out = torch.zeros((self.G,) + tuple(x.shape[1:]), device=self.dev, dtype=x.dtype)
        return out.index_add(0, self.gidx, x)


# ----------------------------------------------------------------------------- prices
#
# Occupancy of agent i is split into  act_i  (approaching or carrying: its delays count) and
# park_i (parked after delivery or idle: blocks others, suffers nothing).  O_all / O_act are the
# group totals incl. background.  Expected delays (linear form: expected encounters):
#     own delay of i            beta * sum_{s,x} act_i * phi(O_all_{-i})            (+ swap encounters)
#     social marginal cost of   act_i : beta [phi(O_all_{-i}) + phi'(O_all_{-i}) O_act_{-i}]
#                               park_i: beta  phi'(O_all_{-i}) O_act_{-i}
# Decisions use the social prices (system optimum); predicted cost uses own delays only.
def _zone_diff(B: Batch, mm):
    """Zone-resolved (success - failure) next-step occupancy for intended moves mm (R, Vm, 4).
    Returns (R, Z*Vm): entry [z*Vm + y] = contribution landing at y from moves originating in zone z."""
    R, Vm, Z = B.R, B.Vm, B.Z
    zfl = B.zone.repeat_interleave(4, dim=1)
    idx_s = zfl * Vm + B.nb.reshape(R, Vm * 4)
    out = torch.zeros((R, Z * Vm), device=B.dev)
    out.scatter_add_(1, idx_s, mm.reshape(R, Vm * 4))
    mt = mm.sum(-1)
    idx_f = B.zone * Vm + torch.arange(Vm, device=B.dev)[None, :]
    out.scatter_add_(1, idx_f, -0.5 * mt)
    out.scatter_add_(1, idx_s, (-0.125 * mt)[..., None].expand(R, Vm, 4).reshape(R, Vm * 4))
    return out


def prices(B: Batch, act, park, mm, cfg: CSDTConfig, social: bool = True):
    """act, park (R,H+1,Vm); mm (R,H,Vm,4) intended moves (all averaged over fictitious play).
    Returns dict(w_act (R,H+1,Vm), w_park (R,H+1,Vm), mp (R,H,Vm,4), jcost (G,) or None)."""
    beta = cfg.beta
    R, H, Vm = B.R, B.H, B.Vm
    own_occ = act + park
    O_all = B.gsum(own_occ) + B.bg
    O_act = B.gsum(act) + B.bga
    Om_all = O_all[B.gidx] - own_occ
    Om_act = O_act[B.gidx] - act
    w_own = beta * _phi(Om_all, cfg)
    ext = beta * _dphi(Om_all, cfg) * Om_act if social else torch.zeros_like(w_own)
    p = B.p[:, None, None, None]
    F = (1 - p) * mm + p * 0.125 * mm.sum(-1, keepdim=True)          # expected realised flux
    F = torch.where(B.mv[:, None], F, torch.zeros_like(F))
    Fm = B.gsum(F)[B.gidx] - F
    head_on = torch.gather(Fm.reshape(R, H, Vm * 4), 2, B.swap_idx[:, None, :].expand(R, H, Vm * 4)).view(R, H, Vm, 4)
    mp = (2.0 if social else 1.0) * cfg.beta_swap * beta * head_on   # both parties of a head-on meeting wait
    jcost = None
    if B.any_common and beta > 0:
        var = torch.zeros((B.G, H + 1, Vm), device=B.dev)
        jcost = torch.zeros(B.G, device=B.dev)
        pp = (B.pg * (1 - B.pg))[:, None]
        rp = (B.p * (1 - B.p))[:, None, None]
        zidx = (B.zone[:, :, None] * Vm + B.nb).reshape(R, -1)
        zself = B.zone[:, None, :]
        for s in range(H):
            dz = _zone_diff(B, mm[:, s])                                  # (R, Z*Vm)
            dzg = B.gsum(dz)
            cross = (dzg.view(B.G, B.Z, Vm) ** 2).sum(1) - B.gsum((dz.view(R, B.Z, Vm) ** 2).sum(1))   # (G,Vm)
            var[:, s + 1] = pp * (dzg.view(B.G, B.Z, Vm) ** 2).sum(1)
            # predicted extra encounters from correlated motion: beta phi'(O) * sum_{i != k} Cov(i, k)
            jcost += (beta * _dphi(O_all[:, s + 1], cfg) * pp * cross).sum(-1)
            if social:
                dzm = (dzg[B.gidx] - dz).view(R, B.Z, Vm)
                U = beta * _dphi(Om_all[:, s + 1], cfg)[:, None, :] * dzm
                Uz = torch.gather(U, 1, zself).squeeze(1)
                Unb = torch.gather(U.reshape(R, -1), 1, zidx).view(R, Vm, 4)
                jm = 2.0 * rp * (Unb - 0.5 * Uz[..., None] - 0.125 * Unb.sum(-1, keepdim=True))
                mp[:, s] = mp[:, s] + torch.where(B.common[:, None, None], jm, torch.zeros_like(jm))
        w_own = w_own + 0.5 * beta * _ddphi(Om_all, cfg) * var[B.gidx]
    mp = torch.where(B.mv[:, None], mp, torch.zeros_like(mp))
    return dict(w_act=w_own + ext, w_park=ext, mp=mp, jcost=jcost)


def _zero_prices(B: Batch):
    z = torch.zeros((B.R, B.H + 1, B.Vm), device=B.dev)
    return dict(w_act=z, w_park=z, mp=torch.zeros((B.R, B.H, B.Vm, 4), device=B.dev), jcost=None)


def carry_costs(B: Batch, w_act, w_park):
    """Dc (R,H+1,Jm): price paid while carrying task j absorbed at s, plus parking at q_j afterwards;
    Di (R,H+1,Vm): price paid when parking at x from s+1 on."""
    R, H, Vm = B.R, B.H, B.Vm
    gat = torch.gather(w_act.reshape(R, -1), 1, B.c_flat.reshape(R, -1)).view(B.c_flat.shape)
    Dc = (gat * B.c_valid).sum(-1)
    rev = torch.flip(torch.cumsum(torch.flip(w_park, [1]), 1), [1])
    rev = torch.cat([rev, torch.zeros((R, 1, Vm), device=B.dev)], 1)
    park = torch.gather(rev.reshape(R, -1), 1, (B.park_t * Vm + B.tq[:, None, :]).reshape(R, -1)).view(R, H + 1, B.Jm)
    Dc = Dc + torch.where(B.park_valid, park, torch.zeros_like(park))
    return Dc, rev[:, 1:]


# ----------------------------------------------------------------------------- passes
def _qmove(B, V, mp_s, p):
    R, Vm = B.R, B.Vm
    K = V.shape[1]
    nbf = B.nb.reshape(R, 1, Vm * 4).expand(R, K, Vm * 4)
    Vnb = torch.gather(V, 2, nbf).view(R, K, Vm, 4)
    Qm = (1 - p) * Vnb + p * (0.5 * V + 0.125 * Vnb.sum(-1))[..., None] + mp_s[:, None]
    return torch.where(B.mv[:, None], Qm, torch.full_like(Qm, INF))


def _cell_softmin(B, c, eps):
    """Per cell: softmin over the row's tasks located there, and each task's share."""
    R, Vm = B.R, B.Vm
    cmin = torch.full((R, Vm), INF, device=B.dev).scatter_reduce(1, B.tp, c, reduce="amin", include_self=True)
    ex = torch.exp(-(c - torch.gather(cmin, 1, B.tp)) / eps)
    ex = torch.where(B.tm & torch.isfinite(c), ex, torch.zeros_like(ex))
    ssum = torch.zeros((R, Vm), device=B.dev).scatter_add(1, B.tp, ex)
    A = torch.where(ssum > 0, cmin - eps * torch.log(ssum.clamp(min=1e-30)), torch.full_like(cmin, INF))
    share = ex / torch.gather(ssum, 1, B.tp).clamp(min=1e-30)
    return A, share


def backward_soft(B: Batch, P: Dict, lam, eps, Dc, Di):
    """Joint (all tasks available) entropic backward. Returns pi (H,R,Vm,7), task costs c (H,R,Jm)."""
    H = B.H
    w, mp = P["w_act"], P["mp"]
    p = B.p[:, None, None, None]
    V = torch.where(B.cv, B.h, torch.zeros_like(B.h))[:, None]
    pis, cs = [None] * H, [None] * H
    for s in range(H - 1, -1, -1):
        Qm = _qmove(B, V, mp[:, s], p)[:, 0]
        c = B.g[:, s] + lam + Dc[:, s]
        c = torch.where(B.tm, c, torch.full_like(c, INF))
        A, _ = _cell_softmin(B, c, eps)
        I = B.c_idle[:, None] + Di[:, s]
        opts = torch.cat([Qm, V[:, 0, :, None], A[..., None], I[..., None]], -1)
        pis[s] = torch.softmax(-opts / eps, -1)
        V = (w[:, s] + _softmin(opts, eps, -1))[:, None]
        V = torch.where(B.cv[:, None], V, torch.zeros_like(V))
        cs[s] = c
    return torch.stack(pis), torch.stack(cs)


def forward(B: Batch, pi, c, eps):
    """Push each agent's unit mass. Returns act (R,H+1,Vm) [free + carrying], park (R,H+1,Vm)
    [idle-parked + parked after delivery], mm (R,H,Vm,4), alpha (R,H+1,Jm), iota (R,H,Vm), rhoH (R,Vm)."""
    R, Vm, H, Jm = B.R, B.Vm, B.H, B.Jm
    p = B.p[:, None]
    rho = torch.zeros((R, Vm), device=B.dev)
    rho[torch.arange(R, device=B.dev), B.x0] = 1.0
    nbf = B.nb.reshape(R, Vm * 4)
    free, mms, alphas, iotas = [rho], [], [], []
    for s in range(H):
        P = pi[s]
        mm = rho[..., None] * P[..., :4]
        mt = mm.sum(-1)
        _, share = _cell_softmin(B, c[s], eps)
        alpha = torch.where(B.tm, torch.gather(rho * P[..., 5], 1, B.tp) * share, torch.zeros_like(share))
        iotas.append(rho * P[..., 6])
        succ = torch.zeros((R, Vm), device=B.dev).scatter_add(1, nbf, mm.reshape(R, -1))
        slip = torch.zeros((R, Vm), device=B.dev).scatter_add(1, nbf, (0.125 * mt)[..., None].expand(R, Vm, 4).reshape(R, -1))
        rho = (1 - p) * succ + p * (0.5 * mt + slip) + rho * P[..., 4]
        free.append(rho); mms.append(mm); alphas.append(alpha)
    alpha = torch.cat([torch.stack(alphas, 1), torch.zeros((R, 1, Jm), device=B.dev)], 1)
    iota = torch.stack(iotas, 1)
    act = torch.stack(free, 1)
    vals = (alpha[..., None] * B.c_valid).reshape(R, -1)
    carry = torch.zeros((R, (H + 1) * Vm), device=B.dev).scatter_add(1, B.c_flat.reshape(R, -1), vals)
    act = act + carry.view(R, H + 1, Vm)
    starts = torch.zeros((R, H + 1, Vm), device=B.dev)
    starts[:, 1:] += iota
    pv = torch.where(B.park_valid, alpha, torch.zeros_like(alpha)).reshape(R, -1)
    starts = starts.reshape(R, -1).scatter_add(1, B.park_flat.reshape(R, -1), pv).view(R, H + 1, Vm)
    return act, torch.cumsum(starts, 1), torch.stack(mms, 1), alpha, iota, free[-1]


def backward_hard(B: Batch, P: Dict, Dc, task_chunk: int = 64):
    """Expected cost C (R, Jm) for each row's agent to serve each of its tasks (eps = 0) under the
    given prices; idle not allowed, waiting allowed."""
    R, Vm, H, Jm = B.R, B.Vm, B.H, B.Jm
    w, mp = P["w_act"], P["mp"]
    p = B.p[:, None, None, None]
    out = torch.full((R, Jm), INF, device=B.dev)
    for k0 in range(0, Jm, task_chunk):
        ks = slice(k0, min(Jm, k0 + task_chunk))
        K = ks.stop - ks.start
        V = torch.where(B.cv[:, None], B.h_task[:, ks], torch.zeros_like(B.h_task[:, ks]))
        onehot = torch.zeros((R, K, Vm), dtype=torch.bool, device=B.dev)
        onehot.scatter_(2, B.tp[:, ks, None], True)
        onehot &= B.tm[:, ks, None]
        for s in range(H - 1, -1, -1):
            Qm = _qmove(B, V, mp[:, s], p).min(-1).values
            c = B.g[:, s, ks] + Dc[:, s, ks]
            A = torch.where(onehot, c[..., None], torch.full_like(V, INF))
            V = w[:, s][:, None] + torch.minimum(torch.minimum(Qm, V), A)
            V = torch.where(B.cv[:, None], V, torch.zeros_like(V))
        out[:, ks] = torch.gather(V, 2, B.x0[:, None, None].expand(R, K, 1)).squeeze(-1)
    return torch.where(B.tm, out, torch.full_like(out, INF))


# ----------------------------------------------------------------------------- fictitious play
def fictitious_play(B: Batch, cfg: CSDTConfig, capacity: bool, lam0: Optional[torch.Tensor] = None):
    """Best response (social prices) / occupancy averaging.  Returns the averaged occupancies and the
    final social and own-delay prices."""
    R, H, Vm = B.R, B.H, B.Vm
    lam_g = torch.zeros((B.G, B.Jg), device=B.dev) if lam0 is None else lam0.clone()
    act = torch.zeros((R, H + 1, Vm), device=B.dev)
    park = torch.zeros_like(act)
    mm = torch.zeros((R, H, Vm, 4), device=B.dev)
    eps = cfg.eps0
    interact = cfg.beta > 0
    iters = cfg.iters if (interact or capacity) else 1
    gi2 = B.gidx[:, None].expand_as(B.tg)
    hist = []
    for k in range(iters):
        if interact and k > 0:
            P = prices(B, act, park, mm, cfg, social=True)
        else:
            P = _zero_prices(B)
            if interact:   # first iterate: background only
                Pb = prices(B, act, park, mm, cfg, social=True)
                P = dict(P, w_act=Pb["w_act"], w_park=Pb["w_park"])
        Dc, Di = carry_costs(B, P["w_act"], P["w_park"])
        lam = torch.gather(lam_g[B.gidx], 1, B.tg) * B.tm
        pi, c = backward_soft(B, P, lam, eps, Dc, Di)
        a_, pk_, m_, alpha, _, _ = forward(B, pi, c, eps)
        eta = 1.0 if k == 0 else 2.0 / (k + 2)
        act = (1 - eta) * act + eta * a_
        park = (1 - eta) * park + eta * pk_
        mm = (1 - eta) * mm + eta * m_
        if capacity:
            Pm = alpha.sum(1)
            Ag = torch.zeros((B.G, B.Jg), device=B.dev)
            Ag.index_put_((gi2[B.tm], B.tg[B.tm]), Pm[B.tm], accumulate=True)
            lam_g = torch.clamp(lam_g + eps * torch.log(Ag.clamp(min=1e-6)), min=0)
            hist.append(float((Ag - 1).clamp(min=0).max().item()))
        eps = max(cfg.eps, eps * cfg.anneal)
    if interact:
        social = prices(B, act, park, mm, cfg, social=True)
        own = prices(B, act, park, mm, cfg, social=False)
    else:
        social = own = _zero_prices(B)
    return dict(act=act, park=park, mm=mm, social=social, own=own, lam_g=lam_g, eps=eps, overload_hist=hist)


# ----------------------------------------------------------------------------- public API
def _chunks(groups: Sequence[Problem], rows_per_group: Sequence[int], Hs: Sequence[int], cfg: CSDTConfig):
    """Group indices in chunks whose *padded* size rows * max(Vm) * (max(H)+1) * 4 fits row_budget
    (groups sorted by map size and horizon to limit padding)."""
    order = sorted(range(len(groups)), key=lambda g: (groups[g].M.n_free, Hs[g]))
    cur, rows, vmax, hmax = [], 0, 0, 0
    for gi in order:
        r = max(1, rows_per_group[gi])
        v2, h2 = max(vmax, groups[gi].M.n_free), max(hmax, Hs[gi])
        if cur and (rows + r) * v2 * (h2 + 1) * 4 > cfg.row_budget:
            yield cur
            cur, rows, v2, h2 = [], 0, groups[gi].M.n_free, Hs[gi]
        cur.append(gi); rows += r; vmax, hmax = v2, h2
    if cur:
        yield cur
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


_MEM_CAPPED = False


def _cap_gpu_memory(cfg: CSDTConfig):
    """Shared GPU: keep this process under ~10 GB (other users' training jobs run alongside)."""
    global _MEM_CAPPED
    if not _MEM_CAPPED and cfg.device.startswith("cuda") and torch.cuda.is_available():
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 10e9 / tot))
        _MEM_CAPPED = True


def _lp_duals(C: np.ndarray, c_idle: np.ndarray) -> np.ndarray:
    """Task duals (>= 0) of the assignment LP  min sum C_ij x_ij + c_idle_i x_i0,
    rows sum to 1, task columns <= 1."""
    from scipy.optimize import linprog
    n, m = C.shape
    if m == 0 or n == 0:
        return np.zeros(m)
    nv = n + m
    obj = np.r_[-np.ones(n), np.ones(m)]
    A = np.zeros((n * m, nv))
    r = np.arange(n * m)
    A[r, np.repeat(np.arange(n), m)] = 1.0
    A[r, n + np.tile(np.arange(m), n)] = -1.0
    bounds = [(None, float(c_idle[i])) for i in range(n)] + [(0, None)] * m
    res = linprog(obj, A_ub=A, b_ub=C.reshape(-1), bounds=bounds, method="highs")
    return np.asarray(res.x[n:]) if res.success else np.zeros(m)


def solve_assign(problems: Sequence[Problem], cfg: CSDTConfig, pcs: Optional[Dict] = None):
    """Joint CSDT decision for each problem. Returns list of dicts: y (task idx, m = idle), C, ..."""
    pcs = {} if pcs is None else pcs
    _cap_gpu_memory(cfg)
    Hs = [auto_horizon(pr, cfg) for pr in problems]
    out = [None] * len(problems)
    for ch in _chunks(problems, [len(pr.agent_cells) for pr in problems], Hs, cfg):
        t_start = time.perf_counter()
        groups = [problems[g] for g in ch]
        H = max(Hs[g] for g in ch)
        rows = [(gi, int(c), np.arange(len(pr.task_p))) for gi, pr in enumerate(groups) for c in pr.agent_cells]
        if not rows:
            for g in ch:
                out[g] = dict(y=np.zeros(0, np.int64), C=None, C_idle=None, solve_s=0.0, H=H)
            continue
        B = Batch(groups, rows, H, cfg, pcs)
        Z0 = _zero_prices(B)
        cid = B.c_idle.cpu().numpy()
        if cfg.beta > 0:
            # warm start of task prices: duals of the interaction-free assignment LP
            C0 = backward_hard(B, Z0, carry_costs(B, Z0["w_act"], Z0["w_park"])[0]).cpu().numpy()
            lam0 = np.zeros((B.G, B.Jg), np.float32)
            r0 = 0
            for gi, pr in enumerate(groups):
                n, m = len(pr.agent_cells), len(pr.task_p)
                if n and m:
                    lam0[gi, :m] = _lp_duals(C0[r0:r0 + n, :m], cid[r0:r0 + n])
                r0 += n
            fp = fictitious_play(B, cfg, capacity=True, lam0=torch.as_tensor(lam0, device=B.dev))
            P, ov = fp["social"], (fp["overload_hist"][-1] if fp["overload_hist"] else 0.0)
        else:
            P, ov = Z0, 0.0
        Dc, Di = carry_costs(B, P["w_act"], P["w_park"])
        C = backward_hard(B, P, Dc).cpu().numpy()
        Cidle = (B.c_idle + torch.gather(Di[:, 0], 1, B.x0[:, None]).squeeze(1)).cpu().numpy()
        if B.dev.type == "cuda":
            torch.cuda.synchronize()
        el = time.perf_counter() - t_start
        r0 = 0
        for gi, pr in enumerate(groups):
            n, m = len(pr.agent_cells), len(pr.task_p)
            Cg = C[r0:r0 + n, :m]
            big = np.concatenate([Cg, np.repeat(Cidle[r0:r0 + n, None], n, axis=1)], axis=1)
            rr, cc = linear_sum_assignment(big)
            y = np.full(n, m, np.int64)
            for i, j in zip(rr, cc):
                y[i] = j if j < m else m
            out[ch[gi]] = dict(y=y, C=Cg, C_idle=Cidle[r0:r0 + n], solve_s=el / len(ch), H=H, overload=ov)
            r0 += n
    return out


def predict_cost(problems: Sequence[Problem], assignments: Sequence[Sequence[np.ndarray]], cfg: CSDTConfig,
                 pcs: Optional[Dict] = None):
    """Predicted expected total completion cost of fixed assignments: each assigned agent is a
    commodity with its single task; the fluid of all agents is solved jointly (social prices);
    each agent's expected cost = completion time (+ lateness) + its own expected delays, plus the
    group's common-noise correlated-encounter term (Jensen variant).  Idle agents are stationary
    background.  Returns per problem an array (n_assignments, 2): [total, of which delay]."""
    pcs = {} if pcs is None else pcs
    _cap_gpu_memory(cfg)
    flat = []
    for pi_, (pr, ys) in enumerate(zip(problems, assignments)):
        m = len(pr.task_p)
        for ai, y in enumerate(ys):
            y = np.asarray(y)
            idle = [np.asarray([int(pr.agent_cells[i])]) for i in range(len(y)) if y[i] >= m]
            prb = replace(pr, bg_paths=list(pr.bg_paths) + idle)
            rr = [(int(pr.agent_cells[i]), np.asarray([int(y[i])])) for i in range(len(y)) if y[i] < m]
            flat.append((pi_, ai, prb, rr))
    res = [np.zeros((len(a), 2)) for a in assignments]
    groups_all = [f[2] for f in flat]
    Hs = [auto_horizon(g, cfg) for g in groups_all]
    for ch in _chunks(groups_all, [len(f[3]) for f in flat], Hs, cfg):
        groups = [groups_all[g] for g in ch]
        H = max(Hs[g] for g in ch)
        rows = [(gi, c, tl) for gi, g in enumerate(ch) for (c, tl) in flat[g][3]]
        if not rows:
            continue
        B = Batch(groups, rows, H, cfg, pcs)
        fp = fictitious_play(B, cfg, capacity=False)
        own = dict(fp["own"])
        own["w_park"] = torch.zeros_like(own["w_park"])            # nothing counts after completion
        Dc, _ = carry_costs(B, own["w_act"], own["w_park"])
        C = backward_hard(B, own, Dc)[:, 0]
        Z0 = _zero_prices(B)
        C0 = backward_hard(B, Z0, carry_costs(B, Z0["w_act"], Z0["w_park"])[0])[:, 0]
        tot = B.gsum(C[:, None])[:, 0]
        dly = B.gsum((C - C0)[:, None])[:, 0]
        if own["jcost"] is not None:
            tot = tot + own["jcost"]; dly = dly + own["jcost"]
        tot, dly = tot.cpu().numpy(), dly.cpu().numpy()
        for gi, g in enumerate(ch):
            res[flat[g][0]][flat[g][1]] = (tot[gi], dly[gi])
    return res
