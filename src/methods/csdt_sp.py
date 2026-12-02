"""CSDT-SP: controller-consistent congested stochastic transport (shortest-path routing).

Motivation (reports/icml/paper.tex, appendix C): in the benchmark the PIBT controller receives goals only and
always moves along shortest paths, so a fluid that re-routes mass around congestion predicts detours that
are never executed.  CSDT-SP keeps the Fokker-Planck dynamics but fixes the routing to the controller's:

  For each (agent i, task j) pair, a two-phase graph Fokker-Planck chain
     phase 0: move toward p_j along shortest-path directions (uniform over ties); on reaching p_j pick up
     phase 1: move toward q_j likewise; on reaching q_j the task completes and the agent parks at q_j
  with the planner's noise kernel.  The planner uses kernel="generic" (an intended move fails w.p. p_hat
  and is replaced by a uniformly random action among the five; blocked = stay) with p_hat fitted on pooled
  validation data; it is never given the simulator's noise level or rule (new_method_requirements.md, R10).
  The simulator kernels "mapd" / "salt" remain only for unit tests of the chain.  This gives
     T_ij            expected completion time (first passage, terminal-corrected at the horizon)
     act_ij(s,x)     occupancy while working;  done_ij(s) mass parked at q_j;  F_ij(s,x,d) realised flux
  Expected encounters between pair (i,j) and pair (k,l) (agents i != k):
     E_v[(ij),(kl)] = sum_{s,x} act_ij(s,x) * (act_kl(s,x) + done_kl(s) 1[x = q_l])     (i suffers)
     E_s[(ij),(kl)] = sum_{s,x,d} F_ij(s,x,d) * F_kl(s, nb(x,d), opp(d))                  (head-on)
     E_idle[(ij), k] = sum_s act_ij(s, x_k)                                                (k idle at x_k)
  Predicted total cost of an assignment y (expected total completion time):
     J(y) = sum_i T_{i,y_i} + beta_v * sum_{i != k} E_v + beta_s * sum_{i != k} E_s + beta_v * sum E_idle
  (a quadratic assignment objective: a calibrated, noise-aware replacement for the deterministic J_cpl).
  The interaction matrices are dense matmuls over the occupancy tensors -> GPU.

Decision: mean-field fixed point (Hungarian on the social marginal cost T_ij + sum_kl P_kl (D_ij,kl + D_kl,ij)
with fictitious-play averaging of P), then best-improvement swap/move local search on J, starting from
whole-task Hungarian on T; returns the best J.  With beta = 0 this is whole-task Hungarian on noisy times.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.methods.csdt import OPP, Problem, _cap_gpu_memory, noisy_time


@dataclass
class SPConfig:
    beta_v: float = 1.0
    beta_s: float = 1.0
    noise: bool = True
    H_max: int = 160
    mf_iters: int = 10
    ls_passes: int = 20
    device: str = "cuda"
    row_budget: float = 3e8     # rows * Vm * (H+1) * 6 per chunk (~1.2 GB of float32 fields)
    kernel: str = "mapd"        # "mapd" (benchmark simulator) | "salt" (SALT NoiseModel: slip to a different action)
                                # | "generic" (failure = uniform over the 5 actions; simulator-blind CSDT-SP)
    w_late: float = 0.0         # task cost += w_late * E[(completion - deadline)+]   (0 = no lateness term)


def _sp_masks(M, targets: np.ndarray) -> np.ndarray:
    """(len(targets), n, 4) fraction of the successful move mass sent in each direction (uniform over
    shortest-path directions toward the target; zero at the target)."""
    d = M.dist
    nb = M.nbrs
    out = np.zeros((len(targets), M.n_free, 4), np.float32)
    for k, t in enumerate(targets):
        dt = d[:, t]
        ok = (nb >= 0) & (dt[np.where(nb >= 0, nb, 0)] == dt[:, None] - 1)
        cnt = ok.sum(1, keepdims=True)
        out[k] = np.where(cnt > 0, ok / np.maximum(cnt, 1), 0.0)
    return out


def _horizon(pr: Problem, cfg: SPConfig) -> int:
    pn = pr.p if cfg.noise else 0.0
    Tp = noisy_time(pr.M, pn, pr.task_p, cfg.kernel)[:, pr.agent_cells]           # (m, n)
    Tq = noisy_time(pr.M, pn, pr.task_q, cfg.kernel)[np.arange(len(pr.task_q)), pr.task_p]
    return int(min(cfg.H_max, math.ceil(1.1 * (Tp.max() + Tq.max())) + 4))


_MASK_CACHE: Dict = {}


def _sp_mask_cells(M, cells) -> np.ndarray:
    out = []
    for c in cells:
        key = (M.name, int(c))
        if key not in _MASK_CACHE:
            _MASK_CACHE[key] = _sp_masks(M, np.asarray([int(c)]))[0]
        out.append(_MASK_CACHE[key])
    return np.stack(out) if out else np.zeros((0, M.n_free, 4), np.float32)


class SPBatch:
    """Two-phase Fokker-Planck chains for explicit rows (group, start cell, pickup cell, delivery cell)."""

    def __init__(self, probs: Sequence[Problem], rows: Sequence[tuple], cfg: SPConfig, H: int):
        dev = self.dev = torch.device(cfg.device)
        self.H = H
        self.Vm = Vm = max(pr.M.n_free for pr in probs)
        self.rows = rows
        R = self.R = len(rows)
        nb = np.tile(np.arange(Vm)[None, :, None], (R, 1, 4))
        valid = np.zeros((R, Vm, 4), bool)
        m0 = np.zeros((R, Vm, 4), np.float32); m1 = np.zeros((R, Vm, 4), np.float32)
        x0 = np.zeros(R, np.int64); tp = np.zeros(R, np.int64); tq = np.zeros(R, np.int64)
        p = np.zeros(R, np.float32); remq = np.zeros((R, Vm), np.float32); remp = np.zeros((R, Vm), np.float32)
        Tpq = np.zeros(R, np.float32)
        for r, (g, c0, cp, cq) in enumerate(rows):
            pr = probs[g]; M = pr.M; n = M.n_free
            pn = pr.p if cfg.noise else 0.0
            ok = M.nbrs >= 0
            nb[r, :n] = np.where(ok, M.nbrs, np.arange(n)[:, None]); valid[r, :n] = ok
            m0[r, :n] = _sp_mask_cells(M, [cp])[0]; m1[r, :n] = _sp_mask_cells(M, [cq])[0]
            x0[r] = c0; tp[r] = cp; tq[r] = cq; p[r] = pn
            remp[r, :n] = noisy_time(M, pn, [cp], cfg.kernel)[0]
            remq[r, :n] = noisy_time(M, pn, [cq], cfg.kernel)[0]
            Tpq[r] = remq[r, cp]
        T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
        self.nb, self.valid = T(nb, torch.long), T(valid, torch.bool)
        self.m0, self.m1 = T(m0), T(m1)
        self.x0, self.tp, self.tq, self.p = T(x0, torch.long), T(tp, torch.long), T(tq, torch.long), T(p)
        self.remp, self.remq, self.Tpq = T(remp), T(remq), T(Tpq)
        self.opp_idx = (self.nb * 4 + torch.tensor(OPP, device=dev)[None, None, :]).reshape(R, -1)
        self.kernel = cfg.kernel

    def _step(self, rho, mask, p):
        R, Vm = self.R, self.Vm
        nbf = self.nb.reshape(R, -1)
        succ_dir = rho[..., None] * mask                                   # (R,Vm,4), sums to rho off-target
        moving = succ_dir.sum(-1)                                          # mass that intends to move
        stay = rho - moving                                                # at target (absorbed elsewhere)
        succ = torch.zeros_like(rho).scatter_add_(1, nbf, succ_dir.reshape(R, -1))
        slip = torch.zeros_like(rho).scatter_add_(1, nbf, (0.125 * moving)[..., None].expand(R, Vm, 4).reshape(R, -1))
        if self.kernel == "salt":
            # slip: 1/4 stay, 1/4 to each of the three directions other than the intended one
            slip_dir = 0.25 * (moving[..., None] - succ_dir)
            slip = torch.zeros_like(rho).scatter_add_(1, nbf, slip_dir.reshape(R, -1))
            nxt = (1 - p) * succ + p * (0.25 * moving + slip) + stay
            flux = (1 - p)[..., None] * succ_dir + p[..., None] * slip_dir
        elif self.kernel == "generic":
            # failure: uniform over {stay, 4 moves}; blocked moves stay (nb maps them to the cell itself)
            slip = torch.zeros_like(rho).scatter_add_(1, nbf, (0.2 * moving)[..., None].expand(R, Vm, 4).reshape(R, -1))
            nxt = (1 - p) * succ + p * (0.2 * moving + slip) + stay
            flux = (1 - p)[..., None] * succ_dir + (p * 0.2 * moving)[..., None] * self.valid.float()
        else:
            nxt = (1 - p) * succ + p * (0.5 * moving + slip) + stay
            flux = (1 - p)[..., None] * succ_dir + (p * 0.125 * moving)[..., None] * self.valid.float()
        return nxt, torch.where(self.valid, flux, torch.zeros_like(flux))

    def forward(self):
        """Returns act (R,H+1,Vm), done (R,H+1), F (R,H,Vm,4), T (R,)."""
        R, Vm, H = self.R, self.Vm, self.H
        ar = torch.arange(R, device=self.dev)
        p = self.p[:, None]
        rho0 = torch.zeros((R, Vm), device=self.dev); rho1 = torch.zeros_like(rho0)
        rho0[ar, self.x0] = 1.0
        # pickup / delivery on arrival (incl. at s = 0)
        a = rho0[ar, self.tp].clone(); rho0[ar, self.tp] -= a; rho1[ar, self.tp] += a
        done = torch.zeros(R, device=self.dev)
        dd = rho1[ar, self.tq].clone(); rho1[ar, self.tq] -= dd; done += dd
        acts, dones, Fs = [rho0 + rho1], [done.clone()], []
        ET = torch.zeros(R, device=self.dev)
        for s in range(1, H + 1):
            rho0, F0 = self._step(rho0, self.m0, p)
            rho1, F1 = self._step(rho1, self.m1, p)
            a = rho0[ar, self.tp].clone(); rho0[ar, self.tp] -= a; rho1[ar, self.tp] += a
            dd = rho1[ar, self.tq].clone(); rho1[ar, self.tq] -= dd
            done = done + dd
            ET += s * dd
            acts.append(rho0 + rho1); dones.append(done.clone()); Fs.append(F0 + F1)
        # terminal: remaining mass finishes after its expected remaining noisy time
        rem = (rho0 * (self.remp + self.Tpq[:, None])).sum(1) + (rho1 * self.remq).sum(1)
        ET += H * (1 - done) + rem
        return torch.stack(acts, 1), torch.stack(dones, 1), torch.stack(Fs, 1), ET


def _bg_rows(pr: Problem):
    """Background agents: moving ones (path length > 1) are fixed chains toward their last cell;
    stationary ones (disabled / idle) are cells."""
    mov, stat = [], []
    for pth in pr.bg_paths:
        pth = np.asarray(pth)
        if len(pth) > 1:
            mov.append((int(pth[0]), int(pth[0]), int(pth[-1])))
        else:
            stat.append(int(pth[0]))
    return mov, stat


def _lateness(done: torch.Tensor, ET: torch.Tensor, pr: Problem, n: int, m: int, dev) -> torch.Tensor:
    """E[(tau - d_j)+] per (i, j) row from the completion-time distribution: dd(s) = done(s) - done(s-1) on
    s <= H; the mass not done by H is placed at its conditional mean completion time (from ET)."""
    H = done.shape[1] - 1
    dd = torch.diff(done, dim=1, prepend=torch.zeros_like(done[:, :1]))          # (k, H+1)
    s = torch.arange(H + 1, device=dev, dtype=torch.float32)
    dl = torch.as_tensor(np.asarray(pr.task_deadline, np.float64) - pr.t0, dtype=torch.float32, device=dev)
    d = dl.repeat(n)[:, None]                                                    # row (i, j) -> d_j
    late = (torch.clamp(s[None, :] - d, min=0) * dd).sum(1)
    tail = torch.clamp(1 - done[:, -1], min=0)
    t_tail = torch.where(tail > 1e-9, (ET - (s[None, :] * dd).sum(1)) / torch.clamp(tail, min=1e-9), torch.zeros_like(ET))
    return late + tail * torch.clamp(t_tail - d[:, 0], min=0)


def _pair_tensors(probs: Sequence[Problem], cfg: SPConfig, interactions: bool = True, batch_factory=None,
                  horizons: Optional[Sequence[int]] = None):
    """Per problem: T (n,m) expected completion times; Ev, Es (n,m,n,m) expected encounters
    [i suffers from k]; Eidle (n,m,n) with agent k idle at its cell; Lv, Ls (n,m) encounters with moving
    background agents (suffered + caused); Lstat (n,m) encounters with stationary background agents.
    batch_factory(sub_problems, rows, cfg, H, group_ids) replaces SPBatch (e.g. chains that follow a learned
    policy, src/methods/csdt_fpo.py); horizons overrides the per-problem horizon."""
    _cap_gpu_memory(cfg)
    Hs = list(horizons) if horizons is not None else [_horizon(pr, cfg) for pr in probs]
    order = sorted(range(len(probs)), key=lambda g: (probs[g].M.n_free, Hs[g]))
    out = [None] * len(probs)

    def run(ch):
        H = max(Hs[g] for g in ch)
        sub = [probs[g] for g in ch]
        rows, spans = [], []
        for gi, pr in enumerate(sub):
            a0 = len(rows)
            for c in pr.agent_cells:
                for j in range(len(pr.task_p)):
                    rows.append((gi, int(c), int(pr.task_p[j]), int(pr.task_q[j])))
            b0 = len(rows)
            mov, stat = _bg_rows(pr)
            for (c0, cp, cq) in mov:
                rows.append((gi, c0, cp, cq))
            spans.append((a0, b0, len(rows), stat))
        B = SPBatch(sub, rows, cfg, H) if batch_factory is None else batch_factory(sub, rows, cfg, H, ch)
        act, done, F, ET = B.forward()
        Vm = B.Vm
        Hs1 = F.shape[1]
        for gi, g in enumerate(ch):
            pr = sub[gi]; n, m = len(pr.agent_cells), len(pr.task_p)
            a0, b0, e0, stat = spans[gi]
            k = n * m
            sl = slice(a0, b0)
            Tg = ET[sl]
            if cfg.w_late > 0:
                Tg = Tg + cfg.w_late * _lateness(done[sl], ET[sl], pr, n, m, B.dev)
            if not interactions:
                out[g] = dict(T=Tg.reshape(n, m).cpu().numpy().astype(np.float64), Ev=None, Es=None, Eidle=None,
                              H=H)
                continue
            A = act[sl].reshape(k, -1)
            Ev = A @ A.T
            ql = torch.as_tensor(pr.task_q, device=B.dev)
            G = act[sl][:, :, ql]                                            # (k, H+1, m)
            dn = done[sl].reshape(n, m, -1)
            Ep = torch.einsum("asl,kls->akl", G, dn).reshape(n, m, n, m)     # parked partner at q_l
            Ev = Ev.reshape(n, m, n, m) + Ep
            Fi = F[sl].reshape(k, -1)
            Fo = torch.gather(F[sl].reshape(k, Hs1, -1), 2,
                              B.opp_idx[sl][:, None, :].expand(k, Hs1, Vm * 4)).reshape(k, -1)
            Es = (Fi @ Fo.T).reshape(n, m, n, m)
            xc = torch.as_tensor(pr.agent_cells, device=B.dev)
            Eidle = act[sl][:, :, xc].sum(1).reshape(n, m, n)
            ii = torch.arange(n, device=B.dev)
            Ev[ii, :, ii, :] = 0; Es[ii, :, ii, :] = 0; Eidle[ii, :, ii] = 0; Ep[ii, :, ii, :] = 0
            Lv = torch.zeros(k, device=B.dev); Ls = torch.zeros(k, device=B.dev); Lst = torch.zeros(k, device=B.dev)
            if e0 > b0:
                bs = slice(b0, e0)
                Ab = act[bs].reshape(e0 - b0, -1)
                qb = B.tq[bs]
                Lv = (A @ Ab.T).sum(1) * 2.0                                 # suffered + caused (act-act)
                Lv += torch.einsum("asb,bs->a", act[sl][:, :, qb], done[bs])  # i meets parked bg agent
                # bg agent meets parked decision agent at q_j: sum_s act_b(s, q_j) done_ij(s)
                Gb = act[bs][:, :, ql]                                       # (nb, H+1, m)
                Lv = Lv + torch.einsum("bsl,ils->il", Gb, dn).reshape(k)
                Fbo = torch.gather(F[bs].reshape(e0 - b0, Hs1, -1), 2,
                                   B.opp_idx[bs][:, None, :].expand(e0 - b0, Hs1, Vm * 4)).reshape(e0 - b0, -1)
                Ls = (Fi @ Fbo.T).sum(1) * 2.0
            if stat:
                Lst = act[sl][:, :, torch.as_tensor(stat, device=B.dev)].sum((1, 2))
            out[g] = dict(T=Tg.reshape(n, m).cpu().numpy().astype(np.float64),
                          Ev=Ev.cpu().numpy().astype(np.float64), Es=Es.cpu().numpy().astype(np.float64),
                          Eidle=Eidle.cpu().numpy().astype(np.float64), Ep=Ep.cpu().numpy().astype(np.float64),
                          Lv=Lv.reshape(n, m).cpu().numpy().astype(np.float64) if torch.is_tensor(Lv) else np.zeros((n, m)),
                          Ls=Ls.reshape(n, m).cpu().numpy().astype(np.float64),
                          Lstat=Lst.reshape(n, m).cpu().numpy().astype(np.float64), H=H)
        del act, done, F
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    chunk, rows_, vmax, hmax = [], 0, 0, 0
    for g in order:
        pr = probs[g]
        r = max(1, len(pr.agent_cells) * len(pr.task_p) + len(pr.bg_paths))
        v2, h2 = max(vmax, pr.M.n_free), max(hmax, Hs[g])
        if chunk and (rows_ + r) * v2 * (h2 + 1) * 6 > cfg.row_budget:
            run(chunk)
            chunk, rows_, v2, h2 = [], 0, pr.M.n_free, Hs[g]
        chunk.append(g); rows_ += r; vmax, hmax = v2, h2
    if chunk:
        run(chunk)
    return out


def objective(pt: Dict, y: np.ndarray, bv: float, bs: float, parts: bool = False, bp: Optional[float] = None):
    """J(y) for y (n,) with y_i = task or m (idle).
    bp = None: one coefficient bv for all vertex encounters (moving, parked partners, idle/stationary agents);
    bp given:  bv for moving-moving encounters, bp for encounters with parked/stationary agents."""
    T, Ev, Es, Ei = pt["T"], pt["Ev"], pt["Es"], pt["Eidle"]
    n, m = T.shape
    a = np.where(y < m)[0]
    idle = np.where(y >= m)[0]
    base = T[a, y[a]].sum()
    if Ev is None:                 # interaction tensors not computed (beta = 0)
        return (base, 0.0, 0.0) if parts else base
    if not parts and "Lv" in pt:   # encounters with background agents (dynamic states)
        lin = bv * pt["Lv"] + (bv if bp is None else bp) * pt["Lstat"] + bs * pt["Ls"]
        base += lin[a, y[a]].sum()
    ix = (a[:, None], y[a][:, None], a[None, :], y[a][None, :])
    ei = Ei[a[:, None], y[a][:, None], idle[None, :]].sum() if len(idle) else 0.0
    ev = Ev[ix].sum() + ei
    es = Es[ix].sum()
    if parts:
        return base, ev, es
    if bp is None:
        return base + bv * ev + bs * es
    ep = pt["Ep"][ix].sum() + ei
    return base + bv * (ev - ep) + bp * ep + bs * es


def features(pt: Dict, y: np.ndarray) -> Dict[str, float]:
    """Sums of the cost features of assignment y (for least-squares calibration of the betas)."""
    T, Ev, Es, Ei, Ep = pt["T"], pt["Ev"], pt["Es"], pt["Eidle"], pt["Ep"]
    n, m = T.shape
    a = np.where(y < m)[0]; idle = np.where(y >= m)[0]
    ix = (a[:, None], y[a][:, None], a[None, :], y[a][None, :])
    ei = float(Ei[a[:, None], y[a][:, None], idle[None, :]].sum()) if len(idle) else 0.0
    out = dict(T=float(T[a, y[a]].sum()), Ev_move=float(Ev[ix].sum() - Ep[ix].sum()), Ep=float(Ep[ix].sum()) + ei,
               Es=float(Es[ix].sum()))
    if "Lv" in pt:
        out.update(Lv=float(pt["Lv"][a, y[a]].sum()), Lstat=float(pt["Lstat"][a, y[a]].sum()),
                   Ls=float(pt["Ls"][a, y[a]].sum()))
    return out


def _hung(C: np.ndarray, n: int, m: int, idle_cost: float = 1e6) -> np.ndarray:
    big = np.concatenate([C, np.full((n, n), idle_cost)], 1)
    r, c = linear_sum_assignment(big)
    y = np.full(n, m, np.int64)
    for i, j in zip(r, c):
        y[i] = j if j < m else m
    return y


def decide(pt: Dict, bv: float, bs: float, mf_iters: int = 10, ls_passes: int = 20, bp: Optional[float] = None):
    T = pt["T"]; n, m = T.shape
    if pt["Ev"] is None:
        y0 = _hung(T, n, m)
        return y0, dict(J=objective(pt, y0, 0, 0), J0=objective(pt, y0, 0, 0), src="hungarian_T")
    if "Lv" in pt:
        T = T + bv * pt["Lv"] + (bv if bp is None else bp) * pt["Lstat"] + bs * pt["Ls"]
    if bp is None:
        D = bv * pt["Ev"] + bs * pt["Es"]                                   # D[i,j,k,l]: i suffers from k
    else:
        D = bv * (pt["Ev"] - pt["Ep"]) + bp * pt["Ep"] + bs * pt["Es"]
    Ds = D + D.transpose(2, 3, 0, 1)                                         # social: suffered + caused
    y0 = _hung(T, n, m)
    best, bestJ = y0, objective(pt, y0, bv, bs, bp=bp)
    if bv == 0 and bs == 0 and not bp:
        return best, dict(J=bestJ, J0=bestJ, src="hungarian_T")
    P = np.zeros((n, m)); P[np.arange(n)[y0 < m], y0[y0 < m]] = 1
    src = "hungarian_T"
    for k in range(mf_iters):
        C = T + np.einsum("ijkl,kl->ij", Ds, P)          # Ds[i,:,i,:] = 0 (no self-interaction)
        y = _hung(C, n, m)
        J = objective(pt, y, bv, bs, bp=bp)
        if J < bestJ - 1e-9:
            best, bestJ, src = y, J, f"meanfield{k}"
        Py = np.zeros((n, m)); Py[np.arange(n)[y < m], y[y < m]] = 1
        P = (1 - 2.0 / (k + 3)) * P + 2.0 / (k + 3) * Py
    # best-improvement local search over moves (to unused tasks) and swaps (between assigned agents),
    # with exact incremental deltas (J_int = sum_{a<b} Ds[a,y_a,b,y_b]); each accepted step is verified
    # on the exact objective (which also includes idle-agent terms the deltas ignore)
    y = best.copy(); J = bestJ
    ar = np.arange(n)
    for _ in range(5 * ls_passes):
        act = y < m
        yi = np.minimum(y, m - 1)
        S = Ds[:, :, ar[act], y[act]].sum(-1) if act.any() else np.zeros((n, m))     # S[i,j] = sum_k Ds[i,j,k,y_k]
        cur = np.where(act, T[ar, yi] + S[ar, yi], 0.0)
        used = np.zeros(m, bool); used[y[act]] = True
        dmove = T + S - cur[:, None]
        dmove[:, used] = np.inf
        A = T[:, yi] + S[:, yi] - Ds[ar[:, None], yi[None, :], ar[None, :], yi[None, :]]   # A[i,k]
        E1 = Ds[ar[:, None], yi[None, :], ar[None, :], yi[:, None]]                     # Ds[i,y_k,k,y_i]
        E2 = Ds[ar[:, None], yi[:, None], ar[None, :], yi[None, :]]                     # Ds[i,y_i,k,y_k]
        dswap = A + A.T - cur[:, None] - cur[None, :] + E1 + E2
        ok = act[:, None] & act[None, :] & (ar[:, None] < ar[None, :]) & (y[:, None] != y[None, :])
        dswap = np.where(ok, dswap, np.inf)
        moved = False
        for _try in range(4):
            im, jm = np.unravel_index(np.argmin(dmove), dmove.shape)
            isw, ksw = np.unravel_index(np.argmin(dswap), dswap.shape)
            if min(dmove[im, jm], dswap[isw, ksw]) > -1e-9:
                break
            z = y.copy()
            if dmove[im, jm] <= dswap[isw, ksw]:
                z[im] = jm; dmove[im, jm] = np.inf
            else:
                z[isw], z[ksw] = z[ksw], z[isw]; dswap[isw, ksw] = np.inf
            Jz = objective(pt, z, bv, bs, bp=bp)
            if Jz < J - 1e-9:
                y, J, moved = z, Jz, True
                break
        if not moved:
            break
    if J < bestJ - 1e-9:
        best, bestJ, src = y, J, src + "+ls"
    return best, dict(J=bestJ, J0=objective(pt, y0, bv, bs, bp=bp), src=src)


def solve_assign_sp(probs: Sequence[Problem], cfg: SPConfig, pts: Optional[List[Dict]] = None):
    t0 = time.perf_counter()
    pts = pts if pts is not None else _pair_tensors(probs, cfg)
    t1 = time.perf_counter()
    out = []
    for pr, pt in zip(probs, pts):
        y, info = decide(pt, cfg.beta_v, cfg.beta_s, cfg.mf_iters, cfg.ls_passes)
        info["tensor_s"] = (t1 - t0) / len(probs)
        out.append(dict(y=y, **info))
    return out
