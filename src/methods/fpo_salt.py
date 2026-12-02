"""Goal-conditioned robot policies for SALT's grid world, trained with FPO (flow matching policy gradients,
McAllister et al., ICLR 2026) or PPO, with SALT's separation-principle training loop.

The loop mirrors SALT's official ``train_goal_ppo`` (external/SALT/gridworld/salt/salt_ppo.py): the same
observation (6 features), reward (-1 per step, terminal Manhattan penalty, goal bonus), critic, GAE,
4 full-batch epochs per batch of 64 episodes x N agents, and epsilon-random assignments for exploration,
with OT on the critic's -V otherwise.  Only the actor differs:

  * ``algo="ppo"``: SALT's categorical actor (``_Actor``) and its entropy bonus (0.01), unchanged.
  * ``algo="fpo"``: the flow actor of the official FPO gridworld code (external/fpo/gridworld/models/
    diffusion_policy.py, fpo.py): a 64-64 ReLU velocity network v(obs, a_tau, tau), 10 Euler steps from
    eps ~ N(0, I) at tau = 0 to the action at tau = 1, CFM loss ||v - (a - eps)||^2 at
    a_tau = (1 - tau) eps + tau a, N_mc (tau, eps) pairs stored per action at rollout time and reused, ratio
    exp(clamp(mean_i clamp(l_old - l_new, -3, 3), -3, 3)), PPO clip, no entropy term.
    The 2-D action is snapped to SALT's moves: stay if max|a| < 0.5, else one step along the dominant axis
    (the official FPO gridworld rounds each axis; SALT's grid has no diagonal moves).

Noise: ``noise_levels`` is a list; each training episode draws one level uniformly (individual noise), so a
policy trained on several levels never learns which level it is in (new_method_requirements.md, R10).
The returned policy subclasses SALT's ``GoalConditionedPPOPolicy`` so SALT's official evaluation
(``rollout_separation_ppo``, OT on -V) runs it unchanged.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SALT = os.path.join(ROOT, "external", "SALT", "gridworld")
if _SALT not in sys.path:
    sys.path.insert(0, _SALT)

from salt.env import GridConfig, target_col_lo  # noqa: E402
from salt.salt_ppo import (_Actor, _Critic, _assign_goals_by_value, _epsilon_by_interactions,  # noqa: E402
                           _gae_batched, GoalConditionedPPOPolicy, _obs_sep)

_ACTIONS_ARR = np.array([(-1, 0), (1, 0), (0, -1), (0, 1), (0, 0)], dtype=np.int32)   # SALT's action ids


@dataclass
class RLConfig:
    algo: str = "fpo"                 # "fpo" | "ppo"
    device: str = "cuda"
    gamma: float = 0.98               # SALT-PPO defaults (SepPPOConfig)
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 4
    entropy_coef: float = 0.01        # PPO only; FPO has no entropy term
    max_grad_norm: float = 0.5
    hidden_size: int = 64
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    batch_episodes: int = 64
    n_batches: int = 5000             # SALT's full budget: 5000 x 64 episodes x 7 agents x 100 steps
    eps_start: float = 0.5
    eps_end: float = 0.05
    # FPO (official gridworld values)
    flow_steps: int = 10
    n_mc: int = 50
    chunk_rows: int = 1_500_000       # gradient accumulation chunk (rows of N_mc-expanded batch)
    # FPO++ stabilisers (Yi, Choi et al. 2026, arXiv 2602.02481): per-sample ratio, ASPO (SPO objective for
    # negative advantages), CFM-loss clamp; AdamW with weight decay; minibatched epochs
    fpo_ratio: str = "mean"           # "mean" (FPO, Alg. 1) | "per_sample" (FPO++ Eq. 10)
    neg_adv: str = "ppo"              # "ppo" (clip) | "spo" (FPO++ ASPO: rho*A - |A|/(2 eps) (rho - 1)^2 for A < 0)
    cfm_clamp: float = 0.0            # > 0: clamp each CFM loss to [0, cfm_clamp] before differencing
    optimizer: str = "adam"           # "adam" | "adamw" (FPO++: wd 1e-4, betas (0.9, 0.95))
    weight_decay: float = 0.0
    betas: tuple = (0.9, 0.999)
    minibatches: int = 1              # 1 = SALT's full-batch epochs
    noise_levels: Sequence[float] = field(default_factory=lambda: (0.0, 0.1, 0.25))
    log_every: int = 50
    gpu_mem_gb: float = 6.0


# ----------------------------------------------------------------------------- flow actor (FPO)
class FlowActor(nn.Module):
    """Velocity field v(obs, a_tau, tau); the official FPO gridworld network (in-64-64-out, ReLU)."""

    def __init__(self, obs_dim: int = 6, act_dim: int = 2, hidden: int = 64, steps: int = 10):
        super().__init__()
        self.obs_dim, self.act_dim, self.steps = obs_dim, act_dim, steps
        self.layer1 = nn.Linear(obs_dim + act_dim + 1, hidden)
        self.layer2 = nn.Linear(hidden, hidden)
        self.layer3 = nn.Linear(hidden, act_dim)

    def velocity(self, obs: torch.Tensor, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        h = torch.cat([obs, x, tau], dim=-1)
        return self.layer3(F.relu(self.layer2(F.relu(self.layer1(h)))))

    @torch.no_grad()
    def sample(self, obs: torch.Tensor, eps: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Euler integration from eps (tau = 0) to the action (tau = 1)."""
        x = torch.randn(obs.shape[0], self.act_dim, device=obs.device) if eps is None else eps.clone()
        dt = 1.0 / self.steps
        for k in range(self.steps):
            tau = torch.full((obs.shape[0], 1), k * dt, device=obs.device)
            x = x + dt * self.velocity(obs, x, tau)
        return x

    def cfm_loss(self, obs: torch.Tensor, a: torch.Tensor, eps: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """Per-row conditional flow matching loss (mean over action dims), as in the official code."""
        x_tau = (1 - tau) * eps + tau * a
        return F.mse_loss(self.velocity(obs, x_tau, tau), a - eps, reduction="none").mean(dim=-1)


def snap(a: np.ndarray) -> np.ndarray:
    """2-D continuous action (row delta, col delta) -> SALT action id: stay if max|a| < 0.5, else one step
    along the dominant axis."""
    a = np.asarray(a, dtype=np.float64)
    out = np.full(a.shape[:-1], 4, dtype=np.int64)
    ar, ac = np.abs(a[..., 0]), np.abs(a[..., 1])
    move = np.maximum(ar, ac) >= 0.5
    row = move & (ar >= ac)
    col = move & (ac > ar)
    out[row & (a[..., 0] < 0)] = 0
    out[row & (a[..., 0] >= 0)] = 1
    out[col & (a[..., 1] < 0)] = 2
    out[col & (a[..., 1] >= 0)] = 3
    return out


class GoalConditionedFPOPolicy(GoalConditionedPPOPolicy):
    """SALT policy interface (critic for OT on -V) with a flow actor.  Greedy action: integrate the flow
    from eps = 0 (deterministic) and snap."""

    def act_greedy(self, s, z, t, grid: GridConfig) -> int:
        """Table lookup: the deterministic greedy action depends only on (cell, goal, t), so it is computed
        once for the whole grid in one batched pass (identical to integrating per call)."""
        key = (grid.h, grid.w, grid.horizon)
        if getattr(self, "_tbl_key", None) != key:
            self._build_table(grid)
        return int(self._tbl[s[0], s[1], z[0], z[1], min(int(t), grid.horizon - 1)])

    def _build_table(self, grid: GridConfig):
        h, w, H = grid.h, grid.w, grid.horizon
        dev = torch.device("cuda") if torch.cuda.is_available() else next(self.actor.parameters()).device
        actor = self.actor.to(dev)
        sr, sc, zr, zc = np.meshgrid(np.arange(h), np.arange(w), np.arange(h), np.arange(w), indexing="ij")
        base = np.stack([sr / max(1, h - 1), sc / max(1, w - 1), zr / max(1, h - 1), zc / max(1, w - 1),
                         np.zeros_like(sr, dtype=float),
                         (np.abs(sr - zr) + np.abs(sc - zc)) / max(1, (h - 1) + (w - 1))], -1).reshape(-1, 6)
        tbl = np.empty((base.shape[0], H), np.int8)
        bt = torch.as_tensor(base, dtype=torch.float32, device=dev)
        for t in range(H):
            o = bt.clone(); o[:, 4] = t / max(1, H - 1)
            a = actor.sample(o, eps=torch.zeros(o.shape[0], actor.act_dim, device=dev))
            tbl[:, t] = snap(a.cpu().numpy())
        self._tbl = tbl.reshape(h, w, h, w, H)
        self._tbl_key = (h, w, H)
        self.actor = actor.to(next(self.critic.parameters()).device)

    def action_probs(self, obs: np.ndarray, n_samples: int = 64, seed: int = 0) -> np.ndarray:
        """(B, 5) probabilities of SALT's actions under the stochastic flow policy (Monte Carlo)."""
        dev = next(self.actor.parameters()).device
        g = torch.Generator(device=dev).manual_seed(seed)
        o = torch.as_tensor(obs, dtype=torch.float32, device=dev)
        B = o.shape[0]
        eps = torch.randn(B * n_samples, self.actor.act_dim, generator=g, device=dev)
        a = self.actor.sample(o.repeat_interleave(n_samples, 0), eps=eps).cpu().numpy()
        ids = snap(a).reshape(B, n_samples)
        return np.stack([(ids == k).mean(1) for k in range(5)], axis=1)

    def save(self, path: str):
        torch.save({"kind": "fpo", "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "h": self.h, "w": self.w, "hidden": self.actor.layer1.out_features,
                    "steps": self.actor.steps}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu"):
        d = torch.load(path, map_location=device, weights_only=True)
        actor = FlowActor(hidden=d["hidden"], steps=d["steps"]).to(device)
        actor.load_state_dict(d["actor"])
        critic = _Critic(obs_dim=6, hidden=d["hidden"]).to(device)
        critic.load_state_dict(d["critic"])
        return cls(actor, d["h"], d["w"], critic=critic)


def load_policy(path: str, device: str = "cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    if isinstance(d, dict) and d.get("kind") == "fpo":
        return GoalConditionedFPOPolicy.load(path, device)
    if isinstance(d, dict) and d.get("kind") == "ppo_ours":
        actor = _Actor(obs_dim=6, hidden=d["hidden"]).to(device); actor.load_state_dict(d["actor"])
        critic = _Critic(obs_dim=6, hidden=d["hidden"]).to(device); critic.load_state_dict(d["critic"])
        return GoalConditionedPPOPolicy(actor, d["h"], d["w"], critic=critic)
    return GoalConditionedPPOPolicy.load(path, device=device)


# ----------------------------------------------------------------------------- training
def _cap(cfg: RLConfig):
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, cfg.gpu_mem_gb / tot))


def train_goal_rl(grid: GridConfig, n_agents: int, cfg: RLConfig, seed: int = 0, log=print,
                  ckpt_path: Optional[str] = None) -> tuple:
    """SALT's separation-principle training loop with a PPO or FPO actor.  Returns (policy, curve)."""
    _cap(cfg)
    dev = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    obs_dim, H, E, N = 6, grid.horizon, cfg.batch_episodes, n_agents
    total_interactions = int(cfg.n_batches * E * N * H)
    eps_decay = max(1, total_interactions // 2)

    class _EpsCfg:                                     # SALT's epsilon schedule needs eps_start / eps_end
        eps_start, eps_end = cfg.eps_start, cfg.eps_end

    critic = _Critic(obs_dim=obs_dim, hidden=cfg.hidden_size).to(dev)
    if cfg.algo == "ppo":
        actor = _Actor(obs_dim=obs_dim, hidden=cfg.hidden_size).to(dev)
    else:
        actor = FlowActor(obs_dim=obs_dim, hidden=cfg.hidden_size, steps=cfg.flow_steps).to(dev)
    if cfg.algo == "fpo" and cfg.optimizer == "adamw":
        opt_a = torch.optim.AdamW(actor.parameters(), lr=cfg.lr_actor, weight_decay=cfg.weight_decay,
                                  betas=tuple(cfg.betas))
    else:
        opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
    levels = np.asarray(cfg.noise_levels, dtype=np.float64)
    curve: List[Dict] = []
    t_start = time.time()
    hn, wn, hw = max(1, grid.h - 1), max(1, grid.w - 1), max(1, (grid.h - 1) + (grid.w - 1))

    for b in range(cfg.n_batches):
        starts_r = rng.integers(0, grid.h, size=(E, N)).astype(np.int32)
        starts_c = np.zeros((E, N), dtype=np.int32)
        targets_r = rng.integers(0, grid.h, size=(E, N)).astype(np.int32)
        targets_c = rng.integers(target_col_lo(grid), grid.w, size=(E, N)).astype(np.int32)
        p_ep = levels[rng.integers(0, len(levels), size=E)]                 # one noise level per episode
        goals_r = np.empty((E, N), dtype=np.int32); goals_c = np.empty((E, N), dtype=np.int32)
        for e in range(E):
            eps = _epsilon_by_interactions(int((b * E + e) * N * H), eps_decay, _EpsCfg)
            starts = [(int(starts_r[e, i]), 0) for i in range(N)]
            targets = [(int(targets_r[e, j]), int(targets_c[e, j])) for j in range(N)]
            if rng.random() < eps:
                perm = rng.permutation(N); goals = [targets[int(j)] for j in perm]
            else:
                goals = _assign_goals_by_value(starts, targets, t=0, grid=grid, critic=critic)
            goals_r[e] = [g[0] for g in goals]; goals_c[e] = [g[1] for g in goals]

        s_obs = np.empty((H, E, N, obs_dim), np.float32); s_rew = np.empty((H, E, N), np.float32)
        s_val = np.empty((H, E, N), np.float32); s_mask = np.empty((H, E, N), np.float32)
        if cfg.algo == "ppo":
            s_act = np.empty((H, E, N), np.int64); s_logp = np.empty((H, E, N), np.float32)
        else:
            s_act = np.empty((H, E, N, 2), np.float32)
        pos_r, pos_c = starts_r.copy(), starts_c.copy()
        reached = np.zeros((E, N), bool)
        ep_rew = np.zeros((E, N), np.float32)
        for t in range(H):
            obs = np.empty((E, N, obs_dim), np.float32)
            obs[..., 0] = pos_r / hn; obs[..., 1] = pos_c / wn; obs[..., 2] = goals_r / hn; obs[..., 3] = goals_c / wn
            obs[..., 4] = t / max(1, H - 1)
            obs[..., 5] = (np.abs(pos_r - goals_r) + np.abs(pos_c - goals_c)) / hw
            o_t = torch.as_tensor(obs.reshape(E * N, obs_dim), device=dev)
            with torch.no_grad():
                v = critic(o_t).cpu().numpy().reshape(E, N)
                if cfg.algo == "ppo":
                    a_t, lp_t = actor.sample(o_t)
                    acts = a_t.cpu().numpy().reshape(E, N).astype(np.int64)
                    s_logp[t] = lp_t.cpu().numpy().reshape(E, N)
                    disc = acts.copy()
                else:
                    a_c = actor.sample(o_t).cpu().numpy().reshape(E, N, 2)
                    acts = a_c
                    disc = snap(a_c)
            disc[reached] = 4
            active = ~reached
            exec_a = disc.astype(np.int32).copy()
            slip = active & (rng.random((E, N)) < p_ep[:, None])                # individual noise (SALT)
            if slip.any():
                off = rng.integers(0, 4, size=int(slip.sum())).astype(np.int32)
                old = exec_a[slip]
                exec_a[slip] = off + (off >= old).astype(np.int32)
            new_r, new_c = pos_r.copy(), pos_c.copy()
            new_r[active] = np.clip(pos_r[active] + _ACTIONS_ARR[exec_a, 0][active], 0, grid.h - 1)
            new_c[active] = np.clip(pos_c[active] + _ACTIONS_ARR[exec_a, 1][active], 0, grid.w - 1)
            just = active & (new_r == goals_r) & (new_c == goals_c)
            still = active & ~just
            cost = np.zeros((E, N), np.float32)
            cost[just] = -float(grid.goal_bonus); cost[still] = float(grid.step_cost)
            if t == H - 1:
                cost[still] += (np.abs(new_r - goals_r) + np.abs(new_c - goals_c))[still]
            s_obs[t] = obs; s_act[t] = acts; s_val[t] = v; s_rew[t] = -cost; s_mask[t] = active
            ep_rew += -cost
            reached |= just
            pos_r, pos_c = new_r, new_c

        adv, ret = _gae_batched(s_rew.reshape(H, E * N), s_val.reshape(H, E * N), cfg.gamma, cfg.gae_lambda)
        m = s_mask.reshape(-1) > 0.5
        b_obs = torch.as_tensor(s_obs.reshape(-1, obs_dim)[m], device=dev)
        b_adv = torch.as_tensor(adv.reshape(-1)[m], device=dev)
        b_ret = torch.as_tensor(ret.reshape(-1)[m], device=dev)
        if b_adv.numel() > 1:
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        R = b_obs.shape[0]
        if cfg.algo == "ppo":
            b_act = torch.as_tensor(s_act.reshape(-1)[m], device=dev)
            b_logp = torch.as_tensor(s_logp.reshape(-1)[m], device=dev)
        else:
            b_act = torch.as_tensor(s_act.reshape(-1, 2)[m], device=dev)
            K = cfg.n_mc
            mc_eps = torch.randn(R, K, 2, device=dev)                       # stored once, reused every epoch
            mc_tau = torch.rand(R, K, 1, device=dev)
            c = max(1, cfg.chunk_rows // K)
            parts = []
            with torch.no_grad():
                for i in range(0, R, c):
                    sl = slice(i, i + c)
                    parts.append(actor.cfm_loss(b_obs[sl].unsqueeze(1).expand(-1, K, -1).reshape(-1, obs_dim),
                                                b_act[sl].unsqueeze(1).expand(-1, K, -1).reshape(-1, 2),
                                                mc_eps[sl].reshape(-1, 2), mc_tau[sl].reshape(-1, 1)).view(-1, K))
            l_old = torch.cat(parts)
        clipfrac = []
        for _ in range(cfg.ppo_epochs):
            opt_a.zero_grad()
            if cfg.algo == "ppo":
                dist = actor(b_obs)
                ratio = torch.exp(dist.log_prob(b_act) - b_logp)
                s1, s2 = ratio * b_adv, torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * b_adv
                loss_a = -torch.min(s1, s2).mean() - cfg.entropy_coef * dist.entropy().mean()
                loss_a.backward()
                clipfrac.append(float(((ratio - 1).abs() > cfg.clip_eps).float().mean()))
            else:
                cf = _fpo_actor_step(actor, opt_a, cfg, b_obs, b_act, b_adv, mc_eps, mc_tau, l_old, obs_dim)
                clipfrac.append(cf)
                opt_c.zero_grad()
                loss_c = (critic(b_obs) - b_ret).pow(2).mean()
                loss_c.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
                opt_c.step()
                continue
            nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            opt_a.step()
            opt_c.zero_grad()
            loss_c = (critic(b_obs) - b_ret).pow(2).mean()
            loss_c.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            opt_c.step()
        inter = int((b + 1) * E * N * H)
        amag = float(b_act.abs().mean()) if cfg.algo == "fpo" else float("nan")
        curve.append(dict(batch=b + 1, interactions=inter, reach=float(reached.mean()),
                          ret=float(ep_rew.sum(1).mean()), clipfrac=float(np.mean(clipfrac)),
                          critic_loss=float(loss_c.item()), act_mag=amag))
        if (b + 1) % cfg.log_every == 0 or b == 0:
            log(f"[{cfg.algo}] batch {b + 1}/{cfg.n_batches} inter {inter:.3g} reach {reached.mean():.3f} "
                f"ret {ep_rew.sum(1).mean():.1f} clip {np.mean(clipfrac):.3f} vloss {loss_c.item():.2f} "
                f"|a| {amag:.2f} {time.time() - t_start:.0f}s")
            if ckpt_path:
                _make_policy(actor, critic, grid, cfg).save(ckpt_path)
    return _make_policy(actor, critic, grid, cfg), curve


def _fpo_objective(rho: torch.Tensor, adv: torch.Tensor, cfg: RLConfig) -> torch.Tensor:
    """Per-element surrogate psi(rho, A): PPO clip, or FPO++'s ASPO (SPO for A < 0)."""
    ppo = torch.min(rho * adv, torch.clamp(rho, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv)
    if cfg.neg_adv != "spo":
        return ppo
    spo = rho * adv - adv.abs() / (2 * cfg.clip_eps) * (rho - 1) ** 2
    return torch.where(adv >= 0, ppo, spo)


def _fpo_actor_step(actor, opt_a, cfg, b_obs, b_act, b_adv, mc_eps, mc_tau, l_old, obs_dim) -> float:
    """One FPO epoch (minibatched, chunked gradient accumulation).  Returns the clipped fraction."""
    R, K = b_obs.shape[0], cfg.n_mc
    perm = torch.randperm(R, device=b_obs.device)
    mb = max(1, -(-R // max(1, cfg.minibatches)))
    c = max(1, cfg.chunk_rows // K)
    cf = 0.0
    for m0 in range(0, R, mb):
        idx_mb = perm[m0:m0 + mb]
        n_mb = idx_mb.numel()
        opt_a.zero_grad()
        for i in range(0, n_mb, c):
            idx = idx_mb[i:i + c]
            l_new = actor.cfm_loss(b_obs[idx].unsqueeze(1).expand(-1, K, -1).reshape(-1, obs_dim),
                                   b_act[idx].unsqueeze(1).expand(-1, K, -1).reshape(-1, 2),
                                   mc_eps[idx].reshape(-1, 2), mc_tau[idx].reshape(-1, 1)).view(-1, K)
            lo = l_old[idx]
            if cfg.cfm_clamp > 0:
                l_new, lo = torch.clamp(l_new, 0, cfg.cfm_clamp), torch.clamp(lo, 0, cfg.cfm_clamp)
            diff = torch.clamp(lo - l_new, -3, 3)
            adv = b_adv[idx]
            if cfg.fpo_ratio == "per_sample":
                rho = torch.exp(diff)                                                  # (n, K)
                psi = _fpo_objective(rho, adv[:, None].expand_as(rho), cfg).mean(1)
                cf += float(((rho - 1).abs() > cfg.clip_eps).float().mean(1).sum())
            else:
                rho = torch.exp(torch.clamp(diff.mean(1), -3, 3))                     # (n,)
                psi = _fpo_objective(rho, adv, cfg)
                cf += float(((rho - 1).abs() > cfg.clip_eps).float().sum())
            (-psi.sum() / n_mb).backward()
        nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
        opt_a.step()
    return cf / R


def _make_policy(actor, critic, grid, cfg):
    if cfg.algo == "fpo":
        return GoalConditionedFPOPolicy(actor, grid.h, grid.w, critic=critic)
    pol = GoalConditionedPPOPolicy(actor, grid.h, grid.w, critic=critic)

    def _save(path, a=actor, c=critic):
        torch.save({"kind": "ppo_ours", "actor": a.state_dict(), "critic": c.state_dict(), "h": grid.h, "w": grid.w,
                    "hidden": cfg.hidden_size}, path)
    pol.save = _save
    return pol
