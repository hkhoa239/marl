"""FPO robot policy (src/methods/fpo_salt.py) and CSDT-FPO (src/methods/csdt_fpo.py)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.methods.fpo_salt import FlowActor, GoalConditionedFPOPolicy, snap  # noqa: E402
from salt.env import GridConfig  # noqa: E402
from salt.salt_ppo import _Critic  # noqa: E402

GRID = GridConfig(h=11, w=30, horizon=100, goal_bonus=0.0, target_region="last_ten")


def _policy(seed=0):
    torch.manual_seed(seed)
    return GoalConditionedFPOPolicy(FlowActor(), GRID.h, GRID.w, critic=_Critic(obs_dim=6, hidden=64))


def test_snap():
    a = np.array([[0.1, 0.2], [-0.7, 0.3], [0.2, 0.9], [0.6, -0.8], [0.49, -0.49], [0.9, 0.1]])
    assert snap(a).tolist() == [4, 0, 3, 2, 4, 1]          # SALT ids: up, down, left, right, stay


def test_fpo_ratio_is_one_before_update():
    """Same (tau, eps) draws and unchanged weights -> CFM losses equal -> ratio exp(0) = 1."""
    actor = FlowActor()
    obs = torch.rand(32, 6); a = actor.sample(obs)
    eps = torch.randn(32, 2); tau = torch.rand(32, 1)
    l_old = actor.cfm_loss(obs, a, eps, tau); l_new = actor.cfm_loss(obs, a, eps, tau)
    assert torch.allclose(torch.exp(l_old - l_new), torch.ones(32))


def test_policy_chains_conserve_mass():
    from src.methods.csdt_fpo import PolicyBatch, state_problem
    from src.methods.csdt_sp import SPConfig
    pol = _policy()
    pol._build_table(GRID)
    pr = state_problem(GRID, [(0, 0), (5, 0), (10, 0)], [(2, 25), (7, 22)], [], 3, 0.15)
    rows = [(0, int(c), int(q), int(q)) for c in pr.agent_cells for q in pr.task_p]
    B = PolicyBatch([pr], rows, SPConfig(kernel="generic", device="cuda" if torch.cuda.is_available() else "cpu"),
                    40, [0], pol._tbl, [3])
    act, done, F, _ = B.forward()
    tot = act.sum(-1) + done
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-4)


def test_beta_zero_is_official_salt_assignment():
    """CSDT-FPO with beta = 0 inside SALT's official rollout reproduces SALT's own OT-on-critic evaluation."""
    from src.baselines.salt_adapter.coupled import NoiseConfig, evaluate_salt
    from src.methods.csdt_fpo import evaluate_csdt_fpo
    pol = _policy(1)
    nz = NoiseConfig("individual", 0.1)
    a = evaluate_csdt_fpo(pol, dict(p_hat=0.1, beta_v=0, beta_s=0, beta_p=0), GRID, nz, 7, True, seeds=range(2))
    b = evaluate_salt(pol, "ppo", GRID, nz, 7, True, n_eval=2)
    assert a == [{k: r[k] for k in ("reach_rate", "mean_time_to_reach_including_unreached")} for r in b]
