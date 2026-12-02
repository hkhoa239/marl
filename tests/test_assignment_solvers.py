"""Optimisation-quality checks: exact solvers agree, Hungarian is exact for J_add,
JAX objectives match numpy, encodings decode to feasible assignments."""
import numpy as np
import pytest

from src.planning import coupled_cost as cc
from src.data.scenarios import make_scenario
from src.environments.mapd import MAPDEnv
from src.baselines.assignment import HungarianPolicy


def random_problem(seed, n=4, m=5, w=1.0, fam_idx=None):
    sc = make_scenario("train", seed)
    rng = np.random.default_rng(seed)
    M = sc.map
    pos = rng.choice(M.n_free, n, replace=False)
    pk = rng.choice(M.pickup_cells, m)
    dl = rng.choice(M.delivery_cells, m)
    dl = np.where(dl == pk, rng.choice(M.delivery_cells, m), dl)
    return cc.build_problem(M, 0, np.arange(n), pos, np.arange(m), pk, dl, np.full(m, 30), W=30, w_conf=w)


@pytest.mark.parametrize("seed", range(8))
def test_hungarian_exact_for_additive(seed):
    pr = random_problem(seed, n=4, m=5)
    y = cc.hungarian(pr)
    yb, vb, _ = cc.exact_enumeration(pr, coupled=False)
    assert abs(pr.objective(y, False) - vb) < 1e-9


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("nm", [(3, 5), (4, 4), (5, 3)])
def test_cpsat_matches_enumeration_coupled(seed, nm):
    n, m = nm
    pr = random_problem(seed, n=n, m=m, w=2.0)
    yb, vb, _ = cc.exact_enumeration(pr, coupled=True)
    yc, vc, opt = cc.exact_cpsat(pr, coupled=True, time_limit=30)
    assert opt
    assert abs(vb - vc) < 1e-6
    assert pr.dup(yc) == 0


def test_pairwise_matrix_symmetric_and_zero_same_agent():
    pr = random_problem(3, n=5, m=6)
    P = pr.P
    assert np.allclose(P, P.transpose(2, 3, 0, 1))
    for i in range(pr.n):
        assert (P[i, :, i, :] == 0).all()


@pytest.mark.parametrize("enc", ["direct", "priority"])
def test_jax_objective_matches_numpy(enc):
    import jax
    jax.config.update("jax_platforms", "cpu")
    import jax.numpy as jnp
    pr = random_problem(5, n=4, m=6, w=1.5)
    f, N, K, dec = cc.jax_objectives(pr, True, enc)
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = rng.integers(0, K, size=N)
        oh = np.eye(K)[x]
        v = float(f(jnp.asarray(oh)))
        y = dec(oh)
        if enc == "priority":
            assert pr.dup(y) == 0
            assert abs(v - pr.j_cpl(y)) < 1e-3
        else:
            assert abs(v - pr.objective(y, True)) < 1e-2 * max(1, abs(v))


def test_padded_official_solvers_feasible():
    import jax
    jax.config.update("jax_platforms", "cpu")
    from src.baselines.mbd_adapter import padded_solver, pad_problem
    pr = random_problem(2, n=4, m=5, w=1.0)
    yb, vb, _ = cc.exact_enumeration(pr, True)
    for solver in ["MBD", "CEM", "SA"]:
        for enc in ["direct", "priority"]:
            fn = padded_solver(solver, 6, 8, 64, 20, enc)
            y = fn(*pad_problem(pr, 6, 8), pr.w_conf, 0)[: pr.n]
            # padded-task indices (>= m) and the idle value (8) both mean idle
            # (CEM with 1% elites at 64 samples can return padded choices)
            y = np.where(y >= pr.m, pr.m, y)
            assert pr.dup(y) == 0
            assert pr.j_cpl(y) >= vb - 1e-6


def test_congestion_hungarian_never_worse_than_hungarian():
    for s in range(10):
        pr = random_problem(s, n=5, m=6, w=1.0)
        y0 = cc.hungarian(pr)
        y1, _ = cc.congestion_hungarian(pr)
        assert pr.j_cpl(y1) <= pr.j_cpl(y0) + 1e-9
