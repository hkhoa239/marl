"""CSDT solver: reductions to OT (Prop. 3), conservation, self-interaction removal, noise kernel."""
import os
import sys

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.environments.maps import make_map  # noqa: E402
from src.methods import csdt  # noqa: E402
from src.methods.csdt import Batch, CSDTConfig, Problem, solve_assign  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _maps():
    return [make_map("open", 12, seed=0), make_map("warehouse", 16, seed=0), make_map("bottleneck", 16, seed=0)]


def _random_problem(M, n, m, rng, p=0.0, nt="none"):
    pos = rng.choice(M.n_free, n, replace=False)
    pk = rng.choice(M.pickup_cells, m)
    dl = rng.choice(M.delivery_cells, m)
    for j in range(m):
        while dl[j] == pk[j]:
            dl[j] = rng.choice(M.delivery_cells)
    return Problem(M, 0.0, pos, pk, dl, np.full(m, 1e6), p=p, noise_type=nt)


@pytest.mark.parametrize("whole", [False, True])
def test_reduces_to_hungarian(whole):
    """beta = 0, p = 0: C_ij is the exact (whole-task) distance and the decision is Hungarian-optimal."""
    rng = np.random.default_rng(0)
    probs = [_random_problem(M, n, m, rng) for M in _maps() for (n, m) in ((3, 5), (6, 4), (8, 12))]
    out = solve_assign(probs, CSDTConfig(beta=0.0, noise=False, whole_task=whole, device=DEV))
    for pr, o in zip(probs, out):
        d = pr.M.dist
        C = d[pr.agent_cells][:, pr.task_p].astype(float)
        if whole:
            C = C + d[pr.task_p, pr.task_q][None, :]
        assert np.abs(o["C"] - C).max() < 1e-3
        n, m = C.shape
        big = np.concatenate([C, np.full((n, n), 1e6)], 1)
        r, c = linear_sum_assignment(big)
        y = o["y"]
        assert len(set(y[y < m].tolist())) == int((y < m).sum())       # feasible
        assert int((y < m).sum()) == min(n, m)
        assert abs(C[np.arange(n)[y < m], y[y < m]].sum() - big[r, c].sum() + 1e6 * max(0, n - m)) < 1e-6


def test_mass_conservation_and_no_self_congestion():
    """Fokker-Planck forward conserves each agent's unit mass; a lone agent pays no congestion."""
    M = make_map("warehouse", 16, seed=0)
    rng = np.random.default_rng(1)
    pr = _random_problem(M, 1, 3, rng, p=0.2, nt="independent")
    cfg0 = CSDTConfig(beta=0.0, device=DEV)
    cfg1 = CSDTConfig(beta=3.0, device=DEV)
    o0 = solve_assign([pr], cfg0)[0]
    o1 = solve_assign([pr], cfg1)[0]
    assert np.allclose(o0["C"], o1["C"], atol=1e-3)
    # conservation
    B = Batch([pr], [(0, int(pr.agent_cells[0]), np.arange(3))], csdt.auto_horizon(pr, cfg1), cfg1, {})
    P = csdt._zero_prices(B)
    Dc, Di = csdt.carry_costs(B, P["w_act"], P["w_park"])
    pi, c = csdt.backward_soft(B, P, torch.zeros((1, B.Jm), device=B.dev), 0.5, Dc, Di)
    act, park, mm, alpha, iota, rhoH = csdt.forward(B, pi, c, 0.5)
    total = rhoH.sum() + alpha.sum() + iota.sum()
    assert abs(float(total) - 1.0) < 1e-4
    # occupancy: one agent is somewhere at every step (active or parked), until carry paths leave the horizon
    occ = (act + park)[0].sum(-1)
    assert float(occ[0]) == 1.0 and float(occ.max()) <= 1.0 + 1e-4


def test_congestion_separates_crossing_agents():
    """Two agents whose shortest routes collide head-on in a corridor get a positive interaction price."""
    M = make_map("bottleneck", 16, seed=0)
    d = M.dist
    rng = np.random.default_rng(3)
    best = None
    for _ in range(200):
        a, b = rng.choice(M.n_free, 2, replace=False)
        if d[a, b] >= 8 and (best is None or d[a, b] > d[best[0], best[1]]):
            best = (a, b)
    a, b = best
    # agent at a goes to b's cell and vice versa (head-on)
    pr = Problem(M, 0.0, np.array([a, b]), np.array([b, a]), np.array([a, b]), np.full(2, 1e6))
    ys = [[np.array([0, 1])]]
    c0 = csdt.predict_cost([pr], ys, CSDTConfig(beta=0.0, noise=False, park_after=False, device=DEV))[0][0, 0]
    c1 = csdt.predict_cost([pr], ys, CSDTConfig(beta=1.0, noise=False, park_after=False, device=DEV))[0][0, 0]
    assert c1 > c0 + 0.1


def test_noise_kernel_matches_simulator():
    """Single agent, one task, independent slip p: CSDT expected completion time vs. Monte Carlo of the
    benchmark simulator (PIBT, same noise kernel)."""
    from src.environments.mapd import DONE, MAPDEnv, Scenario
    M = make_map("open", 12, seed=0)
    rng = np.random.default_rng(5)
    p = 0.25
    errs = []
    for trial in range(3):
        pr = _random_problem(M, 1, 1, rng, p=p, nt="independent")
        C = solve_assign([pr], CSDTConfig(beta=0.0, device=DEV))[0]["C"][0, 0]
        T = []
        for s in range(300):
            sc = Scenario("t", "test", 1000 * trial + s, M, 1, pr.agent_cells, pr.task_p, pr.task_q, np.zeros(1, int),
                          np.full(1, 10 ** 6), horizon=400, noise_p=p, noise_type="independent", decision_period=0)
            env = MAPDEnv(sc)
            first = [True]

            def pol(v):
                if first[0]:
                    first[0] = False
                    return {0: 0}
                return {}
            while env.t < 400 and env.task_status[0] != DONE:
                env.step(pol)
            T.append(env.task_done_t[0])
        errs.append((C - np.mean(T)) / np.mean(T))
    assert np.max(np.abs(errs)) < 0.08, errs


# ----------------------------------------------------------------------------- CSDT-SP
def test_sp_reduces_to_wholetask_hungarian():
    from src.methods.csdt_sp import SPConfig, _pair_tensors, decide
    rng = np.random.default_rng(7)
    probs = [_random_problem(M, n, m, rng) for M in _maps() for (n, m) in ((3, 5), (6, 9))]
    pts = _pair_tensors(probs, SPConfig(device=DEV))
    for pr, pt in zip(probs, pts):
        d = pr.M.dist
        C = d[pr.agent_cells][:, pr.task_p] + d[pr.task_p, pr.task_q][None, :]
        assert np.abs(pt["T"] - C).max() < 1e-3                         # p = 0: exact full path
        y, info = decide(pt, 0.0, 0.0)
        r, c = linear_sum_assignment(C)
        assert abs(C[np.arange(len(y)), y].sum() - C[r, c].sum()) < 1e-6
        # encounter tensors: no self-interaction; vertex act-act part symmetric
        n = len(pr.agent_cells)
        assert np.all(pt["Ev"][np.arange(n), :, np.arange(n), :] == 0)
        assert np.allclose(pt["Es"], pt["Es"].transpose(2, 3, 0, 1), atol=1e-4)


def test_sp_expected_time_matches_simulator():
    """Single agent: the shortest-path Fokker-Planck chain reproduces the simulator's mean completion time."""
    from src.environments.mapd import DONE, MAPDEnv, Scenario
    from src.methods.csdt_sp import SPConfig, _pair_tensors
    M = make_map("warehouse", 16, seed=0)
    rng = np.random.default_rng(11)
    p = 0.2
    errs = []
    for trial in range(3):
        pr = _random_problem(M, 1, 1, rng, p=p, nt="independent")
        T = _pair_tensors([pr], SPConfig(device=DEV))[0]["T"][0, 0]
        Ts = []
        for s in range(300):
            sc = Scenario("t", "test", 5000 * trial + s, M, 1, pr.agent_cells, pr.task_p, pr.task_q, np.zeros(1, int),
                          np.full(1, 10 ** 6), horizon=400, noise_p=p, noise_type="independent", decision_period=0)
            env = MAPDEnv(sc)
            first = [True]

            def pol(v):
                if first[0]:
                    first[0] = False
                    return {0: 0}
                return {}
            while env.t < 400 and env.task_status[0] != DONE:
                env.step(pol)
            Ts.append(env.task_done_t[0])
        errs.append((T - np.mean(Ts)) / np.mean(Ts))
    assert np.max(np.abs(errs)) < 0.05, errs


def test_generic_kernel_conserves_mass_and_reduces_at_p0():
    """Simulator-blind kernel: unit mass per chain is conserved; p = 0 gives the exact full-path distance;
    the chain's expected time agrees with value iteration under the same kernel for a single agent."""
    from src.methods.csdt_sp import SPBatch, SPConfig, _horizon, _pair_tensors
    M = make_map("warehouse", 16, seed=0)
    rng = np.random.default_rng(3)
    pr0 = _random_problem(M, 3, 4, rng)
    T0 = _pair_tensors([pr0], SPConfig(device=DEV, kernel="generic"))[0]["T"]
    d = M.dist
    assert np.abs(T0 - (d[pr0.agent_cells][:, pr0.task_p] + d[pr0.task_p, pr0.task_q][None, :])).max() < 1e-3
    pr = _random_problem(M, 2, 3, rng, p=0.2, nt="model")
    cfg = SPConfig(device=DEV, kernel="generic")
    rows = [(0, int(c), int(a), int(b)) for c in pr.agent_cells for a, b in zip(pr.task_p, pr.task_q)]
    B = SPBatch([pr], rows, cfg, _horizon(pr, cfg))
    act, done, F, ET = B.forward()
    tot = act.sum(-1) + done                                     # working + parked mass
    assert torch.allclose(tot, torch.ones_like(tot), atol=1e-4)
    # first leg alone (pickup = delivery): chain time ~ value-iteration time under the same kernel
    q = int(pr.task_p[0]); x = int(pr.agent_cells[0])
    B1 = SPBatch([pr], [(0, x, q, q)], cfg, 200)
    ET1 = float(B1.forward()[3][0])
    Vq = csdt.noisy_time(M, 0.2, [q], "generic")[0, x]
    assert abs(ET1 - Vq) / max(Vq, 1) < 0.1, (ET1, Vq)


def test_lateness_term_matches_completion_distribution():
    """w_late * E[(tau - d)+]: zero for far deadlines; equals the exact value from the chain's done curve."""
    from src.methods.csdt_sp import SPBatch, SPConfig, _horizon, _pair_tensors
    M = make_map("open", 12, seed=0)
    rng = np.random.default_rng(5)
    pr = _random_problem(M, 2, 2, rng, p=0.2, nt="model")
    base = _pair_tensors([pr], SPConfig(device=DEV, kernel="generic"), interactions=False)[0]["T"]
    far = _pair_tensors([pr], SPConfig(device=DEV, kernel="generic", w_late=1.0), interactions=False)[0]["T"]
    assert np.allclose(base, far, atol=1e-4)
    pr.task_deadline = np.zeros(2)                                # deadline now: lateness = completion time
    tight = _pair_tensors([pr], SPConfig(device=DEV, kernel="generic", w_late=1.0), interactions=False)[0]["T"]
    assert np.allclose(tight, 2 * base, rtol=1e-3, atol=1e-2)
    pr.task_deadline = np.full(2, 5.0)
    cfg = SPConfig(device=DEV, kernel="generic", w_late=1.0)
    got = _pair_tensors([pr], cfg, interactions=False)[0]["T"]
    rows = [(0, int(c), int(a), int(b)) for c in pr.agent_cells for a, b in zip(pr.task_p, pr.task_q)]
    _, done, _, ET = SPBatch([pr], rows, cfg, 600).forward()     # long horizon: no tail mass left
    assert float(done[:, -1].min()) > 1 - 1e-5
    dd = np.diff(done.cpu().numpy(), axis=1, prepend=0.0)
    s = np.arange(dd.shape[1])
    exact = (np.clip(s - 5.0, 0, None) * dd).sum(1)
    assert np.allclose(got.reshape(-1), ET.cpu().numpy() + exact, rtol=0.01)


def test_fair_decider_ignores_true_noise():
    """Simulator-blind CSDT-SP: identical proposals whatever the scenario's true noise level and type."""
    from dataclasses import replace
    from src.data.scenarios import map_registry, scenario_from_dict
    from src.environments.mapd import MAPDEnv
    from src.evaluation.oracle import decision_view
    from src.methods.csdt_policy import make_decider
    import json
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reg = map_registry()
    with open(os.path.join(root, "datasets", "scenarios", "id_test.jsonl")) as fh:
        d = json.loads(fh.readline())
    sc = scenario_from_dict(d, reg)
    fc = dict(p_hat=0.1, kernel="generic", beta_v=0.1, beta_s=5.0, w_late=0.0)
    dec = make_decider({"kind": "sp_fair", "config": fc}, root)
    outs = []
    for p, nt in ((0.0, "none"), (0.3, "independent"), (0.25, "global")):
        sc2 = replace(sc, noise_p=p, noise_type=nt)
        env = MAPDEnv(sc2)
        v = decision_view(env)
        outs.append(dec([v], [sc2], {})[0])
    assert outs[0] == outs[1] == outs[2]
