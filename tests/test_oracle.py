"""Snapshot / re-seeding / oracle machinery checks."""
import numpy as np

from src.data.scenarios import make_scenario
from src.environments.mapd import MAPDEnv
from src.baselines.assignment import HungarianPolicy
from src.evaluation.oracle import decision_view, evaluate_snapshot, generate_candidates, rollout_value


def _advance(env, pol, steps):
    for _ in range(steps):
        env.step(pol)


def test_clone_reproduces_trajectory():
    sc = make_scenario("train", 3)
    sc.breakdown_rate = 0.01
    env = MAPDEnv(sc)
    pol = HungarianPolicy(); pol.reset(sc)
    _advance(env, pol, 40)
    c = env.clone()
    pol2 = HungarianPolicy(); pol2.reset(sc)
    while env.t < sc.horizon:
        env.step(pol); c.step(pol2)
    a, b = env.metrics(), c.metrics()
    drop = lambda d: {k: v for k, v in d.items() if not k.startswith("latency")}
    assert drop(a) == drop(b)
    assert np.array_equal(env.pos, c.pos)


def test_clone_does_not_alias_state():
    sc = make_scenario("train", 4)
    env = MAPDEnv(sc)
    pol = HungarianPolicy(); pol.reset(sc)
    _advance(env, pol, 10)
    pos0, st0 = env.pos.copy(), env.task_status.copy()
    c = env.clone()
    _advance(c, pol, 30)
    assert np.array_equal(env.pos, pos0) and np.array_equal(env.task_status, st0)


def test_reseed_future_prefix_and_determinism():
    sc = make_scenario("train", 5)
    env = MAPDEnv(sc)
    pol = HungarianPolicy(); pol.reset(sc)
    _advance(env, pol, 25)
    a = env.clone().reseed_future(11, env.t + 1)
    b = env.clone().reseed_future(11, env.t + 1)
    c = env.clone().reseed_future(12, env.t + 1)
    t1 = env.t + 1
    for name in ("U_fail", "U_slip", "U_zone", "U_glob", "U_brk", "slip_dir", "dyn_dir"):
        assert np.array_equal(getattr(a, name)[:t1], getattr(env, name)[:t1])
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.U_fail[t1:], c.U_fail[t1:])
    # original streams untouched (reseed writes into copies)
    assert not np.shares_memory(a.U_fail, env.U_fail)


def test_snapshot_oracle_identities():
    sc = make_scenario("train", 6)
    env = MAPDEnv(sc)
    pol = HungarianPolicy(); pol.reset(sc)
    while True:  # first decision epoch after t=30 where something can actually be assigned
        if env.t >= 30 and env.is_decision_point():
            v0 = decision_view(env)
            if v0 is not None and v0.agent_available.any() and len(v0.open_tasks) > 0:
                break
        env.step(pol)
    v = decision_view(env)
    names, props = generate_candidates(v, sc, np.random.default_rng(0), 4, 2)
    assert names[0] == "hungarian"
    # Hungarian candidate + Hungarian continuation without reseed == live continuation
    base = HungarianPolicy(); base.reset(sc)
    live = env.clone()
    R_live = 0.0
    for _ in range(20):
        R_live += live.step(base)["reward"]
    e = env.clone()
    R = 0.0
    for _ in range(20):
        R += e.step(base)["reward"]
    assert abs(R - R_live) < 1e-9
    r = evaluate_snapshot(env, sc, H=20, M=4, seed=0, n_local=3, n_random=1)
    assert r["gain_clairvoyant"] >= -1e-12
    assert r["K"] == len(r["candidates"])
