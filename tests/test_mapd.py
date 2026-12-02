"""Integrity tests for Benchmark B: maps, controller, simulator dynamics, rewards, metrics."""
import itertools
from collections import deque

import numpy as np
import pytest

from src.environments.maps import GridMap, make_map, load_movingai
from src.environments.mapd import (MAPDEnv, Scenario, RewardWeights, run_episode,
                                   OPEN, PICKED, DONE, UNRELEASED)
from src.planning.pibt import pibt_step, check_moves
from src.baselines.assignment import make_policy, HungarianPolicy
from src.data.scenarios import make_scenario


def bfs(m: GridMap, s):
    d = np.full(m.n_free, -1)
    d[s] = 0
    q = deque([s])
    while q:
        v = q.popleft()
        for u in m.nbr_lists[v]:
            if d[u] < 0:
                d[u] = d[v] + 1
                q.append(u)
    return d


@pytest.mark.parametrize("fam,size", [(f, s) for f in ["open", "bottleneck", "warehouse", "dynamic"] for s in (12, 16, 24)])
def test_map_distances(fam, size):
    m = make_map(fam, size, 3)
    D = m.dist
    assert (D == D.T).all()
    rng = np.random.default_rng(0)
    for s in rng.choice(m.n_free, 5, replace=False):
        assert (bfs(m, s) == D[s]).all()
    assert len(m.pickup_cells) > 0 and len(m.delivery_cells) > 0
    assert m.pickup_cells.max() < m.n_free and m.delivery_cells.max() < m.n_free
    assert (m.grid[m.cell_rc[:, 0], m.cell_rc[:, 1]] == 0).all()


def test_movingai_maps_connected():
    for f in ["empty-16-16.map", "random-32-32-10.map", "room-32-32-4.map", "maze-32-32-4.map"]:
        m = load_movingai(f)
        assert np.isfinite(m.dist).all()


def test_pibt_conflict_free_random():
    rng = np.random.default_rng(1)
    for trial in range(200):
        m = make_map(["open", "bottleneck", "warehouse"][trial % 3], 12, trial)
        n = int(rng.integers(2, 20))
        pos = rng.choice(m.n_free, n, replace=False)
        goals = rng.choice(m.n_free, n)
        frozen = rng.random(n) < 0.1
        free_cells = np.setdiff1d(np.arange(m.n_free), pos)
        blocked = set(rng.choice(free_cells, 3, replace=False).tolist())
        nxt = pibt_step(pos, goals, rng.random(n), m.dist, m.nbr_lists, frozen, blocked, rng.random(m.n_free))
        assert check_moves(list(pos), nxt, m.nbr_lists) == []
        for i in range(n):
            if frozen[i]:
                assert nxt[i] == pos[i]
            if nxt[i] != pos[i]:
                assert nxt[i] not in blocked


def _single_task_scenario(p=0.0, noise="independent", deadline=1000, slip=0.5):
    m = make_map("open", 12, 0)
    m = GridMap("empty12", "open", np.zeros((12, 12), dtype=np.uint8))
    s, pk, dl = m.rc2cell[0, 0], m.rc2cell[5, 5], m.rc2cell[11, 2]
    return Scenario("t", "test", 123, m, 1, np.array([s]), np.array([pk]), np.array([dl]), np.array([0]),
                    np.array([deadline]), horizon=60, noise_p=p, noise_type=noise, slip_frac=slip)


def test_single_agent_deterministic_timing():
    sc = _single_task_scenario()
    m = run_episode(sc, HungarianPolicy())
    D = sc.map.dist
    expected = D[sc.agent_starts[0], sc.task_pickup[0]] + D[sc.task_pickup[0], sc.task_delivery[0]]
    assert m["tasks_completed"] == 1
    assert m["avg_flow_time"] == expected
    assert m["r_deliver"] == 1.0
    assert m["deadline_miss_rate"] == 0.0
    assert m["conflicts"] == 0


def test_deadline_miss_and_late_penalty():
    sc = _single_task_scenario(deadline=5)  # impossible to meet
    env = MAPDEnv(sc)
    pol = HungarianPolicy()
    pol.reset(sc)
    while env.t < sc.horizon:
        env.step(pol)
    mt = env.metrics()
    assert mt["deadline_miss_rate"] == 1.0
    assert mt["r_late"] == -RewardWeights().late
    assert mt["tasks_completed"] == 1


def test_noise_full_stall_blocks_motion():
    sc = _single_task_scenario(p=1.0, slip=0.0)
    m = run_episode(sc, HungarianPolicy())
    assert m["tasks_completed"] == 0
    assert m["r_deliver"] == 0


def test_global_noise_identical_across_agents():
    sc = make_scenario("train", 5)
    sc.noise_type, sc.noise_p = "global", 0.5
    env = MAPDEnv(sc)
    f = env._noise_fail(3)
    assert f.all() or (~f).all()


def _check_invariants(env: MAPDEnv, prev_status, prev_carry):
    sc = env.sc
    assert len(set(env.pos.tolist())) == sc.n_agents, "vertex collision"
    assert not (set(env.pos.tolist()) & set(env.dyn.tolist())), "agent on dynamic obstacle"
    # task state machine: UNRELEASED->OPEN->PICKED->DONE, never backwards
    assert (env.task_status >= prev_status).all()
    for tk in np.where((prev_status == OPEN) & (env.task_status == DONE))[0]:
        raise AssertionError(f"task {tk} delivered without pickup")
    carried = env.carrying[env.carrying >= 0]
    assert len(carried) == len(set(carried.tolist())), "task carried twice"
    assert (env.task_status[carried] == PICKED).all()
    assigned = env.assigned[env.assigned >= 0]
    assert len(assigned) == len(set(assigned.tolist())), "duplicate assignment"
    assert (env.task_status[assigned] == OPEN).all()
    assert not ((env.carrying >= 0) & (env.assigned >= 0)).any()
    # released only when release time reached
    assert (sc.task_release[env.task_status != UNRELEASED] <= env.t).all()


@pytest.mark.parametrize("pol", ["random", "greedy", "hungarian", "tp", "tpts", "flow_unit", "flow_traffic",
                                 "cong_hungarian", "sinkhorn"])
@pytest.mark.parametrize("idx", [0, 7, 13])
def test_simulator_invariants_and_reward_accounting(pol, idx):
    sc = make_scenario("train", idx)
    sc.breakdown_rate = 0.01  # exercise disruptions
    env = MAPDEnv(sc)
    p = make_policy(pol)
    p.reset(sc)
    total = 0.0
    while env.t < sc.horizon:
        prev_s, prev_c = env.task_status.copy(), env.carrying.copy()
        prev_pos = env.pos.copy()
        out = env.step(p)
        total += out["reward"]
        # every move is to a neighbour or stay
        for a in range(sc.n_agents):
            assert env.pos[a] == prev_pos[a] or env.pos[a] in sc.map.nbr_lists[prev_pos[a]]
        # deliveries happen only at the delivery cell
        for tk in out["delivered"]:
            assert env.task_done_t[tk] == env.t
        _check_invariants(env, prev_s, prev_c)
    mt = env.metrics()
    assert abs(total - mt["return"]) < 1e-6
    comp = sum(mt[k] for k in mt if k.startswith("r_"))
    assert abs(comp - mt["return"]) < 1e-6
    assert mt["tasks_completed"] <= mt["tasks_released"]
    assert mt["feasible_assignment_rate"] == 1.0  # all built-in policies must be feasible
    assert mt["r_deliver"] == mt["tasks_completed"] * RewardWeights().deliver


def test_determinism_and_common_random_numbers():
    sc = make_scenario("train", 11)
    a = run_episode(sc, make_policy("hungarian"))
    b = run_episode(sc, make_policy("hungarian"))
    drop = lambda d: {k: v for k, v in d.items() if not k.startswith("latency")}  # wall-clock
    assert drop(a) == drop(b)
    e1, e2 = MAPDEnv(sc), MAPDEnv(sc)
    assert np.array_equal(e1.U_fail, e2.U_fail) and np.array_equal(e1.U_zone, e2.U_zone)


def test_apply_assignment_validation():
    sc = make_scenario("train", 2)
    env = MAPDEnv(sc)
    ot = env.open_tasks()
    viol = env.apply_assignment({0: int(ot[0]), 1: int(ot[0])})
    assert viol["duplicate"] == 1
    assert (env.assigned >= 0).sum() == 1
    unreleased = np.where(env.task_status == UNRELEASED)[0]
    if len(unreleased):
        viol = env.apply_assignment({2: int(unreleased[0])})
        assert viol["bad_task"] == 1
    viol = env.apply_assignment({999: int(ot[0])})
    assert viol["bad_agent"] == 1
    assert env.metrics()["feasible_assignment_rate"] < 1.0
