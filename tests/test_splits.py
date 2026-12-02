"""Leakage checks for scenario splits."""
import numpy as np

from src.data.scenarios import (SPLITS, make_scenario, scenario_to_dict, scenario_fingerprint,
                                train_pool, ood_map_pool)


def test_seed_ranges_disjoint():
    ranges = [(c["seed0"], c["seed0"] + c["n"]) for c in SPLITS.values()]
    ranges.sort()
    for (a0, a1), (b0, b1) in zip(ranges, ranges[1:]):
        assert a1 <= b0


def test_ood_maps_unseen():
    tr = {m.digest() for m in train_pool()}
    ood = {m.digest() for m in ood_map_pool()}
    assert not tr & ood
    assert min(m.H for m in ood_map_pool()) >= 24


def test_no_duplicate_scenarios_across_splits_sample():
    fps = {}
    for split in SPLITS:
        for i in range(60):
            d = scenario_to_dict(make_scenario(split, i))
            fp = scenario_fingerprint(d)
            assert fp not in fps, f"{split}-{i} duplicates {fps[fp]}"
            fps[fp] = f"{split}-{i}"


def test_split_parameter_ranges():
    for i in range(40):
        s = make_scenario("ood_noise", i); assert 0.2 <= s.noise_p <= 0.3
        s = make_scenario("train", i); assert s.noise_p <= 0.15 and s.n_agents in (4, 6, 8)
        s = make_scenario("ood_agents", i); assert s.n_agents in (12, 16, 32) and s.map.H == 16
        s = make_scenario("ood_demand", i); assert s.meta["n_init"] >= 12
        s = make_scenario("ood_map", i); assert s.map.H >= 24 and s.horizon >= 300


def test_tasks_well_formed():
    for split in SPLITS:
        for i in range(20):
            s = make_scenario(split, i)
            assert (s.task_pickup != s.task_delivery).all()
            assert (np.diff(s.task_release) >= 0).all()
            assert (s.task_deadline > s.task_release).all()
            assert set(s.task_pickup.tolist()) <= set(s.map.pickup_cells.tolist()) | set(s.map.delivery_cells.tolist())
            assert len(set(s.agent_starts.tolist())) == s.n_agents
