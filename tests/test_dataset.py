"""Integrity checks for generated offline trajectories (skipped if not generated yet)."""
import glob
import json
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHARDS = sorted(glob.glob(os.path.join(ROOT, "datasets", "trajectories", "val", "*", "shard_000.npz")))


@pytest.mark.skipif(not SHARDS, reason="trajectories not generated")
@pytest.mark.parametrize("path", SHARDS)
def test_shard_consistency(path):
    z = dict(np.load(path))  # decompress once (npz access is lazy and re-decompresses per access)
    meta = json.load(open(path.replace(".npz", ".meta.json")))
    ep = z["ep"]
    n_max, m_max = int(z["n_max"]), int(z["m_max"])
    masks = np.unpackbits(z["mask_packed"], axis=1)[:, : n_max * m_max].reshape(-1, n_max, m_max).astype(bool)
    for e, md in enumerate(meta):
        idx = np.where(ep == e)[0]
        assert len(idx) > 0
        n, m = md["n_agents"], md["n_tasks"]
        # durations tile the horizon from the first decision
        assert (z["duration"][idx] >= 1).all()
        assert z["t"][idx[0]] + z["duration"][idx].sum() == md["horizon"]
        assert z["truncated"][idx[-1]] and not z["truncated"][idx[:-1]].any()
        assert not z["terminated"][idx].any()
        # rewards of all intervals sum to the episode return
        assert abs(z["reward"][idx].sum() - md["metrics"]["return"]) < 1e-3 * max(1, abs(md["metrics"]["return"]))
        assert np.allclose(z["rcomp"][idx].sum(1), z["reward"][idx], atol=1e-4)
        for a, b in zip(idx[:-1], idx[1:]):
            assert z["t"][a] + z["duration"][a] == z["t"][b]
            # next state of a == state of b (agent positions/carrying/tasks)
            assert (z["next_pos"][a, :n] == z["pos"][b, :n]).all()
            assert (z["next_carrying"][a, :n] == z["carrying"][b, :n]).all()
            assert (z["next_task_status"][a, :m] == z["task_status"][b, :m]).all()
            assert (z["next_assign"][a, :n] == z["assign_prev"][b, :n]).all()
        for k in idx:
            st = z["task_status"][k, :m]
            av = z["available"][k, :n]
            assert (masks[k, :n, :m] == np.outer(av, st == 1)).all()
            new = z["assign_new"][k, :n]
            real = new[new >= 0]
            assert len(real) == len(set(real.tolist())), "duplicate task in assignment"
            assert (st[real] == 1).all(), "assigned task not open"
            # no future info: released tasks only (status != 0) can be assigned
            assert (z["carrying"][k, :n][~av & ~z["disabled"][k, :n]] >= 0).all()
