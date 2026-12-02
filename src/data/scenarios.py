"""Scenario generation for Benchmark B with leakage-safe splits.

Map pools
---------
TRAIN_POOL (used by train / val / id_test / ood_noise / ood_agents / ood_demand):
    procedural {open, bottleneck, warehouse, dynamic} x {12, 16} x 6 seeds
    + MovingAI empty-16-16                                         (49 maps)
OOD_MAP_POOL (used only by ood_map):
    procedural {open, bottleneck, warehouse, dynamic} x {24, 32} x 3 seeds
    + MovingAI empty-32-32, random-32-32-10, room-32-32-4, maze-32-32-4,
      warehouse-10-20-10-2-1 cropped (0,12,32,32)                   (29 maps)
Map seeds of the two pools come from disjoint ranges.

Splits (scenario seeds from disjoint ranges; see SPLITS)
--------------------------------------------------------
            agents      noise p     noise types           init tasks  load     horizon
train       4,6,8       U[0,.15]    ind/corr/glob         4-12        .3-.9    200
val/id_test same as train
ood_noise   4,6,8       U[.2,.3]    ind/corr/glob         4-12        .3-.9    200
ood_map     4,6,8       U[0,.15]    ind/corr/glob         4-12        .3-.9    300 (24) / 400 (32)
ood_agents  12,16,32    U[0,.15]    ind/corr/glob         4-12*       .3-.9    200   (16x16 maps only)
ood_demand  4,6,8       U[0,.15]    ind/corr/glob         12-48       1.0-1.5  200
(*) initial tasks scale with agents: 4-12 x n/8.

Demand: Poisson arrivals with rate  lambda = load * n_agents / E[service],
E[service] = mean over pickup/delivery pairs of d(p, q) + mean d(free, p).
Deadline = release + slack * (d(p, q) + mean d(free, p)), slack ~ U[1.5, 3].
Disruptions: breakdown rate in {0, .002, .005} per agent-step, duration U{10..30}.
Dynamic obstacles: only for the 'dynamic' family, 2-6 random walkers.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from functools import lru_cache
from typing import Dict, List

import numpy as np

from src.environments.maps import GridMap, load_movingai, make_map
from src.environments.mapd import Scenario

FAMILIES = ["open", "bottleneck", "warehouse", "dynamic"]

SPLITS = {
    "train":      dict(seed0=1_000_000, n=5000),
    "val":        dict(seed0=2_000_000, n=500),
    "id_test":    dict(seed0=3_000_000, n=500),
    "ood_noise":  dict(seed0=4_000_000, n=200),
    "ood_map":    dict(seed0=5_000_000, n=200),
    "ood_agents": dict(seed0=6_000_000, n=200),
    "ood_demand": dict(seed0=7_000_000, n=200),
}


@lru_cache(maxsize=1)
def train_pool() -> List[GridMap]:
    maps = []
    for fam in FAMILIES:
        for size in (12, 16):
            for k in range(6):
                maps.append(make_map(fam, size, 10_000 + 100 * size + k, name=f"{fam}-{size}-tr{k}"))
    maps.append(load_movingai("empty-16-16.map"))
    return maps


@lru_cache(maxsize=1)
def ood_map_pool() -> List[GridMap]:
    maps = []
    for fam in FAMILIES:
        for size in (24, 32):
            for k in range(3):
                maps.append(make_map(fam, size, 90_000 + 100 * size + k, name=f"{fam}-{size}-ood{k}"))
    for f in ["empty-32-32.map", "random-32-32-10.map", "room-32-32-4.map", "maze-32-32-4.map"]:
        maps.append(load_movingai(f))
    maps.append(load_movingai("warehouse-10-20-10-2-1.map", crop=(0, 12, 32, 32)))
    return maps


def map_registry() -> Dict[str, GridMap]:
    return {m.name: m for m in train_pool() + ood_map_pool()}


def _mean_approach(m: GridMap) -> float:
    return float(m.dist[:, m.pickup_cells].mean())


def _sample_tasks(m: GridMap, rng, n_init, lam, horizon, slack_rng):
    d = m.dist
    appr = _mean_approach(m)
    rel = [0] * n_init
    for t in range(1, horizon):
        rel += [t] * int(rng.poisson(lam))
    k = len(rel)
    P = rng.choice(m.pickup_cells, size=k)
    Q = rng.choice(m.delivery_cells, size=k)
    if m.family == "bottleneck":  # bidirectional traffic through the doors
        flip = rng.random(k) < 0.5
        P2 = rng.choice(m.delivery_cells, size=k)
        Q2 = rng.choice(m.pickup_cells, size=k)
        P = np.where(flip, P2, P); Q = np.where(flip, Q2, Q)
    same = P == Q
    while same.any():
        Q[same] = rng.choice(m.delivery_cells, size=int(same.sum()))
        same = P == Q
    slack = slack_rng.uniform(1.5, 3.0, size=k)
    dl = np.array(rel) + np.ceil(slack * (d[P, Q] + appr)).astype(int)
    return np.asarray(P), np.asarray(Q), np.asarray(rel), dl


def make_scenario(split: str, idx: int) -> Scenario:
    cfg = SPLITS[split]
    seed = cfg["seed0"] + idx
    rng = np.random.default_rng(seed)
    pool = ood_map_pool() if split == "ood_map" else train_pool()
    if split == "ood_agents":
        pool = [m for m in pool if m.H == 16]
    m = pool[int(rng.integers(len(pool)))]

    if split == "ood_agents":
        n_agents = int(rng.choice([12, 16, 32]))
    else:
        n_agents = int(rng.choice([4, 6, 8]))
    if split == "ood_noise":
        p = float(rng.uniform(0.2, 0.3))
    else:
        p = float(rng.uniform(0.0, 0.15))
    ntype = str(rng.choice(["independent", "correlated", "global"], p=[0.5, 0.3, 0.2]))
    if split == "ood_demand":
        n_init = int(rng.integers(12, 49)); load = float(rng.uniform(1.0, 1.5))
    else:
        n_init = int(rng.integers(4, 13)); load = float(rng.uniform(0.3, 0.9))
        if split == "ood_agents":
            n_init = int(np.ceil(n_init * n_agents / 8))
    horizon = 200
    if split == "ood_map":
        horizon = 300 if m.H <= 24 else 400
    brk = float(rng.choice([0.0, 0.002, 0.005]))
    brk_dur = int(rng.integers(10, 31))
    n_dyn = int(rng.integers(2, 7)) if m.family == "dynamic" else 0

    service = float(m.dist[m.pickup_cells][:, m.delivery_cells].mean()) + _mean_approach(m)
    lam = load * n_agents / service
    P, Q, R, DL = _sample_tasks(m, rng, n_init, lam, horizon, rng)

    cells = rng.permutation(m.n_free)
    starts = cells[:n_agents]
    dyn = cells[n_agents:n_agents + n_dyn] if n_dyn else None
    return Scenario(
        scenario_id=f"{split}-{idx:05d}", split=split, seed=seed, map=m, n_agents=n_agents,
        agent_starts=starts, task_pickup=P, task_delivery=Q, task_release=R, task_deadline=DL,
        horizon=horizon, noise_p=p, noise_type=ntype if p > 0 else "none",
        breakdown_rate=brk, breakdown_duration=brk_dur, n_dyn_obstacles=n_dyn, dyn_starts=dyn,
        meta={"load": load, "lambda": lam, "n_init": n_init, "map_family": m.family, "map_size": m.H})


def make_sweep_scenario(map_name: str, n_agents: int, load: float, p: float, rep: int,
                        noise_type: str = "independent", horizon: int = 200) -> Scenario:
    """Controlled scenarios for the congestion / arrival-rate sweep (Exp. 3b).
    No breakdowns, no dynamic obstacles (unless 'dynamic' family), fixed slack 2.0.
    Seeds from range 8_000_000+ (disjoint from all splits)."""
    import zlib
    m = map_registry()[map_name]
    seed = 8_000_000 + zlib.crc32(f"{map_name}|{n_agents}|{load}|{p}|{rep}|{noise_type}".encode()) % 1_000_000
    rng = np.random.default_rng(seed)
    service = float(m.dist[m.pickup_cells][:, m.delivery_cells].mean()) + _mean_approach(m)
    lam = load * n_agents / service
    n_init = n_agents
    P, Q, R, DL = _sample_tasks(m, rng, n_init, lam, horizon, np.random.default_rng(seed + 1))
    cells = rng.permutation(m.n_free)
    n_dyn = 4 if m.family == "dynamic" else 0
    return Scenario(
        scenario_id=f"sweep-{map_name}-n{n_agents}-l{load}-p{p}-{noise_type}-r{rep}", split="sweep", seed=seed,
        map=m, n_agents=n_agents, agent_starts=cells[:n_agents], task_pickup=P, task_delivery=Q,
        task_release=R, task_deadline=DL, horizon=horizon, noise_p=p,
        noise_type=noise_type if p > 0 else "none", n_dyn_obstacles=n_dyn,
        dyn_starts=cells[n_agents:n_agents + n_dyn] if n_dyn else None,
        meta={"load": load, "lambda": lam, "n_init": n_init, "map_family": m.family, "map_size": m.H})


def scenario_to_dict(sc: Scenario) -> Dict:
    return {
        "scenario_id": sc.scenario_id, "split": sc.split, "seed": sc.seed, "map_name": sc.map.name,
        "map_digest": sc.map.digest(), "n_agents": sc.n_agents, "agent_starts": sc.agent_starts.tolist(),
        "task_pickup": sc.task_pickup.tolist(), "task_delivery": sc.task_delivery.tolist(),
        "task_release": sc.task_release.tolist(), "task_deadline": sc.task_deadline.tolist(),
        "horizon": sc.horizon, "noise_p": sc.noise_p, "noise_type": sc.noise_type,
        "slip_frac": sc.slip_frac, "zone_size": sc.zone_size, "breakdown_rate": sc.breakdown_rate,
        "breakdown_duration": sc.breakdown_duration, "n_dyn_obstacles": sc.n_dyn_obstacles,
        "dyn_starts": None if sc.dyn_starts is None else sc.dyn_starts.tolist(),
        "decision_period": sc.decision_period, "meta": sc.meta,
    }


def scenario_from_dict(d: Dict, maps: Dict[str, GridMap]) -> Scenario:
    m = maps[d["map_name"]]
    assert m.digest() == d["map_digest"], f"map digest mismatch for {d['map_name']}"
    return Scenario(
        scenario_id=d["scenario_id"], split=d["split"], seed=d["seed"], map=m, n_agents=d["n_agents"],
        agent_starts=np.array(d["agent_starts"]), task_pickup=np.array(d["task_pickup"]),
        task_delivery=np.array(d["task_delivery"]), task_release=np.array(d["task_release"]),
        task_deadline=np.array(d["task_deadline"]), horizon=d["horizon"], noise_p=d["noise_p"],
        noise_type=d["noise_type"], slip_frac=d["slip_frac"], zone_size=d["zone_size"],
        breakdown_rate=d["breakdown_rate"], breakdown_duration=d["breakdown_duration"],
        n_dyn_obstacles=d["n_dyn_obstacles"],
        dyn_starts=None if d["dyn_starts"] is None else np.array(d["dyn_starts"]),
        decision_period=d["decision_period"], meta=d["meta"])


def scenario_fingerprint(d: Dict) -> str:
    """Content hash used for cross-split leakage checks (ignores ids/split names)."""
    keys = ["map_digest", "n_agents", "agent_starts", "task_pickup", "task_delivery", "task_release",
            "noise_p", "noise_type", "seed"]
    return hashlib.sha1(json.dumps({k: d[k] for k in keys}, sort_keys=True).encode()).hexdigest()


def load_split(path: str, maps: Dict[str, GridMap] = None, limit: int = None) -> List[Scenario]:
    maps = maps or map_registry()
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            out.append(scenario_from_dict(json.loads(line), maps))
    return out
