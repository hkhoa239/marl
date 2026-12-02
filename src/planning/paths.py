"""Path utilities on GridMap free-cell graphs (deterministic shortest paths)."""
from __future__ import annotations

from functools import lru_cache
from typing import List

import numpy as np

from src.environments.maps import GridMap


def shortest_path(m: GridMap, s: int, g: int) -> List[int]:
    """Deterministic shortest path s->g following the BFS distance gradient
    (ties broken by neighbour order up, down, left, right). Inclusive of s and g."""
    d = m.dist
    path = [int(s)]
    v = int(s)
    while v != g:
        best = None
        for u in m.nbr_lists[v]:
            if d[g, u] == d[g, v] - 1:
                best = u
                break
        if best is None:  # should not happen on a connected map
            raise RuntimeError("no descent")
        v = best
        path.append(v)
    return path


class PathCache:
    def __init__(self, m: GridMap):
        self.m = m
        self._c = {}

    def get(self, s: int, g: int) -> List[int]:
        k = (int(s), int(g))
        p = self._c.get(k)
        if p is None:
            p = shortest_path(self.m, s, g)
            self._c[k] = p
        return p


def timed_path(pc: PathCache, start: int, waypoints: List[int], W: int) -> np.ndarray:
    """Cells occupied at times 0..W following shortest paths through waypoints,
    then waiting at the last waypoint."""
    out = [int(start)]
    cur = int(start)
    for w in waypoints:
        p = pc.get(cur, w)
        out += p[1:]
        cur = int(w)
        if len(out) > W + 1:
            break
    if len(out) < W + 1:
        out += [out[-1]] * (W + 1 - len(out))
    return np.asarray(out[:W + 1], dtype=np.int64)


def load_map(m: GridMap, paths: List[np.ndarray]) -> np.ndarray:
    """Spatial congestion: number of (path, time) visits per cell."""
    load = np.zeros(m.n_free, dtype=np.float64)
    for p in paths:
        np.add.at(load, p, 1.0)
    return load
