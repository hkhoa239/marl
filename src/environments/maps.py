"""Grid maps for Benchmark B (stochastic dynamic MAPD).

Families
--------
open        empty / sparse random obstacles; pickups & deliveries anywhere.
bottleneck  rooms separated by walls with 1-cell doors; pickups in one room,
            deliveries in the other, so traffic must cross the doors.
warehouse   shelf blocks with 1-cell aisles; pickups adjacent to shelves,
            deliveries at stations on the left/right borders.
dynamic     open/warehouse layout + moving obstacles (set in the scenario).
movingai    maps from https://movingai.com/benchmarks/mapf/ (optionally cropped).

Cells are indexed in row-major order over *free* cells; ``dist`` is the
all-pairs shortest-path matrix (4-connected, unit cost) over free cells.
"""
from __future__ import annotations

import hashlib
import os
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOVINGAI_ZIP = os.path.join(ROOT, "datasets", "maps", "movingai", "mapf-map.zip")

MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)], dtype=np.int64)


@dataclass
class GridMap:
    name: str
    family: str
    grid: np.ndarray  # (H, W) uint8, 1 = obstacle
    pickup_cells: np.ndarray = field(default=None)  # free-cell indices
    delivery_cells: np.ndarray = field(default=None)
    _dist: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self):
        self.grid = np.ascontiguousarray(self.grid.astype(np.uint8))
        self.H, self.W = self.grid.shape
        rc = np.argwhere(self.grid == 0)
        self.cell_rc = rc.astype(np.int64)  # (n_free, 2)
        self.n_free = len(rc)
        self.rc2cell = -np.ones((self.H, self.W), dtype=np.int64)
        self.rc2cell[rc[:, 0], rc[:, 1]] = np.arange(self.n_free)
        nbrs = -np.ones((self.n_free, 4), dtype=np.int64)
        for k, (dr, dc) in enumerate(MOVES):
            r2, c2 = rc[:, 0] + dr, rc[:, 1] + dc
            ok = (r2 >= 0) & (r2 < self.H) & (c2 >= 0) & (c2 < self.W)
            idx = np.where(ok)[0]
            nbrs[idx, k] = self.rc2cell[r2[idx], c2[idx]]
        self.nbrs = nbrs  # -1 = blocked
        self.nbr_lists: List[List[int]] = [[int(x) for x in row if x >= 0] for row in nbrs]
        if self.pickup_cells is None:
            self.pickup_cells = np.arange(self.n_free)
        if self.delivery_cells is None:
            self.delivery_cells = np.arange(self.n_free)
        self.pickup_cells = np.asarray(self.pickup_cells, dtype=np.int64)
        self.delivery_cells = np.asarray(self.delivery_cells, dtype=np.int64)

    # ------------------------------------------------------------------
    @property
    def dist(self) -> np.ndarray:
        if self._dist is None:
            rows, cols = [], []
            for i, row in enumerate(self.nbr_lists):
                rows += [i] * len(row)
                cols += row
            A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.n_free, self.n_free))
            d = shortest_path(A, method="D", unweighted=True, directed=False)
            if np.isinf(d).any():
                raise ValueError(f"map {self.name} is not connected")
            self._dist = d.astype(np.int32)
        return self._dist

    def digest(self) -> str:
        h = hashlib.sha1(self.grid.tobytes())
        h.update(self.pickup_cells.tobytes()); h.update(self.delivery_cells.tobytes())
        return h.hexdigest()[:16]

    def to_dict(self) -> Dict:
        return {"name": self.name, "family": self.family, "grid": self.grid.tolist(),
                "pickup_cells": self.pickup_cells.tolist(), "delivery_cells": self.delivery_cells.tolist()}

    @staticmethod
    def from_dict(d: Dict) -> "GridMap":
        return GridMap(d["name"], d["family"], np.array(d["grid"], dtype=np.uint8),
                       np.array(d["pickup_cells"]), np.array(d["delivery_cells"]))


# ----------------------------------------------------------------------
def _largest_component(grid: np.ndarray) -> np.ndarray:
    """Turn every free cell outside the largest 4-connected component into an obstacle."""
    g = grid.copy()
    free = np.argwhere(g == 0)
    if len(free) == 0:
        return g
    idx = -np.ones(g.shape, dtype=np.int64)
    idx[free[:, 0], free[:, 1]] = np.arange(len(free))
    rows, cols = [], []
    for (dr, dc) in MOVES:
        r2, c2 = free[:, 0] + dr, free[:, 1] + dc
        ok = (r2 >= 0) & (r2 < g.shape[0]) & (c2 >= 0) & (c2 < g.shape[1])
        a = np.where(ok)[0]
        b = idx[r2[a], c2[a]]
        m = b >= 0
        rows += list(a[m]); cols += list(b[m])
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(free), len(free)))
    _, lab = connected_components(A, directed=False)
    keep = np.argmax(np.bincount(lab))
    drop = free[lab != keep]
    g[drop[:, 0], drop[:, 1]] = 1
    return g


def gen_open(H: int, W: int, density: float, rng: np.random.Generator, name: str) -> GridMap:
    g = (rng.random((H, W)) < density).astype(np.uint8)
    g = _largest_component(g)
    return GridMap(name, "open", g)


def gen_bottleneck(H: int, W: int, rng: np.random.Generator, name: str, n_doors: int = 2) -> GridMap:
    """Two rooms split by a vertical wall with ``n_doors`` single-cell doors."""
    g = np.zeros((H, W), dtype=np.uint8)
    wc = W // 2 + int(rng.integers(-1, 2))
    g[:, wc] = 1
    doors = rng.choice(np.arange(1, H - 1), size=min(n_doors, H - 2), replace=False)
    g[doors, wc] = 0
    # a few random obstacles inside rooms
    extra = (rng.random((H, W)) < 0.04).astype(np.uint8)
    extra[:, max(0, wc - 1):wc + 2] = 0
    g = np.maximum(g, extra)
    g = _largest_component(g)
    m = GridMap(name, "bottleneck", g)
    left = np.where(m.cell_rc[:, 1] < wc)[0]
    right = np.where(m.cell_rc[:, 1] > wc)[0]
    # tasks flow left->right and right->left: pickups in one room, deliveries in the other.
    m.pickup_cells = left
    m.delivery_cells = right
    return m


def gen_warehouse(H: int, W: int, rng: np.random.Generator, name: str) -> GridMap:
    """Shelf blocks (2 rows x L cols) separated by 1-cell aisles; stations on borders."""
    g = np.zeros((H, W), dtype=np.uint8)
    L = max(2, (W - 4) // 4)
    n_blocks = max(1, (W - 4 + 1) // (L + 1))
    total = n_blocks * (L + 1) - 1
    c0 = (W - total) // 2
    r = 1 + int(rng.integers(0, 2))
    while r + 2 <= H - 1:
        for b in range(n_blocks):
            c = c0 + b * (L + 1)
            g[r:r + 2, c:c + L] = 1
        r += 3
    g = _largest_component(g)
    m = GridMap(name, "warehouse", g)
    rc = m.cell_rc
    adj_shelf = np.zeros(m.n_free, dtype=bool)
    for (dr, dc) in MOVES:
        r2, c2 = rc[:, 0] + dr, rc[:, 1] + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        adj_shelf[ok] |= g[r2[ok], c2[ok]] == 1
    stations = np.where((rc[:, 1] == 0) | (rc[:, 1] == W - 1))[0]
    m.pickup_cells = np.where(adj_shelf & (rc[:, 1] > 0) & (rc[:, 1] < W - 1))[0]
    m.delivery_cells = stations
    return m


def load_movingai(fname: str, crop: Optional[Tuple[int, int, int, int]] = None,
                  zip_path: str = MOVINGAI_ZIP) -> GridMap:
    """Load a MovingAI .map ('.' and 'G' free; '@','O','T','S','W' blocked)."""
    with zipfile.ZipFile(zip_path) as z:
        lines = z.read(fname).decode().splitlines()
    i = lines.index("map")
    rows = lines[i + 1:]
    g = np.array([[0 if ch in ".G" else 1 for ch in row] for row in rows if row], dtype=np.uint8)
    name = fname.replace(".map", "")
    if crop is not None:
        r0, c0, h, w = crop
        g = g[r0:r0 + h, c0:c0 + w]
        name += f"_crop{r0}_{c0}_{h}x{w}"
    g = _largest_component(g)
    fam = "movingai"
    m = GridMap(name, fam, g)
    if name.startswith("warehouse"):
        rc = m.cell_rc
        adj = np.zeros(m.n_free, dtype=bool)
        for (dr, dc) in MOVES:
            r2, c2 = rc[:, 0] + dr, rc[:, 1] + dc
            ok = (r2 >= 0) & (r2 < g.shape[0]) & (c2 >= 0) & (c2 < g.shape[1])
            adj[ok] |= g[r2[ok], c2[ok]] == 1
        m.pickup_cells = np.where(adj)[0]
        border = np.where((rc[:, 1] <= 1) | (rc[:, 1] >= g.shape[1] - 2))[0]
        m.delivery_cells = border if len(border) else np.arange(m.n_free)
    return m


def make_map(family: str, size: int, seed: int, name: Optional[str] = None) -> GridMap:
    rng = np.random.default_rng(seed)
    name = name or f"{family}-{size}-{seed}"
    if family in ("open", "dynamic"):
        dens = float(rng.choice([0.0, 0.05, 0.1]))
        m = gen_open(size, size, dens, rng, name)
        m.family = family
        return m
    if family == "bottleneck":
        return gen_bottleneck(size, size, rng, name, n_doors=int(rng.integers(1, 3)))
    if family == "warehouse":
        return gen_warehouse(size, size, rng, name)
    raise ValueError(family)
