"""Shared low-level controller for Benchmark B: PIBT (Okumura et al., AIJ 2022).

Priority Inheritance with Backtracking is a *reservation-based* one-step
planner: agents, in priority order, reserve their next cell among
{stay} U neighbours sorted by exact shortest-path distance to their goal (an
admissible-and-exact A* heuristic precomputed by BFS); an agent that wants a
cell occupied by an undecided lower-priority agent passes its priority down
("inheritance") and that agent must move away first, backtracking on failure.
The resulting joint move is free of vertex and edge(swap) conflicts.

The same controller is used by every assignment-only method so that
comparisons isolate the assignment decision.
"""
from __future__ import annotations

import sys
from typing import Dict, List, Sequence, Set

import numpy as np

sys.setrecursionlimit(10000)


def pibt_step(
    pos: Sequence[int],
    goals: Sequence[int],
    prio: Sequence[float],
    dist: np.ndarray,
    nbr_lists: List[List[int]],
    frozen: Sequence[bool],
    blocked: Set[int],
    tiebreak: np.ndarray,
) -> List[int]:
    """Return collision-free next cells for all agents.

    pos, goals : current / goal free-cell index per agent
    prio       : higher = planned earlier
    frozen     : agents that must stay (disabled, servicing)
    blocked    : cells that may not be entered this step (dynamic obstacles)
    tiebreak   : per-cell random keys for breaking distance ties
    """
    n = len(pos)
    occ_now: Dict[int, int] = {int(pos[i]): i for i in range(n)}
    nxt = [-1] * n
    occ_next: Dict[int, int] = {}
    for i in range(n):
        if frozen[i]:
            nxt[i] = int(pos[i])
            occ_next[int(pos[i])] = i

    def func(i: int, parent: int) -> bool:
        v = int(pos[i])
        g = int(goals[i])
        cands = [v] + nbr_lists[v]
        drow = dist[g]
        cands.sort(key=lambda c: (drow[c], tiebreak[c]))
        pv = int(pos[parent]) if parent >= 0 else -1
        for c in cands:
            if c in occ_next or c in blocked or c == pv:
                continue
            occ_next[c] = i
            nxt[i] = c
            k = occ_now.get(c, -1)
            if k >= 0 and k != i and nxt[k] == -1:
                if not func(k, i):
                    continue  # k stays on c (it overwrote occ_next[c]); try next cell
            return True
        nxt[i] = v
        occ_next[v] = i
        return False

    for i in sorted(range(n), key=lambda a: -prio[a]):
        if nxt[i] == -1:
            func(i, -1)
    return nxt


def check_moves(pos: Sequence[int], nxt: Sequence[int], nbr_lists: List[List[int]]) -> List[str]:
    """Return a list of violated invariants (empty = valid joint move)."""
    errs = []
    n = len(pos)
    if len(set(nxt)) != n:
        errs.append("vertex conflict")
    for i in range(n):
        if nxt[i] != pos[i] and nxt[i] not in nbr_lists[pos[i]]:
            errs.append(f"agent {i} non-adjacent move {pos[i]}->{nxt[i]}")
    where = {int(p): i for i, p in enumerate(pos)}
    for i in range(n):
        j = where.get(int(nxt[i]), -1)
        if j >= 0 and j != i and nxt[j] == pos[i]:
            errs.append(f"swap conflict {i}<->{j}")
    return errs
