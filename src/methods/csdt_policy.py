"""CSDT as an assignment policy for the MAPD simulator (decision set = Hungarian's: all available agents,
all open tasks; reassignment allowed).  Background occupancy = carrying agents on their shortest path
to the delivery cell (then parked) and disabled agents (stationary)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from src.environments.mapd import AssignmentView, Scenario
from src.methods.csdt import CSDTConfig, Problem, solve_assign
from src.planning.paths import PathCache


def problem_from_view(v: AssignmentView, pc: PathCache, p_model: float = 0.0) -> Optional[Problem]:
    """p_model: the planner's own noise parameter.  The scenario's true noise level and type are never read
    (new_method_requirements.md, R10)."""
    av = np.where(v.agent_available)[0]
    ot = v.open_tasks
    if len(av) == 0 or len(ot) == 0:
        return None
    bg = []
    for a in np.where(~v.agent_available)[0]:
        if v.agent_carrying[a] >= 0:
            bg.append(np.asarray(pc.get(int(v.agent_pos[a]), int(v.task_delivery[v.agent_carrying[a]]))))
        else:
            bg.append(np.asarray([int(v.agent_pos[a])]))
    return Problem(v.map, float(v.t), v.agent_pos[av].copy(), v.task_pickup[ot].copy(),
                   v.task_delivery[ot].copy(), v.task_deadline[ot].astype(float), p=float(p_model),
                   noise_type="model", bg_paths=bg)


def proposal_from_y(v: AssignmentView, y: np.ndarray) -> Dict[int, int]:
    av = np.where(v.agent_available)[0]
    ot = v.open_tasks
    m = len(ot)
    return {int(a): (int(ot[j]) if j < m else -1) for a, j in zip(av, y)}


def csdt_proposals(views: Sequence[AssignmentView], scs: Sequence[Scenario], cfg: CSDTConfig,
                   pcs: Dict) -> List[Dict[int, int]]:
    """Batched: one GPU solve for many decision views (fluid CSDT; noise-free, p_model = 0)."""
    out: List[Optional[Dict[int, int]]] = [None] * len(views)
    probs, idx = [], []
    for i, (v, sc) in enumerate(zip(views, scs)):
        pc = pcs.setdefault(v.map.name, PathCache(v.map))
        pr = problem_from_view(v, pc, 0.0)
        if pr is None:
            av = np.where(v.agent_available)[0]
            out[i] = {int(a): -1 for a in av}
        else:
            probs.append(pr); idx.append(i)
    if probs:
        res = solve_assign(probs, cfg, pcs)
        for i, r in zip(idx, res):
            out[i] = proposal_from_y(views[i], r["y"])
    return out


class CSDTPolicy:
    """Single-env policy (one GPU solve per decision; for batched episodes use csdt_proposals)."""
    name = "csdt"

    def __init__(self, cfg: CSDTConfig):
        self.cfg = cfg
        self.pcs: Dict = {}

    def reset(self, sc: Scenario):
        self.sc = sc

    def __call__(self, v: AssignmentView) -> Dict[int, int]:
        return csdt_proposals([v], [self.sc], self.cfg, self.pcs)[0]


# ----------------------------------------------------------------------------- CSDT-SP (simulator-blind)
def csdt_fair_proposals(views, scs, pcs: Dict, fc: Dict, beta_zero: bool = False):
    """Simulator-blind CSDT-SP: one fixed (p_hat, kernel, beta, w_late) for every episode, fitted on validation
    data pooled over all noise conditions (results/raw/csdt_fair/mapd_config.json).  The scenario objects are
    only passed through for the path cache; their noise fields are never read."""
    from src.methods.csdt_sp import SPConfig, _pair_tensors, decide
    out = [None] * len(views)
    probs, idx = [], []
    for i, v in enumerate(views):
        pc = pcs.setdefault(v.map.name, PathCache(v.map))
        pr = problem_from_view(v, pc, p_model=fc["p_hat"])
        if pr is None:
            out[i] = {int(a): -1 for a in np.where(v.agent_available)[0]}
        else:
            probs.append(pr); idx.append(i)
    if probs:
        bv, bs = (0.0, 0.0) if beta_zero else (fc["beta_v"], fc["beta_s"])
        cfg = SPConfig(kernel=fc["kernel"], w_late=float(fc.get("w_late") or 0.0))
        pts = _pair_tensors(probs, cfg, interactions=(bv > 0 or bs > 0))
        for i, pt in zip(idx, pts):
            y, _ = decide(pt, bv, bs)
            out[i] = proposal_from_y(views[i], y)
    return out


def make_decider(spec: Dict, root: str):
    """spec: {"kind": "sp_fair", ...} (simulator-blind CSDT-SP, results/raw/csdt_fair/mapd_config.json) or
    CSDTConfig kwargs (noise-free fluid CSDT).  Returns f(views, scs, pcs) -> proposals."""
    import json
    import os
    spec = dict(spec)
    if spec.get("kind") == "sp_fair":
        # {"kind": "sp_fair", "config": path | dict, "beta_zero": bool, overrides...}
        c = spec.get("config", os.path.join(root, "results", "raw", "csdt_fair", "mapd_config.json"))
        fc = dict(json.load(open(c)) if isinstance(c, str) else c)
        fc.update({k: spec[k] for k in ("w_late", "p_hat", "beta_v", "beta_s", "kernel") if k in spec})
        bz = bool(spec.get("beta_zero", False))
        return lambda vs, ss, pcs: csdt_fair_proposals(vs, ss, pcs, fc, beta_zero=bz)
    spec.pop("kind", None)
    cfg = CSDTConfig(**spec)
    return lambda vs, ss, pcs: csdt_proposals(vs, ss, cfg, pcs)
