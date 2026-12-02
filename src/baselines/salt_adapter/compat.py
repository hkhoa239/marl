"""Compatibility shim for the official SALT grid-world code (external/SALT/gridworld).

The public snapshot (commit 09a4bd45) is internally inconsistent: the driver
``scripts/run_comparison.py`` passes ``device=`` (and, for some baselines,
``early_stop_reach_window_batches=``) to config dataclasses whose definitions
do not declare those fields, so the official script crashes before training.

This module makes those dataclasses *tolerant*: unknown keyword arguments are
stored as plain attributes instead of raising ``TypeError``.  No dynamics,
rewards, learners or evaluation code are modified.  Every dropped/attached
keyword is recorded in ``PATCH_LOG`` so runs can report what was shimmed.

Consequences (documented in reports/reproduction_report.md):
  * baselines whose trainers never read ``cfg.device`` run on CPU (the default
    in their code) regardless of ``--device``;
  * ``early_stop_reach_window_batches`` is ignored by MAPPO/MFQ trainers; this
    is a no-op for the paper protocol, which disables early stopping.
"""
from __future__ import annotations

import dataclasses
import functools
import importlib
from typing import Dict, List

PATCH_LOG: Dict[str, List[str]] = {}

_TARGETS = {
    "salt.mappo": ["MAPPOConfig"],
    "salt.ippo": ["IPPOConfig"],
    "salt.happo": ["HAPPOConfig"],
    "salt.qmix": ["QMIXConfig"],
    "salt.vdn": ["VDNConfig"],
    "salt.mfq": ["MFQConfig"],
    "salt.mfq_local": ["MFQLocalConfig"],
    "salt.salt_dqn": ["SepDeepDQNConfig"],
    "salt.salt_ppo": ["SepPPOConfig"],
    "salt.q_learning": ["QConfig"],
}


def _make_tolerant(cls) -> None:
    if getattr(cls, "_salt_compat_patched", False):
        return
    names = {f.name for f in dataclasses.fields(cls)}
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        extra = {k: kwargs.pop(k) for k in list(kwargs) if k not in names}
        orig_init(self, *args, **kwargs)
        for k, v in extra.items():
            object.__setattr__(self, k, v)
            PATCH_LOG.setdefault(cls.__name__, [])
            if k not in PATCH_LOG[cls.__name__]:
                PATCH_LOG[cls.__name__].append(k)

    cls.__init__ = __init__
    cls._salt_compat_patched = True


def _assign_goals_by_q(self, pos, targets):
    """Missing in the public snapshot but called by run_comparison._sep_assign.

    Reconstructed from (i) the README ("min_a Q(s, z, a) for tabular SALT-Q"),
    (ii) the identical assignment step inside ``train_goal_q_multiagent``, and
    (iii) the padding/fallback convention of ``salt_dqn._assign_goals_by_qmax``.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    n, m = len(pos), len(targets)
    size = max(n, m)
    C = np.full((size, size), 1e6, dtype=np.float64)
    if n and m:
        pr = np.array([p[0] for p in pos]); pc = np.array([p[1] for p in pos])
        tr = np.array([z[0] for z in targets]); tc = np.array([z[1] for z in targets])
        C[:n, :m] = np.min(self.Q[pr[:, None], pc[:, None], tr[None, :], tc[None, :], :], axis=-1)
    row_ind, col_ind = linear_sum_assignment(C)
    r2c = {int(r): int(c) for r, c in zip(row_ind, col_ind)}
    out = []
    for i in range(n):
        j = r2c.get(i, -1)
        if 0 <= j < m:
            out.append(targets[j])
        else:
            d = [abs(pos[i][0] - z[0]) + abs(pos[i][1] - z[1]) for z in targets]
            out.append(targets[int(np.argmin(d))])
    return out


def apply() -> Dict[str, List[str]]:
    for mod_name, classes in _TARGETS.items():
        mod = importlib.import_module(mod_name)
        for c in classes:
            _make_tolerant(getattr(mod, c))
    qmod = importlib.import_module("salt.q_learning")
    if not hasattr(qmod.GoalConditionedTabularQ, "assign_goals_by_q"):
        qmod.GoalConditionedTabularQ.assign_goals_by_q = _assign_goals_by_q
        PATCH_LOG["GoalConditionedTabularQ"] = ["+assign_goals_by_q (reconstructed)"]
    return PATCH_LOG
