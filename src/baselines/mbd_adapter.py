"""Adapter: official discrete-mbd solvers (external/discrete-mbd/solver) on assignment problems.

The official solvers are ``jax.jit``-ed with ``cost_fn`` as a *static* argument,
so a new closure per instance would trigger a re-compilation each call.  We call
the *unjitted* official function (``solver.__wrapped__``) inside our own
``jax.jit`` where the problem data (C, P, F, w) are traced arguments; the solver
code itself is untouched.  Problems are padded to (n_max, m_max):

  * padded agents can only be idle (cost 0), padded tasks are unusable (BIG cost);
  * value m_max (direct) / no assignment (priority) means idle.

Encodings (see src/planning/coupled_cost.py):
  direct   N = n_max vars, K = m_max+1, duplicates penalised (DUP_PENALTY)
  priority N = n_max*m_max vars, K = m_max levels, greedy feasible decoding
           (paper's priority encoding adapted to single-task agents; pairs with
           BIG cost are never decoded).
Returned assignment = best-cost iterate over the solver history (no extra
objective evaluations).  Budget = Nsample * Ndiffuse objective evaluations.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MBD = os.path.join(ROOT, "external", "discrete-mbd")
if _MBD not in sys.path:
    sys.path.insert(0, _MBD)

BIG = 1e4
DUP_PENALTY = 1e4


@dataclass(unsafe_hash=True)
class SolverArgs:
    N: int
    K: int
    Ndiffuse: int = 100
    Nsample: int = 2048
    temp_sample: float = 1e-5
    sample_ratio: float = 0.75
    elite_frac: float = 0.01
    T0: float = 1.0
    alpha: float = 0.95
    destroy_k_ratio: float = 0.1


def _official(name):
    from solver.cem import cem
    from solver.lns import lns
    from solver.sa import sa
    from solver.smc import smc
    from solver.discrete_mbd import discrete_mbd
    from solver.rounded_mbd import rounded_mbd
    f = {"MBD": discrete_mbd, "CEM": cem, "SA": sa, "SMC": smc, "LNS": lns, "Rounded-MBD": rounded_mbd}[name]
    return f.__wrapped__


def pad_problem(prob, n_max: int, m_max: int):
    n, m = prob.n, prob.m
    C = np.full((n_max, m_max + 1), BIG, dtype=np.float32)
    C[:n, :m] = prob.C[:, :m]
    C[:n, m_max] = prob.C[:, m]
    C[n:, m_max] = 0.0
    P = np.zeros((n_max, m_max + 1, n_max, m_max + 1), dtype=np.float32)
    P[:n, :m, :n, :m] = prob.P[:, :m, :, :m]
    P[:n, m_max, :n, :m] = prob.P[:, m, :, :m]
    P[:n, :m, :n, m_max] = prob.P[:, :m, :, m]
    P[:n, m_max, :n, m_max] = prob.P[:, m, :, m]
    F = np.zeros((n_max, m_max + 1), dtype=np.float32)
    F[:n, :m] = prob.F[:, :m]
    F[:n, m_max] = prob.F[:, m]
    return C, P, F


@lru_cache(maxsize=64)
def padded_solver(solver: str, n_max: int, m_max: int, Nsample: int, Ndiffuse: int,
                  encoding: str = "direct", return_cost: bool = False):
    import jax
    import jax.numpy as jnp

    K_dir = m_max + 1
    ar = jnp.arange(n_max)
    fn = _official(solver)

    def j_of_y(y, C, P, F, w):
        add = C[ar, y].sum()
        Pi = P[ar, y]
        pair = Pi[ar[:, None], ar[None, :], y[None, :]].sum() / 2.0
        return add + w * (pair + F[ar, y].sum())

    if encoding == "direct":
        args = SolverArgs(N=n_max, K=K_dir, Ndiffuse=Ndiffuse, Nsample=Nsample)

        def decode(x, C):
            return jnp.argmax(x, axis=-1)

        def make_cost(C, P, F, w):
            def cost_fn(x):
                y = jnp.argmax(x, axis=-1)
                cnt = jax.nn.one_hot(y, K_dir)[:, :m_max].sum(0)
                return j_of_y(y, C, P, F, w) + DUP_PENALTY * jnp.maximum(cnt - 1.0, 0.0).sum()
            return cost_fn
    elif encoding == "priority":
        args = SolverArgs(N=n_max * m_max, K=m_max, Ndiffuse=Ndiffuse, Nsample=Nsample)

        def decode(x, C):
            lv = jnp.argmax(x, axis=-1)
            valid = (C[:, :m_max] < BIG / 2).reshape(-1)
            key = jnp.where(valid, lv, m_max + 1) * (n_max * m_max) + jnp.arange(n_max * m_max)
            order = jnp.argsort(key)

            def body(carry, idx):
                au, tu, y = carry
                i, j = idx // m_max, idx % m_max
                ok = (~au[i]) & (~tu[j]) & valid[idx]
                au = au.at[i].set(au[i] | ok)
                tu = tu.at[j].set(tu[j] | ok)
                y = y.at[i].set(jnp.where(ok, j, y[i]))
                return (au, tu, y), None

            init = (jnp.zeros(n_max, bool), jnp.zeros(m_max, bool), jnp.full(n_max, m_max, dtype=jnp.int32))
            (_, _, y), _ = jax.lax.scan(body, init, order)
            return y

        def make_cost(C, P, F, w):
            def cost_fn(x):
                return j_of_y(decode(x, C), C, P, F, w)
            return cost_fn
    else:
        raise ValueError(encoding)

    @jax.jit
    def run(C, P, F, w, seed):
        cost_fn = make_cost(C, P, F, w)
        hist = fn(args, cost_fn, seed)
        costs = jax.vmap(cost_fn)(hist)
        k = jnp.argmin(costs)
        return decode(hist[k], C), costs[k]

    def call(C, P, F, w, seed):
        y, c = run(jnp.asarray(C), jnp.asarray(P), jnp.asarray(F), jnp.float32(w), int(seed) % (2 ** 31 - 1))
        return (np.asarray(y), float(c)) if return_cost else np.asarray(y)

    return call
