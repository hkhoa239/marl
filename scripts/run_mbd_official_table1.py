#!/usr/bin/env python
"""Reduced reproduction of Discrete MBD Table I with the official run.run().

Paper: 50 instances x 5 solver seeds, M=100, 2048 samples, GPU.
Here : --trials instances x 1 solver seed (seed = instance index, as in the
official run.py), same M / samples / hyper-parameters, CPU or GPU.
SA and LNS (present in the official code, absent from the paper's Table I)
are included.
"""
import argparse
import io
import json
import os
import sys
import contextlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "external", "discrete-mbd"))
import run as mbd_run  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--problems", default="UIQP,UPO")
ap.add_argument("--Ns", default="10,50")
ap.add_argument("--Ks", default="10,50")
ap.add_argument("--trials", type=int, default=10)
ap.add_argument("--out", default=os.path.join(ROOT, "results", "raw", "discrete_mbd", "table1_repro.json"))
a = ap.parse_args()

out = {}
if os.path.exists(a.out):
    out = json.load(open(a.out))
for prob in a.problems.split(","):
    for N in map(int, a.Ns.split(",")):
        for K in map(int, a.Ks.split(",")):
            key = f"{prob}_N{N}_K{K}"
            if key in out:
                continue
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = mbd_run.run(prob, N, K, tuple(mbd_run.SOLVERS), a.trials)
            print(buf.getvalue(), flush=True)
            out[key] = {m: [[None if c is None else float(c), float(t)] for c, t in v] for m, v in res.items()}
            json.dump(out, open(a.out, "w"), indent=1)
