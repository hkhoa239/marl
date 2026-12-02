#!/usr/bin/env python
"""Reproduce LifelongTA (Zhang et al. 2025) Table 1 'With 1s Timeout' columns on
Warehouse Small with the official C++ binary (build/lifelongta/lifelong).

Method -> official CLI flags (src/driver.cpp, src/TaskScheduler.cpp):
  Greedy            -m 5
  Flow-UnitCost     -m 1 -u 0
  Flow-Traffic      -m 1 -u 1
  Flow-AvgWaiting   -m 2
  Matching+Dijkstra -m 3     (Linear assignment baseline, Exp. 1)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "lifelongta", "lifelong")
INST = os.path.join(ROOT, "external", "LifelongTA", "instances")
OUT = os.path.join(ROOT, "results", "raw", "lifelongta")

METHODS = {
    "greedy": ["-m", "5"],
    "flow_unit": ["-m", "1", "-u", "0"],
    "flow_traffic": ["-m", "1", "-u", "1"],
    "flow_avgwait": ["-m", "2"],
    "matching_dijkstra": ["-m", "3"],
}


def run(job):
    domain, n, method, steps, tlim, tag = job
    inp = os.path.join(INST, domain, f"{domain}_{n}.json")
    d = os.path.join(OUT, tag)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"{domain}_{n}_{method}.json")
    if os.path.exists(out):
        return f"skip {out}"
    cmd = [BIN, "-i", inp, "-o", out, "-s", str(steps), "-t", str(tlim), "-c", "3",
           "-l", out.replace(".json", ".log")] + METHODS[method]
    t0 = time.time()
    rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dt = time.time() - t0
    if rc != 0:
        return f"FAIL rc={rc} {out}"
    r = json.load(open(out))
    return f"{domain} n={n} {method}: finished={r.get('numTaskFinished')} timeouts={r.get('numEntryTimeouts')} wall={dt:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="warehouseSmall")
    ap.add_argument("--teams", default="200,400,600")
    ap.add_argument("--methods", default="greedy,flow_unit,flow_traffic,flow_avgwait")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--tlim", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="repro_1s")
    a = ap.parse_args()
    jobs = [(a.domain, int(n), m, a.steps, a.tlim, a.tag)
            for n, m in itertools.product(a.teams.split(","), a.methods.split(","))]
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(run, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
