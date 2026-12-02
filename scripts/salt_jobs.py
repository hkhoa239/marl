#!/usr/bin/env python
"""Resumable launcher for official-SALT grid-world runs (Benchmark A).

Each job = one (stage, group, noise, p, seed) cell, run through
scripts/run_salt_official.py in its own process with OMP_NUM_THREADS=1.
A job is skipped if its DONE marker exists.  Example:

    python scripts/salt_jobs.py --stage validate --workers 2
    python scripts/salt_jobs.py --stage pilot_salt --workers 10
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, "envs", "main", "bin", "python")
RUNNER = os.path.join(ROOT, "scripts", "run_salt_official.py")
OUT = os.path.join(ROOT, "results", "raw", "salt")

NOISES = ["individual", "local", "global"]
PS = ["0", "0.1", "0.25"]

# Paper budget (Table 2): 320k episodes = 5000 batches x 64 episodes.
GROUPS = {
    # SALT-Q, full budget
    "saltq": ["--sep_method", "q", "--sep_episodes", "320000", "--no-mappo"],
    # SALT-PPO, full budget
    "saltppo": ["--sep_method", "ppo", "--sep_ppo_batches", "5000", "--sep_ppo_batch_eps", "64", "--no-mappo"],
    # MARL baselines, full budget (SALT-Q also re-trained cheaply? no: sep disabled via tiny q)
    "marl": ["--sep_method", "q", "--sep_episodes", "1", "--mappo_batches", "5000", "--mappo_batch_eps", "64",
             "--run_ippo", "--ippo_batches", "5000", "--ippo_batch_eps", "64",
             "--run_qmix", "--qmix_batches", "5000", "--qmix_batch_eps", "64",
             "--run_vdn", "--vdn_batches", "5000", "--vdn_batch_eps", "64"],
    # reduced budgets for validation
    "saltppo_r1000": ["--sep_method", "ppo", "--sep_ppo_batches", "1000", "--sep_ppo_batch_eps", "64", "--no-mappo"],
    "marl_r1000": ["--sep_method", "q", "--sep_episodes", "1", "--mappo_batches", "1000", "--mappo_batch_eps", "64",
                   "--run_ippo", "--ippo_batches", "1000", "--ippo_batch_eps", "64",
                   "--run_qmix", "--qmix_batches", "1000", "--qmix_batch_eps", "64",
                   "--run_vdn", "--vdn_batches", "1000", "--vdn_batch_eps", "64"],
}

STAGES = {
    "validate": [("saltq", "individual", "0.1", 0), ("saltppo_r1000", "individual", "0.1", 0),
                 ("marl_r1000", "individual", "0.1", 0)],
    # seed-major order so that a complete seed-0 sweep finishes first
    "pilot_salt": [(g, n, p, s) for s in (0, 1, 2) for g in ("saltq", "saltppo") for n in NOISES for p in PS],
    "pilot_marl": [("marl", n, p, 0) for n in NOISES for p in PS],
    # 20%-budget MARL baselines (validated against paper at p=0.1/individual)
    "pilot_marl_r1000": [("marl_r1000", n, p, 0) for n in NOISES for p in PS],
    "final_salt": [(g, n, p, s) for g in ("saltq", "saltppo") for n in NOISES for p in PS for s in (3, 4)],
}


def job_dir(stage: str, g: str, n: str, p: str, s: int) -> str:
    return os.path.join(OUT, stage, f"{g}__{n}__p{p}__s{s}")


def run_job(stage: str, job) -> str:
    g, n, p, s = job
    d = job_dir(stage, g, n, p, s)
    if os.path.exists(os.path.join(d, "DONE")):
        return f"skip {d}"
    # atomic claim: creating the job directory claims the job; an existing directory means the job
    # was started by another launcher (possibly still running) -> skip
    try:
        os.makedirs(d, exist_ok=False)
    except FileExistsError:
        return f"skip-started {d}"
    cmd = [PY, RUNNER, "--noise_mode", n, "--p", p, "--seed", str(s), "--eval_seeds", "50",
           "--device", "cpu", "--outdir", d] + GROUPS[g]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    t0 = time.time()
    with open(os.path.join(d, "run.log"), "w") as f:
        f.write(" ".join(cmd) + "\n"); f.flush()
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    dt = time.time() - t0
    if rc == 0:
        with open(os.path.join(d, "DONE"), "w") as f:
            f.write(f"{dt:.1f}\n")
    return f"rc={rc} {dt/60:.1f}min {d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    jobs = STAGES[a.stage]
    print(f"[salt_jobs] stage={a.stage} jobs={len(jobs)} workers={a.workers}", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda j: run_job(a.stage, j), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
