#!/usr/bin/env python
"""Launch EPyMARL (official trainer) runs on Benchmark B (MAPD) and Benchmark C (TA-RWARE).

    python scripts/epymarl_jobs.py --stage mapd_pilot --workers 4
Logs: results/raw/epymarl/logs/<stage>/<alg>__s<seed>.log ; models under results/raw/epymarl/models.
Algorithm hyper-parameters = EPyMARL defaults (src/config/algs/*.yaml) except the
overrides listed below (buffer sizes reduced to fit memory; parallel runners).
"""
import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, "envs", "epymarl", "bin", "python")

COMMON = ["use_cuda=False", "save_model=True", "test_nepisode=20"]
# EPyMARL only saves when save_model_interval has elapsed, so the final checkpoint is within one interval of t_max
SAVE = {"mapd": ["save_model_interval=100000"], "tarware": ["save_model_interval=200000"]}
ALG_OVR = {
    "mappo": [],
    "ippo": [],
    "qmix": ["runner=parallel", "batch_size_run=10", "buffer_size=1000"],
    "vdn": ["runner=parallel", "batch_size_run=10", "buffer_size=1000"],
}
ENVS = {
    "mapd": ["env=mapd", "env_args.scenario_split=train", "env_args.time_limit=200", "env_args.max_tasks=8",
             "test_interval=100000", "log_interval=50000", "runner_log_interval=50000",
             "learner_log_interval=50000"],
    "tarware": ["env=tarware", "env_args.key=tarware-tiny-3agvs-2pickers-partialobs-v1", "env_args.time_limit=500",
                "test_interval=200000", "log_interval=100000", "runner_log_interval=100000",
                "learner_log_interval=100000"],
}
STAGES = {
    "mapd_pilot": [("mapd", a, s, 1_000_000) for s in (0,) for a in ("mappo", "ippo", "qmix", "vdn")],
    "mapd_seeds": [("mapd", a, s, 1_000_000) for s in (1, 2) for a in ("mappo", "ippo", "qmix", "vdn")],
    "mapd_all": [("mapd", a, s, 1_000_000) for s in (0, 1, 2) for a in ("mappo", "ippo", "qmix", "vdn")],
    "tarware_pilot": [("tarware", a, s, 2_000_000) for s in (0,) for a in ("mappo", "ippo", "qmix", "vdn")],
    "tarware_seeds": [("tarware", a, s, 2_000_000) for s in (1, 2) for a in ("mappo", "ippo", "qmix", "vdn")],
}


def run(stage, job):
    env, alg, seed, tmax = job
    logd = os.path.join(ROOT, "results", "raw", "epymarl", "logs", stage)
    os.makedirs(logd, exist_ok=True)
    log = os.path.join(logd, f"{env}__{alg}__s{seed}.log")
    done = log + ".DONE"
    if os.path.exists(done):
        return f"skip {log}"
    cmd = [PY, os.path.join(ROOT, "scripts", "run_epymarl.py"), f"--config={alg}", "--env-config=gymma", "with",
           *ENVS[env], *COMMON, *SAVE[env], *ALG_OVR[alg], f"t_max={tmax}", f"seed={seed}", f"label={stage}"]
    envv = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    t0 = time.time()
    with open(log, "w") as f:
        f.write(" ".join(cmd) + "\n"); f.flush()
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=envv, cwd=ROOT)
    if rc == 0:
        open(done, "w").write(f"{time.time()-t0:.0f}\n")
    return f"rc={rc} {(time.time()-t0)/60:.1f}min {log}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    with ThreadPoolExecutor(a.workers) as ex:
        for msg in ex.map(lambda j: run(a.stage, j), STAGES[a.stage]):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
