# Experimental foundation: stochastic multi-agent task allocation (OT / MARL / diffusion baselines)

This repository sets up and evaluates **existing** methods for dynamic multi-agent task allocation
under stochastic execution, congestion, dynamic arrivals, deadlines and disruptions. It contains no
new method. Reports:

| Report | Content |
|---|---|
| `reports/literature_review.md` | verified metadata, assumptions and protocols of all reference papers |
| `reports/environment_report.md` | installation, versions, commit hashes, every deviation and fix, simulator spec |
| `reports/reproduction_report.md` | SALT, LifelongTA, Discrete MBD, TA-RWARE, EPyMARL vs. the papers |
| `reports/benchmark_report.md` | Benchmark B/C results: Experiments 2–6, OOD, efficiency, failure cases |
| `reports/research_gap_report.md` | evidence-based answers to the six research-gap questions |

## Layout

```
external/        official repos, untouched (SALT, epymarl, task-assignment-robotic-warehouse, LifelongTA,
                 discrete-mbd, OptiFlow, QDFM)
papers/          8 PDFs (arXiv)
configs/         experiments.yaml (every command), salt_paper_reference.json, frozen requirements
src/environments maps.py, mapd.py (Benchmark B simulator), mapd_marl.py (EPyMARL interface)
src/planning     pibt.py (shared controller), paths.py, coupled_cost.py (J_add / J_cpl, exact solvers, encodings)
src/baselines    assignment.py (classical / congestion-aware / TP / search / SBO / exact policies),
                 mbd_adapter.py (official discrete-mbd solvers on assignment problems),
                 learned_cost.py (SALT-style learned cost-to-go), marl_policy.py (EPyMARL agents in our harness),
                 salt_adapter/ (compat shim for the official SALT code; coupled-dynamics evaluation),
                 epymarl_adapter/ (TA-RWARE and MAPD MultiAgentEnv wrappers)
src/data         scenarios.py (splits, sweep), trajectories.py (offline SMDP datasets)
src/evaluation   aggregate.py (tables)
scripts/         install.sh, run_* / *_jobs.py launchers, analyze_* / aggregate_* / plot_* analysis
datasets/        scenarios/*.jsonl, maps/, trajectories/   (see datasets/README.md)
tests/           92 integrity tests (pytest)
checkpoints/     learned cost tables, coupled-trained SALT-Q
results/raw      all logs / per-episode JSONL / official outputs;  results/tables, results/plots
build/, third_party/, third_party_src/, envs/   compiled LifelongTA + LEMON, Python environments
```

## Quick start

```bash
bash scripts/install.sh                     # repos, envs, LEMON + LifelongTA build, datasets, tests
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
envs/main/bin/python -m pytest -q tests/    # simulator / solver / dataset integrity
# Benchmark A (official SALT, through the compatibility shim)
envs/main/bin/python scripts/run_salt_official.py --noise_mode individual --p 0.1 --sep_method q,ppo \
    --sep_episodes 2000 --sep_ppo_batches 5 --mappo_batches 5 --eval_seeds 2 --outdir results/raw/salt/smoke
# Benchmark B (one policy, 20 ID-test scenarios)
envs/main/bin/python scripts/run_mapd_eval.py --exp demo --split id_test --limit 20 --policies hungarian,tpts
# Benchmark C (official TA-RWARE heuristic)
envs/main/bin/python scripts/run_tarware_heuristic.py --episodes 10
```

All experiment commands are listed in `configs/experiments.yaml`.

## Provenance labels

* **official**: unmodified upstream code (SALT runs through `src/baselines/salt_adapter/compat.py`, which
  only makes config dataclasses tolerant and adds one missing method; see the environment report).
  Covers SALT-Q/PPO and SALT-repo MARL baselines, the LifelongTA binary, the discrete-mbd solvers
  (MBD/CEM/SA/SMC/LNS), the TA-RWARE heuristic, and the EPyMARL trainers.
* **adaptation**: an official algorithm applied to a new problem through our interface: discrete-mbd
  solvers on assignment objectives (`mbd_adapter.py`), EPyMARL on MAPD/TA-RWARE, SALT under coupled
  dynamics, SALT-style learned cost-to-go for MAPD, LifelongTA-style min-cost flow in Python/OR-Tools.
* **independent implementation**: random, greedy, Hungarian, Sinkhorn, congestion-aware Hungarian,
  local swap, domain-specific SA, CP-SAT/enumeration exact references, TP/TPTS assignment rules, PIBT,
  and the Benchmark-B simulator.

## Caveats

The host was shared with other heavy jobs. All networks were trained on CPU, and latency numbers
carry contention noise (see the environment report). Several learned baselines use reduced budgets
and fewer seeds than their papers; every such deviation is stated where its numbers are reported.
