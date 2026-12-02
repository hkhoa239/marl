# Environment report

Date: 2026-12-01. Host: Ubuntu 22.04 (kernel 6.8), 32 CPU cores, 125 GB RAM, 1× NVIDIA RTX 6000 Ada
(48 GB, driver 580.196.07, CUDA 13.0). **The machine was shared**: other IsaacLab / Isaac Sim training
jobs kept the GPU at 70–99% utilisation and the CPU load average at 18–100 throughout.

**Device placement, measured on this shared GPU:**

| Workload | CPU | GPU | Decision |
|---|---|---|---|
| official discrete-mbd solvers on J_cpl (n=16, 102k evals): MBD-direct / MBD-priority / CEM / SMC | 3.77 / 89.6 / 4.05 / 0.46 s per solve (1 thread) | 0.010 / 0.33 / 0.014 / 0.019 s | **GPU** (Exp. 2 SBO stage, Exp. 3 in-loop SBO policies), via `envs/mbd` (CUDA JAX) with `XLA_PYTHON_CLIENT_PREALLOCATE=false` (≈600 MiB per process) |
| official SALT-PPO, 20 batches × 64 episodes | 22.3 s | 22.5 s | CPU (simulation-bound; identical results on both devices) |
| EPyMARL MAPPO on MAPD, 15k decision steps | 71 s | 131 s | CPU (GPU queueing behind other jobs + per-step transfers) |

All neural networks (≤115k parameters) were therefore trained on CPU. Wall-clock and latency
numbers carry contention noise. The efficiency experiment reports medians, compares latencies
only between methods measured in the same process, and labels CPU vs. GPU timings explicitly.
The Exp. 2 SBO stage was first run on CPU; partial CPU timings for n ∈ {4, 8} are kept in
`results/raw/exp2/sbo_cpu_partial.jsonl`, and the stage was re-run completely on GPU.

One-command installation: `scripts/install.sh`. Frozen package lists:
`configs/requirements_{main,epymarl,mbd}_freeze.txt`.

## 1. Repositories (all preserved unmodified under `external/`; `git status` clean)

| Repo | Commit | Last commit date | Status |
|---|---|---|---|
| lucia-pezzetti/SALT | 09a4bd45cc7a5638d5fac17c986e53df5b500e3a | 2026-11-04 | runs **only through a compatibility shim** (see §3.1) |
| uoe-agents/task-assignment-robotic-warehouse | 6109c33f7228cace1e463c81f0568b754ff5f198 | 2024-08-28 | installed (editable), heuristic runs |
| uoe-agents/epymarl | cbc38c09588064eab978501d0f12c2cf58fa7fc2 | 2024-09-24 | runs via our launcher (custom env registration) |
| YueZhang-studyuse/LifelongTA | 5d6a5202f2f3e2d62242be9284d7d30dcf304b42 | 2025-08-13 | compiled (out-of-source) and run |
| joonlee16/discrete-mbd | 04898e78052afda49e739ee2c75a845575b55a86 | 2026-11-11 | official locked env; examples run |
| Yonsei-DILLab/OptiFlow | d54ad7364646bed9405bf0b7fe313eea9587f3bf | 2026-10-13 | cloned (reference only) |
| FairozNowerKhan/QDFM | 35ebe68ce71ce01cc7dda270696fde9e6f326f0f | 2026-11-07 | cloned (reference only) |
| raulsteleac/pyastar2d_TARWARE (TA-RWARE dep.) | ff9257df2166e659f6c0a51bfc09b119db58d3d8 | — | `third_party_src/` |
| LEMON 1.3.1 (LifelongTA dep.) | sha256 71b7c725… | 2014 | built into `third_party/lemon` |
| MovingAI MAPF maps | mapf-map.zip sha256 9da2e4c5… | — | `datasets/maps/movingai/` |

The Discrete Flow Matching paper (2407.15595) lists no official repository, and Token Passing
(1705.10868) has none. TP/TPTS are therefore independent re-implementations of their *assignment
rules* (§4).

## 2. Python environments

| Env | Python | Key packages | Used for |
|---|---|---|---|
| `envs/main` | 3.12.15 | torch 2.5.1+cu124, jax/jaxlib 0.11.0, numpy 2.5.5, scipy 1.18.1, ortools 9.15, gymnasium 1.4.0, networkx 3.2.1, tarware 1.1.0 | our code, SALT, TA-RWARE heuristic, JAX solvers |
| `envs/epymarl` | 3.10.12 | torch 2.5.1+cu124, sacred 0.8.7, PyYAML 5.3.1, numpy 2.2.6, smaclite, tarware | EPyMARL training |
| `envs/mbd` | 3.12.15 | official `uv.lock` (jax 0.11.0 + cuda12 plugin, numpy 2.5.1) | official Discrete MBD examples |
| `envs/buildtools` | 3.12 | cmake 3.27.9 | building LEMON |

## 3. Installation problems encountered and how each was resolved

### 3.1 SALT (official grid world) — the public snapshot does not run as-is
1. `scripts/run_comparison.py` passes `device=` to `MAPPOConfig`, `IPPOConfig`, `HAPPOConfig`,
   `QMIXConfig`, `VDNConfig`, `MFQConfig`, `MFQLocalConfig` and `SepDeepDQNConfig`, and
   `early_stop_reach_window_batches=` to MAPPO/MFQ/MFQ-local. These dataclasses do not declare
   the fields → `TypeError` before training.
2. `_sep_assign` calls `GoalConditionedTabularQ.assign_goals_by_q`, which does not exist →
   `AttributeError` at the first SALT-Q evaluation.
3. The README references files that are absent from the repository:
   `scripts/run_pair_frequency_transfer.py`, `scripts/plot_pair_frequency_transfer.py`,
   `clariden.toml`, `scripts/build_clariden_image.sh`, `scripts/run_comparison_rank.sh`,
   `scripts/submit_clariden_comparison.sh`.

**Resolution (no file under `external/` modified):** `src/baselines/salt_adapter/compat.py`
(i) makes the listed config dataclasses tolerant of unknown kwargs, stored as attributes, and
(ii) adds `assign_goals_by_q`, reconstructed from three sources: the README ("min_a Q(s,z,a) for
tabular SALT-Q"), the identical assignment step inside the official `train_goal_q_multiagent`, and
the padding/fallback convention of the official `_assign_goals_by_qmax`.
`scripts/run_salt_official.py` applies the shim and executes the official driver with `runpy`.
Consequences: baselines whose trainers never read `cfg.device` run on CPU (that is their code's
default), and `early_stop_reach_window_batches` is ignored, which is a no-op because the paper
protocol disables early stopping. Validation that the reconstruction is faithful: SALT-Q
travel time 30.9 vs. 31.7 reported (individual, p=0.1), reach 100% (`reproduction_report.md`).

### 3.2 TA-RWARE
* `pyastar2d_TARWARE` uses `setup_requires`/`fetch_build_eggs(["numpy"])`, which fails inside
  uv's isolated build (it tries to compile numpy from source) → installed with
  `--no-build-isolation` against the env's numpy.
* `env.reset()` returns observations only, not gymnasium's `(obs, info)`, and seeding uses the
  global `np.random` → handled in our EPyMARL adapter.
* The official `scripts/run_heuristic.py` hard-codes the `extralarge-14agvs-7pickers` task;
  `scripts/run_tarware_heuristic.py` calls the same `heuristic_episode` and the same pick-rate
  formula on any task.

### 3.3 EPyMARL
* `requirements.txt` pins `PyYAML==5.3.1` (no wheels for py≥3.10; builds with `cython<3` and
  `--no-build-isolation`). `sacred` imports `pkg_resources` → `setuptools<70`.
* `src/envs/__init__.py` imports `smaclite` unconditionally → installed from git.
* The `gymma` wrapper returns all-ones action masks and expects `(obs, info)` from reset.
  TA-RWARE's masked macro actions and our MAPD task slots need real masks → custom
  `MultiAgentEnv` adapters in `src/baselines/epymarl_adapter/envs.py`, registered at run time
  by `scripts/run_epymarl.py`, which replicates `main.py`'s `__main__` block, writes sacred
  results to `results/raw/epymarl/`, and declares our `env_args` so sacred accepts them.
* Memory: the default QMIX/VDN buffer (5000 episodes) would need ≈7–13 GB per run for these
  observation sizes → `buffer_size=1000` (MAPD) / 500 (TA-RWARE smoke).

### 3.4 LifelongTA (C++)
* LEMON is not installed and there is no sudo → LEMON 1.3.1 built from source into
  `third_party/lemon`. Its CMakeLists sets `CMP0048 OLD`, which CMake 4.3 rejects → built with
  CMake 3.27.9 (pip). LifelongTA was configured out-of-source in `build/lifelongta` with
  `-DLEMON_DIR=…`. Boost 1.74 (system) suffices. Build succeeded without warnings-as-errors.
* The CLI exposes the paper's variants: `-m 5` Greedy, `-m 1 -u 0` Flow-Unit, `-m 1 -u 1`
  Flow-Traffic, `-m 2` Flow-AvgWaiting, `-m 3` Matching+Dijkstra.
* Each simulated step consumes nearly the full planning budget (Guided-PIBT + LNS refine), so a
  1000-step run takes ≈15 min **independent of method**. Throughput under a 1 s/step limit
  therefore depends on available CPU; ours were run 4-way parallel on the loaded host.

### 3.5 Discrete MBD
* Installed from the official `uv.lock` (`uv sync --frozen --extra cuda12`) into `envs/mbd` via
  `UV_PROJECT_ENVIRONMENT`, so nothing is written inside the repo. Gurobi (reference solver) needs
  a licence and was **not** installed; our exact references use OR-Tools CP-SAT and enumeration.
* The official Table I reproduction ran with JAX on CPU (`JAX_PLATFORMS=cpu`, pinned to 4 cores with
  `taskset`; otherwise XLA spawns a thread pool over all 32 cores). The Benchmark-B solver runs
  (Exp. 2 SBO stage, Exp. 3 in-loop policies) were moved to the GPU after measuring 24–380×
  speed-ups (§0 table).
* For use inside our optimisers, `src/baselines/mbd_adapter.py` calls the *unjitted* official
  solver function (`solver.__wrapped__`) inside our own `jax.jit`, with problem data as traced
  arguments. Without this, every instance would re-compile, because the official functions
  treat `cost_fn` as a static argument. The solver code is unchanged.

## 4. Benchmark B — stochastic dynamic MAPD simulator (`src/environments/`)

**Maps** (`maps.py`): families *open* (0/5/10% random obstacles), *bottleneck* (two rooms, 1–2
single-cell doors, pickups and deliveries in opposite rooms, bidirectional traffic),
*warehouse* (2-row shelf blocks with 1-cell aisles, pickups next to shelves, stations on the
left/right borders), *dynamic* (open layout + 2–6 random-walking obstacles), plus MovingAI maps
(empty-16-16, empty-32-32, random-32-32-10, room-32-32-4, maze-32-32-4, and
warehouse-10-20-10-2-1 cropped (0,12,32,32)). Each map keeps its largest 4-connected component.
All-pairs BFS distances are exact (tested against an independent BFS).

**Dynamics** (`mapd.py`, one step): task release → breakdowns (rate ∈ {0, .002, .005} per
agent-step, 10–30 steps; a broken, not-yet-loaded agent loses its task) → dynamic-obstacle moves
→ *assignment decision* (event-triggered on new task / freed agent / recovery, and every 10
steps; proposals are validated and repaired; violations are counted) → shared **PIBT** controller
(exact BFS heuristic, priority = time since last goal) → **execution noise** (*independent*: per
agent; *correlated*: per 4×4 zone; *global*: one draw for all) where a failing moving agent
stalls (50%) or slips to a random neighbour (50%) → iterated move cancellation for vertex, swap
and occupied-cell conflicts, each counted as an *attempted conflict* → pickup on arrival,
delivery on arrival only while carrying (pickup strictly before delivery) → deadline accounting.

**Rewards (components logged separately):** +1 per delivery, −0.5 per deadline miss (once, when
the deadline passes), −0.01 per attempted conflict, −0.01 per released-but-undelivered task per
step (aligns the return with total flow time), and +0 pickup shaping.

**Common random numbers:** all noise, breakdown, obstacle and tie-break draws are pre-sampled
from the scenario seed and indexed by (t, agent) or (t, zone). Every method faces the same
disturbance stream, and policies never see future arrivals or noise.

**Metrics** (`MAPDEnv.metrics`): completion rate (completed/released), throughput
(completed/step), average flow time (completed tasks; plus a censored version), deadline miss
rate (tasks due before the horizon not delivered on time), return and its components, attempted
conflict rate (cancelled moves / attempted moves), stuck fraction and deadlock events (an agent
with a goal that has not moved for ≥20 steps), assignment switching rate (re-assignments per
assigned task), feasible assignment rate (decisions without violations), and mean/P95 decision
latency.

**Integrity tests** (`tests/`, 92 tests, all passing): exact distances, PIBT conflict-freedom
over 200 random states, single-agent timing equals BFS distance, deadline-miss and late-penalty
accounting, full-stall noise blocks motion, global noise identical across agents, a per-step
invariant check over 9 policies × 3 scenarios with breakdowns (no collisions, no agent on a
dynamic obstacle, a monotone task state machine, no delivery without pickup, no duplicate
assignment or carry, release-time respect, reward = Σ components = Σ step rewards),
determinism/CRN, assignment-validation counters, Hungarian = enumeration on J_add, CP-SAT =
enumeration on J_cpl, JAX objective = numpy objective (both encodings), padded official solvers
return feasible assignments, cross-split leakage checks, and offline-dataset consistency
(`tests/test_dataset.py`).

## 5. Benchmark C — TA-RWARE
`tarware-tiny-3agvs-2pickers-partialobs-v1`: 5 agents (3 AGV + 2 Picker), 55 macro actions,
obs 119 (AGV) / 29 (Picker) dims, 500 steps, request queue 20. The official heuristic and a
random-valid-action baseline run at ≈2.8k steps/s. EPyMARL runs use our adapter: real
validity masks via `compute_valid_action_masks()`, padded observations, a summed team reward,
and episode metrics (deliveries, pick rate, clashes, stucks) in the terminal info.

## 6. Datasets (`datasets/`)
* `scenarios/<split>.jsonl` with disjoint seed ranges, plus `manifest.json` (sha256 per file,
  per-split statistics, leakage checks: 6800/6800 unique fingerprints; OOD-map pool disjoint from
  the training pool).
* `maps/registry.json`: every map grid with pickup/delivery cells and a digest. Scenarios
  reference maps by name + digest, and loading checks the digest.
* `trajectories/<split>/<policy>/shard_XXX.npz` (+ `.meta.json`): semi-MDP transitions at
  decision points for the random, greedy and Hungarian (OT) policies on all 5000 train and 500
  val scenarios (≈75 transitions per episode, ≈1.1M train transitions), and for trained MAPPO
  (see benchmark report). Fields: agent states, task states, previous and new assignments,
  packed action masks, interval reward and its 5 components, next state, truncation/termination,
  duration, scenario ID and seed, plus a per-episode static task table and map reference.
