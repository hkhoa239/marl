# What a new method would need

Requirements for the method to be designed in phase 2, derived from the phase-1 benchmark
(`reports/research_gap_report.md`, `reports/latex/benchmark_report.pdf`). Each requirement states
**what** is needed, **why** (the measured evidence), **how it will be measured** with the existing
benchmark, and **the bar to pass** (numbers from our baselines). §3–§8 specify requirements only;
§9 records how the current method (CSDT-SP) measures against them under the fair protocol of R10.

---

## 1. The decision problem the method must solve

At each decision epoch $t_k$ (new task, freed or recovered agent, or every 10 steps), choose an
assignment $y\in\mathcal Y_{t_k}$ of available agents to open tasks. Each task is assigned to at
most one agent, only available agents receive tasks, and carrying agents keep theirs. The world
then evolves under **coupled stochastic dynamics**: the shared PIBT controller, execution noise
(independent, zone-correlated or global; stall or slip), move cancellation on conflicts,
breakdowns, dynamic obstacles, and new task arrivals. The quantity to optimise is the **realised**
cost, not a surrogate:

$$\mathcal C(y)=\mathbb E_{w}\Big[\textstyle\sum_{i:\,y_i\neq\varnothing}T^{\mathrm{done}}_{y_i}(y,w)\Big]
\quad\text{(one decision)},\qquad
\max\ \mathbb E\Big[\textstyle\sum_t r_t\Big]\ \text{or throughput / flow time / deadline misses}\quad\text{(episode)} .$$

The method may replace or augment the **assignment layer**. Changing the low-level controller is
a separate decision (see §7, open question 3), because it breaks comparability with every
assignment baseline.

## 2. Hard constraints (from the project brief)

| Constraint | Requirement |
|---|---|
| No LLMs / LLM-based verification | none in training, inference or evaluation |
| No large pretrained models | train from scratch on our simulators/datasets |
| Model size | < 5M trainable parameters (the EPyMARL agents we trained have 115k) |
| Compute | CPU-friendly simulation, single-GPU training; report CPU/GPU hours and peak memory |
| Rewards / evaluation | programmatic only (`src/environments/mapd.py` metrics) |
| Feasibility | no duplicate allocation, pickup before delivery, only open tasks, only available agents |
| Fair comparison | same observations, scenarios, seeds, disturbance streams (common random numbers) and controller as the baselines; matched objective-evaluation budgets for sampling-based components |
| Information parity (R10) | no privileged inputs: the method never reads the noise level, noise type, the simulator's noise rule, seeds or future draws, and never queries the simulator at decision time; every choice is made on `val` and frozen before the first test run |

## 3. Functional requirements

### R1. A calibrated, stochastic interaction cost
* **Need.** The cost used to rank assignments must predict **realised** completion under the actual
  controller and noise, including how noise and congestion compound.
* **Evidence.**
  * The deterministic space-time conflict surrogate $J_{\mathrm{cpl}}$ has rank correlation
    ρ ≈ −0.09…0.36 with realised cost, and its exact optimum is up to **3.7% worse** than Hungarian
    when executed.
  * Interaction alone adds 1.7–13.2% delay over the shortest-path ideal, while noise × interaction
    adds **39.5–68.5%** at slip 0.25.
* **Measure.**
  * Exp. 2 realised protocol (`scripts/run_exp2_static.py --part realize`): per instance, Spearman
    ρ between the method's predicted cost and realised total completion time across candidate
    assignments, plus calibration error (predicted vs. realised completion times), per noise type
    and density.
* **Bar.**
  * ρ ≥ the full-path-length predictor (0.73–0.91 at n=4, 0.69–0.73 at n=8, 0.51–0.70 at n=16) in
    every cell, and strictly above it at n=16 with p ≥ 0.1, where that baseline is weakest.
  * The assignment chosen by the method's cost must have **lower realised cost than Hungarian** at
    n=16, p ∈ {0.1, 0.25} (paired over instances × noise seeds, 95% CI excluding 0).

### R2. Whole-task cost: delivery leg, deadlines, lateness
* **Need.** Price the full task (agent → pickup → delivery) and its deadline, not just the distance
  to pickup.
* **Evidence.** Full path length predicts realised cost at ρ = 0.51–0.91, against 0.13–0.51 for the
  agent → pickup cost that OT methods use. The lateness term already cuts deadline misses from
  0.104 to 0.091 on the ID test.
* **Measure.** Deadline miss rate, average and censored flow time on ID and OOD-demand.
* **Bar.** Deadline miss rate ≤ 0.091 (best baseline, Hungarian + lateness) with flow time no worse
  than Hungarian (25.7 steps, paired Δ CI ≤ 0).

### R3. Awareness of arrival order and terminal occupancy
* **Need.** Represent *who arrives when*. Under physical coupling, arrival order decides
  reachability, and a static, order-agnostic transport assignment cannot represent it.
* **Evidence.**
  * SALT-Q under blocking: reach 93.7 / 86.6 / 78.6% at N = 7 / 14 / 21.
  * Retraining on coupled data: 77.4% at N = 21. OT + PIBT controller: 83.4% at N = 21.
  * Without noise it is worst: 69.3% at N = 14.
* **Measure.** `scripts/salt_coupled.py eval` grid (N ∈ {7, 14, 21}, p ∈ {0, 0.1, 0.25}, 50 seeds),
  using the official grid world with blocking. Benchmark B bottleneck and warehouse maps at high
  density.
* **Bar.**
  * Coupled reach > 88.4% at N=14 and > 83.4% at N=21 (best baseline, OT + PIBT), and > 83.7% at
    N=14 with p=0.
  * No loss in the decoupled grid (100% reach, travel time within 1 step of SALT).

### R4. Feasible by construction
* **Need.** Every proposed joint assignment must already satisfy the constraints in §2, with no
  post-hoc repair.
* **Evidence.** MARL's decentralised choices need repair in **62%** of decisions (MAPPO/IPPO
  feasibility 0.38, QMIX 0.56, VDN 0.41). Generic samplers with direct encoding waste budget on
  duplicates (CEM-direct is 84% from the best at n=16), while the priority encoding is always
  feasible.
* **Measure.** Feasible-assignment rate (simulator counter `n_infeasible_decisions`).
* **Bar.** Exactly 1.000 on every split.

### R5. Decision-time compute that scales
* **Need.** Optimise the cost at each decision within a real-time budget, from 4 to at least 32
  agents (64 for additive parts).
* **Evidence.**
  * Hungarian: 0.3 ms at n=64.
  * CP-SAT on $J_{\mathrm{cpl}}$ proves optimality on only 23% of n=16 instances within 120 s.
  * Building pairwise interaction terms costs O((nm)²) per decision, which is too slow for the
    12–32-agent OOD split.
  * Uniform-prior samplers degrade with dimension: MBD-direct is 188% from the best at n=32 with
    10k evaluations, while warm-started local search reaches 1.2% in 0.2 s.
* **Measure.**
  * Exp. 5 protocol (`scripts/run_exp5_scaling.py`): median and P95 latency per decision, objective
    evaluations, single CPU thread, plus GPU timings labelled separately.
  * In-loop latency in Exp. 3.
* **Bar.**
  * P95 decision latency ≤ 100 ms on one CPU thread at n=32, or ≤ 20 ms on GPU (the GPU MBD solver
    takes 10–360 ms per solve).
  * Runs on every split including OOD-agents (32 agents).
  * Report evaluations used, and compare at matched budgets with warm-started SA and local swap.

### R6. Generalisation across maps, fleet sizes, noise and demand
* **Need.** No component tied to a particular map or team size.
* **Evidence.** The tabular learned cost-to-go is map-specific (it falls back to BFS distance on
  unseen maps). EPyMARL policies cannot run with more than 8 agents. Classical methods transfer by
  construction.
* **Measure.**
  * OOD splits: `ood_map` (29 unseen maps, 24×24/32×32 incl. MovingAI), `ood_agents` (12/16/32
    agents), `ood_noise` (slip 0.2–0.3), `ood_demand` (utilisation 1.0–1.5).
  * Train only on `train`, select on `val`; `id_test` and OOD are test-only.
* **Bar.**
  * Paired Δ throughput vs. Hungarian ≥ 0 (CI) on every OOD split.
  * The method's advantage on OOD splits is no smaller than its ID advantage minus its CI.

### R7. Robustness under overload and disruptions
* **Need.** Do not trade real throughput for predicted conflicts when every agent is busy. Stay
  stable under breakdowns and dynamic obstacles.
* **Evidence.**
  * Under overload, the $J_{\mathrm{cpl}}$-driven methods lose 6.5–6.8% throughput.
  * Stuck agents appear in 23–53% of episodes (48% on dynamic-obstacle maps), caused by the
    controller.
* **Measure.** OOD-demand throughput, deadlock-episode rate, stuck fraction, switching rate.
* **Bar.**
  * OOD-demand throughput ≥ Hungarian (0.352 task/step).
  * Deadlock and stuck rates no worse than Hungarian.
  * Switching rate ≤ 0.46 (the highest among competitive baselines) to avoid chattering.

### R8. Sample and data efficiency
* **Need.** Any learned component must learn from a budget the project can afford and use the
  offline data where possible.
* **Evidence.** Tabular TD learned only 0.02–0.12 steps of excess delay from 5,000 episodes. MARL
  at 1M decision steps collapsed to a greedy rule. Available: 1.1M offline SMDP transitions
  (random, greedy, Hungarian) plus MAPPO rollouts, and a simulator running about 1,450
  decisions/s per process.
* **Measure.** Learning curves against simulator steps and offline transitions, ≥ 5 training seeds,
  and CPU/GPU hours.
* **Bar.** Meets R1–R7 within ≤ 1M simulator decision steps (or the offline dataset plus ≤ 0.5M
  online) and ≤ 24 GPU-hours on one GPU, with < 5M parameters.

### R9. Do no harm where OT is already near-optimal
* **Need.** At moderate density, Hungarian with reassignment ties every alternative. The method
  must not lose there.
* **Evidence.** ID test: Hungarian / Sinkhorn / flow / TPTS are statistically tied. Across the
  congestion sweep, only 5 of 432 paired comparisons beat Hungarian, by at most 2.2%, which is
  fewer than chance.
* **Measure.** Paired Δ (95% CI) vs. Hungarian on `id_test` (500 scenarios) and on each sweep cell
  (18 scenarios per cell, pooled over noise).
* **Bar.**
  * ID test: Δ throughput CI lower bound ≥ −0.0005 task/step and Δ flow CI upper bound ≤ +0.2 steps.
  * Sweep: significantly worse in no more cells than chance (≤ 11 of 432 tests at a two-sided 5%
    level).

### R10. Information parity: no privileged inputs
* **Need.** The method may use only what every compared method receives through the benchmark
  interface:
  * the map and the controller's routing rule;
  * robot positions and states;
  * tasks (cells, release times, deadlines) and the current time.

  It must not read the noise level, the noise type, the simulator's noise rule, random seeds or future
  noise draws, and it must not query the simulator at decision time. A model parameter that stands in
  for one of these, such as a noise rate, is fitted on validation data **pooled over all validation
  conditions**, so the method uses the same value in every episode, as a learned baseline trained on a
  pooled training set does.
* **Evidence (2026-12-02).** The first CSDT-SP broke this rule in three ways:
  * it read each scenario's true noise level p;
  * it used a copy of each simulator's exact noise rule (stall ½ / slip ⅛ on MAPD, the different-action
    rule on SALT's grid);
  * it interpolated its coefficients in p.

  The interface exposed p to every policy, but no baseline read it. In addition, the lateness term was
  dropped after looking at 24 overload *test* episodes, and the rollout oracle (§4) simulated the true
  environment. Every result produced this way was withdrawn (§9).
* **Measure.**
  * *Code.* A unit test checks that the method's decisions are identical when the scenario's noise fields
    change (`tests/test_csdt.py::test_fair_decider_ignores_true_noise`). The planner builds its problem
    from its own `p_model` only (`src/methods/csdt_policy.py::problem_from_view`).
  * *Protocol.* The configuration file records `frozen_at` before any test run, and the test scripts
    refuse an unfrozen configuration (`scripts/csdt_fair_chain.sh`).
  * *Reporting.* The paper states which inputs every method receives.
* **Bar.**
  * Every reported result of the method satisfies the rule.
  * A variant that uses a privileged input is not reported, not even as a labelled reference, unless
    every compared method receives the same input.

## 4. Prerequisite: measure the headroom before committing

> **Withdrawn (2026-12-02).** The oracles below simulate the *true* environment: its noise level, noise
> rule and dynamics. That violates R10, so their results (`results/raw/oracle/decision_*`, the oracle
> columns of `results/raw/oracle/episode_*`) and `reports/oracle_headroom_report.md` were removed.
> Target regimes are no longer justified by oracle headroom; the bars in §3 and §5 stand on the
> baselines alone. The text is kept only as a record of what was planned.

We have **not** measured how much of the 40–69% noise × congestion delay an assignment layer could
recover. Before investing in a design, measure an oracle bound per regime (density × utilisation ×
noise × map family):

1. **Best-of-K realised oracle.** At snapshot states from `val` scenarios, evaluate K candidate
   assignments by simulation under the *same* noise realisation (common random numbers). The
   candidates are Hungarian, full-path Hungarian, lateness-aware, local-swap variants and random
   feasible ones. Report realised improvement over Hungarian.
2. **Expected-value oracle.** The same, averaging over M noise draws, which is the achievable
   target for any non-clairvoyant method.
3. **Episode-level bound.** A rollout-based look-ahead policy (simulate each candidate for H steps,
   M draws) run in the full dynamic loop. It is expensive, but it gives the throughput a perfect
   cost model could reach.

**Decision rule.** If the expected-value oracle gains less than about 2% over Hungarian in a
regime, the method's case must rest on the regimes with demonstrated headroom: coupled or
order-dependent (R3), overload (R7) and high noise × density. In regimes where the oracle gain
is not small, it is the target R1 must reach.

Needed infrastructure: snapshot/clone of `MAPDEnv` mid-episode, with streams re-seeded from t₀.
Exp. 2 currently simulates only from static initial states.

### Outcome

Removed with the oracle results (see the note at the top of this section).

## 5. Acceptance test suite (what "better" will mean)

| Test | Protocol (existing code) | Must beat |
|---|---|---|
| Realised cost, static | Exp. 2 realise, n ∈ {4, 8, 16}, p ∈ {0, 0.1, 0.25} | Hungarian, full-path Hungarian, CP-SAT optimum of $J_{\mathrm{cpl}}$ |
| Dynamic ID | `run_mapd_eval.py --split id_test` (500) | Hungarian, flow-traffic, TPTS (paired CIs) |
| Congestion sweep | `--split sweep` (864) | Hungarian per cell; significant wins beyond chance in dense cells |
| OOD ×4 | `--split ood_*` (200 each) | Hungarian on each split, incl. 32 agents |
| SALT under coupling | `salt_coupled.py eval` | OT + PIBT (83.4% at N=21) |
| Efficiency | Exp. 5 at n = 4…64 | warm-started SA / local swap at matched evaluations; latency bar of R5 |
| Optional: TA-RWARE | `run_tarware_heuristic.py` / EPyMARL adapter | official heuristic (pick rate 30.4) |

**Reporting rules**
* ≥ 5 training seeds for learned parts; mean ± std over seeds plus paired 95% CIs over scenarios.
* Common random numbers for every comparison.
* Hyperparameters selected on `val` only.
* Latency measured in one process with labelled devices.
* Parameter count, CPU/GPU hours and peak memory reported.
* Ablations removing each component tied to R1–R4.
* Information parity (R10): state each method's inputs, and keep the invariance unit test passing.
* Every choice (hyperparameters, model parameters, cost terms) is made on `val`, and the configuration is
  frozen (timestamp in the config file) before the first test run. Nothing is changed after seeing test
  results; a change after that point needs a fresh test set.

## 6. What the codebase already provides

| Need | Where |
|---|---|
| Policy interface (view → {agent: task}) | `src/baselines/assignment.py::Policy`, `src/environments/mapd.py::AssignmentView` |
| Simulator, metrics, common random numbers | `src/environments/mapd.py` (`run_episode`, `MAPDEnv.metrics`) |
| Additive / coupled objectives, exact CP-SAT, structured search | `src/planning/coupled_cost.py` |
| Official samplers (MBD, CEM, SA, SMC, LNS) on assignment objectives, GPU | `src/baselines/mbd_adapter.py` (`envs/mbd`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`) |
| Offline SMDP transitions (states, masks, interval rewards, durations) | `datasets/trajectories/**` (format in `datasets/README.md`) |
| MARL training on the same simulator | `scripts/epymarl_jobs.py`, `src/environments/mapd_marl.py` |
| SALT grid world with/without coupling | `scripts/run_salt_official.py`, `src/baselines/salt_adapter/coupled.py` |
| Leakage-safe splits, OOD splits, sweep | `datasets/scenarios/*.jsonl` |
| Report regeneration | `bash scripts/rebuild_report.sh` |

Still missing (needed by §4 and likely by any method): mid-episode `MAPDEnv` snapshot/clone,
and a batched simulator for many candidate rollouts.

## 7. Design-space implications (constraints on the design, not a proposal)

* **R1 + R6** rule out map-specific tables. The cost model must take map-agnostic inputs (local
  geometry, densities, positions relative to other agents' routes) and must be learned from, or
  estimated by, the stochastic simulator, not hand-coded as conflict counts.
* **R1 + R3** require a cost that is not a sum of per-pair terms: it must depend on the joint
  assignment, or at least on interactions and timing among agents. That rules out plain OT on
  any per-agent cost, learned or not.
* **R4 + R5** require structured, feasible decoding: matching, permutation or priority encoding,
  or a projection onto the assignment polytope. Warm starts from the Hungarian solution should
  beat uniform-prior sampling (Exp. 2 and Exp. 5).
* **R9** favours methods that *refine* the OT solution where the predicted benefit is
  significant, rather than replacing it everywhere.
* Mathematical tools in the reference set, each to be judged against the tests in §5:
  * value-weighted entropic OT pairing (OptiFlow);
  * Q-weighted discrete flow matching with factorised multi-agent paths (QDFM);
  * learned discrete probability paths (Discrete Flow Matching);
  * training-free sampling (Discrete MBD, which lost to structured search here).

## 8. Open questions for you to decide

1. **Target regime.** The baseline evidence points to coupled/order-dependent settings (R3),
   overload (R7) and high noise × density (the oracle headroom measurements were withdrawn under R10). Average ID throughput is already saturated by OT. Which
   regime is the headline?
2. **Objective.** Throughput, flow time, deadline misses or the shaped return? They rank methods
   slightly differently (e.g. the lateness term trades flow time for misses).
3. **Controller in scope?** The deadlocks behind broken-down agents come from the controller, and
   no assignment method fixes them. Fixing them changes comparability.
4. **Execution model.** Centralised assignment at each epoch (what the classical baselines assume)
   or decentralised (what MARL assumes, at the cost of R4)?
5. **Learning setting.** Offline only (existing dataset), online with the simulator, or both?
   Which budget is acceptable under R8?
6. **Benchmarks.** Is the SALT grid world with coupling (R3) a primary or secondary benchmark? Is
   TA-RWARE in scope?

## 9. Status of CSDT-SP under the fair protocol (2026-12-02)

### What was fixed

| Problem | Fix |
|---|---|
| CSDT-SP read the scenario's true noise level p | The planner builds its problem from its own `p_model` only (`problem_from_view`). The benchmark's `AssignmentView` no longer carries `noise_p`, so no policy can read it. A unit test checks that decisions are identical for any scenario noise level and type. |
| It used each simulator's exact noise rule | One generic rule for every benchmark: with probability p̂ an action is replaced by a uniformly random action among the five (stay included). It matches neither simulator. |
| Its coefficients were fitted per noise level and interpolated in p | One p̂ and one coefficient set per benchmark, fitted by pooled NNLS on validation data over p ∈ {0, 0.1, 0.25}. p̂ is chosen on a grid {0, …, 0.25} by validation residual. Result: MAPD p̂ = 0.10 (β_v = 0.20, β_h = 8.81); SALT p̂ = 0.15 (β_v = 0.01, β_h = 0, β_p = 24.8). |
| The lateness term was dropped after looking at test episodes | The lateness weight w ∈ {0, 0.25, 0.5, 1} was chosen on the 132 `val_dyn` episodes before any test run: w = 0 (+2.0 ± 0.9% throughput vs Hungarian; every w > 0 was lower). |
| Test runs were not tied to a fixed configuration | `results/raw/csdt_fair/{mapd,salt}_config.json` record `frozen_at`. `scripts/csdt_fair_chain.sh` runs fit → validation choices → freeze → test, and refuses test runs on an unfrozen config. |
| The rollout oracle simulated the true environment | Its results, report and scripts were removed (§4). The paper no longer cites it. |
| Results, scripts and documents built on the above | Moved out of the project to `/mnt/data1/diffusion/_removed_true_noise_rl/` (listed in its `MANIFEST.txt`). Mixed files keep only rows from methods that never read p. |

### Results (test sets, every method on the same instances and noise streams)

| Benchmark | Metric | CSDT-SP (fair) | Best prior method | Bar |
|---|---|---|---|---|
| Static, n = 4 / 8 / 16 | total completion vs Hungarian | −7.0 ± 3.0 / −8.2 ± 2.2 / −13.0 ± 2.3% | whole-task Hungarian −6.7 / −7.5 / −10.8% | R1 (realised cost < Hungarian at n = 16): **met** |
| Static, n = 16 | vs SP0 (same model, β = 0) | −1.8 to −2.8% in all 7 noise settings, all significant | — | — |
| Lifelong overload (100) | throughput / flow / misses | +5.2 ± 3.0% / −4.5 steps / −12.3 pts | +1.9% (SALT learned cost) | R7 (≥ Hungarian): **met** |
| Lifelong sweep (288) | throughput | +2.6 ± 0.9% (bottleneck +6.6%, warehouse +3.8%) | +0.2% (flow-based) | — |
| Lifelong ID (200) | Δ throughput / Δ flow | −0.0003 ± 0.0009 task/step / −0.09 ± 0.32 steps | ±0.3% | R9 (CI bounds −0.0005 / +0.2): **not met** (CI −0.0012 / +0.23; the bar assumed 500 episodes) |
| Lifelong ID | deadline-miss rate | 0.085 (Hungarian 0.101) | — | R2 (≤ 0.091): **met** on this subset |
| SALT coupled | reach, N = 14 / 21 | 100 / ≥ 99.9% at every p | OT + PIBT 88.4 / 83.4% (p = 0.1) | R3: **met** |
| SALT decoupled | travel vs SALT | ties SALT-PPO under noise; +0.6 to +1.3 steps at p = 0 | — | R3 (within 1 step): **not met** at p = 0, N = 7 (+1.3) |
| SALT coupled | interactions to hold 99% reach | 4.2 × 10⁴, one configuration for all p | SALT-PPO 1.1–2.1 × 10⁷ (decoupled, per p) | R8: **met** |
| All | privileged inputs | none | — | R10: **met** |

Not re-measured under the fair protocol:
* R1's rank-correlation bar (predicted vs realised cost);
* R5 at n = 32 (the largest fleet tested is 24; the mean decision time is 3–11 ms on GPU);
* R6's other OOD splits (`ood_map`, `ood_agents`, `ood_noise`).

### What is still not equal

* **SALT's checkpoints are trained separately for each noise level** (SALT's own protocol). They are
  adapted to the level they are evaluated on, while CSDT-SP uses one configuration for all levels. This
  favours SALT. It is why CSDT-SP is slower than SALT in the noise-free decoupled grid.
* **Tuning effort.** The baselines run with their published or phase-1 settings. CSDT-SP went through
  several design iterations.
* **Design-level exposure to test.** Earlier versions of CSDT-SP were evaluated on the same test sets
  during development. The fair version re-fixed every parameter on validation and froze it before its
  test run. Still, the choice of method structure (shortest-path chains, the three encounter types) was
  made after seeing earlier test results. An untouched estimate needs a fresh test set: new static
  instances and new lifelong scenarios drawn with unused seeds.
* **Validation does not confirm the overload gain**: +0.1 ± 0.7% on the overload validation scenarios,
  against +7.0 ± 2.0% on dense-warehouse validation. The test overload gain (+5.2%) should be read as
  scenario dependent.
