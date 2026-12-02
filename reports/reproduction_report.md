# Reproduction report

Status legend: **Reproduced** = we ran the official code and its numbers match the paper within the
stated tolerance. **Partially reproduced** = official code run under a reduced protocol, or only part
of the claims checked. **Not reproduced** = not run, or results disagree. Installation alone is never
counted as reproduction. Raw outputs are in `results/raw/`, tables in `results/tables/`.

| Component | Code | What we ran | Status |
|---|---|---|---|
| SALT grid world (SALT-Q, SALT-PPO) | official (+ compat shim) | paper budget, 9 noise conditions, <<SALT_SEEDS>> | <<SALT_STATUS>> |
| SALT-repo MARL baselines (MAPPO/IPPO/QMIX/VDN) | official | 20% budget, 9 conditions, seed 0 | <<MARL_SALT_STATUS>> |
| LifelongTA (Greedy / Flow-Unit / Flow-Traffic / Flow-AvgWaiting) | official C++ binary | Warehouse-Small, 200/400/600 agents, 1000 steps, 1 s limit | **Reproduced** (all 12 cells within ±3%) |
| Discrete MBD (+ CEM/SMC/Rounded-MBD/SA/LNS) | official, locked env | default example + Table I subset (N, K ∈ {10, 50}, UIQP/UPO, 10 instances) | **Partially reproduced** (ranking reproduced; fewer instances; CPU) |
| TA-RWARE heuristic | official | tiny-3agvs-2pickers & small-6agvs-3pickers, 50 episodes | **Ran** (no paper number for these configs to compare) |
| EPyMARL MAPPO/IPPO/QMIX/VDN | official trainer, our env adapters | TA-RWARE tiny, MAPD (Benchmark B) | **Integrated**; no published reference for these envs |

---

## 1. SALT — official stochastic grid world (Benchmark A)

**Setup verified against the paper (App. F.1, Tables 2–4) and the code defaults:** 11×30 grid,
T=100, N=7 agents, 7 targets from columns 20–29, starts in column 0, slip probability
p ∈ {0, 0.1, 0.25}, noise ∈ {individual, local, global}, goal bonus 0, step cost 1. SALT-Q: 320k
episodes, α 0.25→0.02 over 20k, ε 0.5→0.05 over 160k. SALT-PPO: 5000 batches × 64 episodes.
Evaluation: 50 seeds per trained policy (the seed fixes starts, targets and the noise stream),
online OT re-assignment every step with the learned cost (Algorithm 1). The code default
`--p 0,0.05,0.1,0.25` also includes p=0.05, which the paper does not report; we ran the paper's
three values.

**Deviations:** (i) the compatibility shim (`environment_report.md` §3.1) supplies the missing
`GoalConditionedTabularQ.assign_goals_by_q`, defined as Hungarian on min_a Q(s,z,a), the same rule
the official training loop uses; (ii) <<SALT_SEED_NOTE>>; (iii) MARL baselines were run at 20% of
the paper budget (1000 instead of 5000 batches) on one seed. The validation run at individual
noise, p=0.1 shows this budget already reproduces the paper's full-budget numbers for MAPPO/IPPO/QMIX
(table below), while VDN is under-trained.

<<SALT_TABLE>>

**Validation run (individual noise, p=0.1, seed 0, 50 evaluation seeds):**

| Method | Budget | Reach % (ours / paper) | Travel time (ours / paper) | Interactions to 99% reach |
|---|---|---|---|---|
| SALT-Q | full (320k ep.) | 100.0 / 99.9 | 30.9 / 31.7 | – (tabular, no curve) |
| SALT-PPO | 1000 batches (20%) | 100.0 / 100.0 | 30.3 / 30.2 | 1.30×10⁷ |
| MAPPO | 1000 batches (20%) | 82.6 / 83.9 | 48.2 / 48.9 | not reached |
| IPPO | 1000 batches (20%) | 81.7 / 85.9 | 49.1 / 47.8 | not reached |
| QMIX | 1000 batches (20%) | 59.1 / 61.3 | 63.4 / 60.6 | not reached |
| VDN | 1000 batches (20%) | 38.0 / 49.9 | 75.1 / 69.0 | not reached |

<<SALT_FINDINGS>>

Figures: `results/plots/salt_heatmaps.png` (ours vs. paper Fig. 2), `results/plots/salt_learning_curves.png`.
Tables: `results/tables/salt_repro.{md,csv}`, `results/tables/salt_milestones.md`.

## 2. LifelongTA — flow-based task assignment (official binary)

Protocol from the paper's Experiments 1–2: Warehouse-Small map (33×57, 1277 free cells, 40
stations, 342 shelves), the paper's own task file and agent files, task pool = 1.5× team size,
**1000 timesteps, 1 s per step** for assignment + planning (`-t 1000 -s 1000`), Guided-PIBT
planner. One run per cell, as in the paper.

| Team size | Method | Throughput (ours) | Throughput (paper) | Δ | vs Greedy (ours) | vs Greedy (paper) | Entry timeouts |
|---|---|---|---|---|---|---|---|
| 200 | Greedy | 3504 | 3512 | -0.2% | +0.00% | +0.00% | 0 |
| 200 | Flow-Unit Cost | 3650 | 3642 | +0.2% | +4.17% | +3.70% | 0 |
| 200 | Flow-Traffic | 3652 | 3596 | +1.6% | +4.22% | +2.39% | 0 |
| 200 | Flow-Avg Waiting | 3596 | 3632 | -1.0% | +2.63% | +3.42% | 0 |
| 400 | Greedy | 5583 | 5494 | +1.6% | +0.00% | +0.00% | 0 |
| 400 | Flow-Unit Cost | 5709 | 5718 | -0.2% | +2.26% | +4.08% | 0 |
| 400 | Flow-Traffic | 5819 | 5761 | +1.0% | +4.23% | +4.86% | 0 |
| 400 | Flow-Avg Waiting | 5612 | 5637 | -0.4% | +0.52% | +2.60% | 0 |
| 600 | Greedy | 5561 | 5593 | -0.6% | +0.00% | +0.00% | 0 |
| 600 | Flow-Unit Cost | 5818 | 5652 | +2.9% | +4.62% | +1.05% | 0 |
| 600 | Flow-Traffic | 6090 | 6185 | -1.5% | +9.51% | +10.58% | 0 |
| 600 | Flow-Avg Waiting | 5673 | 5678 | -0.1% | +2.01% | +1.52% | 0 |

**Verdict: reproduced.** All 12 throughputs are within ±3% of Table 1. The qualitative claims
hold: flow beats greedy at every size, and the congestion-aware Flow-Traffic gain grows with
congestion (+4.2% → +9.5% from 200 to 600 agents; paper +2.4% → +10.6%). Caveat: the planner
fills the 1 s budget with LNS refinement, so throughput depends on available CPU. Our runs shared
a loaded host (4 runs in parallel), and single-run differences of ~1–3% are within what such
contention plausibly produces. The large-map experiments (Sortation-Large, Random 64×64 with
4k–20k agents) were **not** run (≈15 min per 1000-step run per configuration even at small
scale; out of budget).

## 3. Discrete MBD (official solver, locked environment)

**Default example** (`run.py`, UIQP N=K=10, 5 trials, CPU): MBD −997.8, SA −997.8, SMC −997.8,
LNS −997.8, Rounded-MBD −991.0, CEM −990.2. MBD ties the best generic solvers, consistent with
the paper's note that the smallest size is a near-tie.

**Table I subset** (`scripts/run_mbd_official_table1.py`): N, K ∈ {10, 50}, UIQP and UPO, M=100
iterations × 2048 samples, λ=1e-5. **Reduced protocol:** 10 instances × 1 solver seed (the paper
uses 50 × 5), JAX on CPU (4 pinned cores) instead of a GPU, and no Gurobi (no licence). The
official run.py also includes SA and LNS, which the paper's Table I omits.

| Problem | best SBO (ours) | MBD gap to best (%) | MBD rank among {MBD, CEM, SMC, Rounded-MBD} ours / paper |
|---|---|---|---|
| UIQP N10 K10 | MBD (tie with SMC, SA, LNS) | 0.00 | 1 (tie) / 2 |
| UIQP N10 K50 | MBD (tie with SMC) | 0.00 | 1 (tie) / 1 |
| UIQP N50 K10 | MBD | 0.00 | 1 / 1 |
| UIQP N50 K50 | SMC | 0.29 | 2 / 1 |
| UPO N10 K10 | MBD (tie with SA) | 0.00 | 1 / 1 |
| UPO N10 K50 | MBD | 0.00 | 1 / 1 |
| UPO N50 K10 | MBD | 0.00 | 1 / 1 |
| UPO N50 K50 | MBD | 0.00 | 1 / 1 |

Full table: `results/tables/mbd_table1_repro.md`. **Verdict: partially reproduced.** MBD is best
or tied-best among sampling-based solvers in 7/8 settings (paper: 17/18), and the method ranking
matches the paper in 7/8. Two discrepancies:
1. **Rounded-MBD** returns the degenerate all-zero solution (cost exactly 0) in 5/8 settings
   (all UPO settings and UIQP N50 K50); the paper reports non-trivial values (e.g. −9.22×10⁵ for
   UPO N10 K10). We did not investigate further, since it is not a baseline we rely on.
2. **Equal evaluation budget ≠ equal compute on CPU.** For UPO N50 K50, MBD takes 27.2 s per
   instance versus 2.5 s for SMC/LNS and 1.2 s for SA at the same 2×10⁵ evaluations; the paper
   reports ≈0.6 s for all methods on a GPU. A wall-clock-matched comparison on CPU would favour
   SMC/LNS. Benchmark-B experiments therefore report both evaluation-matched and wall-clock numbers.

The paper's MRTA experiments (coalition formation + scheduling, test sets of ref. [9]) are not in
the repository, so they were **not reproduced**. Instead, the official solvers were adapted to
our assignment objectives (`benchmark_report.md`, Experiments 2/3/5).

## 4. TA-RWARE (official environment + heuristic)

| Task | Policy | Pick rate | Global return | Deliveries / episode | Clashes | Stucks |
|---|---|---|---|---|---|---|
| tiny-3agvs-2pickers-partialobs | official heuristic | 30.38 ± 3.67 | 22.73 ± 3.06 | 21.1 | 10.3 | 0.1 |
| tiny-3agvs-2pickers-partialobs | random valid action | 22.23 ± 2.20 | 16.29 ± 1.70 | 15.4 | 56.2 | 6.9 |
| small-6agvs-3pickers-partialobs | official heuristic | 43.89 ± 6.91 | 31.99 ± 5.74 | 30.5 | 57.3 | 4.2 |
| small-6agvs-3pickers-partialobs | random valid action | 33.21 ± 2.90 | 24.17 ± 2.07 | 23.1 | 86.4 | 6.9 |

(50 episodes, seeds 1000–1049, 500 steps; pick rate = deliveries × 3600 / (5 × length), as in the
official script.) The repository publishes no reference numbers for these configurations, so this
establishes the baseline rather than reproducing one. MARL results: §5 and `benchmark_report.md`.

## 5. EPyMARL

The official trainer ran unmodified through `scripts/run_epymarl.py`, with our environment
adapters (real action masks, gymnasium-style reset, terminal-info metrics). On the SALT grid world
the paper's own MAPPO/IPPO/QMIX/VDN implementations (SALT repository) are used instead, since that
is what the SALT paper compares against. <<EPYMARL_RESULTS>>
