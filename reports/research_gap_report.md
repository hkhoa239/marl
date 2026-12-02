# Research gap report

Every number below comes from runs in `results/raw/`; table and figure IDs refer to
`reports/latex/benchmark_report.pdf` (rebuild with `bash scripts/rebuild_report.sh`). Status
2026-12-01: everything is final except 9 seed-2 SALT pilot runs. Those affect only the seed
spread in the SALT reproduction tables, not any conclusion below.

## The gap in one sentence

No existing method has an assignment cost that is **stochastic, calibrated to realised outcomes,
aware of task completion and arrival order, and cheap enough to optimise per decision while
staying feasible**. Each family covers a different subset of these properties, and the benchmark
shows where each one breaks.

| Requirement | Classical OT / Hungarian | Congestion-aware (deterministic) | SALT (learned cost-to-go) | MARL (EPyMARL) | Discrete MBD |
|---|---|---|---|---|---|
| (a) stochastic, calibrated interaction cost | no | miscalibrated | per-agent noise only | in principle; not learned | optimiser only |
| (b) whole-task cost (delivery leg, deadlines) | omitted in standard use | partial | no | in principle | depends on objective |
| (c) arrival order / sequencing | no | no | no | in principle; not learned | depends on objective |
| (d) cheap, feasible by construction | yes | yes / partly | yes | no (62% of decisions repaired) | feasible via priority encoding; slow to converge |
| (e) transfers across maps / fleet sizes | yes | yes | no (tabular, map-specific) | no (fixed team size) | yes |

## Q1. When does classical OT become insufficient?

Not where it is usually assumed.

* **Dynamic MAPD at training utilisations:** OT-type global matching with reassignment is
  statistically tied with every alternative (Exp. 3, Table "ID test"). Across the congestion sweep,
  only 5 of 432 paired comparisons beat Hungarian significantly, by at most 2.2%. That is fewer
  than the roughly 11 expected by chance (Table "sweep"). Two of the five are traffic-aware flow
  on the 24-agent warehouse (+2.1%), consistent with LifelongTA.
* OT becomes insufficient when:
  1. **Its cost omits the completion structure of the task.** Across candidate assignments, realised
     completion time correlates with full path length (agent → pickup → delivery) at ρ = 0.51–0.91,
     but with the agent → pickup cost OT normally uses only at ρ = 0.13–0.51 (Exp. 2, Table "correlation").
  2. **Arrivals interact through ordering.** In the SALT grid world with physical blocking,
     order-agnostic OT loses 6–21 points of reach (Q4).
  3. **Noise and congestion compound.** Interaction alone adds 1.7–13.2% to completion time over
     the shortest-path ideal (16% on the bottleneck map). With slip probability 0.25 the excess grows
     to 39.5–68.5%, more than the sum of the two effects (Exp. 2, Table "delay").

## Q2. Does congestion-aware optimisation solve the problem?

**No.** A deterministic space-time conflict surrogate (J_cpl: vertex, swap and near-conflicts of
shortest timed paths) is miscalibrated:

* Its **exact optimum** (CP-SAT) is 2.9–3.7% **worse** than Hungarian in realised total
  completion time at n = 8, and at most 1.2% better at n = 16 (Exp. 2, Table "realised").
* Its rank correlation with realised cost is about zero (ρ ≈ −0.09 to 0.36).
* In the dynamic loop, J_cpl-driven methods lengthen flow time on bottleneck maps (+1.0 steps) and
  under correlated or global noise (+0.6). They lose **6.5–6.8% throughput under overload** (OOD
  demand) and are significantly worse than Hungarian in 9 of 48 sweep cells.
* The mechanism: the PIBT controller resolves predicted conflicts with short waits, so trading
  real travel distance for predicted conflicts does not pay (qualitative figure, bottleneck instance).
* Separable traffic-aware edge costs (LifelongTA-style flow) never hurt but gain little at
  4–32 agents. The official LifelongTA reproduction shows their benefit growing to +9.5% only at
  600 agents.

The missing ingredient is a **calibrated, stochastic** interaction cost, not a better optimiser for
a deterministic one.

## Q3. Does learned cost-to-go improve long-term decisions?

**Not in the forms tested.**

* **SALT-style tabular cost-to-go** (TD(0) on 5,000 training episodes, initialised at BFS distance)
  learns only 0.02–0.12 steps of excess delay on visited pairs. The noise alone should add about
  0.1 per step travelled, so the table stays near its prior and its decisions track Hungarian's
  (paired Δ within noise on the ID test, OOD and sweep). It is also map-specific by construction.
* **Retraining SALT's cost-to-go on coupled experience** does not recover coupled performance
  (77.4% reach at N = 21 vs. 78.6% decoupled-trained).
* **MARL** (MAPPO, IPPO, QMIX, VDN; 3 seeds, 1M decision steps) learns no coordination.
  * All six MAPPO and IPPO checkpoints deterministically choose "take the nearest open task" for
    every available agent. They are therefore identical: throughput 2% below Hungarian, flow time
    +2.3 steps, 38% of decisions feasible.
  * QMIX spreads its choices (56% feasible) but is no better, and VDN is unstable.
  * On TA-RWARE (2M steps), all four score below uniformly random valid actions (pick rate
    6.7–17.8 vs. 22.2; heuristic 30.4), with 2–3× more clashes.

## Q4. How does SALT perform under coupled agent dynamics?

Same official grid, noise, targets, rollout code and checkpoints. Only the grid class adds
physical blocking: agents cannot share cells, and arrived agents freeze in place as obstacles.

| Method (individual noise, p = 0.1) | N = 7 | N = 14 | N = 21 |
|---|---|---|---|
| SALT-Q, decoupled dynamics | 100% | 100% | 100% |
| SALT-Q, coupled dynamics | 93.7% | 86.6% | 78.6% |
| SALT-PPO, coupled | 96.0% | 88.3% | 76.8% |
| SALT-Q retrained on coupled experience (3 seeds), coupled | 91.3% | 84.1% | 77.4% |
| Manhattan OT + PIBT controller (coupling-aware) | 95.4% | 88.4% | 83.4% |

* Reach falls and travel time rises by 7–19 steps as the fleet grows.
* It is **worst without noise** (69.3% reach at N = 14, p = 0): deterministic greedy policies stay
  stuck behind frozen agents forever, while random slips sometimes free them.
* The failure is **structural**. Agents that arrive first wall off the remaining targets
  (failure figure), so the *order* of arrivals is part of the decision. Neither the separation
  bound nor any static OT assignment represents order.

## Q5. Does Discrete MBD outperform classical search under matched budgets?

* **On generic unconstrained problems, against other generic samplers:** yes. The official code is
  best or tied-best in 7 of 8 Table-I settings we reran (SMC +0.29% in the other).
* **On assignment objectives:** no.
  * At 102,400 evaluations on J_cpl with n = 16, MBD is 15.0% (priority encoding) and 19.1%
    (direct) from the best known solution. CEM with the same priority encoding reaches 10.0%,
    simulated annealing warm-started from Hungarian 0.9%, and local swap 9.8% after under 800
    evaluations. CP-SAT proves optimality only up to n = 8 (23% of n = 16 instances within 120 s).
  * At n = 32 with 10k evaluations, direct MBD is 188% from the best solution; local swap reaches
    1.2% in 0.2 s.
* **Wall clock:** MBD is fast only on a GPU (0.01–0.36 s per solve vs. 3.8–90 s on one CPU thread).
* Because J_cpl is miscalibrated (Q2), a better J_cpl optimum does not give a better realised
  outcome (MBD's J_cpl solutions are 2–4.5% worse than Hungarian when executed).

## Q6. Which failure cases remain unresolved?

1. **Controller deadlocks behind long-lived obstacles.** Broken-down agents and dynamic obstacles
   block the only distance-reducing move, and PIBT's static BFS heuristic never prefers stepping
   away. Stuck agents occur in 23–53% of episodes (rising with fleet size), 48% on dynamic-obstacle
   maps. No assignment method fixes this.
2. **Order-dependent target occupancy** (SALT under blocking).
3. **The noise × congestion interaction:** 40–69% of completion time at p = 0.25. No deterministic
   surrogate models it and no decoupled cost-to-go represents it.
4. **Uncoordinated decentralised assignment:** MARL collapses to a greedy rule, 62% of its
   decisions need repair, and it is unstable across seeds.
5. **Exact coupled optimisation stops scaling** at about 16 agents. Building pairwise interaction
   terms costs O((nm)²) per decision.
6. **Learned components do not transfer:** tabular cost-to-go is map-specific, and MARL is tied to
   its team size.

## Headroom: what is and is not established

* **Established:** 21–23 points of reach lost by SALT under coupling, which neither retraining nor
  a coupled controller recovers. 3–7% losses caused by miscalibrated congestion surrogates.
  40–69% of completion time attributable to noise × congestion.
* **Not established:** how much of that noise and congestion delay an assignment layer could
  recover in dynamic MAPD. We did not compute an oracle bound, such as a hindsight-optimal
  assignment with the noise known in advance, or the best of K sampled assignments evaluated by
  simulation with common random numbers. **That is the recommended first measurement before
  committing to a method design.** If the oracle gap at moderate density is only a few percent,
  the case for a new method should rest on the coupled, order-dependent regime (Q4) and on
  overload robustness, not on average throughput.

## Requirements for a new method (derived, not proposed)

An assignment layer whose transport cost is:
1. **(a) stochastic and calibrated** to realised completion times under the actual controller and
   noise, including the noise × congestion interaction;
2. **(b) whole-task:** delivery leg, deadlines and lateness;
3. **(c) order-aware:** captures arrival sequencing and terminal occupancy;
4. **(d) cheap and feasible by construction**, so that it can be optimised per decision at ≥32 agents
   (structured warm starts beat uniform-prior sampling);
5. **(e) transferable** across maps and fleet sizes.

This report deliberately stops here; no method is proposed.
