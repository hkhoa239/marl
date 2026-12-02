# Literature review: OT, MARL, diffusion and classical methods for stochastic multi-agent task allocation

All links, arXiv metadata and repositories below were verified on 2026-12-01 (arXiv abstract pages,
`git ls-remote`). PDFs are in `papers/`, code in `external/` (commit hashes in
`reports/environment_report.md`).

| Ref | arXiv / venue | Authors | Code (verified) | Role here |
|---|---|---|---|---|
| SALT | 2611.09644 (6 Nov 2026) | Pezzetti, Lanzetti, Terpin, Dörfler, Ramponi | lucia-pezzetti/SALT @09a4bd45 | primary baseline |
| EPyMARL | 2006.07869 (NeurIPS D&B 2021) | Papoudakis, Christianos, Schäfer, Albrecht | uoe-agents/epymarl @cbc38c09 | MAPPO/IPPO/QMIX/VDN |
| TA-RWARE | (repo; paper arXiv 2212.11498) | Krnjaic, Steleac, et al. | uoe-agents/task-assignment-robotic-warehouse @6109c33f | Benchmark C |
| LifelongTA | 2508.05890 (7 Aug 2025) | Y. Zhang, Z. Chen, Harabor, Le Bodic, Stuckey | YueZhang-studyuse/LifelongTA @5d6a5202 | flow-based assignment |
| Discrete MBD | 2611.13382 (9 Nov 2026) | H. Lee, Vielmetti, X. Wang, Panagou | joonlee16/discrete-mbd @04898e78 | diffusion optimiser |
| OptiFlow | 2609.15883 (14 Sep 2026) | Shon, Choi, Jeon, J. Lee | Yonsei-DILLab/OptiFlow @d54ad736 | math reference |
| QDFM | 2602.06138 (5 Feb 2026) | F. N. Khan, Nahim, Huang, Yang, Ju | FairozNowerKhan/QDFM @35ebe68c | math reference |
| Discrete Flow Matching | 2407.15595 (NeurIPS 2024) | Gat, Remez, Shaul, Kreuk, Chen, Synnaeve, Adi, Lipman | (none listed) | math reference |
| TP / TPTS | 1705.10868 (AAMAS 2017) | H. Ma, J. Li, T. K. S. Kumar, S. Koenig | (none) | MAPD baselines |

Note: the task text calls 1705.10868 "Token Passing and Task Swaps"; its actual title is
*Lifelong Multi-Agent Path Finding for Online Pickup and Delivery Tasks*. It introduces TP and TPTS.

---

## 1. SALT — a separation principle for cooperative MARL (primary baseline)

**Problem class.** N homogeneous agents with *decoupled* noisy dynamics
s^i_{t+1} = f_t(s^i_t, a^i_t, w^i_t), agent-level stage costs, and a population-level terminal
cost that is an optimal-transport (OT) cost K[c](μ_T, ν) between the final empirical
distribution and a target distribution ν. Three noise models: *individual* (independent draws),
*local* (agents in the same state–action pair share a draw), *global* (one draw for everyone).

**Result (Thm 3.1).** The population cost-to-go is **upper-bounded** by an OT problem whose
transport cost is the target-conditioned single-agent cost-to-go j_t(s, z) ("noise averaged
out"). The bound is exact for deterministic dynamics. Part II turns the bound into a deployable
policy: solve OT with ĵ_t, then each agent follows π(·|s, z). Corollary 3.3 carries the bound to N
agents and N targets, where the OT reduces to a linear assignment problem (Hungarian, O(N³)).

**Algorithm (Alg. 1).** Train a shared target-conditioned learner (tabular Q, DDQN, PPO, A2C).
Each episode assigns targets by OT on ĵ_0 with probability 1-α_k, otherwise at random, then
keeps the assignment fixed. Trajectories of all agents are pooled. At deployment the OT is
re-solved every step with ĵ_t (online assignment).

**Assumptions to stress-test (paper §6 "Limitations" + App. E).**
1. *Decoupled dynamics* ("ruling out settings with strong interactions, collisions, or
   non-transport objectives"). App. E bounds the loss under *weak* coupling by
   Σ_τ(δ_τ + L_{τ+1} ε^f_τ). This term does not vanish when agents physically block each other.
2. A *transport-type terminal objective*, with no deadlines, sequencing, pickup→delivery
   precedence, or arrivals over time.
3. One target per agent, fixed target set per episode, and homogeneous agents.
4. The single-agent learner must generalise over the whole target space.

**Official grid-world protocol (verified in paper App. F.1, Tables 2–4, and in code).**
11×30 grid, T=100, N=7 agents, 7 targets sampled uniformly from columns 20–29, starts in column 0,
5 actions, slip probability p ∈ {0, 0.1, 0.25} (the code default also includes 0.05), noise
∈ {individual, local, global}. Stage cost 1 per active step. MARL baselines add the terminal OT
cost (Manhattan); SALT agents add the Manhattan distance to their assigned target. Goal bonus 0.
Budget: 320k episodes (2.24×10⁸ interactions); neural methods use 5000 batches × 64 episodes.
5 training seeds × 50 evaluation seeds (evaluation seed fixes starts, targets and the noise
stream). **Metrics:** reach rate, average travel time (time to target, horizon if unreached,
pooled over 250 rollouts), terminal empirical OT cost (mean Manhattan matching distance of final
positions), and sample efficiency (interactions to reach-rate milestones held for 10 consecutive
batches).

**Reported numbers (Fig. 2 / Fig. 6, used as reproduction targets).** SALT variants reach
≈100% everywhere with travel time 26.3 (p=0), 30.2–31.8 (p=0.1), 38.2–43.1 (p=0.25). MAPPO is at
45.2/48.7–50.1/56.2–56.8 with ≈80–85% reach, QMIX 57–67 (≈57–64%), VDN 67–74 (≈44–53%).

## 2. EPyMARL (Papoudakis et al.)

A benchmark of independent learners (IQL, IA2C, IPPO), centralised policy gradient (MADDPG,
COMA, MAA2C, MAPPO) and value decomposition (VDN, QMIX) under one codebase, with parameter
sharing on or off. Findings relevant here: sparse-reward coordination tasks (RWARE) favour
policy-gradient methods (IPPO/MAPPO) over value decomposition; QMIX and VDN struggle when
rewards are sparse and the joint action space is large. EPyMARL requires a **fixed team size**
and fixed-size action and observation vectors. Its `gymma` wrapper marks **all actions as
available**, so action masks must come from a custom wrapper (done here for TA-RWARE and MAPD).

## 3. TA-RWARE (Krnjaic et al., 2023 preprint; repository)

A warehouse with heterogeneous AGVs (carriers) and Pickers (loaders). Actions are *macro
actions*: a target location (shelf or goal). An internal A* plus a clash and stuck-recovery
routine moves agents. Rewards: AGV +1 per delivered requested shelf, Picker +0.1 per load or
unload assist, −0.001 per step. Metric: **pick rate** = deliveries × 3600 / (5 × episode
length). The official heuristic is a FIFO queue in which the closest free AGV and the zone's
Picker serve the oldest request. Two features make it a stress test for flat MARL: the large
masked macro-action space (55 actions on *tiny*) and AGV–Picker synchronisation (a pick needs
both agents at the same location). `reset()` returns observations only, not `(obs, info)`, and the
env uses the global `np.random` seed.

## 4. Flow-based task assignment for online MAPD (LifelongTA)

Online MAPD is decomposed into assignment plus lifelong MAPF (Guided-PIBT with LNS refinement,
built on the LoRR start-kit). Instead of a bipartite agent–task matrix with O(nm) shortest-path
costs, the assignment is a **min-cost flow on the map graph**: source → agent cells, grid edges,
task cells → sink. With unit edge costs this equals Hungarian on BFS distances but never builds
the cost matrix. **Congestion-aware edge costs** come in two forms: (i) *traffic* estimated from
the planner's guide paths, using convex costs (p_v = n_v² − 1 style), and (ii) *average
historical waiting*. Task swapping is allowed every timestep. Network simplex (LEMON) is used.
Results (Table 1, 1 s limit per timestep): flow beats greedy by up to ≈11%. The traffic variant
helps most in congested settings (Sortation-Large 16–20k agents, Warehouse-Small 400–600 agents),
while unit-cost flow can lose to greedy when re-planning guide paths after swaps blows the 1 s
budget. **Limitations relevant here:** deterministic execution with no action noise;
congestion enters only as a separable per-edge cost (the assignment's own induced congestion is
modelled through convex arcs, not through time-expanded interactions); and no deadlines.

## 5. Discrete Model-Based Diffusion (Discrete MBD)

A training-free, zeroth-order sampler for min_{y∈{0..K−1}^N} J(y). It runs the reverse process
of a uniform categorical diffusion (Austin et al. D3PM) whose score is *estimated from cost
samples*. At each step it (i) samples candidates around the iterate from Cat(x_i Q̄_iᵀ),
(ii) builds a softmax(−J/λ)-weighted estimate of x_0, (iii) combines it with the exact
categorical posterior q(x_{i−1}|x_i,x_0), and (iv) draws more samples, keeping the best of the
step. λ=1e-5 makes the weights near-greedy. The cosine schedule ends at ᾱ_M=1e-3, 75% of the
samples go to stage 1, and the budget is N_sample × N_diffuse evaluations (paper: 2048 × 100,
or ×350 for MRTA). **Constraint handling** for heterogeneous MRTA uses a *priority encoding* (one
priority level per robot–task pair) decoded greedily into a feasible plan. Penalty-based
handling is mentioned as the common alternative. Reported (Table I): MBD is best among
sampling-based optimisers (CEM, SMC, Rounded-MBD) in 17/18 unconstrained settings, at roughly
0.6 s on a GPU. **Observations from the code:** the repository also ships SA and LNS, which the
paper's unconstrained table does not report. Our reduced reproduction shows SMC/LNS tying MBD at
small sizes and SA close to MBD in the default example (`reports/reproduction_report.md`).
**Limitations:** deterministic objectives only (paper §VI lists stochastic objectives as future
work), and solutions are not sequential (each re-plan starts from a uniform prior; no warm start).

## 6. Token Passing (TP) and TP with Task Swaps (TPTS) (Ma et al., 2017)

Decoupled lifelong MAPD algorithms for *well-formed* instances (non-task endpoints exist for
parking). **TP:** a token holds all agents' paths. A free agent holding the token takes the
unassigned task with the smallest h-value (distance to pickup) whose endpoints are not path
endpoints of other agents, then plans a collision-free path with space-time A* against the token.
**TPTS:** an agent may also take a task already assigned to another agent (not yet picked up) if
it arrives earlier; the displaced agent then re-plans. Both are complete for well-formed
instances. TP scales to hundreds of agents; TPTS trades a little computation for better
service time. Neither models execution noise.

## 7. Mathematical references for future work (not reproduced)

* **OptiFlow (value-weighted OT + flow matching).** One-step flow policies for offline RL,
  trained by coupling reference-flow and one-step-policy action samples through *state-wise
  entropic OT*. The critic value sets the target priority and the action distance sets the
  transport cost, which avoids direct critic maximisation (OOD exploitation). Relevance: a
  template for using OT to *pair* candidate decisions with value-ranked targets rather than to
  assign agents.
* **QDFM (Q-weighted discrete flow matching).** Flow matching on continuous-time Markov chains
  for **discrete** actions, trained with a Q-weighted objective that, in an oracle single
  improvement step, recovers the KL-regularised Boltzmann policy. A *factorised conditional
  path* avoids the exponential joint action space in multi-agent settings. Relevance:
  discrete generative policies over joint assignments with value guidance.
* **Discrete Flow Matching (Gat et al.).** A general family of probability paths between
  discrete source and target distributions, sampled with learned posteriors (x- or
  ε-prediction) and scheduler-dependent paths; scaled to 1.7B parameters on code generation.
  Relevance: the generative backbone for learned (as opposed to training-free) discrete
  samplers. Discrete MBD's uniform-transition corruption is a special case of such paths.

## 8. Synthesis: what each family assumes, and where the benchmark can break it

| Assumption | Classical OT / Hungarian | Congestion-aware flow (LifelongTA) | SALT | MARL (EPyMARL) | Discrete MBD | TP/TPTS |
|---|---|---|---|---|---|---|
| additive agent–task costs | **yes** | separable edge costs + convex arcs | **yes** (learned ĵ) | no | no (any J) | greedy, additive |
| decoupled dynamics | implicit | no (congestion via costs) | **required** (theory) | no | n/a | no (reservations) |
| stochastic execution | no | no | **yes** (averaged) | yes | no (deterministic J) | no |
| dynamic arrivals / deadlines | re-solve | re-solve every step | no | yes | re-solve | yes (online) |
| fixed team size | no | no | no | **yes** | no | no |
| learned component | none | none | ĵ, π | full policy | none | none |

These assumptions motivate Experiments 2–6: additive vs coupled objectives, congestion and
arrival sweeps, SALT under physical coupling, OOD shifts in noise, maps, agent counts and
demand, and matched-budget comparison of sampling optimisers.
