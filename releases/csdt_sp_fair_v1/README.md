# CSDT-SP, fair version (v1, frozen 2026-12-02)

Controller-consistent stochastic transport with a **model-based** cost-to-go: for every robot–task pair, a
shortest-path Fokker–Planck chain under a generic noise model (an action fails with probability p̂ and is
replaced by a uniformly random action among the five). The planner never receives the noise level, the
noise type or the simulator's noise rule (`reports/new_method_requirements.md`, R10).

This folder is a frozen copy of the files that define, run and report this version, with SHA-256
checksums in `MANIFEST.sha256`. It is a record, not a standalone package: the code imports the rest of the
repository (`src/environments`, `src/planning`, datasets). To rerun, use the repository with these files in
place and run `scripts/csdt_fair_chain.sh`, then the three asset scripts listed in `reports/icml/README.md`.

## Frozen configuration

| Benchmark | kernel | p̂ | β_v | β_h | β_p | lateness w | frozen at |
|---|---|---|---|---|---|---|---|
| MAPD (static + lifelong) | generic | 0.10 | 0.20 | 8.81 | = β_v | 0 | 2026-12-02 16:16:11 |
| SALT grid world | generic | 0.15 | 0.01 | 0.00 | 24.8 | — | 2026-12-02 16:06:40 |

## Test results (paired with every baseline: same instances, same noise streams)

| Benchmark | CSDT-SP | Best other method |
|---|---|---|
| Static, n = 4 / 8 / 16 (total completion vs Hungarian) | −7.0 / −8.2 / −13.0% | whole-task Hungarian −6.7 / −7.5 / −10.8% |
| Lifelong overload (throughput vs Hungarian) | +5.2 ± 3.0% | +1.9% (SALT learned cost) |
| Lifelong congestion sweep | +2.6 ± 0.9% | +0.2% |
| Lifelong ID test | −0.1 ± 0.4% (n.s.) | at most +0.3% |
| SALT coupled reach (p = 0 / 0.1 / 0.25) | 100 / 100 / 99.9% | SALT-PPO 61.7 / 86.2 / 92.7% |
| SALT decoupled travel | ties SALT-PPO under noise; 0.6–1.3 steps slower at p = 0 | — |
| Interactions to hold 99% coupled reach | 4.2 × 10⁴ | SALT-PPO never (1.1–2.1 × 10⁷ decoupled) |

Open caveats are listed in `reports/new_method_requirements.md` §9.

## Contents

* `src/`, `scripts/`, `tests/`: method, protocol runner, tests (106 repository tests passed at freeze time).
* `results/raw/csdt_fair/`: frozen configs, validation fits, all test results; `results/tables/csdt_fair_summary.json`.
* `reports/icml/`: paper source, PDF, generated tables and figures, asset scripts, style files.
* `slides/`: the four-slide deck.
* `reports/new_method_requirements.md`: requirements R1–R10 and this version's status (§9).
