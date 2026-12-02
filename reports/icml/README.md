# ICML 2026 submission: Controller-Consistent Stochastic Transport

`paper.tex` uses the ICML 2026 style. Every table body (`generated/*.tex`) and every figure
(`figures/*.pdf`) is computed from the raw results under `results/`, so no number is typed by hand.

## Fair protocol (new_method_requirements.md, R10)

CSDT-SP never receives the noise level, the noise type or the simulator's noise rule. It uses a generic
noise model with one fitted parameter `p_hat` and one set of encounter coefficients per benchmark, fitted
on validation data pooled over all noise conditions. The lateness term was chosen on validation episodes.
The configuration was frozen (`frozen_at` in `results/raw/csdt_fair/*_config.json`) before any test run.
Results of methods that read the true noise level or the true simulator (the earlier CSDT-SP and the
rollout oracle) were removed from the project.

## Rebuild

From the repository root, run the protocol once (about 30 minutes on one GPU and 12 CPU cores):

```bash
scripts/csdt_fair_chain.sh          # fit -> validation choices -> freeze -> test runs (results/raw/csdt_fair/)
```

Then regenerate the tables and figures. Matplotlib's PGF backend with pdflatex and Times gives Type-1 fonts.

```bash
envs/main/bin/python reports/icml/find_example.py      # Figure 1 instance (fixed selection rule, see script)
envs/main/bin/python reports/icml/make_assets.py       # tables, Figures 1-3, results/tables/csdt_fair_summary.json
envs/main/bin/python reports/icml/make_moves_figs.py   # appendix: robot-move replays for the three benchmarks
```

Then compile:

```bash
cd reports/icml
pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper
```

## Contents

* `refs.bib`: bibliography. The phase-1 entries were copied from `reports/latex/bench.bib`, whose
  arXiv metadata was verified; the rest are standard references.
* `figures/example_instance.json`: the Figure 1 search result. `fig_idx` is chosen by a rule that does not
  look at realised outcomes: among the 8 largest-disagreement instances, the one where expected travel time
  most strongly prefers the other assignment.
* The main body must stay within 8 pages. The appendix holds all proofs, the fluid formulation (negative
  result), implementation and benchmark details, and the full result tables.
