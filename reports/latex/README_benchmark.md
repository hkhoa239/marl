# Benchmark report (LaTeX)

`benchmark_report.tex` is the paper-style report for this repository's experimental foundation
(stochastic OT / MARL / diffusion baselines for multi-agent task allocation). It uses the same
template class (`style.cls`, unchanged) and preamble conventions as `paper.tex`. The DIEM files
(`paper*.tex`, `custom.bib`, `generated/`, `figure/`) are untouched.

| File | Contents |
|---|---|
| `benchmark_report.tex` | report: problem setting (SALT-style population OT, coupled MAPD, J_add / J_cpl, learned cost-to-go, Discrete MBD, MARL), benchmarks and metrics, reproductions, Experiments 2–5, SALT under coupling, OOD, failure cases, research-gap answers, appendix |
| `bench.bib` | bibliography (2025–2026 arXiv metadata verified) |
| `generated_bench/*.tex` | tables and number macros, written by `scripts/build_latex_report.py`; do not edit by hand |
| `figure_bench/*.png` | figures copied from `results/plots/` by the same script (plus the map gallery) |
| `texmf/`, `texmf-var/`, `texmf-config/` | local TeX tree with `babel-latin` (TL2021 v4.0), `fontawesome5` and `inconsolata`, which the system TeX Live lacks; font maps registered with `updmap-user` in this tree only |
| `latexmkrc` | points `TEXMFHOME/TEXMFVAR/TEXMFCONFIG` at the local tree (also lets `paper.tex` compile locally) |

## Rebuild

```bash
bash scripts/rebuild_report.sh          # refresh analyses + tables + figures, then latexmk
```

Cells shown in red (`\pend`) depend on runs that were still in progress when the PDF was built
(SALT pilot seeds, EPyMARL on MAPD / TA-RWARE, OOD splits, sweep). Re-running the script fills them in.
Prose numbers that can change are macros in `generated_bench/numbers.tex`.
