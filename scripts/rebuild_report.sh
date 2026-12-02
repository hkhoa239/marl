#!/usr/bin/env bash
# Refresh every analysis table/plot from results/raw and rebuild reports/latex/benchmark_report.pdf.
# Safe to run while experiments are still going: unfinished cells render as red "pending".
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=envs/main/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
$PY scripts/aggregate_salt.py >/dev/null 2>&1 || echo "aggregate_salt failed"
$PY scripts/analyze_mapd.py exp2 exp3 sweep ood scaling >/dev/null 2>&1 || echo "analyze_mapd failed"
$PY scripts/plot_marl_curves.py >/dev/null 2>&1 || echo "plot_marl_curves failed (no runs yet?)"
$PY scripts/build_latex_report.py | grep -E "FAILED|wrote" || true
cd reports/latex
latexmk -pdf -interaction=nonstopmode -halt-on-error benchmark_report.tex >/dev/null 2>&1 \
  && echo "OK: $(pwd)/benchmark_report.pdf ($(pdfinfo benchmark_report.pdf | awk '/Pages/{print $2}') pages, $(cat generated_bench/*.tex | grep -o '\\pend' | wc -l) pending cells)" \
  || { echo "LaTeX failed:"; grep -E '^!' -A3 benchmark_report.log | head; }
