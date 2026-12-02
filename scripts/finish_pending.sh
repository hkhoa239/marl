#!/usr/bin/env bash
# Detached finisher: waits for the running training launchers, then runs every remaining
# evaluation / dataset / report step.  Safe to re-run (all steps skip finished work).
#   setsid nohup bash scripts/finish_pending.sh > results/raw/finish_pending.log 2>&1 < /dev/null &
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=envs/main/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
log() { echo "[$(date '+%F %T')] $*"; }
wait_for() {  # wait until no process matches the pattern
  while pgrep -f "$1" >/dev/null; do sleep 120; done
}

# 1) MARL on Benchmark B: evaluate every trained policy in our harness, add MAPPO trajectories to the dataset
log "waiting for EPyMARL MAPD training (stage mapd_all)"
wait_for "epymarl_jobs.py --stage mapd_all"
log "evaluating MARL policies on id_test"
POLS=""
for a in mappo ippo qmix vdn; do for s in 0 1 2; do POLS="$POLS,marl:$a:$s"; done; done
$PY scripts/run_mapd_eval.py --exp exp3 --split id_test --policies "${POLS#,}" --workers 3 --chunk 100
log "evaluating MARL seed-0 policies on OOD splits with <= 8 agents"
for sp in ood_noise ood_demand ood_map; do
  $PY scripts/run_mapd_eval.py --exp exp4 --split $sp --policies marl:mappo:0,marl:ippo:0 --workers 2 --chunk 50
done
log "generating MAPPO offline trajectories (train split, <= 8 agents)"
$PY scripts/generate_trajectories.py --splits train --policies marl:mappo:0 --workers 4

# 2) SALT: wait for the pilot (incl. orphaned runs from the first launcher), then re-run coupled evaluation
log "waiting for SALT pilot runs"
wait_for "salt_jobs.py --stage pilot_salt"
wait_for "run_salt_official.py"
log "re-running SALT coupled-dynamics evaluation with all pilot seeds"
cp results/raw/salt_coupled/eval.jsonl "results/raw/salt_coupled/eval_before_finish_$(date +%s).jsonl" 2>/dev/null
$PY scripts/salt_coupled.py eval --workers 4

# 3) TA-RWARE MARL
log "waiting for TA-RWARE MARL"
wait_for "epymarl_jobs.py --stage tarware_pilot"

# 4) final report
log "rebuilding report"
bash scripts/rebuild_report.sh
log "ALL DONE"
