#!/bin/bash
# Simulator-blind CSDT-SP, full fair protocol (new_method_requirements.md).
#   chain A (GPU, ~1 core):  fit -> static assign -> val_dyn lateness grid -> freeze -> test episodes
#   chain B (CPU, 12 cores): static realise -> SALT fit -> SALT decoupled -> SALT coupled -> milestones
cd "$(dirname "$(readlink -f "$0")")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=envs/main/bin/python
F=results/raw/csdt_fair
mkdir -p $F logs

chain_a() {
  $PY scripts/run_csdt_fair.py fit || return 1
  $PY scripts/run_csdt_fair.py static_assign || return 1
  touch $F/.static_assigned
  V='{"SPF_l0.0": {"kind": "sp_fair", "w_late": 0.0}, "SPF_l0.25": {"kind": "sp_fair", "w_late": 0.25},
      "SPF_l0.5": {"kind": "sp_fair", "w_late": 0.5}, "SPF_l1.0": {"kind": "sp_fair", "w_late": 1.0}}'
  $PY scripts/run_csdt_exp.py --part episode --splits val_dyn --variants SPF_l0.0,SPF_l0.25,SPF_l0.5,SPF_l1.0 \
      --batch 66 --episode_out ../csdt_fair/episode_val_dyn.jsonl --variant_json "$V" || return 1
  $PY scripts/run_csdt_fair.py select_late || return 1
  $PY -c "import json,sys; c=json.load(open('$F/mapd_config.json')); sys.exit(0 if c['frozen_at'] else 1)" || return 1
  V='{"SPF": {"kind": "sp_fair"}, "SPF0": {"kind": "sp_fair", "beta_zero": true}}'
  for split in ood_demand sweep id_test; do
    $PY scripts/run_csdt_exp.py --part episode --splits $split --variants SPF,SPF0 --batch 50 \
        --episode_out ../csdt_fair/episode_test.jsonl --variant_json "$V" || return 1
  done
  echo CHAIN_A_DONE
}

chain_b() {
  until [ -f $F/.static_assigned ]; do sleep 10; done
  $PY scripts/run_csdt_fair.py static_realize --workers 12 || return 1
  $PY scripts/run_csdt_fair.py salt_fit --workers 12 || return 1
  $PY scripts/run_csdt_fair.py salt_decoupled --workers 9 || return 1
  $PY scripts/run_csdt_fair.py salt_coupled || return 1
  $PY scripts/run_csdt_fair.py salt_milestones || return 1
  echo CHAIN_B_DONE
}

rm -f $F/.static_assigned
chain_a > logs/csdt_fair_a.log 2>&1 &
chain_b > logs/csdt_fair_b.log 2>&1 &
wait
echo FAIR_ALL_DONE
