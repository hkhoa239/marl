#!/bin/bash
# Selected FPO configuration (FPO++ stabilisers, results/raw/fpo_salt/fpo_config_selection.json) at SALT's full
# budget, 3 seeds, pooled noise; then SALT's official test evaluation (OT on -V = "SALT-FPO"), the CSDT-FPO
# validation fit and the CSDT-FPO test evaluation with blocking.
cd "$(dirname "$(readlink -f "$0")")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=envs/main/bin/python
CFG='{"fpo_ratio":"per_sample","neg_adv":"spo","cfm_clamp":10,"optimizer":"adamw","weight_decay":1e-4,"betas":[0.9,0.95],"clip_eps":0.05,"n_mc":16,"lr_actor":1e-4,"ppo_epochs":16,"minibatches":4}'
run() {  # seed
  t=fpopp_pooled_s$1; L=logs/fpo_salt_$t.log
  $PY scripts/run_fpo_salt.py train --tag $t --algo fpo --batches 5000 --seed $1 --cfg_json "$CFG" > $L 2>&1 || { echo "FAILED train $t"; return; }
  $PY scripts/run_fpo_salt.py eval --tag $t >> $L 2>&1 || { echo "FAILED eval $t"; return; }
  $PY scripts/run_csdt_fpo.py fit --tag $t --workers 3 > logs/csdt_fpo_$t.log 2>&1 || { echo "FAILED fit $t"; return; }
  for p in 0.0 0.1 0.25; do
    $PY scripts/run_csdt_fpo.py eval --tag $t --p $p >> logs/csdt_fpo_$t.log 2>&1 || { echo "FAILED csdt eval $t $p"; return; }
  done
  echo "DONE $t"
}
for s in 0 1 2; do run $s & done
wait
echo FPO_FULL_DONE
