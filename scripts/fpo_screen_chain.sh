#!/bin/bash
# FPO configuration screening (1000 batches, seed 0, pooled noise); choice made on validation seeds only.
cd "$(dirname "$(readlink -f "$0")")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=envs/main/bin/python
PP='"fpo_ratio":"per_sample","neg_adv":"spo","cfm_clamp":10,"optimizer":"adamw","weight_decay":1e-4,"betas":[0.9,0.95],"clip_eps":0.05,"n_mc":16'
run() {  # tag cfg_json
  $PY scripts/run_fpo_salt.py train --tag $1 --algo fpo --batches 1000 --seed 0 --cfg_json "$2" > logs/fpo_salt_$1.log 2>&1 && \
  $PY scripts/run_fpo_salt.py val --tag $1 >> logs/fpo_salt_$1.log 2>&1 && echo "DONE $1" || echo "FAILED $1"
}
run screenA_fpo_c05 '{"clip_eps":0.05,"lr_actor":1e-4,"n_mc":16}' &
run screenB_fpopp_salt "{$PP,\"lr_actor\":1e-4}" &
run screenC_fpopp_mb "{$PP,\"lr_actor\":1e-4,\"ppo_epochs\":16,\"minibatches\":4}" &
run screenD_fpopp_lr3e4 "{$PP,\"lr_actor\":3e-4}" &
wait
echo SCREEN_DONE
