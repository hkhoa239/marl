#!/bin/bash
# Stage 1 of the FPO version: robot policies on SALT's grid (full SALT budget, 5000 x 64 episodes x 7 agents),
# each followed by SALT's official evaluation.  One CPU core per run (numpy rollouts), small GPU footprint.
cd "$(dirname "$(readlink -f "$0")")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=envs/main/bin/python
mkdir -p logs results/raw/fpo_salt
run() {  # tag algo levels seed
  $PY scripts/run_fpo_salt.py train --tag $1 --algo $2 --levels $3 --seed $4 > logs/fpo_salt_$1.log 2>&1 && \
  $PY scripts/run_fpo_salt.py eval --tag $1 >> logs/fpo_salt_$1.log 2>&1 && echo "DONE $1" || echo "FAILED $1"
}
run ppo_p0.1_s0_check ppo 0.1 0 &
for s in 0 1 2; do
  run fpo_pooled_s$s fpo 0,0.1,0.25 $s &
  run ppo_pooled_s$s ppo 0,0.1,0.25 $s &
done
wait
echo FPO_STAGE1_DONE
