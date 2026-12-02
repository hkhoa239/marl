#!/bin/bash
# PPO control runs with the same loop: pooled noise (3 seeds) and one single-level run (p = 0.1) that checks the
# loop against SALT's own PPO; each followed by SALT's official test evaluation.
cd "$(dirname "$(readlink -f "$0")")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=envs/main/bin/python
run() {  # tag levels seed
  $PY scripts/run_fpo_salt.py train --tag $1 --algo ppo --levels $2 --seed $3 > logs/fpo_salt_$1.log 2>&1 && \
  $PY scripts/run_fpo_salt.py eval --tag $1 >> logs/fpo_salt_$1.log 2>&1 && echo "DONE $1" || echo "FAILED $1"
}
run ppo_p0.1_s0_check 0.1 0 &
for s in 0 1 2; do run ppo_pooled_s$s 0,0.1,0.25 $s & done
wait
echo PPO_DONE
