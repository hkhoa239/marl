#!/bin/bash
# Keep a copy of the named runs' checkpoints every 250 batches (the trainer overwrites policy.pt every 50).
# Usage: fpo_ckpt_watch.sh tag1 tag2 ...   Exits when every named run has finished or failed.
cd "$(dirname "$(readlink -f "$0")")/.."
while true; do
  alive=0
  for tag in "$@"; do
    d=results/raw/fpo_salt/$tag; log=logs/fpo_salt_$tag.log
    [ -f $log ] || { alive=1; continue; }
    grep -q "TRAIN_DONE\|Traceback\|Error" $log && continue
    alive=1
    b=$(grep -o "batch [0-9]*/" $log | tail -1 | tr -dc 0-9)
    [ -n "$b" ] || continue
    if [ $((b % 250)) -eq 0 ] && [ ! -f $d/ckpt/policy_b$b.pt ]; then
      sleep 3; mkdir -p $d/ckpt; cp $d/policy.pt $d/ckpt/policy_b$b.pt
    fi
  done
  [ $alive -eq 0 ] && break
  sleep 5
done
echo WATCH_DONE
