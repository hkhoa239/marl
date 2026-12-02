#!/bin/bash
# Pack the large raw data that is not in git (see .gitignore) into transfer/data_bundle.tar.
# On the new machine: copy the tar to the repo root and run  tar xf data_bundle.tar
cd "$(dirname "$(readlink -f "$0")")/.."
mkdir -p transfer
find results/raw/salt \( -name "*_metrics.json" -o -name "eval_trajectories*.json" -o -name "*.npy" -o -name "*.png" \) \
     -print > transfer/files.txt
find results/raw/epymarl -name "*.th" -print >> transfer/files.txt
find datasets/trajectories -type f -print >> transfer/files.txt
tar cf transfer/data_bundle.tar -T transfer/files.txt
echo "wrote transfer/data_bundle.tar ($(du -h transfer/data_bundle.tar | cut -f1), $(wc -l < transfer/files.txt) files)"
