#!/bin/bash
# Pack results for download: everything under runs/ except checkpoints, the input files from the bundle and Slurm noise.
#   bash scripts/hpc/collect.sh     -> hpc_results_<time>.tar in the project folder
# Download it with the Open OnDemand file browser; on the Mac, `tar -xf hpc_results_*.tar` in the repo.
cd "$(dirname "$0")/../.."
out=hpc_results_$(date +%m%d-%H%M).tar
tar -cf "$out" --exclude='checkpoint-*' --exclude-from=<(tar -tf p2_inputs.list 2>/dev/null) runs
echo "$out: $(du -h "$out" | cut -f1)"
