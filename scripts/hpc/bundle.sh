#!/bin/bash
# On the Mac: code, data and the input runs (RFT traces, adapters) for NYU HPC, plus the job list.
#   bash scripts/hpc/bundle.sh runs/p1/rft_decomp/data.jsonl runs/p1/rft_decomp/stats.json runs/p1/sft_all_r1/adapter
# -> hpc_upload/p2_bundle.tar. Upload it with the Open OnDemand file browser, then run bootstrap.sh (see that file).
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p hpc_upload
printf '%s\n' "$@" > p2_inputs.list
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs --exclude='__pycache__' --exclude='checkpoint-*' \
    -cf hpc_upload/p2_bundle.tar src scripts requirements.txt requirements-gpu.txt data p2_inputs.list "$@"
rm p2_inputs.list
echo "hpc_upload/p2_bundle.tar: $(du -h hpc_upload/p2_bundle.tar | cut -f1)"
tar -tf hpc_upload/p2_bundle.tar | grep -v '^src/\|^scripts/' | head -20
