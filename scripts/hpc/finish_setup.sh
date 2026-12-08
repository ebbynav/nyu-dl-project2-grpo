#!/bin/bash
# Build or repair the environment (setup_env.sh skips finished steps), cache the model, check the stack, then submit
# scripts/hpc/jobs.txt (SUBMIT=0 skips that). Run from anywhere; bootstrap.sh calls it after unpacking the bundle.
set -euo pipefail
cd "$(dirname "$0")/../.."
PROJ=$PWD bash scripts/hpc/setup_env.sh
singularity exec --overlay env/overlay.ext3:ro env/image.sif /bin/bash -c \
    "source /ext3/env.sh && export HF_HOME=$PWD/env/hf && cd $PWD && \
     python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-0.5B-Instruct')\" > /dev/null && \
     python -m src.lora"
echo "environment ready"
if [ "${SUBMIT:-1}" = 1 ]; then bash scripts/hpc/resubmit.sh; fi
squeue --me
