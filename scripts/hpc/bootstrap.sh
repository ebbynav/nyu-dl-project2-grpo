#!/bin/bash
# One command on NYU HPC: unpack the bundle made on the Mac by scripts/hpc/bundle.sh, build the environment once,
# download the model, and submit the jobs in the bundle's job list. In an Open OnDemand Jupyter terminal, in the
# folder where p2_bundle.tar was uploaded:
#
#   tar -xOf p2_bundle.tar scripts/hpc/bootstrap.sh | bash
#
# Job list lines (scripts/hpc/jobs.txt):  NAME|SHELL COMMAND     (# comments). SUBMIT=0 skips submission.
set -euo pipefail
BUNDLE=${BUNDLE:-$PWD/p2_bundle.tar}
if [ -z "${PROJ:-}" ]; then
    if [ -d "/scratch/$USER" ] && [ -w "/scratch/$USER" ]; then PROJ=/scratch/$USER/dl2; else PROJ=$HOME/dl2; fi
fi
echo "project folder: $PROJ"
mkdir -p "$PROJ"
tar -C "$PROJ" -xf "$BUNDLE"
cd "$PROJ"
mkdir -p runs/hpc
PROJ=$PROJ bash scripts/hpc/setup_env.sh
singularity exec --overlay env/overlay.ext3:ro env/image.sif /bin/bash -c \
    "source /ext3/env.sh && export HF_HOME=$PROJ/env/hf && cd $PROJ && \
     python -c \"from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-0.5B-Instruct')\" > /dev/null && \
     python -m src.lora"
[ "${SUBMIT:-1}" = 1 ] && bash scripts/hpc/resubmit.sh
squeue --me
echo "progress: bash $PROJ/scripts/hpc/status.sh    results: bash $PROJ/scripts/hpc/collect.sh"
