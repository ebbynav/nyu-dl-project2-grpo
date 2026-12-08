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
SUBMIT=${SUBMIT:-1} bash scripts/hpc/finish_setup.sh
echo "progress: bash $PROJ/scripts/hpc/status.sh    results: bash $PROJ/scripts/hpc/collect.sh"
