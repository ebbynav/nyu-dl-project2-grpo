#!/usr/bin/env bash
# Near-miss comparison (scripts/margins.py) of the fold-0 SFT variants on fold 0 and validation, then a sampling-
# temperature scan of the chunk3 model on its own training questions, to pick a GRPO temperature with reward variance.
# Needs runs/grab_f0 (colab.py putdir runs/grab_f0). usage: bash scripts/pipelines/near_miss_f0.sh RUN_NAME
set -uo pipefail
N=$1; G=runs/grab_f0
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
stage "near-misses on fold0 and validation"
python -u scripts/margins.py --adapter $G/scr__f0_c2e8__sft/adapter --adapter $G/scr__f0_c3e8__sft/adapter \
  --adapter $G/scr__f0_c3e12__sft/adapter --split fold0 --split validation --batch-size 16
stage "temperature scan on the training questions (train_nofold0)"
python -u scripts/margins.py --adapter $G/scr__f0_c3e12__sft/adapter --split train_nofold0 --batch-size 16 --show 20
mkdir -p "runs/$N" && for d in $G/*/; do b=$(basename "$d"); for j in "$d"adapter/margins_*.json; do cp "$j" "runs/$N/${b}_$(basename "$j")"; done; done
stage done
