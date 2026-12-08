#!/usr/bin/env bash
# Fold-0 comparison of scripted-trace variants (train without fold 0 -> fold 0 and validation), outputs collected
# into runs/<name>_out for colab.py fetch.  usage: bash scripts/pipelines/scr_variants.sh "NAME:STYLE:EPOCHS:LORA ..."
set -uo pipefail
for v in ${1:-c2e4:chunk2:4:all_r1 c2e8:chunk2:8:all_r1}; do
  IFS=: read -r name style epochs lora <<< "$v"
  STYLE=$style EPOCHS=$epochs LORA=$lora bash scripts/pipelines/scripted.sh "runs/scr/f0_$name" train_nofold0 fold0 validation
  bash scripts/pipelines/collect.sh "runs/scr/f0_$name" "scr_f0_${name}_out"
done
