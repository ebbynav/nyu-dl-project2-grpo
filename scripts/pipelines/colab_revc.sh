#!/usr/bin/env bash
# Dec 10: does writing every carry and borrow (style revc) beat rev on held-out questions? Three SFT arms in parallel
# on one Colab A100 (SFT and HF inference only, no vLLM): revc on folds 0 and 1 (seed 0), compared with the existing
# rev seed-0 arms, and rev seed 1 on fold 0 as the seed-variance control. `colab.py sh` passes no environment, so
# STYLE and SEED are set here. Outputs -> runs/arms_out/{f0_revc,f1_revc,f0_rev1}.
# usage: bash scripts/pipelines/colab_revc.sh
set -uo pipefail
mkdir -p runs/scr
STYLE=revc SEED=0 bash scripts/pipelines/fold_arm.sh revc 0 > runs/scr/f0_revc.log 2>&1 &
STYLE=revc SEED=0 bash scripts/pipelines/fold_arm.sh revc 1 > runs/scr/f1_revc.log 2>&1 &
STYLE=rev SEED=1 bash scripts/pipelines/fold_arm.sh rev1 0 > runs/scr/f0_rev1.log 2>&1 &
wait
for l in f0_revc f1_revc f0_rev1; do
  echo "=== $(date -u +%H:%M:%S) arm $l"
  grep -E "^=== |^accuracy|questions with|^   p=|pass@1" "runs/scr/$l.log" | cut -c1-300
done
echo "=== $(date -u +%H:%M:%S) done"
