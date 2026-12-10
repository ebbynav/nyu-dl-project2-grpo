#!/usr/bin/env bash
# Dec 10: does writing every carry and borrow (style revc) beat rev on held-out questions? Three SFT arms in parallel
# on one Colab A100 (SFT and HF inference only, no vLLM): revc seed 0 on fold 1 and revc seed 1 on folds 0 and 1,
# compared with the existing rev arms (seed 0 on folds 0 and 1, seed 1 on fold 0 from NYU HPC). revc seed 0 on fold 0
# runs on the Mac (runs/arms_out/f0_revc_mac). `colab.py sh` passes no environment, so STYLE and SEED are set here.
# Outputs -> runs/arms_out/{f1_revc,f0_revc1,f1_revc1}.
# usage: bash scripts/pipelines/colab_revc.sh
set -uo pipefail
mkdir -p runs/scr
STYLE=revc SEED=0 bash scripts/pipelines/fold_arm.sh revc 1 > runs/scr/f1_revc.log 2>&1 &
STYLE=revc SEED=1 bash scripts/pipelines/fold_arm.sh revc1 0 > runs/scr/f0_revc1.log 2>&1 &
STYLE=revc SEED=1 bash scripts/pipelines/fold_arm.sh revc1 1 > runs/scr/f1_revc1.log 2>&1 &
wait
for l in f1_revc f0_revc1 f1_revc1; do
  echo "=== $(date -u +%H:%M:%S) arm $l"
  grep -E "^=== |^accuracy|questions with|^   p=|pass@1" "runs/scr/$l.log" | cut -c1-300
done
echo "=== $(date -u +%H:%M:%S) done"
