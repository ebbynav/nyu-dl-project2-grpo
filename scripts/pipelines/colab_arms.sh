#!/usr/bin/env bash
# Dec 10 (HPC A100 nodes failing to boot): the rev arms on folds 0 and 1 and retry arm r1 in parallel on one Colab
# A100. SFT and HF inference only, no vLLM: the Dec 9 VM died minutes after two SFT arms started beside a vLLM GRPO
# job. Then the chunk3ns fold-0 sampled-accuracy control (adapter uploaded from runs/fmt_f0_out/c3ns).
# Outputs -> runs/arms_out/{f0_rev,f1_rev} and runs/retry_f0_out/{r1,c3ns}.
# usage: bash scripts/pipelines/colab_arms.sh
set -uo pipefail
mkdir -p runs/scr
STYLE=rev bash scripts/pipelines/fold_arm.sh rev 0 > runs/scr/f0_rev.log 2>&1 &
STYLE=rev bash scripts/pipelines/fold_arm.sh rev 1 > runs/scr/f1_rev.log 2>&1 &
bash scripts/pipelines/retry_arm.sh r1 1 > runs/scr/f0_r1.log 2>&1 &
wait
for l in f0_rev f1_rev f0_r1; do
  echo "=== $(date -u +%H:%M:%S) arm $l"
  grep -E "^=== |^accuracy|questions with|^   p=|pass@1" "runs/scr/$l.log" | cut -c1-300
done
bash scripts/pipelines/samp15.sh runs/fmt_f0_out/c3ns/adapter fold0 runs/retry_f0_out/c3ns
echo "=== $(date -u +%H:%M:%S) done"
