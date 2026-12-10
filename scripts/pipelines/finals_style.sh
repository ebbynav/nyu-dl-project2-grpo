#!/usr/bin/env bash
# Submission candidates for one trace style, one phase per call, so each phase's outputs can be fetched before the
# next starts (the Dec 9 VM died mid-GRPO and took every unfetched output with it).
#   sft:      all-train SFT for seeds 0 and 1 in parallel (val eval, near-misses, test CSV; final_scripted.sh), then
#             sampled accuracy at T = 1.5 on validation for both (a selection metric with far more power than the
#             300 greedy answers) -> runs/PREFIX_s{0,1}_out/sft
#   grpo S:   GRPO T = 1.5 on all train from seed S's SFT adapter, then the same validation sampling
#             -> runs/PREFIX_sS_g15_out/grpo
# usage: bash scripts/pipelines/finals_style.sh PREFIX sft STYLE     (colab.py sh passes arguments, not env vars)
#        bash scripts/pipelines/finals_style.sh PREFIX grpo 0
set -uo pipefail
P=$1; PHASE=$2
stage() { echo "=== $(date -u +%H:%M:%S) $*"; }
mkdir -p runs/scr
if [ "$PHASE" = sft ]; then
  export STYLE=${3:?style}
  for s in 0 1; do
    SEED=$s bash scripts/pipelines/final_scripted.sh "${P}_s$s" > "runs/scr/final_${P}_s$s.log" 2>&1 &
  done
  wait
  for s in 0 1; do
    stage "seed $s"; grep -E "^=== |^accuracy|questions with|^   p=" "runs/scr/final_${P}_s$s.log" | cut -c1-200
    bash scripts/pipelines/samp15.sh "runs/final/${P}_s$s/sft/adapter" validation "runs/${P}_s${s}_out/sft"
  done
elif [ "$PHASE" = grpo ]; then
  s=${3:?seed}
  SFT_FROM="runs/final/${P}_s$s/sft/adapter" GRPO=1 GRPO_ARGS="--temperature 1.5" SEED=$s \
    bash scripts/pipelines/final_scripted.sh "${P}_s${s}_g15" || exit 1
  bash scripts/pipelines/samp15.sh "runs/final/${P}_s${s}_g15/grpo/adapter" validation "runs/${P}_s${s}_g15_out/grpo"
else
  echo "unknown phase $PHASE"; exit 2
fi
stage done
