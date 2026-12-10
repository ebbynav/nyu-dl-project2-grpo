#!/usr/bin/env bash
# Dec 9: chunk3ns (chunk3 without spaces; fold-0 arm 360/360 + 300/300 with 0 flips, fmt_f0.sh) as the next candidate.
# Phase 1, in parallel (SFT only, no vLLM on the GPU yet):
#   fold-1 arm: train_nofold1 -> fold1 + validation (chunk3 scored 360/360 + 299/300) -> runs/c3ns_f1_out
#   all-train SFT, seeds 0 and 1 -> eval val, near-misses, test CSV -> runs/c3ns_s0_out/sft, runs/c3ns_s1_out/sft
# Phase 2, alone on the GPU: GRPO T = 1.5 from the seed-0 SFT model -> runs/c3ns_s0_g15_out/grpo
# usage: bash scripts/pipelines/finals_ns.sh
set -uo pipefail
export STYLE=chunk3ns
mkdir -p runs/scr runs/c3ns_f1_out
(
  bash scripts/pipelines/scripted.sh runs/scr/f1_c3ns train_nofold1 fold1 validation > runs/scr/f1_c3ns.log 2>&1
  cp -r runs/scr/f1_c3ns/sft/adapter runs/scr/f1_c3ns/sft/eval_fold1 runs/scr/f1_c3ns/sft/eval_validation runs/c3ns_f1_out/
  grep -v "mean_token_accuracy\|it/s\]\|Warning" runs/scr/f1_c3ns.log > runs/c3ns_f1_out/summary.log
  echo "=== $(date -u +%H:%M:%S) fold-1 arm finished"; grep -E "^=== |^accuracy|questions with|^   p=" runs/c3ns_f1_out/summary.log
) &
SEED=0 bash scripts/pipelines/final_scripted.sh c3ns_s0 > runs/scr/final_c3ns_s0.log 2>&1 &
SEED=1 bash scripts/pipelines/final_scripted.sh c3ns_s1 > runs/scr/final_c3ns_s1.log 2>&1 &
wait
for s in 0 1; do echo "=== seed $s SFT"; grep -E "^=== |^accuracy|questions with|^   p=" runs/scr/final_c3ns_s$s.log; done
SFT_FROM=runs/final/c3ns_s0/sft/adapter GRPO=1 GRPO_ARGS="--temperature 1.5" \
  bash scripts/pipelines/final_scripted.sh c3ns_s0_g15
echo "=== $(date -u +%H:%M:%S) all done"
