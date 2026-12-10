#!/usr/bin/env bash
# One retry arm of retry_f0.sh as its own GPU job (NYU HPC): chunk3nsr traces + RETRIES retry examples per train
# question (one value slipped, then ` redo` and the step; no loss on the slip), SFT on train_nofold0, greedy eval on
# fold0 + validation with near-misses, then sampled accuracy at T = 1.5 on fold0. Outputs -> runs/retry_f0_out/NAME.
# usage: bash scripts/pipelines/retry_arm.sh NAME RETRIES      e.g. retry_arm.sh r1 1
set -uo pipefail
name=$1; k=$2; R=runs/scr/f0_$name; o=runs/retry_f0_out/$name
STYLE=chunk3nsr TRACE_ARGS="--aug retry --retries $k" \
  bash scripts/pipelines/scripted.sh "$R" train_nofold0 fold0 validation || exit 1
mkdir -p "$o"
cp -r "$R/sft/adapter" "$R/sft/eval_fold0" "$R/sft/eval_validation" "$o/"
cp "$R/traces/stats.json" "$o/"
bash scripts/pipelines/samp15.sh "$R/sft/adapter" fold0 "$o"
