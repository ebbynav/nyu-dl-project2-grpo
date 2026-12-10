#!/usr/bin/env bash
# One held-out arm as its own GPU job (NYU HPC): traces in STYLE (+ TRACE_ARGS), SFT on train_nofoldF, greedy eval on
# foldF + validation with near-misses, then sampled accuracy at T = 1.5 on foldF. Outputs -> runs/arms_out/fF_NAME.
# usage: [STYLE=rev] [TRACE_ARGS=...] [SEED=0] bash scripts/pipelines/fold_arm.sh NAME F     e.g. fold_arm.sh rev 0
set -uo pipefail
name=$1; f=$2; R=runs/scr/f${f}_$name; o=runs/arms_out/f${f}_$name
bash scripts/pipelines/scripted.sh "$R" "train_nofold$f" "fold$f" validation || exit 1
mkdir -p "$o"
cp -r "$R/sft/adapter" "$R/sft/eval_fold$f" "$R/sft/eval_validation" "$o/"
cp "$R/traces/stats.json" "$o/"
bash scripts/pipelines/samp15.sh "$R/sft/adapter" "fold$f" "$o"
