#!/usr/bin/env bash
# Quick out-of-fold estimate, SFT only: for each fold K, SFT on train minus fold K, greedy eval on fold K (and on
# validation). 1,800 held-out predictions in about 50 min on an L4; oof.sh adds GRPO on top.
# usage: [DATA=traces.jsonl] [LORA=all_r1] bash scripts/pipelines/oof_sft.sh [OUT_ROOT] [FOLDS]
set -uo pipefail
R=${1:-runs/oof_sft}; FOLDS=${2:-0 1 2 3 4}
DATA=${DATA:-runs/p1/rft_decomp/data.jsonl}; LORA=${LORA:-all_r1}
for K in $FOLDS; do
  echo; echo "=== $(date -u +%H:%M:%S) fold $K: sft on train minus fold $K"
  python -u -m src.sft --data "$DATA" --lora "$LORA" --split "train_nofold$K" --out "$R/fold$K/sft" || continue
  for s in fold$K validation; do
    echo "=== $(date -u +%H:%M:%S) eval fold $K adapter on $s"
    python -u -m src.infer --adapter "$R/fold$K/sft/adapter" --split "$s" --batch-size 64 --out "$R/fold$K/sft/eval_$s"
  done
done
echo "=== done"
