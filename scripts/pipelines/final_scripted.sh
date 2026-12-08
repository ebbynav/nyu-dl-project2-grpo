#!/usr/bin/env bash
# Submission candidate from scripted traces: SFT on all 1,800 train questions, greedy eval on validation, test
# predictions written to OUT/submission.csv (never submitted from here). Outputs are collected into runs/<name>_out.
# usage: [STYLE=chunk3] [EPOCHS=12] [LORA=all_r1] [LR=2e-4] [SEED=0] bash scripts/pipelines/final_scripted.sh OUT_NAME
set -uo pipefail
N=$1; R=runs/final/$N
STYLE=${STYLE:-chunk3}; EPOCHS=${EPOCHS:-12}; LORA=${LORA:-all_r1}; LR=${LR:-2e-4}; SEED=${SEED:-0}
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
mkdir -p "$R"
stage "scripted traces ($STYLE)"
python -u scripts/make_traces.py --style "$STYLE" --split train --out "$R/traces" || exit 1
stage "sft on all train ($EPOCHS epochs, lora $LORA, lr $LR, seed $SEED)"
python -u -m src.sft --data "$R/traces/data.jsonl" --lora "$LORA" --split train --epochs "$EPOCHS" --lr "$LR" --seed "$SEED" \
  --out "$R/sft" || exit 1
stage "eval on validation"
python -u -m src.infer --adapter "$R/sft/adapter" --split validation --batch-size 64 --out "$R/sft/eval_validation"
stage "near-misses on validation"
python -u scripts/margins.py --adapter "$R/sft/adapter" --split validation --batch-size 16
stage "test predictions (not submitted)"
python -u -m src.infer --adapter "$R/sft/adapter" --split test --batch-size 64 --out "$R/sft/submission.csv"
mkdir -p "runs/${N}_out" && cp -r "$R/sft/adapter" "$R/sft/run_config.json" "$R/sft/eval_validation" "$R/sft/submission.csv" \
  "runs/${N}_out/"
stage done
