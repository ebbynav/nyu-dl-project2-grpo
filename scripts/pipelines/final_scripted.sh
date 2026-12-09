#!/usr/bin/env bash
# Submission candidate from scripted traces: SFT on all 1,800 train questions, then (GRPO=1) GRPO on all train from it.
# Each model gets a greedy eval on validation, the near-miss analysis on validation, and test predictions written to
# its submission.csv (never submitted from here). Outputs are collected into runs/<name>_out/{sft,grpo}.
# usage: [STYLE=chunk3] [EPOCHS=12] [LORA=all_r1] [LR=2e-4] [SEED=0] [GRPO=0] [GRPO_ARGS="--temperature 2"] \
#        bash scripts/pipelines/final_scripted.sh OUT_NAME
# SFT_FROM=DIR (an adapter folder with run_config.json) skips the traces and SFT and runs GRPO from that adapter.
set -uo pipefail
N=$1; R=runs/final/$N
STYLE=${STYLE:-chunk3}; EPOCHS=${EPOCHS:-12}; LORA=${LORA:-all_r1}; LR=${LR:-2e-4}; SEED=${SEED:-0}; GRPO=${GRPO:-0}
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
finish() {  # $1: model dir with adapter/ -> eval, near-misses, test predictions, copy to runs/${N}_out/$2
  stage "eval $1 on validation"
  python -u -m src.infer --adapter "$1/adapter" --split validation --batch-size 64 --out "$1/eval_validation"
  stage "near-misses of $1 on validation"
  python -u scripts/margins.py --adapter "$1/adapter" --split validation --batch-size 16
  stage "test predictions of $1 (not submitted)"
  python -u -m src.infer --adapter "$1/adapter" --split test --batch-size 64 --out "$1/submission.csv"
  mkdir -p "runs/${N}_out/$2" && cp -r "$1/adapter" "$1/eval_validation" "$1/submission.csv" "runs/${N}_out/$2/"
  cp "$1"/run_config.json "$1"/log.jsonl "runs/${N}_out/$2/" 2>/dev/null
}
mkdir -p "$R"
if [ -n "${SFT_FROM:-}" ]; then
  stage "sft adapter from $SFT_FROM"
  mkdir -p "$R/sft" && cp -r "$SFT_FROM" "$R/sft/adapter" || exit 1
else
  stage "scripted traces ($STYLE)"
  python -u scripts/make_traces.py --style "$STYLE" ${TRACE_ARGS:-} --split train --out "$R/traces" || exit 1
  stage "sft on all train ($EPOCHS epochs, lora $LORA, lr $LR, seed $SEED)"
  python -u -m src.sft --data "$R/traces/data.jsonl" --lora "$LORA" --split train --epochs "$EPOCHS" --lr "$LR" \
    --seed "$SEED" --out "$R/sft" || exit 1
  finish "$R/sft" sft
fi
if [ "$GRPO" = 1 ]; then
  stage "grpo on all train from the sft adapter (${GRPO_ARGS:-defaults})"
  python -u -m src.grpo --init-adapter "$R/sft/adapter" --split train --use-vllm --lr-scheduler cosine --save-steps 25 \
    --seed "$SEED" ${GRPO_ARGS:-} --out "$R/grpo" || exit 1
  finish "$R/grpo" grpo
fi
stage done
