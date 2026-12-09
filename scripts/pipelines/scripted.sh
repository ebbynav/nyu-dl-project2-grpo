#!/usr/bin/env bash
# Scripted-trace SFT (scripts/make_traces.py), measured on held-out questions, then optionally GRPO.
#   1. write the scripted traces for all train questions (src.sft keeps only the questions of SPLIT)
#   2. SFT a new adapter on SPLIT -> greedy eval on each EVAL split
#   (after each model: near-miss analysis, scripts/margins.py, on the same labelled EVAL splits)
#   3. if GRPO=1: GRPO from it on SPLIT (cosine LR decay, checkpoint every 10 steps) -> eval, checkpoint sweep
# usage: [STYLE=chunk3] [TRACE_ARGS="--aug commute"] [EPOCHS=12] [LORA=all_r1] [LR=2e-4] [SEED=0] [GRPO=0] bash scripts/pipelines/scripted.sh OUT [SPLIT] [EVAL...]
#   e.g. bash scripts/pipelines/scripted.sh runs/scr/f0 train_nofold0 fold0 validation
#        GRPO=1 bash scripts/pipelines/scripted.sh runs/scr/fit train_fit validation dev
set -uo pipefail
R=$1; SPLIT=${2:-train_fit}; shift $(( $# >= 2 ? 2 : $# )); EVALS=${*:-validation dev}
STYLE=${STYLE:-chunk3}; EPOCHS=${EPOCHS:-12}; LORA=${LORA:-all_r1}; LR=${LR:-2e-4}; SEED=${SEED:-0}; GRPO=${GRPO:-0}
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
evaluate() {
  for s in $EVALS; do
    stage "eval $1 on $s"
    python -u -m src.infer --adapter "$1/adapter" --split "$s" --batch-size 64 --out "$1/eval_$s"
  done
  stage "near-misses of $1"
  python -u scripts/margins.py --adapter "$1/adapter" $(printf -- '--split %s ' $EVALS) --batch-size 16
}
mkdir -p "$R"
stage "scripted traces ($STYLE)"
python -u scripts/make_traces.py --style "$STYLE" ${TRACE_ARGS:-} --split train --out "$R/traces" || exit 1
stage "sft on $SPLIT ($EPOCHS epochs, lora $LORA, lr $LR, seed $SEED)"
python -u -m src.sft --data "$R/traces/data.jsonl" --lora "$LORA" --split "$SPLIT" --epochs "$EPOCHS" --lr "$LR" --seed "$SEED" \
  --out "$R/sft" || exit 1
evaluate "$R/sft"
if [ "$GRPO" = 1 ]; then
  stage "grpo on $SPLIT"
  python -u -m src.grpo --init-adapter "$R/sft/adapter" --split "$SPLIT" --use-vllm --lr-scheduler cosine --save-steps 10 \
    ${GRPO_ARGS:-} --out "$R/grpo" || exit 1
  evaluate "$R/grpo"
fi
stage done
