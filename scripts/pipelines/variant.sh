#!/usr/bin/env bash
# One ablation arm: [SFT on the RFT traces ->] GRPO -> val/dev eval. Settings come from environment variables:
#   SFT    extra src.sft args (e.g. "--lora qv_r8"), or "skip" to run GRPO straight from INIT or the base model
#   INIT   adapter to start GRPO from (default: the SFT adapter this script trains)
#   GRPO   extra src.grpo args (e.g. "--reward starter", "--num-generations 16"), or "skip" for SFT only
#   DATA   RFT traces (default runs/p1/rft_decomp/data.jsonl)
#   VLLM   1 (default) generates GRPO samples with vLLM colocated; 0 uses HF generate
#   EVAL   splits to evaluate after each stage (default "validation dev")
# usage: [VAR=...] bash scripts/pipelines/variant.sh OUT
# e.g.:  SFT="--lora qv_r8" bash scripts/pipelines/variant.sh runs/abl/qv_r8
#        SFT=skip GRPO="--prompt decomp --lora all_r1" bash scripts/pipelines/variant.sh runs/abl/grpo_only
set -uo pipefail
OUT=$1
DATA=${DATA:-runs/p1/rft_decomp/data.jsonl}
SFT=${SFT:-}; GRPO=${GRPO:-}; INIT=${INIT:-}; VLLM=${VLLM:-1}; EVAL=${EVAL:-validation dev}
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
evaluate() {
  for s in $EVAL; do
    stage "eval $1 on $s"
    python -u -m src.infer --adapter "$1/adapter" --split "$s" --batch-size 64 --out "$1/eval_$s" || return 1
  done
}
mkdir -p "$OUT"
if [ "$SFT" != skip ] && [ -z "$INIT" ]; then
  stage "sft $SFT"
  python -u -m src.sft --data "$DATA" --split train_fit $SFT --out "$OUT/sft" || exit 1
  evaluate "$OUT/sft"
  INIT=$OUT/sft/adapter
fi
if [ "$GRPO" != skip ]; then
  stage "grpo from ${INIT:-base} $GRPO"
  use_vllm=""; [ "$VLLM" = 1 ] && use_vllm=--use-vllm
  python -u -m src.grpo ${INIT:+--init-adapter "$INIT"} $use_vllm $GRPO --out "$OUT/grpo" || exit 1
  evaluate "$OUT/grpo"
fi
stage done
