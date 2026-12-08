#!/usr/bin/env bash
# Out-of-fold run K (0-4) of the current recipe, for an accuracy estimate on 1,800 held-out train questions
# instead of 600 (val + dev): SFT on train minus fold K -> GRPO on the same questions -> greedy eval on fold K and
# validation, for the SFT adapter, the final GRPO adapter and every GRPO checkpoint.
# usage: [DATA=traces.jsonl] [PROMPT=decomp] bash scripts/pipelines/oof.sh K [OUT_ROOT]   (default runs/oof)
set -uo pipefail
K=$1; R=${2:-runs/oof}/fold$K
DATA=${DATA:-runs/p1/rft_decomp/data.jsonl}
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
evaluate() {
  for s in fold$K validation; do
    stage "eval $1 on $s"
    python -u -m src.infer --adapter "$1/adapter" --split "$s" --batch-size 64 --out "$1/eval_$s"
  done
}
mkdir -p "$R"
stage "sft on train minus fold $K"
python -u -m src.sft --data "$DATA" --lora all_r1 --split "train_nofold$K" --out "$R/sft" || exit 1
evaluate "$R/sft"
stage "grpo on train minus fold $K"
python -u -m src.grpo --init-adapter "$R/sft/adapter" --use-vllm --split "train_nofold$K" --out "$R/grpo" || exit 1
evaluate "$R/grpo"
stage "checkpoint sweep"
bash scripts/pipelines/eval_ckpts.sh "$R/grpo" "fold$K" validation
stage done
