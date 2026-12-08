#!/usr/bin/env bash
# Phase 1 on one GPU, as a single job so the VM never sits idle between stages:
#   rejection sampling (decomp prompt, all 1,800 train questions, 16 samples each)
#   -> SFT-only adapter (all_r1, train_fit traces; dev held out) -> val/dev eval
#   -> our GRPO from it (partial reward, G=8, 128 tokens, dr_grpo) -> val/dev eval, test CSV (not submitted)
#   -> starter-baseline GRPO reimplementation (basic prompt, q,v r8, G=4, 64 tokens, KL 0.04) -> val eval
# Run from the repo root:  bash scripts/pipelines/phase1.sh [OUT_ROOT]   (default runs/p1)
set -uo pipefail
R=${1:-runs/p1}
mkdir -p "$R"
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
evaluate() {  # evaluate RUN_DIR SPLIT...
  local a=$1; shift
  for s in "$@"; do
    stage "eval $a on $s"
    python -u -m src.infer --adapter "$a/adapter" --split "$s" --batch-size 64 --out "$a/eval_$s"
  done
}

stage rft
if python -u -m src.rft --prompt decomp --split train --n 16 --temperature 0.8 --engine vllm --out "$R/rft_decomp"; then
  stage "sft all_r1"
  if python -u -m src.sft --data "$R/rft_decomp/data.jsonl" --lora all_r1 --split train_fit --out "$R/sft_all_r1"; then
    evaluate "$R/sft_all_r1" validation dev
    stage "grpo all_r1 from sft"
    if python -u -m src.grpo --init-adapter "$R/sft_all_r1/adapter" --use-vllm --out "$R/grpo_all_r1"; then
      evaluate "$R/grpo_all_r1" validation dev
      stage "test predictions grpo_all_r1 (not submitted)"
      python -u -m src.infer --adapter "$R/grpo_all_r1/adapter" --split test --batch-size 64 \
        --out "$R/grpo_all_r1/submission_test.csv"
    fi
  fi
fi

stage "grpo starter baseline"
if python -u -m src.grpo --prompt basic --lora qv_r8 --reward starter --num-generations 4 \
    --max-completion-length 64 --beta 0.04 --loss-type grpo --scale-rewards group --use-vllm \
    --out "$R/grpo_starter"; then
  evaluate "$R/grpo_starter" validation
fi
stage done
