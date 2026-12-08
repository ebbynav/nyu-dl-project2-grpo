#!/usr/bin/env bash
# Expert iteration, round 2: sample train traces from a GRPO-trained adapter, re-run SFT from the base model, then GRPO.
#   1. RFT round 2 from SRC (decomp prompt, all 1,800 train questions, 16 samples each, keep up to 4 correct)
#   2. SFT arms from a new all_r1 adapter on train_fit (dev held out), each evaluated on val + dev:
#        sft_r2:  round-2 traces only       sft_r12: round-1 + round-2 traces
#   3. GRPO from the arm with the higher val + dev (cosine LR decay, checkpoint every 10 steps)
#   4. Greedy val + dev evaluation of every GRPO checkpoint (pick by val + dev afterwards)
# usage: bash scripts/pipelines/ei.sh [OUT_ROOT] [SRC_ADAPTER] [R1_TRACES]
set -uo pipefail
R=${1:-runs/ei}
SRC=${2:-runs/p1/grpo_all_r1/checkpoint-125}
R1=${3:-runs/p1/rft_decomp/data.jsonl}
mkdir -p "$R"
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
evaluate() {
  for s in validation dev; do
    stage "eval $1 on $s"
    python -u -m src.infer --adapter "$1/adapter" --split "$s" --batch-size 64 --out "$1/eval_$s"
  done
}
score() { python -c "import json,sys; print(sum(json.load(open(f'$1/eval_{s}/summary.json'))['correct'] for s in ('validation','dev')))" 2>/dev/null || echo 0; }

stage "rft round 2 from $SRC"
python -u -m src.rft --adapter "$SRC" --prompt decomp --split train --n 16 --temperature 0.8 --keep 4 --engine vllm \
  --out "$R/rft2" || exit 1
stage "sft on round-2 traces"
python -u -m src.sft --data "$R/rft2/data.jsonl" --lora all_r1 --split train_fit --out "$R/sft_r2" && evaluate "$R/sft_r2"
stage "sft on round-1 + round-2 traces"
python -u -m src.sft --data "$R1" "$R/rft2/data.jsonl" --lora all_r1 --split train_fit --out "$R/sft_r12" && evaluate "$R/sft_r12"

a=$(score "$R/sft_r2"); b=$(score "$R/sft_r12")
best=$R/sft_r2; [ "$b" -gt "$a" ] && best=$R/sft_r12
stage "val + dev: sft_r2 $a, sft_r12 $b; GRPO from $best"
python -u -m src.grpo --init-adapter "$best/adapter" --use-vllm --lr-scheduler cosine --save-steps 10 --out "$R/grpo" || exit 1
evaluate "$R/grpo"
stage "checkpoint sweep"
bash scripts/pipelines/eval_ckpts.sh "$R/grpo"
stage done
