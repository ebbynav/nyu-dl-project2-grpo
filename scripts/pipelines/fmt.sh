#!/usr/bin/env bash
# Grow a new trace style from the model's own outputs, then train on it:
#   1. sample 32 completions per train question from SRC (a trained adapter) with the style's prompt
#   2. keep correct traces written in the style (scripts/filter_traces.py; plus EXTRA sample files if given)
#   3. step-level error analysis of the samples (do the smaller steps really fail less?)
#   4. SFT a new all_r1 adapter on the kept traces (train_fit; dev held out) -> val + dev
#   5. GRPO from it (cosine LR decay, checkpoint every 10 steps) -> val + dev, and every checkpoint
# usage: [SRC=adapter] [EXTRA="samples.jsonl ..."] bash scripts/pipelines/fmt.sh STYLE [OUT]
set -uo pipefail
P=$1; R=${2:-runs/fmt_$P}
SRC=${SRC:-runs/p1/grpo_all_r1/checkpoint-125}
EXTRA=${EXTRA:-}
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
evaluate() {
  for s in validation dev; do
    stage "eval $1 on $s"
    python -u -m src.infer --adapter "$1/adapter" --split "$s" --batch-size 64 --out "$1/eval_$s"
  done
}
mkdir -p "$R"
if [ ! -f "$R/rft/samples.jsonl" ]; then
  stage "sample 32 per train question from $SRC with prompt $P"
  python -u -m src.rft --adapter "$SRC" --prompt "$P" --split train --n 32 --temperature 1.0 --keep 32 --engine vllm \
    --out "$R/rft" || exit 1
fi
stage "filter to style $P (extra sources: ${EXTRA:-none})"
python -u scripts/filter_traces.py "$R/rft/samples.jsonl" $EXTRA --style "$P" --keep 4 --out "$R/data" || exit 1
stage "step-level errors of the samples"
python -u scripts/error_taxonomy.py "$R/rft/samples.jsonl" --top 20
stage "sft on the filtered traces"
python -u -m src.sft --data "$R/data/data.jsonl" --lora all_r1 --split train_fit --out "$R/sft" || exit 1
evaluate "$R/sft"
stage "grpo"
python -u -m src.grpo --init-adapter "$R/sft/adapter" --use-vllm --lr-scheduler cosine --save-steps 10 --out "$R/grpo" || exit 1
evaluate "$R/grpo"
stage "checkpoint sweep"
bash scripts/pipelines/eval_ckpts.sh "$R/grpo"
stage done
