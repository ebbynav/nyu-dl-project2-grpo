#!/usr/bin/env bash
# GRPO on top of a scripted-trace SFT adapter, measured on held-out questions; outputs collected into runs/<name>_out.
# usage: [GRPO_ARGS="--temperature 2"] bash scripts/pipelines/scr_grpo.sh RUN_DIR SPLIT NAME [EVAL...]
#   e.g. bash scripts/pipelines/scr_grpo.sh runs/scr/f0_c3e12 train_nofold0 scr_f0_c3e12_grpo fold0 validation
set -uo pipefail
R=$1; SPLIT=$2; N=$3; shift 3; EVALS=${*:-validation dev}
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
stage "grpo from $R/sft on $SPLIT"
python -u -m src.grpo --init-adapter "$R/sft/adapter" --split "$SPLIT" --use-vllm --lr-scheduler cosine --save-steps 25 \
  ${GRPO_ARGS:-} --out "$R/grpo" || exit 1
for s in $EVALS; do
  stage "eval $R/grpo on $s"
  python -u -m src.infer --adapter "$R/grpo/adapter" --split "$s" --batch-size 64 --out "$R/grpo/eval_$s"
done
stage "near-misses of $R/grpo"
python -u scripts/margins.py --adapter "$R/grpo/adapter" $(printf -- '--split %s ' $EVALS) --batch-size 16
stage "checkpoint sweep"
bash scripts/pipelines/eval_ckpts.sh "$R/grpo" $EVALS
bash scripts/pipelines/collect.sh "$R/grpo" "$N"
stage done
