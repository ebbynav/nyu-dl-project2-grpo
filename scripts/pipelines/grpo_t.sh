#!/usr/bin/env bash
# GRPO at a raised sampling temperature from the fold-0 chunk3 SFT model (runs/grab_f0, via colab.py putdir), measured
# on fold 0 and validation (greedy, near-misses, checkpoint sweep). At T = 1 every sampled group on train is all right,
# so GRPO gets no gradient; margins.py's temperature scan gives the share of groups with mixed rewards at each T.
# usage: bash scripts/pipelines/grpo_t.sh TEMP NAME [more src.grpo args]
set -uo pipefail
T=$1; N=$2; shift 2
R=runs/scr/f0_c3e12_t$T
mkdir -p "$R/sft" && cp -r runs/grab_f0/scr__f0_c3e12__sft/adapter "$R/sft/"
GRPO_ARGS="--temperature $T $*" bash scripts/pipelines/scr_grpo.sh "$R" train_nofold0 "$N" fold0 validation
