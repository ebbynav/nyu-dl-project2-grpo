#!/usr/bin/env bash
# Final candidates with GRPO at T = 1.5 on all train (one VM job, run one after another: two vLLM runs do not fit):
#   seed 0: GRPO from the existing chunk3 e12 SFT model runs/c3e12_s0_out/adapter (colab.py putdir runs/c3e12_s0_out)
#   seed 1: chunk3 e12 SFT with seed 1, then GRPO
# usage: bash scripts/pipelines/finals_g15.sh
set -uo pipefail
SFT_FROM=runs/c3e12_s0_out/adapter GRPO=1 GRPO_ARGS="--temperature 1.5" bash scripts/pipelines/final_scripted.sh c3e12_s0_g15
SEED=1 GRPO=1 GRPO_ARGS="--temperature 1.5" bash scripts/pipelines/final_scripted.sh c3e12_s1_g15
