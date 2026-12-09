#!/usr/bin/env bash
# grpo_t.sh on its own torch.distributed port, so two GRPO runs can share one GPU (both default to 29500).
# usage: PORT_ARG TEMP NAME [...]: bash scripts/pipelines/grpo_t_port.sh 29517 2.0 grpo_t20_out
export MASTER_PORT=$1; shift
exec bash scripts/pipelines/grpo_t.sh "$@"
