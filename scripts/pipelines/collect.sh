#!/usr/bin/env bash
# Copy a nested run's small outputs (eval completions, metrics, configs; no adapters) into runs/DEST for colab.py fetch.
# usage: bash scripts/pipelines/collect.sh runs/scr/f0 DEST
set -euo pipefail
SRC=$1; DEST=runs/$2
mkdir -p "$DEST"
(cd "$SRC" && find . \( -name "*.jsonl" -o -name "*.json" -o -name "*.csv" -o -name "*.txt" \) -not -path "*/checkpoint-*" \
  -not -name "samples.jsonl" -print0 | xargs -0 -I{} cp --parents {} "$OLDPWD/$DEST/")
find "$DEST" -type f | wc -l
