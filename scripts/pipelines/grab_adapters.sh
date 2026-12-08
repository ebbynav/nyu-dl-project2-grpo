#!/usr/bin/env bash
# Copy adapter folders (weights and configs) into one flat run, for colab.py fetch (it cannot fetch nested runs).
# usage: bash scripts/pipelines/grab_adapters.sh DEST SRC_DIR...   e.g. grab_adapters.sh f0_adapters runs/scr/f0_c3e12/sft
set -uo pipefail
D=runs/$1; shift
mkdir -p "$D"
for src in "$@"; do
  name=$(echo "$src" | sed 's#^runs/##; s#/#__#g')
  mkdir -p "$D/$name"
  cp -r "$src/adapter" "$D/$name/" && cp "$src"/run_config.json "$D/$name/" 2>/dev/null
  echo "$src -> $D/$name"
done
