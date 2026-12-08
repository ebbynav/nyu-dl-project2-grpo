#!/usr/bin/env bash
# Greedy val/dev evaluation of every saved checkpoint of a run, to see where accuracy peaks.
# Results go to RUN/ckpt_eval/<checkpoint>_<split>/ (outside checkpoint-*, so fetches include them).
# usage: bash scripts/pipelines/eval_ckpts.sh RUN_DIR [SPLIT...]      (default splits: validation dev)
set -uo pipefail
RUN=$1; shift
SPLITS=${*:-validation dev}
for c in $(printf '%s\n' "$RUN"/checkpoint-* | sort -V); do
  [ -d "$c" ] || continue
  for s in $SPLITS; do
    out="$RUN/ckpt_eval/$(basename "$c")_$s"
    [ -f "$out/summary.json" ] && continue
    echo "=== $(basename "$c") $s"
    python -u -m src.infer --adapter "$c" --split "$s" --batch-size 64 --out "$out" 2>&1 | grep -E "^accuracy|^  \[|WARNING"
  done
done
