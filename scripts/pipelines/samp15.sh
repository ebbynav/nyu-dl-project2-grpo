#!/usr/bin/env bash
# Sampled accuracy at a raised temperature (default T = 1.5, 8 samples per question, HF engine): a robustness measure
# far finer than greedy accuracy, which only counts the 1-3 held-out misses. Keeps the stats and all samples as
# OUT/samp15_stats.json and OUT/samp15_samples.jsonl; the kept-traces file (held-out questions) is deleted, so it can
# never become training data.
# usage: [TEMP=1.5] [N=8] [BATCH=32 questions per HF batch; lower it for large N] bash scripts/pipelines/samp15.sh ADAPTER SPLIT OUT
set -uo pipefail
A=$1; S=$2; O=$3; T=${TEMP:-1.5}; N=${N:-8}; B=${BATCH:-32}
echo "=== $(date -u +%H:%M:%S) sampled accuracy at T=$T (n=$N) on $S: $A"
python -u -m src.rft --adapter "$A" --split "$S" --n "$N" --temperature "$T" --engine hf --batch-size "$B" --out "$O.tmp" \
  2>&1 | grep -E "pass@1|\"(NN|\()" | tr -d ' \n'; echo
rm -f "$O.tmp/data.jsonl"
mkdir -p "$O" && mv "$O.tmp/stats.json" "$O/samp15_stats.json" && mv "$O.tmp/samples.jsonl" "$O/samp15_samples.jsonl" \
  && rm -rf "$O.tmp"
