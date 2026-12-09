#!/usr/bin/env bash
# Dec 9: trace-format arms against the chunk3 fold-0 baseline (fold0 359/360, val 299/300), in parallel on one GPU.
# Each arm: SFT on train_nofold0 (12 epochs, seed 0) -> greedy eval and near-misses on fold0 and validation.
#   c4      chunk4: no spaces, the carry-deciding column written before each sum (scripts/make_traces.py)
#   c4aug   chunk4 + a second trace of every NN * NN - NN train question with the factors' roles swapped
#   c3ns    chunk3 without spaces (control: is any chunk4 change just the tokens?)
#   c3a4m1  chunk3 with more adapter capacity (attention r4 + MLP r1, 955,392 parameters)
# Outputs (adapters, evals, margins, logs) are copied to runs/fmt_f0_out for scripts/colab.py fetch.
# usage: bash scripts/pipelines/fmt_f0.sh [ARM...]   (default: all four)
set -uo pipefail
mkdir -p runs/scr runs/fmt_f0_out
arm() {
  local name=$1; shift
  env "$@" bash scripts/pipelines/scripted.sh "runs/scr/f0_$name" train_nofold0 fold0 validation > "runs/scr/f0_$name.log" 2>&1
  local o=runs/fmt_f0_out/$name; mkdir -p "$o"
  cp -r "runs/scr/f0_$name/sft/adapter" "runs/scr/f0_$name/sft/eval_fold0" "runs/scr/f0_$name/sft/eval_validation" "$o/" 2>/dev/null
  cp "runs/scr/f0_$name/sft/run_config.json" "runs/scr/f0_$name/sft/log.jsonl" "runs/scr/f0_$name/traces/stats.json" "$o/" 2>/dev/null
  grep -v "mean_token_accuracy\|it/s\]\|Warning" "runs/scr/f0_$name.log" > "$o/summary.log"
  echo "=== $(date -u +%H:%M:%S) arm $name finished"
  grep -E "^=== |^accuracy|questions with|^   p=" "$o/summary.log"
}
for a in ${*:-c4 c4aug c3ns c3a4m1}; do
  case $a in
    c4) arm c4 STYLE=chunk4 & ;;
    c4aug) arm c4aug STYLE=chunk4 TRACE_ARGS="--aug commute" & ;;
    c3ns) arm c3ns STYLE=chunk3ns & ;;
    c3a4m1) arm c3a4m1 LORA=attn_r4_mlp_r1 & ;;
    *) echo "unknown arm $a"; exit 1 ;;
  esac
done
wait
echo "=== $(date -u +%H:%M:%S) done"
