#!/usr/bin/env bash
# Dec 9: can the model learn to catch its own slips? Retry arms on fold 0 (train_nofold0 -> fold0 + validation):
#   r1: chunk3nsr traces + 1 retry example per train question (one value slipped, then ` redo` and the step;
#       no loss on the slip: scripts/make_traces.py --aug retry), r2: 2 retry examples per question.
# Then the robustness test that greedy accuracy is too coarse for: sampled accuracy at T = 1.5 (8 samples per fold-0
# question, HF engine) for r1, r2 and the chunk3ns arm (runs/scr/f0_c3ns from fmt_f0.sh). Outputs -> runs/retry_f0_out.
# usage: bash scripts/pipelines/retry_f0.sh [WAIT_FOR]
#   WAIT_FOR: start only once this file exists (+2 min), e.g. another job's GRPO log, so this job's memory use never
#   changes while that job's vLLM is profiling memory at start-up (gives up waiting after 80 min).
set -uo pipefail
WAIT_FOR=${1:-}
if [ -n "${WAIT_FOR:-}" ]; then
  for _ in $(seq 160); do [ -f "$WAIT_FOR" ] && break; sleep 30; done
  sleep 120
fi
stage() { echo "=== $(date -u +%H:%M:%S) $*"; }
mkdir -p runs/scr runs/retry_f0_out
arm() {
  local name=$1 k=$2
  STYLE=chunk3nsr TRACE_ARGS="--aug retry --retries $k" bash scripts/pipelines/scripted.sh "runs/scr/f0_$name" \
    train_nofold0 fold0 validation > "runs/scr/f0_$name.log" 2>&1
  local o=runs/retry_f0_out/$name; mkdir -p "$o"
  cp -r "runs/scr/f0_$name/sft/adapter" "runs/scr/f0_$name/sft/eval_fold0" "runs/scr/f0_$name/sft/eval_validation" "$o/"
  cp "runs/scr/f0_$name/traces/stats.json" "$o/"
  grep -v "mean_token_accuracy\|it/s\]\|Warning" "runs/scr/f0_$name.log" > "$o/summary.log"
  stage "arm $name finished"; grep -E "^=== |^accuracy|questions with|^   p=" "$o/summary.log"
}
stage "retry arms start"
arm r1 1 &
arm r2 2 &
wait
for a in r1 r2 c3ns; do
  stage "sampled accuracy at T=1.5 on fold0: $a"
  s=runs/scr/f0_$a/samp15_fold0
  python -u -m src.rft --adapter "runs/scr/f0_$a/sft/adapter" --split fold0 --n 8 --temperature 1.5 --engine hf \
    --batch-size 32 --out "$s" 2>&1 | grep -E "pass@1|\"(NN|\()" | tr -d ' \n'; echo
  rm -f "$s/data.jsonl"  # kept traces of held-out questions: never training data
  mkdir -p "runs/retry_f0_out/$a" && cp "$s/stats.json" "$s/samples.jsonl" "runs/retry_f0_out/$a/" && \
    mv "runs/retry_f0_out/$a/stats.json" "runs/retry_f0_out/$a/samp15_stats.json" && \
    mv "runs/retry_f0_out/$a/samples.jsonl" "runs/retry_f0_out/$a/samp15_samples.jsonl"
done
stage done
