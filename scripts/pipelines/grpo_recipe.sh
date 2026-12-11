#!/usr/bin/env bash
# One GRPO recipe from an existing SFT adapter, measured the same way on held-out folds and for finals (Dec 11).
#   RECIPE=os5    GRPO T = 1.5, cosine, 3 epochs, NN*NN-NN oversampled 5x: the recipe of rev_s0_os5 (public 180/180)
#   RECIPE=focus  first sample the SFT adapter on SPLIT (train questions only; n = 16, T = 1.5), then os5 plus --focus:
#                 questions with any failed sample count 4x (adaptive hard-example weighting, not one fixed template)
#   RECIPE=stage2 os5, then mine with the os5 adapter the same way and run a short second GRPO from it (1 epoch,
#                 lr 1e-5, --focus x4); both models are measured
#   RECIPE=s2only SFT_ADAPTER is already an os5 GRPO adapter: only the second stage runs and is measured
#   RECIPE=trace  os5 with --reward trace (TA-approved Dec 11): wrong answers earn partial credit for the share of
#                 the scripted reference trace they match before the first divergence. The references are built
#                 here from SPLIT only (make_traces.py --style ${STYLE:-rev}, checked against the train labels).
#   RECIPE=tfocus trace plus the focus weighting
# After each model: greedy eval on every EVAL split, margins.py near-misses, sampling at T = 1.5 with n = 64 on the first
# EVAL split, and with TEST=1 the test predictions (never submitted from here).
# Outputs -> runs/arms_out/<first EVAL>_<NAME> (stage2 also ..._s2; BASE64=1 adds the SFT adapter's own n = 64
# sampling as ..._sft), the layout scripts/compare_arms.py reads. Mined kept-traces files are deleted.
# usage: RECIPE=os5 [SEED=0] [TEST=0] [BASE64=0] bash scripts/pipelines/grpo_recipe.sh NAME SFT_ADAPTER SPLIT EVAL...
#   e.g. RECIPE=focus bash scripts/pipelines/grpo_recipe.sh focus runs/init/f0_rev_sft train_nofold0 fold0 validation
#        RECIPE=os5 TEST=1 bash scripts/pipelines/grpo_recipe.sh rev_s0_os5 runs/final/rev_s0/sft/adapter train validation
set -uo pipefail
NAME=$1; SFT=$2; SPLIT=$3; shift 3; EVALS=("$@"); E0=${EVALS[0]}
RECIPE=${RECIPE:-os5}; SEED=${SEED:-0}; TEST=${TEST:-0}
R=runs/recipes/${E0}_$NAME; O=runs/arms_out/${E0}_$NAME
OS5=(--temperature 1.5 --oversample "NN*NN-NN=5")
TRACE=(--reward trace --reference "$R/ref/data.jsonl")
stage() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }

mine() {  # $1 adapter, $2 out dir -> $2/focus.jsonl: a sample fails only if its FIRST `FINAL:` value is wrong
  # (junk after a right answer is not an arithmetic weakness, and GRPO already removes it)
  stage "mine $SPLIT with $1 (n=16, T=1.5)"
  python -u -m src.rft --adapter "$1" --split "$SPLIT" --n 16 --temperature 1.5 --out "$2" 2>&1 \
    | grep -E "pass@1|\"(NN|\()" | tr -d ' \n'; echo
  rm -f "$2/data.jsonl"
  python - "$SPLIT" "$2" <<'EOF'
import json, re, sys
from src.data import load_rows
split, d = sys.argv[1], sys.argv[2]
label = {r["id"]: int(r["answer"]) for r in load_rows(split)}
n = bad = 0
weak = set()
with open(f"{d}/samples.jsonl") as f, open(f"{d}/focus.jsonl", "w") as g:
    for line in f:
        s = json.loads(line)
        m = re.search(r"FINAL:\s*(-?\d+)", s["completion"])
        ok = m is not None and int(m.group(1)) == label[s["id"]]
        n += 1; bad += not ok
        if not ok: weak.add(s["id"])
        g.write(json.dumps({"id": s["id"], "correct": ok}) + "\n")
print(f"mined {n} samples: {bad} with a wrong first FINAL, on {len(weak)} of {len(label)} questions")
EOF
  test -s "$2/focus.jsonl"
}

ref() {  # scripted reference traces of SPLIT's questions only (held-out questions are never loaded)
  stage "reference traces of $SPLIT (style ${STYLE:-rev})"
  python -u scripts/make_traces.py --style "${STYLE:-rev}" --split "$SPLIT" --out "$R/ref" | tr -d ' \n' | cut -c1-200
  echo; test -s "$R/ref/data.jsonl"
}

grpo() {  # $1 init adapter, $2 out dir, then extra src.grpo arguments
  local init=$1 out=$2; shift 2
  stage "grpo on $SPLIT from $init (seed $SEED: $*)"
  python -u -m src.grpo --init-adapter "$init" --split "$SPLIT" --use-vllm --lr-scheduler cosine --save-steps 50 \
    --seed "$SEED" "$@" --out "$out"
}

measure() {  # $1 model dir with adapter/, $2 output dir
  local s
  for s in "${EVALS[@]}"; do
    stage "eval $1 on $s"
    python -u -m src.infer --adapter "$1/adapter" --split "$s" --batch-size 64 --out "$1/eval_$s"
  done
  stage "near-misses of $1"
  python -u scripts/margins.py --adapter "$1/adapter" $(printf -- '--split %s ' "${EVALS[@]}") --batch-size 16
  if [ "$TEST" = 1 ]; then
    stage "test predictions of $1 (not submitted)"
    python -u -m src.infer --adapter "$1/adapter" --split test --batch-size 64 --out "$1/submission.csv"
  fi
  mkdir -p "$2" && cp -r "$1/adapter" "$2/"
  for s in "${EVALS[@]}"; do cp -r "$1/eval_$s" "$2/"; done
  if [ "$TEST" = 1 ]; then cp "$1/submission.csv" "$2/"; fi
  cp "$1/run_config.json" "$1/log.jsonl" "$2/" 2>/dev/null
  N=64 BATCH=8 bash scripts/pipelines/samp15.sh "$1/adapter" "$E0" "$2"
}

mkdir -p "$R"
if [ "${BASE64:-0}" = 1 ]; then
  stage "SFT baseline: sampling at T=1.5 (n=64) on $E0"
  N=64 BATCH=8 bash scripts/pipelines/samp15.sh "$SFT" "$E0" "${O}_sft"
fi
FIRST="$R/grpo/adapter"
case $RECIPE in
  os5|stage2) grpo "$SFT" "$R/grpo" "${OS5[@]}" || exit 1 ;;
  focus) mine "$SFT" "$R/mine" || exit 1
         grpo "$SFT" "$R/grpo" "${OS5[@]}" --focus "$R/mine/focus.jsonl" --focus-factor 4 || exit 1 ;;
  trace) ref || exit 1
         grpo "$SFT" "$R/grpo" "${OS5[@]}" "${TRACE[@]}" || exit 1 ;;
  tfocus) ref || exit 1; mine "$SFT" "$R/mine" || exit 1
          grpo "$SFT" "$R/grpo" "${OS5[@]}" "${TRACE[@]}" --focus "$R/mine/focus.jsonl" --focus-factor 4 || exit 1 ;;
  s2only) FIRST=$SFT ;;  # SFT_ADAPTER is already an os5 GRPO adapter: run only the second stage from it
  *) echo "unknown RECIPE=$RECIPE"; exit 2 ;;
esac
[ "$RECIPE" != s2only ] && measure "$R/grpo" "$O"
if [ "$RECIPE" = stage2 ] || [ "$RECIPE" = s2only ]; then
  mine "$FIRST" "$R/mine2" || exit 1
  grpo "$FIRST" "$R/grpo2" --temperature 1.5 --epochs 1 --lr 1e-5 \
    --focus "$R/mine2/focus.jsonl" --focus-factor 4 || exit 1
  measure "$R/grpo2" "${O}_s2"
fi
stage done
