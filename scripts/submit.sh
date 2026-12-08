#!/usr/bin/env bash
# Validate a submission CSV, then submit it to Kaggle. Only run after the user approves the submission.
#   scripts/submit.sh runs/X/submission.csv "Run name: recipe, val 0.993 (298/300)"
set -euo pipefail
cd "$(dirname "$0")/.."
csv="$1"; msg="$2"
.venv/bin/python - "$csv" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
sample = [r["id"] for r in csv.DictReader(open("data/sample_submission.csv"))]
assert list(rows[0].keys()) == ["id", "answer"], rows[0].keys()
assert [r["id"] for r in rows] == sample, "ids differ from sample_submission.csv"
bad = [r for r in rows if not r["answer"].lstrip("-").isdigit() or r["answer"] == "-999999"]
assert not bad, f"{len(bad)} invalid answers, e.g. {bad[:3]}"
print(f"OK: {len(rows)} rows, ids match sample_submission.csv, all integers")
EOF
~/.local/bin/kaggle competitions submissions nyu-dl-f26-project-2 | head -4
~/.local/bin/kaggle competitions submission-limits nyu-dl-f26-project-2
~/.local/bin/kaggle competitions submit nyu-dl-f26-project-2 -f "$csv" -m "$msg"
