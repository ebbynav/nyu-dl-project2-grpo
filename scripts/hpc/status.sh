#!/bin/bash
# Queue state, then each job's exit code and its latest stage/accuracy lines.
cd "$(dirname "$0")/../.."
squeue --me -o "%.10i %.22j %.9T %.10M %.10l %R"
for log in runs/hpc/*.log; do
    [ -f "$log" ] || continue
    n=$(basename "$log" .log)
    echo "[$n] exit=$(cat "runs/hpc/$n.exit_code" 2>/dev/null || echo -) | $(grep -E '^(===|accuracy)' "$log" | tail -2 | tr '\n' ' ')"
    tail -n 1 "$log"
done
