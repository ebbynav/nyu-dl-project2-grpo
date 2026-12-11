#!/bin/bash
# Submit every job in scripts/hpc/jobs.txt that has no exit code yet and is not queued. Cloud nodes sometimes fail to
# boot and Slurm cancels the job; run this again to retry those. A job that ran and failed has an exit code: delete
# runs/hpc/NAME.exit_code to rerun it. Optional argument: a regex; only matching job names are submitted.
# TIME=HH:MM:SS sets the time limit (default 8 h from job.sbatch); Slurm reserves the whole limit against the
# per-user GPU-minute quota, so a short limit lets more jobs run at once.
cd "$(dirname "$0")/../.."
PAT=${1:-.}
queued=$(squeue --me -h -o %j)
while IFS='|' read -r name cmd; do
    if [ -z "$name" ] || [ "${name:0:1}" = "#" ]; then continue; fi
    grep -qE "$PAT" <<<"$name" || continue
    [ -f "runs/hpc/$name.exit_code" ] && continue
    grep -qx "$name" <<<"$queued" && continue
    echo "submit $name: $(sbatch --parsable --job-name="$name" ${TIME:+--time=$TIME} scripts/hpc/job.sbatch "$cmd")"
done < scripts/hpc/jobs.txt
