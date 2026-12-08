#!/bin/bash
# Launcher for when no shell is available (submit this through OnDemand's Job Composer, "From Specified Path" =
# this folder): submits the pending jobs of scripts/hpc/jobs.txt that match LAUNCH_PATTERN, then runs the first job
# (h_oof0) itself on this GPU node. Log: runs/hpc/launch_submit.log
#SBATCH --job-name=h_oof0
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64GB
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/as21153/dl2/runs/hpc/slurm-%x-%j.out
export PROJ=/scratch/as21153/dl2
cd "$PROJ"
{ date; bash scripts/hpc/resubmit.sh "${LAUNCH_PATTERN:-oof[1-4]|rft_decomp3|fmt_decomp3}"; squeue --me; } >> runs/hpc/launch_submit.log 2>&1
bash scripts/hpc/job.sbatch "bash scripts/pipelines/oof.sh 0"
