#!/bin/bash
# One job on NYU HPC Cloud Bursting (1x A100 40 GB), inside the Singularity + overlay environment from setup_env.sh.
# From the project folder:   sbatch --job-name=NAME scripts/hpc/job.sbatch "SHELL COMMAND"
# e.g. sbatch --job-name=h_reward_starter scripts/hpc/job.sbatch \
#        "INIT=runs/p1/sft_all_r1/adapter GRPO='--reward starter' bash scripts/pipelines/variant.sh runs/hpc/reward_starter"
# Output: runs/hpc/NAME.log and runs/hpc/NAME.exit_code (the command writes its own results under runs/).
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64GB
#SBATCH --time=08:00:00
#SBATCH --export=ALL
#SBATCH --output=runs/hpc/slurm-%x-%j.out
set -uo pipefail
PROJ=${PROJ:-$SLURM_SUBMIT_DIR}
ENV=${ENV:-$PROJ/env}
cd "$PROJ"
mkdir -p runs/hpc
LOG=runs/hpc/$SLURM_JOB_NAME.log
echo "$(date) job $SLURM_JOB_ID on $(hostname): $1" >> "$LOG"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >> "$LOG" 2>&1
singularity exec --nv --overlay "$ENV/overlay.ext3:ro" "$ENV/image.sif" /bin/bash -c \
    "source /ext3/env.sh && cd '$PROJ' && export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME='$PROJ/env/hf' && $1" \
    >> "$LOG" 2>&1
echo $? > "runs/hpc/$SLURM_JOB_NAME.exit_code"
