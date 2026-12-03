#!/bin/bash
# One Slurm array task = one line of the config file = one fold of one run.
# Submit through slurm/submit.sh (it sets --array, --time and the job name).
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
CONFIG="$1"
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CONFIG")
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m lens.train $ARGS
