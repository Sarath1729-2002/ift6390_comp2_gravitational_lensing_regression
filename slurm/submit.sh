#!/bin/bash
# Submit every line of a config file as one Slurm array.
#   bash slurm/submit.sh <config file> <time limit> [max jobs running at once]
#   bash slurm/submit.sh slurm/configs/sweep.txt 1:00:00
#   bash slurm/submit.sh slurm/configs/full.txt 3:00:00 40
# Needs your allocation:  export SBATCH_ACCOUNT=def-<your PI>   (sbatch reads it automatically)
# Optional GPU type:      export LENS_GPU=a100   ->  --gpus-per-node=a100:1
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"
TIME="${2:-1:00:00}"
MAX="${3:-100}"
N=$(grep -c . "$CONFIG")
: "${SBATCH_ACCOUNT:?set it first: export SBATCH_ACCOUNT=def-<your PI>}"
GPU_ARG=()
[ -n "${LENS_GPU:-}" ] && GPU_ARG=(--gpus-per-node="${LENS_GPU}:1")
mkdir -p logs
sbatch --array="0-$((N - 1))%${MAX}" --time="$TIME" --job-name="lens_$(basename "$CONFIG" .txt)" \
    "${GPU_ARG[@]}" slurm/run_array.sh "$CONFIG"
echo "submitted $N tasks from $CONFIG (time limit $TIME). Watch: squeue -u \$USER ; tail -f logs/*"
