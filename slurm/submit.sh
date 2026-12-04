#!/bin/bash
# Submit a config file as whole-node jobs: one array task per block of lines.
#   bash slurm/submit.sh <config file> <time limit> [lines per node, default 16]
#   bash slurm/submit.sh slurm/configs/sweep.txt 2:00:00          (80 lines -> 5 nodes)
#   bash slurm/submit.sh slurm/configs/full.txt 6:00:00 16
# Needs: export SBATCH_ACCOUNT=<your account>  (sbatch reads it). GPU type: LENS_GPU (default h100:4).
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"
TIME="${2:-2:00:00}"
BLOCK="${3:-16}"
N=$(grep -c . "$CONFIG")
NODES=$(( (N + BLOCK - 1) / BLOCK ))
: "${SBATCH_ACCOUNT:?set it first: export SBATCH_ACCOUNT=<your account>}"
mkdir -p logs
sbatch --array="0-$((NODES - 1))" --time="$TIME" --gpus-per-node="${LENS_GPU:-h100:4}" \
    --job-name="lens_$(basename "$CONFIG" .txt)" slurm/node.sh "$CONFIG" "$BLOCK"
echo "submitted $N lines as $NODES node jobs ($BLOCK lines each). Watch: squeue -u \$USER ; ls logs/"
