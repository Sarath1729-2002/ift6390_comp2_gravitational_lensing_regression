#!/bin/bash
# ONE job that runs the tests on a GPU node, then every line of slurm/configs/smoke.txt (3 epochs each),
# one after another. Proves the weights load offline and measures speed for scripts/time_estimate.py.
#   sbatch slurm/smoke.sh          (needs: export SBATCH_ACCOUNT=def-<your PI>)
#SBATCH --job-name=lens_smoke
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:45:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m pytest -q tests
while read -r ARGS; do
    [ -z "$ARGS" ] && continue
    python -m lens.train $ARGS --log-every 3
done < slurm/configs/smoke.txt
python scripts/time_estimate.py
