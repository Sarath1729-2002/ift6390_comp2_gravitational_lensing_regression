#!/bin/bash
# ONE whole-node job: the tests on a GPU node, then every line of slurm/configs/smoke.txt (3 epochs each,
# 8 at a time). Proves the weights load offline and measures speed (scripts/time_estimate.py).
#   sbatch slurm/smoke.sh          (needs: export SBATCH_ACCOUNT=<your account>)
#SBATCH --job-name=lens_smoke
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=0:45:00
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python -m pytest -q tests
N=$(grep -c . slurm/configs/smoke.txt)
LENS_EXTRA="--log-every 3" SLURM_ARRAY_TASK_ID=0 bash slurm/node.sh slurm/configs/smoke.txt "$N"
grep -h "done\|Error\|error" logs/smoke_line*.out | tail -40
python scripts/time_estimate.py
