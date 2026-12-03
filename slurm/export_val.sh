#!/bin/bash
# Re-create Kaggle's validation copies on a T4 GPU (see scripts/export_val_copies_gpu.py for why a T4).
#   LENS_GPU=t4 is set below; clusters without T4s: use kaggle/export_val_copies.py on Kaggle instead.
#   sbatch slurm/export_val.sh
#SBATCH --job-name=lens_export_val
#SBATCH --gpus-per-node=t4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:15:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python scripts/export_val_copies_gpu.py
