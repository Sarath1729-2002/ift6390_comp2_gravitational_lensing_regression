#!/bin/bash
# CNN adversarial validation for every kind of move, in parallel on one node (~5 min).
#   sbatch slurm/adv.sh      ->  logs/lens_adv_<id>.out
#SBATCH --job-name=lens_adv
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=0:30:00
#SBATCH --output=logs/%x_%j.out
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
i=0
for aug in bilinear bicubic exact fourier control; do
    CUDA_VISIBLE_DEVICES=$((i % 4)) python scripts/adv_cnn.py $aug 3000 &
    i=$((i + 1))
done
wait
