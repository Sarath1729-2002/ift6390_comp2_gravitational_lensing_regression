#!/bin/bash
# One WHOLE NODE (4 H100s) works through a block of lines of a config file: 8 workers (2 per GPU, our models
# are small) each take every 8th line of the block. Each line = one fold of one run (python -m lens.train).
# Submitted by slurm/submit.sh, which sets --array (one array task per block), --time and the job name.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --output=logs/%x_%A_%a.out
set -uo pipefail
CONFIG="$1"
BLOCK="$2"                                   # lines per node job
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
NGPU=$(nvidia-smi -L | wc -l)
WORKERS=$((NGPU * ${LENS_PER_GPU:-2}))
FIRST=$(( ${SLURM_ARRAY_TASK_ID:-0} * BLOCK ))
TOTAL=$(grep -c . "$CONFIG")
LAST=$(( FIRST + BLOCK < TOTAL ? FIRST + BLOCK : TOTAL ))
export OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "lines $FIRST-$((LAST - 1)) of $CONFIG on $NGPU GPUs, $WORKERS workers"

for ((w = 0; w < WORKERS; w++)); do
    (
        gpu=$((w % NGPU))
        for ((i = FIRST + w; i < LAST; i += WORKERS)); do
            ARGS=$(sed -n "$((i + 1))p" "$CONFIG")
            LOG="logs/$(basename "$CONFIG" .txt)_line${i}.out"
            echo "worker $w gpu $gpu line $i -> $LOG"
            CUDA_VISIBLE_DEVICES=$gpu python -m lens.train $ARGS ${LENS_EXTRA:-} > "$LOG" 2>&1 \
                || echo "line $i FAILED, see $LOG"
        done
    ) &
done
wait
echo "node done"
