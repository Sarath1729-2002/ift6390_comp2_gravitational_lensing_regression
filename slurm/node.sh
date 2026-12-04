#!/bin/bash
# One WHOLE NODE (4 H100s) works through a block of lines of a config file: 8 workers (2 per GPU, our models
# are small) each take every 8th line of the block. Each line = one fold of one run (python -m lens.train).
# Everything the training reads (environment, code, data, weights) and every cache is first copied to the
# node's local disk ($SLURM_TMPDIR): the shared filesystems stall on many small reads and on file locks.
# Results and logs are still written to the repo on $SCRATCH.
# Submitted by slurm/submit.sh, which sets --array (one array task per block), --time and the job name.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --output=logs/%x_%A_%a.out
set -uo pipefail
CONFIG="$(realpath "$1")"
BLOCK="$2"                                   # lines per node job
SUBMIT="$SLURM_SUBMIT_DIR"
cd "$SUBMIT"
source slurm/env.sh
LOCAL="${SLURM_TMPDIR:-/tmp/$USER/lens_$$}"
mkdir -p "$LOCAL/cache" "$LOCAL/repo" "$LOCAL/data"
echo "staging to $LOCAL ($(date +%T))"

# 1) environment: one tarball (made by setup_env.sh) unpacked locally = one big sequential read
if [ -z "${LENS_CONDA_ENV:-}" ]; then
    [ -f "$LENS_VENV.tar" ] || tar -C "$(dirname "$LENS_VENV")" -cf "$LENS_VENV.tar" "$(basename "$LENS_VENV")"
    tar -C "$LOCAL" -xf "$LENS_VENV.tar"
    export VIRTUAL_ENV="$LOCAL/$(basename "$LENS_VENV")"
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi
# 2) caches on local disk (no lock files on the shared filesystem)
export XDG_CACHE_HOME="$LOCAL/cache" TORCH_HOME="$LOCAL/cache/torch" TRITON_CACHE_DIR="$LOCAL/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL/cache/inductor" CUDA_CACHE_PATH="$LOCAL/cache/nv" MPLCONFIGDIR="$LOCAL/cache/mpl"
# 3) code, data, weights
cp -r lens "$LOCAL/repo/"
cp data/*.npy data/*.csv "$LOCAL/data/"
[ -f data/val_copies_kaggle.npz ] && cp data/val_copies_kaggle.npz "$LOCAL/data/"
cp -r weights "$LOCAL/"
python -c "import torch, timm; print('python ok: torch', torch.__version__, '| timm', timm.__version__)"
echo "staged ($(date +%T), $(du -sh "$LOCAL" | cut -f1))"

NGPU=$(nvidia-smi -L | wc -l)
WORKERS=$((NGPU * ${LENS_PER_GPU:-2}))
FIRST=$(( ${SLURM_ARRAY_TASK_ID:-0} * BLOCK ))
TOTAL=$(grep -c . "$CONFIG")
LAST=$(( FIRST + BLOCK < TOTAL ? FIRST + BLOCK : TOTAL ))
export OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "lines $FIRST-$((LAST - 1)) of $CONFIG on $NGPU GPUs, $WORKERS workers"

cd "$LOCAL/repo"                             # python imports lens/ from the local copy
for ((w = 0; w < WORKERS; w++)); do
    (
        gpu=$((w % NGPU))
        for ((i = FIRST + w; i < LAST; i += WORKERS)); do
            ARGS=$(sed -n "$((i + 1))p" "$CONFIG")
            OUT=$(echo "$ARGS" | grep -o -- '--out-dir [^ ]*' | cut -d' ' -f2)
            LOG="$SUBMIT/logs/$(basename "$CONFIG" .txt)_line${i}.out"
            echo "worker $w gpu $gpu line $i -> $LOG ($(date +%T))"
            CUDA_VISIBLE_DEVICES=$gpu python -m lens.train $ARGS ${LENS_EXTRA:-} \
                --out-dir "$SUBMIT/$OUT" --data-dir "$LOCAL/data" --weights-dir "$LOCAL/weights" \
                --val-copies "$LOCAL/data/val_copies_kaggle.npz" > "$LOG" 2>&1 \
                || echo "line $i FAILED, see $LOG"
        done
    ) &
done
wait
echo "node done ($(date +%T))"
