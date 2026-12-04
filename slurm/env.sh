# Sourced by every job and by setup_env.sh. Everything big lives on $SCRATCH (home quota is tiny).
module load StdEnv/2023 python/3.11 2>/dev/null || true
BIG="${SCRATCH:-$HOME}"
export LENS_VENV="${LENS_VENV:-$BIG/envs/lens}"
export PIP_CACHE_DIR="$BIG/.cache/pip"
export HF_HOME="$BIG/.cache/huggingface"
export TORCH_HOME="$BIG/.cache/torch"
export XDG_CACHE_HOME="$BIG/.cache"
if [ -n "${LENS_CONDA_ENV:-}" ]; then
    eval "$(conda shell.bash hook)"          # alternative: export LENS_CONDA_ENV=<env> to use conda
    conda activate "$LENS_CONDA_ENV"
elif [ -f "$LENS_VENV/bin/activate" ]; then
    source "$LENS_VENV/bin/activate"
fi
export HF_HUB_OFFLINE=1          # compute nodes have no internet: weights come from weights/*.pth
export PYTHONUNBUFFERED=1
