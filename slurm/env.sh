# Sourced by every job and by setup_env.sh. Edit once if your environment differs.
# Default: a Python virtualenv in ~/envs/lens built from the Alliance (Compute Canada) wheelhouse.
module load StdEnv/2023 python/3.11 2>/dev/null || true
if [ -n "${LENS_CONDA_ENV:-}" ]; then
    # alternative: export LENS_CONDA_ENV=<your env> before submitting to use conda instead
    eval "$(conda shell.bash hook)"
    conda activate "$LENS_CONDA_ENV"
else
    source "${LENS_VENV:-$HOME/envs/lens}/bin/activate"
fi
export HF_HUB_OFFLINE=1          # compute nodes have no internet: weights come from weights/*.pth
export PYTHONUNBUFFERED=1
