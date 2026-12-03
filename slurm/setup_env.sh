#!/bin/bash
# Run ONCE on the LOGIN node (needs internet), from the repo root:   bash slurm/setup_env.sh
# 1) Python environment  2) unzip data  3) download pretrained weights  4) write the sweep  5) run the tests
set -euo pipefail
cd "$(dirname "$0")/.."
module load StdEnv/2023 python/3.11 2>/dev/null || true

if [ -z "${LENS_CONDA_ENV:-}" ] && [ ! -d "${LENS_VENV:-$HOME/envs/lens}" ]; then
    virtualenv --no-download "${LENS_VENV:-$HOME/envs/lens}" 2>/dev/null || python -m venv "${LENS_VENV:-$HOME/envs/lens}"
    source "${LENS_VENV:-$HOME/envs/lens}/bin/activate"
    pip install --no-index --upgrade pip || pip install --upgrade pip
    # Alliance wheelhouse first (--no-index); fall back to PyPI for anything missing there
    pip install --no-index torch torchvision timm numpy pandas scikit-learn pytest \
        || pip install torch torchvision timm numpy pandas scikit-learn pytest
fi
source slurm/env.sh
unset HF_HUB_OFFLINE             # the login node may download

[ -f data/train_images.npy ] || unzip -o -q data/galaxy-mass-regression.zip -d data/
python scripts/fetch_weights.py
python scripts/make_sweep.py
mkdir -p logs runs results
python -m pytest -q tests
python -c "import torch, timm, numpy, pandas, sklearn; print('versions: torch', torch.__version__, '| timm', timm.__version__, '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| sklearn', sklearn.__version__)" | tee results/versions.txt
echo "setup done. Next: export SBATCH_ACCOUNT=def-<your PI>  then  sbatch slurm/smoke.sh"
