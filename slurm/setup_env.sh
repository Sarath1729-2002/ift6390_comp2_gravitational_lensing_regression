#!/bin/bash
# Run ONCE on the LOGIN node (needs internet), from the repo root (clone the repo on $SCRATCH):
#   bash slurm/setup_env.sh
# 1) Python env on $SCRATCH  2) unzip data  3) download pretrained weights  4) write configs  5) run tests
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
unset HF_HUB_OFFLINE                        # the login node may download

if [ -z "${LENS_CONDA_ENV:-}" ] && [ ! -f "$LENS_VENV/bin/activate" ]; then
    mkdir -p "$(dirname "$LENS_VENV")"
    virtualenv --no-download "$LENS_VENV" 2>/dev/null || python -m venv "$LENS_VENV"
fi
[ -z "${LENS_CONDA_ENV:-}" ] && source "$LENS_VENV/bin/activate"

# one package at a time: the cluster wheelhouse first (--no-index, prebuilt for this cluster, no big
# downloads); only a package missing there comes from PyPI, and then WITHOUT its dependencies, so PyPI never
# pulls a second multi-GB torch
for pkg in numpy pandas scikit-learn torch torchvision pyyaml safetensors huggingface_hub pytest timm; do
    if pip install --no-index -q "$pkg" 2>/dev/null; then
        echo "$pkg: from the cluster wheelhouse"
    else
        pip install --no-cache-dir --no-deps -q "$pkg" && echo "$pkg: from PyPI (no dependencies)"
    fi
done
python -c "import torch, timm; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| timm', timm.__version__)"

[ -f data/train_images.npy ] || unzip -o -q data/galaxy-mass-regression.zip -d data/
python scripts/fetch_weights.py
# the jobs unpack this one file onto the node's local disk (fast) instead of reading the venv's ~20k files
[ -z "${LENS_CONDA_ENV:-}" ] && tar -C "$(dirname "$LENS_VENV")" -cf "$LENS_VENV.tar" "$(basename "$LENS_VENV")"
python scripts/make_sweep.py
mkdir -p logs runs results
python -m pytest -q tests --ignore=tests/test_pipeline.py   # fast checks; the slow end-to-end test runs in slurm/smoke.sh
python -c "import torch, timm, numpy, pandas, sklearn; print('torch', torch.__version__, '| timm', timm.__version__, '| numpy', numpy.__version__, '| pandas', pandas.__version__, '| sklearn', sklearn.__version__)" | tee results/versions.txt
echo "setup done. Next: export SBATCH_ACCOUNT=<your account>  then  sbatch slurm/smoke.sh"
