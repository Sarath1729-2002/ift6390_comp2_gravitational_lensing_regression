# Lens mass regression with pretrained backbones (IFT6390 Competition 2)

Predict log10 lens mass from 64×64 single-band images (metric: MAE). This repo runs the Kaggle pipeline on a
Slurm cluster (Compute Canada / Alliance) with **ImageNet-pretrained timm backbones**, one fold per job.

The simulation is identical to the Kaggle scripts (`lens_mt.py`):
- **Training images:** random flip + rotation, a ±10 px shift, test-level Gaussian noise (σ drawn from the 1036 measured test noise levels), then asinh normalisation.
- **Folds:** the same 5-fold split (KFold, shuffle, seed 42).
- **Prediction:** averaged over the 8 dihedral symmetries.

What's new:
- The 64 px image is enlarged to 128 or 224 px and fed to a pretrained backbone (ResNet18/34/50, EfficientNet-B0/B2, ConvNeXt-nano/tiny, RegNetY-1.6GF). The 3-channel first layer is turned into 1 channel by summing its RGB filters.
- Weight averaging (EMA, decay 0.999), plus the lens-centre helper loss.

## Layout
```
lens/data.py         data, noise, shifts, validation copies, folds
lens/models.py       pretrained backbone (or our from-scratch CNN) + mass head + centre head
lens/train.py        train one fold:  python -m lens.train --help
lens/grid.py         the sweep: which configs are tried
scripts/             fetch_weights, make_sweep, time_estimate, pick_full, merge_folds, blend
slurm/               env.sh, setup_env.sh, smoke.sh, submit.sh, run_array.sh, configs/*.txt
kaggle/              export_val_copies.py (paste into a Kaggle cell)
tests/               pytest suite (CPU, ~2 min)
data/                galaxy-mass-regression.zip (competition data)
```

## Steps on the cluster
```bash
# 0) on the LOGIN node (it has internet; compute nodes do not)
git clone https://github.com/Sarath1729-2002/ift6390_comp2_gravitational_lensing_regression.git
cd ift6390_comp2_gravitational_lensing_regression
bash slurm/setup_env.sh            # venv in ~/envs/lens, unzip data, download weights, write sweep, run tests
                                   # (to use conda instead: export LENS_CONDA_ENV=<env> first)
export SBATCH_ACCOUNT=def-<your PI>    # put it in ~/.bashrc

# 1) smoke test: one ~20-min job, every backbone 3 epochs on a GPU node, prints speed per backbone
sbatch slurm/smoke.sh
cat logs/lens_smoke_*.out          # last table = minutes per sweep fold and per full fold

# 2) sweep: 40 configs x folds 0-1, 300 epochs (80 jobs)
bash slurm/submit.sh slurm/configs/sweep.txt 1:00:00

# 3) rank + pick: prints the comparison table and a verdict, writes slurm/configs/full.txt
python scripts/pick_full.py                       # default: top 4 configs x seeds 42 43 44 x 5 folds
bash slurm/submit.sh slurm/configs/full.txt 3:00:00

# 4) assemble + blend with the Kaggle models
python scripts/merge_folds.py runs/full           # -> results/oof_*, testpred_*, submission_*, cv_table.csv
python scripts/blend.py                           # -> results/submission_blend*.csv
```
- **Resubmitting is safe:** finished folds are skipped. So after a timeout or preemption, run the same `submit.sh` line again.
- **Partial results:** `pick_full.py` and `merge_folds.py` work on whatever has finished so far.
- **Time limits:** take them from the smoke job's table and add a margin. 1:00:00 for the sweep and 3:00:00 for the full stage are safe on V100/A100.
- **GPU type:** `export LENS_GPU=a100` (or v100, …) asks for a specific GPU.

## Blending with the Kaggle models (same validation images)
The Kaggle out-of-fold files were scored on validation copies made with a CUDA random generator on a T4. CUDA
random numbers are not guaranteed to match on other GPU types, so we export the copies instead of regenerating
them:
1. Make `data/val_copies_kaggle.npz` **before** the sweep, either way:
   - **cluster:** `sbatch slurm/export_val.sh`. It needs a **T4**, because PyTorch's large CUDA random draws only match on a GPU with the same layout as Kaggle's T4. The script refuses on other GPUs, and checks itself against Kaggle's saved centre predictions (it expects 0.96 px; a mismatch gives about 10 px).
   - **Kaggle:** run `kaggle/export_val_copies.py` in one cell (GPU on) and download the file into `data/`.

   Every run prints which copies it used (`validation copies: Kaggle export` vs `generated on CPU`).
2. The Kaggle outputs of the Dec 3 run are already in `kaggle/`: `oof_*` and `testpred_*` for mt_w1.0, mt_w2.0, rc_cart_ref, rc_polar and rc_polar_ref. The logs, scripts and centres are in `kaggle/run_dec3/`.

Without step 1 everything still works; only the CVs of blends that mix Kaggle and cluster models become
optimistic (`blend.py` warns).

## Decision rule
A CV difference under 0.0005 is noise: identical reruns differ by about 0.0002, and the public leaderboard wobbles by about ±0.0008. `pick_full.py` prints these paired comparisons, all on the same folds and validation images:
- best config vs our Kaggle model, reproduced here on the same 300-epoch budget;
- pretrained vs random init (ResNet18, ConvNeXt-nano, EfficientNet-B0);
- with vs without weight averaging;
- with vs without the centre helper loss.

## Tests
`python -m pytest -q tests` (CPU, about 2 minutes) checks:
- the measured test noise level (0.1346);
- that the shift puts the lens exactly where its centre label says;
- that the validation copies are identical every time and load from the Kaggle export;
- that the folds are the Kaggle folds;
- that every backbone builds with 1 channel;
- that local pretrained weights load correctly;
- that symmetry averaging is exactly invariant, and that EMA works;
- the full workflow end to end on a tiny fake dataset (train → resubmit skip → merge → seed average → pick → blend).

## Versions
`slurm/setup_env.sh` writes the exact versions used to `results/versions.txt`. Developed with Python 3.11–3.13,
torch 2.x, timm 1.0, numpy, pandas, scikit-learn.
