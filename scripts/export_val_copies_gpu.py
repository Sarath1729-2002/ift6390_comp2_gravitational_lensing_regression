# Re-create Kaggle's validation copies on a cluster GPU and save them as data/val_copies_kaggle.npz.
#   sbatch slurm/export_val.sh        (or: python scripts/export_val_copies_gpu.py on a GPU node)
#
# Why this needs care: PyTorch's CUDA random generator spreads a draw over a number of thread blocks that
# depends on the GPU (number of SMs x threads per SM). Small draws (the 2000 shifts and rotations) come out the
# same on any GPU; large draws (the 8 million noise values) only match on a GPU with the same layout as
# Kaggle's T4 (40 SMs x 1024 threads). So:
#   check 1: the GPU layout must match the T4's, otherwise we refuse (use the Kaggle cell instead)
#   check 2: the shifts must match Kaggle's: Kaggle's out-of-fold centre predictions of mt_w2.0_1000 were 0.96 px
#            from Kaggle's true centres, so they must be ~0.96 px from ours too (a mismatch gives ~8 px)
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.data import SEED, LensData, find_data_dir  # noqa: E402

KAGGLE_LAYOUT = 40 * 1024             # Tesla T4: 40 SMs x 1024 threads per SM
KAGGLE_TORCH = "2.11"
KAGGLE_CENTRE_ERROR = 0.96            # out-of-fold centre error of mt_w2.0_1000 printed in the Kaggle log

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda")
p.add_argument("--centres", default="kaggle/run_dec3/centre_oof_mt_w2.0_1000.npy")
p.add_argument("--out", default="data/val_copies_kaggle.npz")
p.add_argument("--force", action="store_true", help="save even if the GPU layout differs (not recommended)")
args = p.parse_args()

ok = True
if args.device.startswith("cuda"):
    props = torch.cuda.get_device_properties(0)
    layout = props.multi_processor_count * props.max_threads_per_multi_processor
    print(f"GPU {props.name}: {props.multi_processor_count} SMs x {props.max_threads_per_multi_processor} threads"
          f" = {layout} (Kaggle T4: {KAGGLE_LAYOUT})")
    if layout != KAGGLE_LAYOUT:
        print("CHECK 1 FAILED: different GPU layout, so the noise values would differ from Kaggle's.")
        print("  -> ask for a T4 (export LENS_GPU=t4, e.g. on Graham) or run kaggle/export_val_copies.py on Kaggle.")
        ok = False
    else:
        print("check 1 ok: same GPU layout as Kaggle's T4")
else:
    print(f"device {args.device}: CPU random numbers never match Kaggle's CUDA ones (this run only tests the code)")
    ok = False
if not torch.__version__.startswith(KAGGLE_TORCH):
    print(f"note: torch {torch.__version__} here, {KAGGLE_TORCH} on Kaggle; random kernels rarely change, but can")

# exactly the Kaggle recipe: one CUDA generator seeded 42, move() then add_noise(), same order of draws
data = LensData(find_data_dir(), args.device)
g = torch.Generator(device=args.device).manual_seed(SEED)
with torch.no_grad():
    moved, centre = data.move(data.raw_train, g)
    noisy = data.add_noise(moved, g)
centre = centre.cpu().numpy()

kaggle_pred = np.load(args.centres)
err = float(np.linalg.norm(kaggle_pred - centre, axis=1).mean())
print(f"Kaggle's predicted centres vs our true centres: {err:.2f} px (expected ~{KAGGLE_CENTRE_ERROR})")
if abs(err - KAGGLE_CENTRE_ERROR) < 0.1:
    print("check 2 ok: shifts and rotations match Kaggle's")
else:
    print("CHECK 2 FAILED: the shifts differ from Kaggle's")
    ok = False

if ok or args.force:
    np.savez(args.out, noisy=noisy.cpu().numpy(), centre=centre)
    print(f"saved {args.out} | checksum {float(noisy.double().sum()):.6f} (compare with the Kaggle cell if unsure)")
else:
    print("NOT saved. Training still works without it (CPU-made copies); only blend CVs with Kaggle models"
          " become a bit optimistic.")
    sys.exit(1)
