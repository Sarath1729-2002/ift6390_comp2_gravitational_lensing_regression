# ---- paste into ONE Kaggle notebook cell (GPU T4 accelerator ON, competition data attached) ----------------
# Re-creates the exact validation copies used by lens_mt.py / lens_rc.py on Kaggle (seed 42, CUDA generator)
# and saves them, so the cluster runs are scored on the very same images as the Kaggle out-of-fold files.
# CUDA random numbers can differ between GPU types, which is why we export them instead of regenerating.
# Takes ~10 seconds. Download /kaggle/working/val_copies_kaggle.npz and put it in data/ of the repo.
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda:0"
SEED, SHIFT_SIZE = 42, 10.0
data_dir = sorted(Path("/kaggle/input").rglob("train_images.npy"))[0].parent
X_train = np.load(data_dir / "train_images.npy").astype(np.float32)
X_test = np.load(data_dir / "test_images.npy").astype(np.float32)
corners = X_test[:, np.hypot(*np.mgrid[0:64, 0:64] - 31.5) > 28]
TEST_NOISE = 1.4826 * np.median(np.abs(corners - np.median(corners, axis=1, keepdims=True)), axis=1)
noise_pool = torch.tensor(TEST_NOISE, dtype=torch.float32, device=DEVICE)


def add_noise(x, generator=None):
    pick = torch.randint(0, len(noise_pool), (len(x),), device=x.device, generator=generator)
    return x + noise_pool[pick].view(-1, 1, 1, 1) * torch.randn(x.shape, device=x.device, generator=generator)


def move(x, generator=None):
    # identical to lens_mt.py (square shifts of +-10 px), same order of random draws
    n = len(x)
    angle = torch.rand(n, device=DEVICE, generator=generator) * 2 * np.pi
    flip = torch.where(torch.rand(n, device=DEVICE, generator=generator) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    A = torch.stack([torch.stack([cos * flip, -sin], 1), torch.stack([sin * flip, cos], 1)], 1)
    centre_px = (torch.rand(n, 2, device=DEVICE, generator=generator) * 2 - 1) * SHIFT_SIZE
    t = -(A @ (centre_px / 32).unsqueeze(2)).squeeze(2)
    grid = F.affine_grid(torch.cat([A, t.unsqueeze(2)], 2), [n, 1, 64, 64], align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False), centre_px


raw_train = torch.tensor(X_train).unsqueeze(1).to(DEVICE)
g = torch.Generator(device=DEVICE).manual_seed(SEED)
with torch.no_grad():
    moved_val, centre_val = move(raw_train, generator=g)
    noisy_val = add_noise(moved_val, generator=g)
np.savez("/kaggle/working/val_copies_kaggle.npz", noisy=noisy_val.cpu().numpy(), centre=centre_val.cpu().numpy())
print(torch.__version__, torch.cuda.get_device_name(0))
print("saved /kaggle/working/val_copies_kaggle.npz | checksum", float(noisy_val.double().sum()),
      "| first centres", centre_val[:2].cpu().numpy().round(3).tolist())
