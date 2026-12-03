# Data, noise, geometry and validation copies.
# This is the same simulation as the Kaggle scripts (lens_mt.py): random flip + rotation + shift of the clean
# training image, then white Gaussian noise at a level drawn from the measured test noise levels, then
# asinh normalisation. The 5 folds are the same KFold(shuffle, seed 42) split as on Kaggle.
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold

SEED = 42            # fold split and validation copies, identical for every run
SHIFT_SIZE = 10.0    # test lenses are shifted uniformly within +-10 px (fitted on the average test image)


def find_data_dir(start="data"):
    # the folder holding train_images.npy (inside data/, or anywhere below it after unzipping)
    for root in [Path(start), Path("/kaggle/input"), Path(".")]:
        hits = sorted(root.rglob("train_images.npy")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("train_images.npy not found: run  unzip data/galaxy-mass-regression.zip -d data/")


def measure_test_noise(x_test):
    # noise level of each test image, from the pixels in the corners (no lens light there).
    # 1.4826 * median absolute deviation = standard deviation for Gaussian noise
    yy, xx = np.mgrid[0:64, 0:64]
    corners = x_test[:, np.hypot(yy - 31.5, xx - 31.5) > 28]
    centred = np.abs(corners - np.median(corners, axis=1, keepdims=True))
    return 1.4826 * np.median(centred, axis=1)


def kfold_splits(n):
    return list(KFold(5, shuffle=True, random_state=SEED).split(np.arange(n)))


class LensData:
    """Loads the competition data onto one device and provides the noise / geometry / normalisation."""

    def __init__(self, data_dir, device, val_copies=None):
        self.device = device
        data_dir = Path(data_dir)
        x_train = np.load(data_dir / "train_images.npy").astype(np.float32)     # noiseless, centred
        x_test = np.load(data_dir / "test_images.npy").astype(np.float32)       # noisy, off-centre
        self.y = pd.read_csv(data_dir / "train_labels.csv")["log10_mass"].to_numpy().astype(np.float32)
        self.n_train, self.n_test = len(x_train), len(x_test)

        test_noise = measure_test_noise(x_test)
        self.noise_pool = torch.tensor(test_noise, dtype=torch.float32, device=device)
        self.scale = float(np.median(test_noise))            # asinh scale = typical test noise level

        self.raw_train = torch.tensor(x_train, device=device).unsqueeze(1)    # (n, 1, 64, 64)
        self.raw_test = torch.tensor(x_test, device=device).unsqueeze(1)

        # pixel mean / std after asinh, measured on one noisy copy of the training set (fixed seed)
        g = torch.Generator(device=device).manual_seed(0)
        with torch.no_grad():
            sample = torch.asinh(self.add_noise(self.raw_train, g) / self.scale)
        self.pix_mean, self.pix_std = sample.mean().item(), sample.std().item()

        # targets standardised for training
        self.y_mean, self.y_std = float(self.y.mean()), float(self.y.std())
        self.y_t = torch.tensor((self.y - self.y_mean) / self.y_std, device=device)

        # validation copies: every training image moved + noised ONCE, the same images for every run.
        # Preferred: the exact copies exported from Kaggle (so the out-of-fold predictions here and on Kaggle
        # are scored on the same images and can be blended). Otherwise: generated here on the CPU.
        if val_copies is not None and Path(val_copies).exists():
            saved = np.load(val_copies)
            noisy_val = torch.tensor(saved["noisy"], device=device)
            self.centre_val = torch.tensor(saved["centre"], device=device)
            self.val_source = f"Kaggle export ({val_copies})"
        else:
            noisy_val, self.centre_val = self.make_val_copies_cpu()
            self.val_source = "generated on CPU (seed 42); NOT the Kaggle copies"
        self.x_val = self.normalise(noisy_val)
        self.x_test = self.normalise(self.raw_test)

    # ---- noise ----------------------------------------------------------------------------------------
    def add_noise(self, x, generator=None):
        # Gaussian noise, one test-like noise level per image
        pick = torch.randint(0, len(self.noise_pool), (len(x),), device=x.device, generator=generator)
        sigma = self.noise_pool[pick].view(-1, 1, 1, 1)
        return x + sigma * torch.randn(x.shape, device=x.device, generator=generator)

    def normalise(self, x):
        return (torch.asinh(x / self.scale) - self.pix_mean) / self.pix_std

    # ---- geometry -------------------------------------------------------------------------------------
    def move(self, x, generator=None):
        # random flip, rotation and shift of each clean image (black background, so no edge artefacts).
        # affine_grid maps output position p to input position A p + t. The lens centre (input 0) ends up at
        # p = -A^-1 t; we choose where it should land (centre_px) and solve for t. 1 pixel = 1/32 grid units.
        n, dev = len(x), x.device
        angle = torch.rand(n, device=dev, generator=generator) * 2 * np.pi
        flip = torch.where(torch.rand(n, device=dev, generator=generator) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(angle), torch.sin(angle)
        row0 = torch.stack([cos * flip, -sin], 1)
        row1 = torch.stack([sin * flip, cos], 1)
        a = torch.stack([row0, row1], 1)                                           # (n, 2, 2)
        centre_px = (torch.rand(n, 2, device=dev, generator=generator) * 2 - 1) * SHIFT_SIZE
        t = -(a @ (centre_px / 32).unsqueeze(2)).squeeze(2)
        theta = torch.cat([a, t.unsqueeze(2)], 2)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        moved = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return moved, centre_px

    def make_val_copies_cpu(self):
        # same recipe as on Kaggle, but with a CPU generator so it is identical on every machine
        g = torch.Generator(device="cpu").manual_seed(SEED)
        cpu_noise = self.noise_pool.cpu()
        with torch.no_grad():
            moved, centre = self.move(self.raw_train.cpu(), g)
            pick = torch.randint(0, len(cpu_noise), (len(moved),), generator=g)
            noisy = moved + cpu_noise[pick].view(-1, 1, 1, 1) * torch.randn(moved.shape, generator=g)
        return noisy.to(self.device), centre.to(self.device)

    def training_batch(self, idx):
        # a fresh random simulation of the chosen training images: move, then noise, then normalise
        moved, centre_px = self.move(self.raw_train[idx])
        return self.normalise(self.add_noise(moved)), centre_px
