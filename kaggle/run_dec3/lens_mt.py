# Five Kaggle cells. Paste each block (without its banner lines) into its own cell, in order.
# Notebook settings: Accelerator = GPU T4 x2, input = the competition data. Then Save & Run All (Commit).


# ====================================================================================================
# CELL 1: three-output model (lens_mt.py)
# ====================================================================================================

# Strong-lens mass regression, multi-task: one ResNet encoder, three outputs, one GPU per process.
#   mass         (the competition target, main loss)
#   lens centre  (where the lens sits after our random shift: we know it, so it is a free training target)
#   clean image  (the noiseless image before we added noise: a free denoising target)
# The two helper outputs are used only for training; the submission uses the mass output.
# Usage: python lens_mt.py <run name> <gpu> <epochs> <weight centre> <weight clean> <shift shape> <shift size> [width]
#   e.g. python lens_mt.py mt_0.1 0 300 0.1 0.1 square 10      (weights 0 0 = plain mass-only model)
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import KFold

NAME = sys.argv[1] if len(sys.argv) > 1 else "mt"
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 0
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 300
W_CENTRE = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1     # weight of the lens-centre loss
W_CLEAN = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1      # weight of the clean-image loss
SHIFT_SHAPE = sys.argv[6] if len(sys.argv) > 6 else "square"    # square, disk or gaussian (see diagnostic)
SHIFT_SIZE = float(sys.argv[7]) if len(sys.argv) > 7 else 10.0  # half-width, radius, or 2 sigma, in pixels
WIDTH = int(sys.argv[8]) if len(sys.argv) > 8 else 32            # channels of the first layer (32 = default)
LOG_EVERY = max(1, EPOCHS // 10)
SEED, BATCH, LR = 42, 64, 2e-3
DEVICE = f"cuda:{GPU}" if torch.cuda.is_available() else "cpu"
if DEVICE != "cpu":
    torch.cuda.set_device(GPU)
USE_AMP = DEVICE != "cpu"                                    # mixed precision on GPU
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
torch.backends.cudnn.benchmark = True
print(f"[{NAME}] torch {torch.__version__} | device {DEVICE} | epochs {EPOCHS} | weights centre {W_CENTRE}, "
      f"clean {W_CLEAN} | shifts {SHIFT_SHAPE} {SHIFT_SIZE} px | width {WIDTH}", flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==== data and noise ================================================================================
def find_data_dir():
    for root in [Path("/kaggle/input"), Path(".")]:
        hits = sorted(root.rglob("train_images.npy")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise FileNotFoundError("train_images.npy not found: add the competition data to the notebook")


DATA_DIR = find_data_dir()
X_train = np.load(DATA_DIR / "train_images.npy").astype(np.float32)   # noiseless, centred
y_train = pd.read_csv(DATA_DIR / "train_labels.csv")["log10_mass"].to_numpy().astype(np.float32)
X_test = np.load(DATA_DIR / "test_images.npy").astype(np.float32)     # noisy, off-centre

corners = X_test[:, np.hypot(*np.mgrid[0:64, 0:64] - 31.5) > 28]
TEST_NOISE = 1.4826 * np.median(np.abs(corners - np.median(corners, axis=1, keepdims=True)), axis=1)
noise_pool = torch.tensor(TEST_NOISE, dtype=torch.float32, device=DEVICE)
SCALE = float(np.median(TEST_NOISE))                       # asinh scale = typical test noise level


def add_noise(x, generator=None):
    # Gaussian noise, one test-like noise level per image
    pick = torch.randint(0, len(noise_pool), (len(x),), device=x.device, generator=generator)
    return x + noise_pool[pick].view(-1, 1, 1, 1) * torch.randn(x.shape, device=x.device, generator=generator)


# ==== geometry: random flip + rotation + shift, and where the lens centre ends up ====================
def random_offsets(n, generator=None):
    # shift of the lens centre in pixels, drawn from the distribution fitted on the test images
    u = torch.rand(n, 2, device=DEVICE, generator=generator)
    if SHIFT_SHAPE == "square":
        return (u * 2 - 1) * SHIFT_SIZE
    if SHIFT_SHAPE == "disk":
        r, t = SHIFT_SIZE * u[:, 0].sqrt(), u[:, 1] * 2 * np.pi
        return torch.stack([r * torch.cos(t), r * torch.sin(t)], 1)
    return torch.randn(n, 2, device=DEVICE, generator=generator) * SHIFT_SIZE / 2


def move(x, generator=None):
    # apply a random flip, rotation and shift to each clean image (black background, so no artefacts).
    # affine_grid maps output position p to input position A p + t; the lens centre (input 0) ends up at
    # p = -A^-1 t, which is returned in pixels as the centre target.
    n = len(x)
    angle = torch.rand(n, device=DEVICE, generator=generator) * 2 * np.pi
    flip = torch.where(torch.rand(n, device=DEVICE, generator=generator) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    A = torch.stack([torch.stack([cos * flip, -sin], 1), torch.stack([sin * flip, cos], 1)], 1)  # (n, 2, 2)
    centre_px = random_offsets(n, generator)                     # where we want the lens centre, in pixels
    t = -(A @ (centre_px / 32).unsqueeze(2)).squeeze(2)          # 1 pixel = 1/32 in grid units
    grid = F.affine_grid(torch.cat([A, t.unsqueeze(2)], 2), x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False), centre_px


# ==== normalisation ================================================================================
raw_train = torch.tensor(X_train).unsqueeze(1).to(DEVICE)
raw_test = torch.tensor(X_test).unsqueeze(1).to(DEVICE)
with torch.no_grad():
    sample = torch.asinh(add_noise(raw_train) / SCALE)
PIX_MEAN, PIX_STD = sample.mean().item(), sample.std().item()


def normalise(x):
    return (torch.asinh(x / SCALE) - PIX_MEAN) / PIX_STD


Y_MEAN, Y_STD = float(y_train.mean()), float(y_train.std())
ytr_t = torch.tensor((y_train - Y_MEAN) / Y_STD, device=DEVICE)

# validation copies: moved + noisy once, with a fixed seed (same images for every run)
g = torch.Generator(device=DEVICE).manual_seed(SEED)
with torch.no_grad():
    moved_val, centre_val = move(raw_train, generator=g)
    Xval_t = normalise(add_noise(moved_val, generator=g))
    clean_val = normalise(moved_val)
Xte_t = normalise(raw_test)


# ==== model: shared encoder, three heads ============================================================
class ResBlock(nn.Module):
    # two 3x3 convolutions with a shortcut; stride 2 halves the image size
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


def up(c_in, c_out):
    # decoder step: double the image size
    return nn.Sequential(nn.ConvTranspose2d(c_in, c_out, 4, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU())


class MultiTaskCNN(nn.Module):
    def __init__(self, w=WIDTH):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.encoder = nn.Sequential(                               # 64 -> 32 -> 16 -> 8 -> 4
            ResBlock(w, w),
            ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w),
            ResBlock(2 * w, 4 * w, 2), ResBlock(4 * w, 4 * w),
            ResBlock(4 * w, 8 * w, 2), ResBlock(8 * w, 8 * w),
            ResBlock(8 * w, 8 * w, 2),
        )
        # mass: from pooled features, as before
        self.mass_head = nn.Sequential(nn.Linear(16 * w, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))
        # lens centre: needs positions, so it reads the whole 4x4 map, not a pooled summary
        self.centre_head = nn.Sequential(nn.Flatten(), nn.Linear(8 * w * 16, 128), nn.ReLU(), nn.Linear(128, 2))
        # clean image: decoder without skip connections, so the encoder itself must capture the arcs
        self.decoder = nn.Sequential(up(8 * w, 4 * w), up(4 * w, 2 * w), up(2 * w, w), up(w, w // 2),
                                     nn.Conv2d(w // 2, 1, 3, 1, 1))

    def forward(self, x):
        f = self.encoder(self.stem(x))
        pooled = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        return self.mass_head(pooled).squeeze(1), self.centre_head(f), self.decoder(f)


# ==== training, prediction, cross-validation =========================================================
def dihedral(x, k, flip):
    x = torch.rot90(x, k, dims=(2, 3))
    return torch.flip(x, dims=(3,)) if flip else x


@torch.no_grad()
def predict_mass(model, x):
    # mass averaged over the 8 symmetries of each image (test-time augmentation), in dex
    model.eval()
    total = torch.zeros(len(x), device=DEVICE)
    for k in range(4):
        for f in range(2):
            for s in range(0, len(x), 512):
                total[s:s + 512] += model(dihedral(x[s:s + 512], k, f))[0].float()
    return (total / 8).cpu().numpy() * Y_STD + Y_MEAN


@torch.no_grad()
def predict_centre(model, x):
    # predicted lens centre (x, y) in pixels, relative to the image centre
    model.eval()
    out = [model(x[s:s + 512])[1].float() * 10 for s in range(0, len(x), 512)]
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def helper_errors(model, idx):
    # how well the helper outputs work on the validation fold: centre error in pixels, clean-image L1
    model.eval()
    _, centre, clean = model(Xval_t[idx])
    centre_err = (centre.float() * 10 - centre_val[idx]).norm(dim=1).mean().item()   # head predicts in 10 px
    return centre_err, (clean.float() - clean_val[idx]).abs().mean().item()


def train(train_idx, val_idx, fold, seed):
    set_seed(seed)
    model = MultiTaskCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, epochs=EPOCHS,
                                                steps_per_epoch=int(np.ceil(len(train_idx) / BATCH)))
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    idx_all = torch.as_tensor(train_idx, device=DEVICE)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = idx_all[torch.randperm(len(idx_all), device=DEVICE)]
        for s in range(0, len(order), BATCH):
            idx = order[s:s + BATCH]
            moved, centre_px = move(raw_train[idx])                    # 1) flip + rotate + shift (clean)
            noisy = normalise(add_noise(moved))                        # 2) test-like noise
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                mass, centre, clean = model(noisy)
                loss = F.l1_loss(mass.float(), ytr_t[idx])                       # main target
                if W_CENTRE > 0:
                    loss = loss + W_CENTRE * F.l1_loss(centre.float(), centre_px / 10)   # in units of 10 px
                if W_CLEAN > 0:
                    loss = loss + W_CLEAN * F.l1_loss(clean.float(), normalise(moved))   # denoising target
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        if epoch % LOG_EVERY == 0 or epoch == EPOCHS:
            val_mae = float(np.abs(predict_mass(model, Xval_t[val_idx]) - y_train[val_idx]).mean())
            centre_err, clean_err = helper_errors(model, val_idx)
            print(f"[{NAME}] fold {fold} epoch {epoch:>4}: val MAE {val_mae:.4f} | centre error "
                  f"{centre_err if W_CENTRE > 0 else float('nan'):.2f} px | clean L1 {clean_err:.3f}",
                  flush=True)
    return model


folds = list(KFold(5, shuffle=True, random_state=SEED).split(X_train))
oof, test_pred = np.zeros(len(y_train)), np.zeros(len(X_test))
centre_oof, centre_test = np.zeros((len(y_train), 2)), np.zeros((len(X_test), 2))
start = time.time()
for fold, (tr, va) in enumerate(folds):
    model = train(tr, va, fold, SEED + fold)
    oof[va] = predict_mass(model, Xval_t[va])
    test_pred += predict_mass(model, Xte_t) / 5
    centre_oof[va] = predict_centre(model, Xval_t[va])          # used by the re-centring step
    centre_test += predict_centre(model, Xte_t) / 5
    if fold == 0:                                    # a few denoised test images, for the report figure
        model.eval()
        with torch.no_grad():
            np.save(OUT_DIR / f"denoised_test_examples_{NAME}.npy", model(Xte_t[:16])[2].float().cpu().numpy())
cv = float(np.abs(oof - y_train).mean())
print(f"[{NAME}] CV MAE {cv:.4f} ({(time.time() - start) / 60:.1f} min) | "
      f"test predictions: mean {test_pred.mean():.3f}, std {test_pred.std():.3f}", flush=True)

pd.DataFrame({"id": np.arange(len(X_test)), "log10_mass": test_pred.round(4)}) \
    .to_csv(OUT_DIR / f"submission_{NAME}__cv{cv:.4f}.csv", index=False)
np.save(OUT_DIR / f"oof_{NAME}.npy", oof)
np.save(OUT_DIR / f"testpred_{NAME}.npy", test_pred)
np.save(OUT_DIR / f"centre_oof_{NAME}.npy", centre_oof)       # (2000, 2) pixels, out of fold
np.save(OUT_DIR / f"centre_test_{NAME}.npy", centre_test)     # (1036, 2) pixels, average of 5 folds
centre_err_oof = np.linalg.norm(centre_oof - centre_val.cpu().numpy(), axis=1).mean()
print(f"[{NAME}] out-of-fold centre error: {centre_err_oof:.2f} px", flush=True)
with open(OUT_DIR / f"results_{NAME}.json", "w") as fh:
    json.dump({"cv_mae": cv, "epochs": EPOCHS, "w_centre": W_CENTRE, "w_clean": W_CLEAN,
               "shift_shape": SHIFT_SHAPE, "shift_size": SHIFT_SIZE}, fh, indent=2)
