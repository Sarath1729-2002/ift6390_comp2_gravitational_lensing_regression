# ====================================================================================================
# CELL 3: re-centring model (lens_rc.py)
# ====================================================================================================

# Strong-lens mass regression, re-centring: move the predicted lens centre to the image centre, then measure.
# Centre predictions come from lens_mt.py (centre_oof_<run>.npy / centre_test_<run>.npy) or from the
# refinement step lens_refine.py; they are looked up in this run's output and in attached inputs.
#
# Training images go through the SAME steps as the test images, in the same order:
#   clean image -> random flip/rotation/shift (+-10 px) -> noise -> re-centred with a slightly wrong centre
#   (true centre + Gaussian error with the per-axis size of the real centre error, measured from the files).
# Re-centring a noisy image interpolates its pixels; doing it after the noise in training too keeps the
# noise statistics identical between training and test.
#
# Two ways to look at a re-centred image:
#   cart  : the image itself + a radius channel (distance from the centre)
#   polar : the image unrolled into (radius, angle); the Einstein ring becomes a horizontal line whose
#           height reads the mass, and a rotation becomes a shift along the angle axis (wrapped around).
# Optional centre averaging at prediction time: re-centre at the predicted centre and at 4 points 0.5 px
# around it, predict each, and average (smooths over the centre error).
#
# Usage: python lens_rc.py <run name> <gpu> <epochs> <jitter px | auto> <centre run> [cart | polar] [0 | 1]
#   e.g. python lens_rc.py rc_polar 1 1000 auto mt_w1.0_1000 polar 1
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

NAME = sys.argv[1] if len(sys.argv) > 1 else "rc"
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 0
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
JITTER_ARG = sys.argv[4] if len(sys.argv) > 4 else "auto"          # px per axis, or "auto" (= measured)
CENTRE_RUN = sys.argv[5] if len(sys.argv) > 5 else "mt_w1.0_1000"  # run whose centre predictions we use
VIEW = sys.argv[6] if len(sys.argv) > 6 else "cart"                # cart or polar
CENTRE_TTA = bool(int(sys.argv[7])) if len(sys.argv) > 7 else True # average over nearby centre guesses
SHIFT_SIZE = 10.0                                                  # test shifts: uniform within +-10 px
R_BINS, T_BINS, R_MAX = 48, 96, 32.0                               # polar grid: radius bins, angle bins, px
LOG_EVERY = max(1, EPOCHS // 10)
SEED, BATCH, LR, WIDTH = 42, 64, 2e-3, 32
DEVICE = f"cuda:{GPU}" if torch.cuda.is_available() else "cpu"
if DEVICE != "cpu":
    torch.cuda.set_device(GPU)
USE_AMP = DEVICE != "cpu"
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
torch.backends.cudnn.benchmark = True
print(f"[{NAME}] torch {torch.__version__} | device {DEVICE} | epochs {EPOCHS} | jitter {JITTER_ARG} | "
      f"centres from {CENTRE_RUN} | view {VIEW} | centre averaging {CENTRE_TTA}", flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_file(name):
    # a result file from this run (/kaggle/working) or from an earlier run attached as input (/kaggle/input)
    for root in [OUT_DIR, Path("/kaggle/input")]:
        hits = sorted(root.rglob(name)) if root.exists() else []
        if hits:
            return hits[0]
    return None


# ==== data, noise, geometry: identical to lens_mt.py, so the validation copies are the same images ====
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
SCALE = float(np.median(TEST_NOISE))


def add_noise(x, generator=None):
    pick = torch.randint(0, len(noise_pool), (len(x),), device=x.device, generator=generator)
    return x + noise_pool[pick].view(-1, 1, 1, 1) * torch.randn(x.shape, device=x.device, generator=generator)


def random_offsets(n, generator=None):
    u = torch.rand(n, 2, device=DEVICE, generator=generator)
    return (u * 2 - 1) * SHIFT_SIZE


def move(x, generator=None):
    # random flip + rotation + shift; returns the images and where the lens centre ends up (pixels)
    n = len(x)
    angle = torch.rand(n, device=DEVICE, generator=generator) * 2 * np.pi
    flip = torch.where(torch.rand(n, device=DEVICE, generator=generator) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    A = torch.stack([torch.stack([cos * flip, -sin], 1), torch.stack([sin * flip, cos], 1)], 1)
    centre_px = random_offsets(n, generator)
    t = -(A @ (centre_px / 32).unsqueeze(2)).squeeze(2)
    grid = F.affine_grid(torch.cat([A, t.unsqueeze(2)], 2), x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False), centre_px


def recentre(x, centre_px):
    # shift each image so that the point centre_px (pixels from the image centre) lands on the image centre
    n = len(x)
    eye = torch.eye(2, device=x.device).expand(n, 2, 2)
    grid = F.affine_grid(torch.cat([eye, (centre_px / 32).unsqueeze(2)], 2), x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


raw_train = torch.tensor(X_train).unsqueeze(1).to(DEVICE)
raw_test = torch.tensor(X_test).unsqueeze(1).to(DEVICE)
with torch.no_grad():
    sample = torch.asinh(add_noise(raw_train) / SCALE)
PIX_MEAN, PIX_STD = sample.mean().item(), sample.std().item()


def normalise(x):
    return (torch.asinh(x / SCALE) - PIX_MEAN) / PIX_STD


Y_MEAN, Y_STD = float(y_train.mean()), float(y_train.std())
ytr_t = torch.tensor((y_train - Y_MEAN) / Y_STD, device=DEVICE)

# validation copies: exactly the same images as in lens_mt.py (same seed, same random calls, same order)
g = torch.Generator(device=DEVICE).manual_seed(SEED)
with torch.no_grad():
    moved_val, centre_val = move(raw_train, generator=g)
    noisy_val = add_noise(moved_val, generator=g)              # raw noisy images (not yet normalised)


# ==== centre predictions (loaded first: their error sets the training jitter) =======================
def load_centres():
    while True:
        oof_file, test_file = find_file(f"centre_oof_{CENTRE_RUN}.npy"), find_file(f"centre_test_{CENTRE_RUN}.npy")
        if oof_file is not None and test_file is not None:
            time.sleep(5)                                    # let a file that was just written finish
            return (torch.tensor(np.load(oof_file), dtype=torch.float32, device=DEVICE),
                    torch.tensor(np.load(test_file), dtype=torch.float32, device=DEVICE))
        print(f"[{NAME}] waiting for the centre files of {CENTRE_RUN} ...", flush=True)
        time.sleep(60)


centre_oof, centre_test = load_centres()
measured = (centre_oof - centre_val).std().item()           # per-axis centre error, pixels
JITTER = measured if JITTER_ARG == "auto" else float(JITTER_ARG)
print(f"[{NAME}] centre error of {CENTRE_RUN}: {(centre_oof - centre_val).norm(dim=1).mean().item():.2f} px "
      f"(per-axis {measured:.2f}); training jitter {JITTER:.2f} px", flush=True)


# ==== the two views of a re-centred image ========================================================
yy, xx = np.mgrid[0:64, 0:64]
RADIUS = torch.tensor(np.hypot(xx - 31.5, yy - 31.5) / 45.0, dtype=torch.float32, device=DEVICE)
r = (torch.arange(R_BINS, device=DEVICE) + 0.5) * R_MAX / R_BINS
theta = torch.arange(T_BINS, device=DEVICE) * 2 * np.pi / T_BINS
POLAR_GRID = torch.stack([r[:, None] * torch.cos(theta)[None], r[:, None] * torch.sin(theta)[None]], -1) / 32


def model_input(raw):
    # normalised re-centred image, either with a radius channel (cart) or unrolled to (radius, angle) (polar)
    x = normalise(raw)
    if VIEW == "polar":
        grid = POLAR_GRID.unsqueeze(0).expand(len(x), R_BINS, T_BINS, 2)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return torch.cat([x, RADIUS.expand(len(x), 1, 64, 64)], dim=1)


# ==== models =======================================================================================
class Conv(nn.Module):
    # 3x3 convolution; in the polar view the angle axis wraps around (circular padding), radius does not
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, 3, stride, 0 if VIEW == "polar" else 1, bias=False)

    def forward(self, x):
        if VIEW == "polar":
            x = F.pad(F.pad(x, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1))
        return self.conv(x)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1, self.bn1 = Conv(c_in, c_out, stride), nn.BatchNorm2d(c_out)
        self.conv2, self.bn2 = Conv(c_out, c_out), nn.BatchNorm2d(c_out)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


class LensCNN(nn.Module):
    def __init__(self, w=WIDTH):
        super().__init__()
        c_in = 1 if VIEW == "polar" else 2
        self.stem = nn.Sequential(Conv(c_in, w), nn.BatchNorm2d(w), nn.ReLU())
        self.stages = nn.Sequential(
            ResBlock(w, w),
            ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w),
            ResBlock(2 * w, 4 * w, 2), ResBlock(4 * w, 4 * w),
            ResBlock(4 * w, 8 * w, 2), ResBlock(8 * w, 8 * w),
            ResBlock(8 * w, 8 * w, 2),
        )
        # polar: pool over the angle only and keep the radius profile (where the ring sits = the mass)
        n_features = 2 * 8 * w * (R_BINS // 16) if VIEW == "polar" else 16 * w
        self.head = nn.Sequential(nn.Linear(n_features, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x):
        f = self.stages(self.stem(x))
        if VIEW == "polar":
            pooled = torch.cat([f.mean(dim=3), f.amax(dim=3)], dim=1).flatten(1)
        else:
            pooled = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        return self.head(pooled).squeeze(1)


def symmetries(x):
    # the 8 symmetries used for test-time averaging (the lens centre stays in place)
    for flip in (False, True):
        for k in range(4):
            if VIEW == "polar":                                     # rotation = shift along the angle axis
                y = torch.roll(torch.flip(x, dims=(3,)), 1, dims=3) if flip else x
                yield torch.roll(y, k * T_BINS // 4, dims=3)
            else:
                y = torch.rot90(x, k, dims=(2, 3))
                yield torch.flip(y, dims=(3,)) if flip else y


CENTRE_STEPS = [(0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)]


@torch.no_grad()
def predict(model, raw, centres, centre_tta=False):
    # mass (dex) from raw images re-centred at 'centres'; averaged over the 8 symmetries and, optionally,
    # over 5 centre guesses around the predicted one
    model.eval()
    steps = CENTRE_STEPS if centre_tta else CENTRE_STEPS[:1]
    total = torch.zeros(len(raw), device=DEVICE)
    for dx, dy in steps:
        shift = torch.tensor([dx, dy], device=DEVICE)
        for s in range(0, len(raw), 256):
            x = model_input(recentre(raw[s:s + 256], centres[s:s + 256] + shift))
            total[s:s + 256] += sum(model(v).float() for v in symmetries(x)) / 8
    return (total / len(steps)).cpu().numpy() * Y_STD + Y_MEAN


def train(train_idx, val_idx, fold, seed):
    set_seed(seed)
    model = LensCNN().to(DEVICE)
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
            moved, centre_px = move(raw_train[idx])                         # 1) flip + rotate + shift
            noisy = add_noise(moved)                                        # 2) test-like noise
            guess = centre_px + JITTER * torch.randn_like(centre_px)        # 3) imperfect centre estimate
            batch = model_input(recentre(noisy, guess))                     # 4) re-centre, as at test time
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                loss = F.l1_loss(model(batch).float(), ytr_t[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        if epoch % LOG_EVERY == 0 or epoch == EPOCHS:
            val_mae = float(np.abs(predict(model, noisy_val[val_idx], centre_oof[val_idx]) - y_train[val_idx]).mean())
            print(f"[{NAME}] fold {fold} epoch {epoch:>4}: val MAE (predicted centres) {val_mae:.4f}", flush=True)
    return model


# ==== 5-fold CV: predicted centres (honest), with/without centre averaging, and true centres (best case) ====
folds = list(KFold(5, shuffle=True, random_state=SEED).split(X_train))
oof, oof_plain, oof_true = (np.zeros(len(y_train)) for _ in range(3))
test_pred, start = np.zeros(len(X_test)), time.time()
for fold, (tr, va) in enumerate(folds):
    model = train(tr, va, fold, SEED + fold)
    oof_plain[va] = predict(model, noisy_val[va], centre_oof[va])
    oof[va] = predict(model, noisy_val[va], centre_oof[va], centre_tta=True) if CENTRE_TTA else oof_plain[va]
    oof_true[va] = predict(model, noisy_val[va], centre_val[va])
    test_pred += predict(model, raw_test, centre_test, centre_tta=CENTRE_TTA) / 5
    print(f"[{NAME}] fold {fold} done ({(time.time() - start) / 60:.1f} min)", flush=True)

mae = lambda p: float(np.abs(p - y_train).mean())
cv = mae(oof)
print(f"[{NAME}] CV MAE {cv:.4f} (predicted centres{', centre averaging' if CENTRE_TTA else ''}) | "
      f"without averaging {mae(oof_plain):.4f} | true centres {mae(oof_true):.4f} (best case) | "
      f"test predictions: mean {test_pred.mean():.3f}, std {test_pred.std():.3f}", flush=True)

pd.DataFrame({"id": np.arange(len(X_test)), "log10_mass": test_pred.round(4)}) \
    .to_csv(OUT_DIR / f"submission_{NAME}__cv{cv:.4f}.csv", index=False)
np.save(OUT_DIR / f"oof_{NAME}.npy", oof)
np.save(OUT_DIR / f"testpred_{NAME}.npy", test_pred)
with open(OUT_DIR / f"results_{NAME}.json", "w") as fh:
    json.dump({"cv_mae": cv, "cv_mae_no_centre_averaging": mae(oof_plain), "cv_mae_true_centres": mae(oof_true),
               "epochs": EPOCHS, "jitter_px": JITTER, "centre_run": CENTRE_RUN, "view": VIEW}, fh, indent=2)
