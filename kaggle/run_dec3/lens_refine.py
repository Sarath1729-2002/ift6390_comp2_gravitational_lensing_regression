# ====================================================================================================
# CELL 2: centre refinement (lens_refine.py)
# ====================================================================================================

# Strong-lens mass regression, centre refinement: a second network corrects the stage-1 centre estimate.
# Stage 1 (lens_mt.py) finds the lens centre to about 1 px. Here, each image is first re-centred with that
# estimate; a small network then predicts the LEFTOVER offset (where the true centre now sits, about 1 px
# away), which is a much easier job than finding the centre across +-10 px. The correction can be applied
# twice. Saves refined centres as centre_oof_<run>.npy / centre_test_<run>.npy for lens_rc.py.
#
# Training: clean image -> random flip/rotation/shift -> noise -> re-centred with a guess that is wrong by
# the same amount as stage 1 (measured on the validation images) -> target = true centre - guess.
#
# Usage: python lens_refine.py <run name> <gpu> <epochs> <stage-1 centre run name>
#   e.g. python lens_refine.py refine 0 500 mt_w1.0_1000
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

NAME = sys.argv[1] if len(sys.argv) > 1 else "refine"
GPU = int(sys.argv[2]) if len(sys.argv) > 2 else 0
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 500
CENTRE_RUN = sys.argv[4] if len(sys.argv) > 4 else "mt_w1.0_1000"
SHIFT_SIZE = 10.0
LOG_EVERY = max(1, EPOCHS // 10)
SEED, BATCH, LR, WIDTH = 42, 64, 2e-3, 32
DEVICE = f"cuda:{GPU}" if torch.cuda.is_available() else "cpu"
if DEVICE != "cpu":
    torch.cuda.set_device(GPU)
USE_AMP = DEVICE != "cpu"
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
torch.backends.cudnn.benchmark = True
print(f"[{NAME}] torch {torch.__version__} | device {DEVICE} | epochs {EPOCHS} | stage-1 centres from {CENTRE_RUN}",
      flush=True)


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


g = torch.Generator(device=DEVICE).manual_seed(SEED)
with torch.no_grad():
    moved_val, centre_val = move(raw_train, generator=g)
    noisy_val = add_noise(moved_val, generator=g)

# ==== stage-1 centres, and how wrong they are ====================================================
oof_file, test_file = find_file(f"centre_oof_{CENTRE_RUN}.npy"), find_file(f"centre_test_{CENTRE_RUN}.npy")
if oof_file is None or test_file is None:
    raise FileNotFoundError(f"centre files of {CENTRE_RUN} not found: attach that run's output as an input")
centre1_oof = torch.tensor(np.load(oof_file), dtype=torch.float32, device=DEVICE)
centre1_test = torch.tensor(np.load(test_file), dtype=torch.float32, device=DEVICE)
STAGE1_SIGMA = (centre1_oof - centre_val).std().item()          # per-axis error of stage 1, in pixels
print(f"[{NAME}] stage-1 centre error: {(centre1_oof - centre_val).norm(dim=1).mean().item():.2f} px "
      f"(per-axis sigma {STAGE1_SIGMA:.2f} px)", flush=True)


# ==== model: ResNet encoder, head reads the whole 4x4 map (positions matter) ======================
class ResBlock(nn.Module):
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


class OffsetCNN(nn.Module):
    def __init__(self, w=WIDTH):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        self.stages = nn.Sequential(
            ResBlock(w, w),
            ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w),
            ResBlock(2 * w, 4 * w, 2), ResBlock(4 * w, 4 * w),
            ResBlock(4 * w, 8 * w, 2), ResBlock(8 * w, 8 * w),
            ResBlock(8 * w, 8 * w, 2),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(8 * w * 16, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.stages(self.stem(x)))


@torch.no_grad()
def predict_offset(model, raw):
    # leftover offset (pixels) of the true centre in already re-centred raw images
    model.eval()
    return torch.cat([model(normalise(raw[s:s + 512])).float() for s in range(0, len(raw), 512)])


def refine(models, raw, centre, steps=2):
    # apply the correction 'steps' times; each step re-centres with the current estimate and adds the offset
    history = [centre]
    for _ in range(steps):
        with torch.no_grad():
            moved = recentre(raw, centre)
            centre = centre + torch.stack([predict_offset(m, moved) for m in models]).mean(0)
        history.append(centre)
    return history


def train(train_idx, val_idx, fold, seed):
    set_seed(seed)
    model = OffsetCNN().to(DEVICE)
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
            guess = centre_px + STAGE1_SIGMA * torch.randn_like(centre_px)  # 3) stage-1-like estimate
            batch = normalise(recentre(noisy, guess))                       # 4) re-centre with the guess
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                loss = F.l1_loss(model(batch).float(), centre_px - guess)  # 5) leftover offset, pixels
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()

        if epoch % LOG_EVERY == 0 or epoch == EPOCHS:
            refined = refine([model], noisy_val[val_idx], centre1_oof[val_idx], steps=1)[-1]
            err = (refined - centre_val[val_idx]).norm(dim=1).mean().item()
            print(f"[{NAME}] fold {fold} epoch {epoch:>4}: refined centre error {err:.2f} px "
                  f"(stage 1: {(centre1_oof[val_idx] - centre_val[val_idx]).norm(dim=1).mean().item():.2f} px)",
                  flush=True)
    return model


folds = list(KFold(5, shuffle=True, random_state=SEED).split(X_train))
oof_steps = [torch.zeros_like(centre1_oof) for _ in range(3)]
models, start = [], time.time()
for fold, (tr, va) in enumerate(folds):
    model = train(tr, va, fold, SEED + fold)
    models.append(model)
    for k, c in enumerate(refine([model], noisy_val[va], centre1_oof[va], steps=2)):
        oof_steps[k][va] = c
    print(f"[{NAME}] fold {fold} done ({(time.time() - start) / 60:.1f} min)", flush=True)

errors = [(c - centre_val).norm(dim=1).mean().item() for c in oof_steps]
best_steps = int(np.argmin(errors))
print(f"[{NAME}] centre error: stage 1 {errors[0]:.2f} px | 1 correction {errors[1]:.2f} px | "
      f"2 corrections {errors[2]:.2f} px -> using {best_steps}", flush=True)

test_centre = refine(models, raw_test, centre1_test, steps=best_steps)[-1]   # 5 fold models averaged
np.save(OUT_DIR / f"centre_oof_{NAME}.npy", oof_steps[best_steps].cpu().numpy())
np.save(OUT_DIR / f"centre_test_{NAME}.npy", test_centre.cpu().numpy())
with open(OUT_DIR / f"results_{NAME}.json", "w") as fh:
    json.dump({"centre_error_px": errors, "steps_used": best_steps, "epochs": EPOCHS,
               "stage1_run": CENTRE_RUN}, fh, indent=2)
