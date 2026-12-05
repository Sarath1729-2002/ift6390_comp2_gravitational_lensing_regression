# Train one model on one fold (or all 5) and save its out-of-fold and test predictions.
#   python -m lens.train --name r18_128 --backbone resnet18 --img-size 128 --lr 1e-3 --epochs 1000 --fold 0
# Output: <out-dir>/<name>/fold<k>.npz (val indices, val / test mass predictions, centre predictions) and
#         <out-dir>/<name>/fold<k>.json (settings, val MAE, timing). scripts/merge_folds.py assembles the folds.
import argparse
import copy
import faulthandler
import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from lens.data import LensData, find_data_dir, kfold_splits
from lens.models import LensRegressor


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--backbone", default="resnet18", help="timm model name, or 'scratch' (our Kaggle CNN)")
    p.add_argument("--img-size", type=int, default=128, help="image enlarged to this size before the backbone")
    p.add_argument("--pretrained", type=int, default=1, help="1 = ImageNet weights, 0 = random init")
    p.add_argument("--width", type=int, default=32, help="width of the scratch network")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay")
    p.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth rate (ConvNeXt recipe: 0.1)")
    p.add_argument("--clip", type=float, default=0.0, help="gradient norm clipping, 0 = off")
    p.add_argument("--aug", default="bilinear", choices=["bilinear", "exact", "bicubic", "fourier"],
                   help="how training/validation images are moved (exact = no interpolation blur)")
    p.add_argument("--pseudo", default="", help="submission csv whose predictions become labels for the "
                   "test images, which are then trained on too (pseudo-labelling); empty = off")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--w-centre", type=float, default=1.0, help="weight of the lens-centre helper loss")
    p.add_argument("--ema", type=float, default=0.999, help="weight averaging decay, 0 = off")
    p.add_argument("--fold", type=int, default=0, help="0-4, or -1 for all five folds in this process")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=0, help="0 = ten logs per run")
    p.add_argument("--out-dir", default="runs/default")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--val-copies", default="data/val_copies_kaggle.npz")
    p.add_argument("--weights-dir", default="weights")
    p.add_argument("--save-model", type=int, default=0)
    p.add_argument("--skip-done", type=int, default=1, help="skip folds already finished (safe resubmits)")
    return p.parse_args(argv)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dihedral(x, k, flip):
    # one of the 8 symmetries of the square: rotate by k * 90 degrees, then optionally mirror
    x = torch.rot90(x, k, dims=(2, 3))
    return torch.flip(x, dims=(3,)) if flip else x


def random_dihedral(x):
    # each image gets its own random rotation by k * 90 degrees and optional mirror (exact, keeps the noise)
    k = torch.randint(0, 4, (len(x),), device=x.device)
    out = x.clone()
    for kk in range(1, 4):
        pick = k == kk
        if pick.any():
            out[pick] = torch.rot90(x[pick], kk, dims=(2, 3))
    mirror = torch.rand(len(x), device=x.device) < 0.5
    out[mirror] = torch.flip(out[mirror], dims=(3,))
    return out


@torch.no_grad()
def predict(model, x, use_amp, batch=256):
    # mass (standardised) averaged over the 8 symmetries, and the centre (pixels) of the plain image
    model.eval()
    mass = torch.zeros(len(x), device=x.device)
    centre = []
    for s in range(0, len(x), batch):
        xb = x[s:s + batch]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            for k in range(4):
                for f in range(2):
                    mass[s:s + batch] += model(dihedral(xb, k, f))[0].float() / 8
            centre.append(model(xb)[1].float() * 10)
    return mass.cpu().numpy(), torch.cat(centre).cpu().numpy()


class EMA:
    # running average of the weights; often gives a smoother, slightly better model than the last step
    def __init__(self, model, decay):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.steps = 0

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))     # short warm-up
        for p_avg, p in zip(self.model.parameters(), model.parameters()):
            p_avg.mul_(d).add_(p.detach(), alpha=1 - d)
        for b_avg, b in zip(self.model.buffers(), model.buffers()):   # batch-norm statistics: copy
            b_avg.copy_(b)


def train_fold(args, data, fold, device):
    train_idx, val_idx = kfold_splits(data.n_train)[fold]
    set_seed(args.seed * 1000 + fold)
    use_amp = device.startswith("cuda")
    model = LensRegressor(args.backbone, args.img_size, bool(args.pretrained), args.width,
                          args.weights_dir, args.drop_path).to(device)
    model = model.to(memory_format=torch.channels_last)
    print(f"[{args.name}] fold {fold}: model ready ({time.strftime('%H:%M:%S')})", flush=True)
    ema = EMA(model, args.ema) if args.ema > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = int(np.ceil(len(train_idx) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    idx_all = torch.as_tensor(train_idx, device=device)
    # pseudo-labelling: the real (noisy, shifted) test images with our best predictions as labels. Each step
    # adds test images in proportion to their number (1036 test vs 1600 training -> 41 per batch of 64).
    pseudo_y, pseudo_per_batch = None, 0
    if args.pseudo:
        labels = pd.read_csv(args.pseudo).sort_values("id")["log10_mass"].to_numpy()
        pseudo_y = torch.tensor((labels - data.y_mean) / data.y_std, dtype=torch.float32, device=device)
        pseudo_per_batch = round(args.batch * data.n_test / len(train_idx))
        pseudo_order = torch.randperm(data.n_test, device=device)
        pseudo_pos = 0
    y_val = data.y[val_idx]
    log_every = args.log_every or max(1, args.epochs // 10)
    history = []
    start = time.time()
    print(f"[{args.name}] fold {fold}: optimiser ready, training starts ({time.strftime('%H:%M:%S')})", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = idx_all[torch.randperm(len(idx_all), device=device)]
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            if len(idx) < 2:                           # batch norm needs at least 2 images
                continue
            x, centre_px = data.training_batch(idx)    # fresh flip/rotation/shift + noise every time
            target = data.y_t[idx]
            n_real = len(idx)
            if pseudo_y is not None:                   # append test images: only exact flips/rotations
                if pseudo_pos + pseudo_per_batch > data.n_test:
                    pseudo_order = torch.randperm(data.n_test, device=device)
                    pseudo_pos = 0
                t_idx = pseudo_order[pseudo_pos:pseudo_pos + pseudo_per_batch]
                pseudo_pos += pseudo_per_batch
                x = torch.cat([x, random_dihedral(data.x_test[t_idx])])
                target = torch.cat([target, pseudo_y[t_idx]])
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                mass, centre = model(x)
                loss = F.l1_loss(mass.float(), target)
                if args.w_centre > 0:                  # centre known only for the simulated training images
                    loss = loss + args.w_centre * F.l1_loss(centre[:n_real].float(), centre_px / 10)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.clip > 0:                          # stops one bad batch from wrecking the model
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)

        if epoch % log_every == 0 or epoch == args.epochs:
            final = ema.model if ema is not None else model
            pred, centre_pred = predict(final, data.x_val[val_idx], use_amp)
            val_mae = float(np.abs(pred * data.y_std + data.y_mean - y_val).mean())
            centre_true = data.centre_val[val_idx].cpu().numpy()
            centre_err = float(np.linalg.norm(centre_pred - centre_true, axis=1).mean())
            minutes = (time.time() - start) / 60
            history.append({"epoch": epoch, "val_mae": val_mae, "centre_err_px": centre_err, "min": minutes})
            print(f"[{args.name}] fold {fold} epoch {epoch:>5}: val MAE {val_mae:.4f} | centre error "
                  f"{centre_err:.2f} px | loss {loss.item():.4f} | {minutes:.1f} min", flush=True)

    final = ema.model if ema is not None else model
    return final, history, time.time() - start


def main(argv=None):
    args = parse_args(argv)
    faulthandler.register(signal.SIGUSR1)       # kill -USR1 <pid> prints where a stuck process is waiting
    print(f"[{args.name}] python started ({time.strftime('%H:%M:%S')})", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    data = LensData(find_data_dir(args.data_dir), device, args.val_copies, args.aug)
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[{args.name}] torch {torch.__version__} | {gpu} | validation copies: {data.val_source}", flush=True)
    print(f"[{args.name}] settings: {vars(args)}", flush=True)

    folds = range(5) if args.fold < 0 else [args.fold]
    for fold in folds:
        if args.skip_done and (out / f"fold{fold}.json").exists():
            print(f"[{args.name}] fold {fold} already finished, skipping (--skip-done 0 to redo)", flush=True)
            continue
        model, history, seconds = train_fold(args, data, fold, device)
        val_idx = kfold_splits(data.n_train)[fold][1]
        use_amp = device == "cuda"
        val_pred, val_centre = predict(model, data.x_val[val_idx], use_amp)
        test_pred, test_centre = predict(model, data.x_test, use_amp)
        val_pred = val_pred * data.y_std + data.y_mean
        test_pred = test_pred * data.y_std + data.y_mean
        val_mae = float(np.abs(val_pred - data.y[val_idx]).mean())
        np.savez(out / f"fold{fold}.npz", val_idx=val_idx, val_pred=val_pred, test_pred=test_pred,
                 val_centre=val_centre, test_centre=test_centre)
        info = {"name": args.name, "fold": fold, "val_mae": val_mae, "minutes": seconds / 60, "gpu": gpu,
                "val_source": data.val_source, "settings": vars(args), "history": history}
        with open(out / f"fold{fold}.json", "w") as fh:
            json.dump(info, fh, indent=2)
        if args.save_model:
            torch.save(model.state_dict(), out / f"fold{fold}_model.pt")
        print(f"[{args.name}] fold {fold} done: val MAE {val_mae:.4f} ({seconds / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
