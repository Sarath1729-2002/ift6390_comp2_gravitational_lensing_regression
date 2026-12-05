# Adversarial validation with a CNN: can a small network tell our simulated images from the real test images?
# AUC 0.5 = indistinguishable (the simulation is right); higher = something still differs. The earlier check
# (gradient boosting on 8 hand-made statistics) missed the interpolation blur entirely, so this one learns its
# own features. 'control' compares two independent simulations (Fourier moves) and must give ~0.5.
#   python scripts/adv_cnn.py <bilinear|bicubic|exact|fourier|control> [steps]
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.data import LensData, find_data_dir  # noqa: E402
from lens.models import ScratchEncoder  # noqa: E402
from lens.train import random_dihedral  # noqa: E402

AUG = sys.argv[1]
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
data = LensData(find_data_dir(), device, aug="fourier" if AUG == "control" else AUG)

# hold out 30% of the training lenses and 30% of the test images for the AUC
rng = np.random.default_rng(0)
tr_idx = rng.permutation(data.n_train); te_idx = rng.permutation(data.n_test)
tr_fit, tr_hold = tr_idx[: int(0.7 * data.n_train)], tr_idx[int(0.7 * data.n_train):]
te_fit, te_hold = te_idx[: int(0.7 * data.n_test)], te_idx[int(0.7 * data.n_test):]
tr_fit_t = torch.as_tensor(tr_fit, device=device)
te_fit_t = torch.as_tensor(te_fit, device=device)


def real_batch(idx):
    # class 1: real test images (or, for the control, a second independent simulation)
    if AUG == "control":
        return data.training_batch(idx)[0]
    return random_dihedral(data.x_test[idx])


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ScratchEncoder(16)
        self.head = nn.Linear(2 * self.encoder.num_features, 1)

    def forward(self, x):
        f = self.encoder.forward_features(x)
        return self.head(torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], 1)).squeeze(1)


model = Detector().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=STEPS)
for step in range(STEPS):
    model.train()
    sim_idx = tr_fit_t[torch.randint(0, len(tr_fit_t), (64,), device=device)]
    pool = tr_fit_t if AUG == "control" else te_fit_t
    real_idx = pool[torch.randint(0, len(pool), (64,), device=device)]
    x = torch.cat([data.training_batch(sim_idx)[0], real_batch(real_idx)])
    y = torch.cat([torch.zeros(64, device=device), torch.ones(64, device=device)])
    loss = F.binary_cross_entropy_with_logits(model(x), y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    sched.step()

# held-out evaluation: 3 fresh simulations of each held-out training lens vs the held-out test images
model.eval()
with torch.no_grad():
    hold = torch.as_tensor(tr_hold, device=device)
    sim = torch.cat([data.training_batch(hold)[0] for _ in range(3)])
    if AUG == "control":
        real = torch.cat([data.training_batch(hold)[0] for _ in range(3)])
    else:
        real = data.x_test[torch.as_tensor(te_hold, device=device)]
    scores = torch.cat([model(sim[s:s + 256]) for s in range(0, len(sim), 256)]
                       + [model(real[s:s + 256]) for s in range(0, len(real), 256)]).float().cpu().numpy()
labels = np.r_[np.zeros(len(sim)), np.ones(len(real))]
print(f"{AUG:<9} adversarial CNN AUC {roc_auc_score(labels, scores):.3f}  (0.5 = indistinguishable; {STEPS} steps)",
      flush=True)
