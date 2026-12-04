# ConvNeXt with its own training recipe: weight decay 0.05 + stochastic depth (drop path) + gradient clipping.
# Why: at weight decay 1e-4 the 1000-epoch ConvNeXt runs (a) collapsed to a constant output at the peak
# learning rate (fold 4, ConvNeXt-small: val MAE 0.1257 = predicting the mean) and (b) overfitted after
# ~epoch 450 (val MAE rose while training loss fell). All 5 folds, seed 42, so each config gets a full CV.
#   python scripts/make_reg.py  ->  slurm/configs/reg.txt (30 jobs)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import make_config, train_args  # noqa: E402

RECIPE = {"wd": 0.05, "drop_path": 0.1, "clip": 1.0}
runs = [  # (config, epochs)
    (make_config("convnext_tiny", 224, 1e-3, **RECIPE), 300),    # sweep winner + recipe (control: e300)
    (make_config("convnext_tiny", 224, 1e-3, **RECIPE), 600),    # does the recipe allow longer training?
    (make_config("convnext_tiny", 224, 5e-4, **RECIPE), 600),    # same, gentler peak
    (make_config("convnext_nano", 224, 1e-3, **RECIPE), 300),
    (make_config("convnext_tiny", 288, 1e-3, **RECIPE), 300),    # sharper input
    (make_config("convnext_small", 224, 5e-4, wd=0.05, drop_path=0.2, clip=1.0), 300),   # bigger
]
lines = [train_args(c, 42, fold, epochs, f"runs/reg{epochs}") for c, epochs in runs for fold in range(5)]
path = Path("slurm/configs/reg.txt")
path.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} jobs -> {path}")
