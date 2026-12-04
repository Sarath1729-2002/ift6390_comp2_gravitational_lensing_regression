# Pseudo-labelling experiment. Our pretrained ConvNeXts lose ~0.0007 between CV and the public leaderboard
# (CV 0.0196 -> public 0.02034) while the Kaggle models do not: they learn details of our SIMULATED test-like
# images that the real test images lack. Training also on the real test images (labels = our best predictions)
# targets exactly that. Note: the labels come from models that saw every training image, so the CV of these
# runs is somewhat optimistic; the public leaderboard is the judge.
#   python scripts/make_pl.py results/submission_blend1__cv0.0193.csv  ->  slurm/configs/pl.txt (30 jobs)
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import make_config, train_args  # noqa: E402

source = Path(sys.argv[1])
labels = Path("data/pseudo_labels.csv").resolve()
shutil.copy(source, labels)                          # frozen copy: later blends cannot overwrite it
print(f"pseudo-labels: {source} -> {labels}")
pl = {"pseudo": str(labels)}
runs = [  # (config, seed, epochs)
    (make_config("convnext_tiny", 224, 1e-3, **pl), 42, 300),          # best single model + test images
    (make_config("convnext_tiny", 224, 1e-3, **pl), 43, 300),
    (make_config("convnext_tiny", 224, 1e-3, **pl), 44, 300),
    (make_config("convnext_small", 224, 5e-4, wd=0.05, drop_path=0.2, clip=1.0, **pl), 42, 300),
    (make_config("resnet34", 224, 1e-3, **pl), 42, 1000),
    (make_config("scratch", 64, 2e-3, pretrained=0, ema=0.0, w_centre=2.0, **pl), 42, 1000),  # Kaggle-style
]
lines = [train_args(c, seed, fold, epochs, f"runs/pl{epochs}") for c, seed, epochs in runs for fold in range(5)]
path = Path("slurm/configs/pl.txt")
path.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} jobs -> {path}")
