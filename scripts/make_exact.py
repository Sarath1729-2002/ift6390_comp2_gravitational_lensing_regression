# Train on SHARP images. Power spectra showed our bilinear rotations/shifts remove 32-60% of the fine-scale
# detail (frequencies 0.2-0.5) that the real test images have; exact moves (90-degree rotations, flips,
# whole-pixel shifts) match the test images within ~10%. Validation copies are also made with exact moves, so
# these CVs are measured on test-like images (comparable among exact runs only, not with older runs).
#   python scripts/make_exact.py  ->  slurm/configs/exact.txt (40 jobs)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import make_config, train_args  # noqa: E402

ex = {"aug": "exact"}
runs = [  # (config, seed, epochs)
    (make_config("convnext_tiny", 224, 1e-3, **ex), 42, 300),
    (make_config("convnext_tiny", 224, 1e-3, **ex), 43, 300),
    (make_config("convnext_tiny", 224, 1e-3, **ex), 44, 300),
    (make_config("convnext_small", 224, 5e-4, wd=0.05, drop_path=0.2, clip=1.0, **ex), 42, 300),
    (make_config("resnet34", 224, 1e-3, **ex), 42, 1000),
    (make_config("resnet34", 224, 1e-3, **ex), 43, 1000),
    (make_config("scratch", 64, 2e-3, pretrained=0, ema=0.0, w_centre=2.0, **ex), 42, 1000),   # Kaggle-style
    (make_config("scratch", 64, 2e-3, pretrained=0, ema=0.0, w_centre=2.0, **ex), 43, 1000),
]
lines = [train_args(c, seed, fold, epochs, f"runs/exact{epochs}") for c, seed, epochs in runs for fold in range(5)]
path = Path("slurm/configs/exact.txt")
path.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} jobs -> {path}")
