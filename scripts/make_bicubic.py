# Sharp AND varied: bicubic moves keep any rotation angle and sub-pixel shift, and match the test images'
# fine detail up to frequency 0.3 (bilinear lost 32% there). Plus extra seeds of the exact models, which
# lifted the public score to 0.01986 when blended with the earlier best.
#   python scripts/make_bicubic.py  ->  slurm/configs/bicubic.txt (50 jobs)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import make_config, train_args  # noqa: E402

runs = []  # (config, seed, epochs)
for aug, seeds in [("bicubic", [42, 43, 44]), ("exact", [45, 46])]:
    for seed in seeds:
        runs.append((make_config("convnext_tiny", 224, 1e-3, aug=aug), seed, 300))
runs.append((make_config("convnext_small", 224, 5e-4, wd=0.05, drop_path=0.2, clip=1.0, aug="bicubic"), 42, 300))
runs.append((make_config("convnext_small", 224, 5e-4, wd=0.05, drop_path=0.2, clip=1.0, aug="exact"), 43, 300))
for seed in [42, 43]:
    runs.append((make_config("scratch", 64, 2e-3, pretrained=0, ema=0.0, w_centre=2.0, aug="bicubic"), seed, 1000))
runs.append((make_config("resnet34", 224, 1e-3, aug="bicubic"), 42, 1000))
lines = [train_args(c, seed, fold, ep, f"runs/{c['aug']}{ep}") for c, seed, ep in runs for fold in range(5)]
path = Path("slurm/configs/bicubic.txt")
path.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} jobs -> {path}")
