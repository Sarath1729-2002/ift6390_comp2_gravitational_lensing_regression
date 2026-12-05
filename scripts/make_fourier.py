# Lossless (Fourier) moves: any angle and sub-pixel shift with no interpolation blur. Same four model families
# as the bicubic/exact runs, plus a training-length check for ConvNeXt-tiny (300 epochs was chosen on blurry
# images). Validation copies use Fourier moves too, so these CVs compare only with other Fourier runs.
#   python scripts/make_fourier.py  ->  slurm/configs/fourier.txt (55 jobs)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import make_config, train_args  # noqa: E402

fo = {"aug": "fourier"}
tiny = make_config("convnext_tiny", 224, 1e-3, **fo)
small = make_config("convnext_small", 224, 5e-4, wd=0.05, drop_path=0.2, clip=1.0, **fo)
resnet = make_config("resnet34", 224, 1e-3, **fo)
scratch = make_config("scratch", 64, 2e-3, pretrained=0, ema=0.0, w_centre=2.0, **fo)
runs = ([(tiny, s, 300) for s in (42, 43, 44)] + [(small, s, 300) for s in (42, 43)]
        + [(resnet, s, 1000) for s in (42, 43)] + [(scratch, s, 1000) for s in (42, 43)]
        + [(tiny, 42, 200), (tiny, 42, 450)])                      # training length on sharp images
lines = [train_args(c, s, f, ep, f"runs/fourier{ep}") for c, s, ep in runs for f in range(5)]
path = Path("slurm/configs/fourier.txt")
path.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} jobs -> {path}")
