# Append exploratory configs to slurm/configs/full.txt (run after pick_full.py). The sweep's trends were:
# bigger ConvNeXt better (tiny > nano), 224 px better than 128 px. So try one step further on each:
# ConvNeXt-small at 224 px and ConvNeXt-tiny at 288 px, straight at 1000 epochs, 5 folds, seed 42.
# They get a full CV, so if either beats the others it simply enters the blend.
#   python scripts/fetch_weights.py convnext_small     (login node, once)
#   python scripts/add_explore.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import make_config, train_args  # noqa: E402

configs = [make_config("convnext_small", 224, 1e-3), make_config("convnext_tiny", 288, 1e-3)]
lines = [train_args(c, 42, fold, 1000, "runs/full") for c in configs for fold in range(5)]
path = Path("slurm/configs/full.txt")
with open(path, "a") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"added {len(lines)} exploratory jobs -> {path} (now {sum(1 for x in open(path) if x.strip())} jobs)")
