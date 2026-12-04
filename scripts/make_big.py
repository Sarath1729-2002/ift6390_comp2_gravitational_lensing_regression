# The biggest ConvNeXts (ImageNet-22k pretrained), with the ConvNeXt recipe. Bigger networks get a lower peak
# learning rate and more stochastic depth, as in the ConvNeXt paper. 300 epochs is the main test (best length for
# ConvNeXt so far); one 1000-epoch run of base is the data point for "does longer ever help".
#   HF_HUB_OFFLINE=0 python scripts/fetch_weights.py convnext_base convnext_large     (login node, once)
#   python scripts/make_big.py  ->  slurm/configs/big.txt (20 jobs)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import make_config, train_args  # noqa: E402

base = make_config("convnext_base", 224, 3e-4, wd=0.05, drop_path=0.3, clip=1.0)     # 89 M parameters
large = make_config("convnext_large", 224, 2e-4, wd=0.05, drop_path=0.4, clip=1.0)   # 198 M parameters
runs = [(base, 42, 300), (base, 43, 300), (large, 42, 300), (base, 42, 1000)]       # (config, seed, epochs)
lines = [train_args(c, seed, fold, epochs, f"runs/big{epochs}") for c, seed, epochs in runs for fold in range(5)]
path = Path("slurm/configs/big.txt")
path.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} jobs -> {path}")
