# Write slurm/configs/sweep.txt: one line of lens.train arguments per Slurm array task.
#   python scripts/make_sweep.py
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import SWEEP_EPOCHS, SWEEP_FOLDS, sweep_configs, train_args  # noqa: E402

lines = []
for config in sweep_configs():
    for fold in SWEEP_FOLDS:
        lines.append(train_args(config, 42, fold, SWEEP_EPOCHS, "runs/sweep"))
path = Path("slurm/configs/sweep.txt")
path.write_text("\n".join(lines) + "\n")
print(f"{len(lines)} jobs ({len(sweep_configs())} configs x {len(SWEEP_FOLDS)} folds) -> {path}")

# smoke test: every backbone at both sizes for 3 epochs on fold 0, with the real pretrained weights.
# Checks that weights load offline on a compute node, and measures the speed (scripts/time_estimate.py).
smoke = []
for config in sweep_configs():
    if config["lr"] == 1e-3 or config["backbone"] == "scratch":
        if config["pretrained"] == 1 or config["backbone"] == "scratch":
            smoke.append(train_args(config, 42, 0, 3, "runs/smoke") + " --skip-done 0")
smoke = list(dict.fromkeys(smoke))
Path("slurm/configs/smoke.txt").write_text("\n".join(smoke) + "\n")
print(f"{len(smoke)} smoke jobs -> slurm/configs/smoke.txt")
