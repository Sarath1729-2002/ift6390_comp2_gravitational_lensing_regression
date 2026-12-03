# Blend: equal-weight averages of 1-4 models, plus a greedy average (Caruana-style: repeatedly add the
# model that lowers the out-of-fold MAE most; a model can be added more than once, which gives it more weight).
# Models are read from results/ (cluster runs, after merge_folds.py) and kaggle/ (oof_*.npy and
# testpred_*.npy copied from the Kaggle notebook output).
#   python scripts/blend.py
# Writes results/blend_table.csv and results/submission_blend_*.csv
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.data import find_data_dir  # noqa: E402

POOL = 12          # combinations are tried among the 12 best single models
GREEDY_STEPS = 15


def load_models(folders):
    models = {}
    for folder in folders:
        for oof_path in sorted(Path(folder).glob("oof_*.npy")):
            name = oof_path.stem[len("oof_"):]
            test_path = oof_path.with_name(f"testpred_{name}.npy")
            if test_path.exists():
                models[name] = (np.load(oof_path), np.load(test_path))
    return models


def write_submission(test, path):
    pd.DataFrame({"id": np.arange(len(test)), "log10_mass": test.round(6)}).to_csv(path, index=False)


def main():
    y = pd.read_csv(find_data_dir() / "train_labels.csv")["log10_mass"].to_numpy()
    models = load_models(["results", "kaggle"])
    if not models:
        sys.exit("no models found in results/ or kaggle/")
    if any(Path("kaggle").glob("oof_*.npy")) and not Path("data/val_copies_kaggle.npz").exists():
        print("WARNING: Kaggle models are scored on Kaggle's validation copies, cluster models on different ones.\n"
              "         The blend CVs below are then optimistic. Export the copies (kaggle/export_val_copies.py).\n")

    # if a config has a seed average, use it instead of its single seeds
    averaged = {n.split("__")[0] for n in models if n.endswith("__seedavg")}
    names = [n for n in models if n.endswith("__seedavg") or n.split("__")[0] not in averaged]
    cv = {n: float(np.abs(models[n][0] - y).mean()) for n in names}
    pool = sorted(names, key=cv.get)[:POOL]
    print("single models:")
    for n in pool:
        print(f"  {cv[n]:.4f}  {n}")

    # ---- equal-weight averages of 1-4 models --------------------------------------------------------
    rows = []
    for size in range(1, 5):
        for combo in itertools.combinations(pool, size):
            oof = np.mean([models[n][0] for n in combo], axis=0)
            rows.append({"cv_mae": float(np.abs(oof - y).mean()), "n": size, "models": " + ".join(combo)})
    table = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)

    # ---- greedy average -------------------------------------------------------------------------------
    chosen, total = [], np.zeros_like(y, dtype=float)
    for _ in range(GREEDY_STEPS):
        best_name, best_mae = None, np.inf
        for n in pool:
            mae = np.abs((total + models[n][0]) / (len(chosen) + 1) - y).mean()
            if mae < best_mae:
                best_name, best_mae = n, mae
        chosen.append(best_name)
        total = total + models[best_name][0]
    counts = pd.Series(chosen).value_counts()
    greedy_test = sum(models[n][1] * k for n, k in counts.items()) / len(chosen)
    greedy_cv = float(np.abs(total / len(chosen) - y).mean())
    print(f"\ngreedy average: CV {greedy_cv:.4f}, weights:")
    for n, k in counts.items():
        print(f"  {k / len(chosen):.2f}  {n}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    table.to_csv(out / "blend_table.csv", index=False)
    print("\nbest equal-weight averages:")
    print(table.head(10).round(4).to_string())
    for rank in range(3):
        combo = table.loc[rank, "models"].split(" + ")
        test = np.mean([models[n][1] for n in combo], axis=0)
        write_submission(test, out / f"submission_blend{rank + 1}__cv{table.loc[rank, 'cv_mae']:.4f}.csv")
    write_submission(greedy_test, out / f"submission_blend_greedy__cv{greedy_cv:.4f}.csv")
    print("\nsubmissions written to results/submission_blend*.csv")


if __name__ == "__main__":
    main()
