# Assemble finished runs: 5 fold files -> one out-of-fold prediction (2000) and one test prediction (mean of
# the 5 fold models). Also averages the seeds of each config. Writes to results/:
#   oof_<run>.npy, testpred_<run>.npy, submission_<run>__cv<cv>.csv, cv_table.csv
#   python scripts/merge_folds.py runs/full            (or runs/sweep: only runs with all 5 folds count)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.data import find_data_dir  # noqa: E402


def merge_run(run_dir, n_train):
    # returns (oof, test) if all five folds are there, else None
    files = [run_dir / f"fold{k}.npz" for k in range(5)]
    if not all(f.exists() for f in files):
        return None
    oof, test = np.full(n_train, np.nan), 0.0
    for f in files:
        d = np.load(f)
        oof[d["val_idx"]] = d["val_pred"]
        test = test + d["test_pred"] / 5
    return oof, test


def save(name, oof, test, y, out):
    cv = float(np.abs(oof - y).mean())
    np.save(out / f"oof_{name}.npy", oof)
    np.save(out / f"testpred_{name}.npy", test)
    sub = pd.DataFrame({"id": np.arange(len(test)), "log10_mass": test.round(6)})
    sub.to_csv(out / f"submission_{name}__cv{cv:.4f}.csv", index=False)
    return cv


def main():
    stage_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/full")
    out = Path("results")
    out.mkdir(exist_ok=True)
    y = pd.read_csv(find_data_dir() / "train_labels.csv")["log10_mass"].to_numpy()

    rows, by_config = [], {}
    for run_dir in sorted(p for p in stage_dir.iterdir() if p.is_dir()):
        merged = merge_run(run_dir, len(y))
        if merged is None:
            done = len(list(run_dir.glob("fold*.npz")))
            print(f"skip {run_dir.name}: {done}/5 folds finished")
            continue
        cv = save(run_dir.name, *merged, y, out)
        rows.append({"model": run_dir.name, "cv_mae": cv, "seeds": 1})
        by_config.setdefault(run_dir.name.split("__")[0], []).append(merged)

    # average the seeds of each config (same folds and validation images, so the average is a fair model)
    for config, runs in by_config.items():
        if len(runs) < 2:
            continue
        oof = np.mean([r[0] for r in runs], axis=0)
        test = np.mean([r[1] for r in runs], axis=0)
        cv = save(f"{config}__seedavg", oof, test, y, out)
        rows.append({"model": f"{config}__seedavg", "cv_mae": cv, "seeds": len(runs)})

    if not rows:
        sys.exit("no complete runs yet")
    table = pd.DataFrame(rows).sort_values("cv_mae")
    table.to_csv(out / "cv_table.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
