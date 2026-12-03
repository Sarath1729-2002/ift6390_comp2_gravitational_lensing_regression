# After the sweep: rank the configs, print the comparisons, and write slurm/configs/full.txt with the best
# configs x seeds x 5 folds for the long runs.
#   python scripts/pick_full.py                       (top 4 configs, seeds 42 43 44, 1000 epochs)
#   python scripts/pick_full.py --k 6 --seeds 42 43 --epochs 1000
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import SWEEP_FOLDS, make_config, train_args  # noqa: E402

REFERENCE = "scratch_w32_lr2e-03_pre0_ema0.0_wc2.0"    # our Kaggle model (mt_w2.0) on the same budget
NOISE = 0.0005                                          # differences below this are not trusted


def load_sweep(sweep_dir):
    rows = []
    for path in sorted(Path(sweep_dir).glob("*/fold*.json")):
        info = json.loads(path.read_text())
        s = info["settings"]
        config = make_config(s["backbone"], s["img_size"], s["lr"], s["pretrained"], s["ema"],
                             s["w_centre"], s["width"])
        rows.append({"config": info["name"].split("__")[0], "fold": info["fold"], "val_mae": info["val_mae"],
                     "minutes": info["minutes"], "gpu": info["gpu"], "settings": json.dumps(config)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sweep-dir", default="runs/sweep")
    p.add_argument("--k", type=int, default=4, help="number of configs for the full stage")
    p.add_argument("--max-per-backbone", type=int, default=2, help="keep the picks diverse")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=1000)
    args = p.parse_args()

    df = load_sweep(args.sweep_dir)
    if df.empty:
        sys.exit("no finished sweep folds found in " + args.sweep_dir)
    table = df.pivot_table(index="config", columns="fold", values="val_mae")
    table.columns = [f"fold{c}" for c in table.columns]
    table["mean"] = table.mean(axis=1)
    table["min_per_fold"] = df.groupby("config")["minutes"].mean().round(1)
    table["settings"] = df.groupby("config")["settings"].first()
    complete = table.dropna(subset=[f"fold{f}" for f in SWEEP_FOLDS if f"fold{f}" in table.columns])
    print(f"{len(df)} folds finished, {len(complete)} of {len(table)} configs have all sweep folds\n")
    complete = complete.sort_values("mean")
    complete.drop(columns="settings").round(4).to_csv("runs/sweep_table.csv")
    print(complete.drop(columns="settings").round(4).to_string())

    # ---- comparisons the report needs (paired: same folds, same validation images) ------------------
    def diff(a, b):
        if a not in complete.index or b not in complete.index:
            return "n/a"
        return f"{complete.loc[a, 'mean'] - complete.loc[b, 'mean']:+.4f}"

    print("\ncomparisons (negative = first one is better):")
    best = complete.index[0]
    print(f"  best ({best}) vs our Kaggle model: {diff(best, REFERENCE)}")
    for name in ["resnet18", "convnext_nano", "efficientnet_b0"]:
        with_weights = f"{name}_128_lr1e-03_pre1_ema0.999_wc1.0"
        random_init = f"{name}_128_lr1e-03_pre0_ema0.999_wc1.0"
        print(f"  {name} pretrained vs random init:  {diff(with_weights, random_init)}")
    r18 = "resnet18_128_lr1e-03_pre1_ema0.999_wc1.0"
    print(f"  resnet18 with vs without weight averaging: {diff(r18, r18.replace('ema0.999', 'ema0.0'))}")
    print(f"  resnet18 with vs without centre helper:    {diff(r18, r18.replace('wc1.0', 'wc0.0'))}")
    if REFERENCE in complete.index:
        gain = complete.loc[REFERENCE, "mean"] - complete.loc[best, "mean"]
        verdict = "YES, worth the full runs" if gain > NOISE else "NO clear gain (within noise)"
        print(f"\nVERDICT: does the best config beat our Kaggle model by more than {NOISE}? {verdict}")

    # ---- pick the full-stage configs: best first, at most max-per-backbone of each backbone -----------
    picks, per_backbone = [], {}
    for name, row in complete.iterrows():
        config = json.loads(row["settings"])
        b = config["backbone"]
        if per_backbone.get(b, 0) >= args.max_per_backbone:
            continue
        picks.append(config)
        per_backbone[b] = per_backbone.get(b, 0) + 1
        if len(picks) == args.k:
            break
    lines = []
    for config in picks:
        for seed in args.seeds:
            for fold in range(5):
                lines.append(train_args(config, seed, fold, args.epochs, "runs/full"))
    path = Path("slurm/configs/full.txt")
    path.write_text("\n".join(lines) + "\n")
    print(f"\nfull stage: {len(picks)} configs x {len(args.seeds)} seeds x 5 folds = {len(lines)} jobs -> {path}")
    for config in picks:
        print("  ", config)


if __name__ == "__main__":
    main()
