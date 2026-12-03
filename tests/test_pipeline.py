# End to end on the tiny fake dataset, exactly as on the cluster but on CPU with 2 epochs:
# train (all folds, 2 seeds + a sweep) -> pick_full -> merge_folds -> blend (with a fake Kaggle model).
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from conftest import ROOT


def run(cwd, *args):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-3000:]
    return out.stdout


def test_whole_workflow(fake_data):
    common = ["--epochs", "2", "--batch", "16", "--img-size", "64", "--pretrained", "0"]
    # full stage: two seeds of one config, all five folds in one process
    for seed in ["42", "43"]:
        run(fake_data, "-m", "lens.train", "--name", f"resnet18_64__s{seed}", "--backbone", "resnet18",
            "--fold", "-1", "--seed", seed, "--out-dir", "runs/full", *common)
    run(fake_data, "-m", "lens.train", "--name", "scratch__s42", "--backbone", "scratch",
        "--fold", "-1", "--out-dir", "runs/full", "--ema", "0", *common)

    fold = json.loads((fake_data / "runs/full/resnet18_64__s42/fold3.json").read_text())
    assert fold["val_mae"] < 1.0 and len(fold["history"]) == 2 and "CPU" in fold["val_source"]

    # resubmitting a finished fold does nothing
    again = run(fake_data, "-m", "lens.train", "--name", "scratch__s42", "--backbone", "scratch",
                "--fold", "0", "--out-dir", "runs/full", *common)
    assert "already finished" in again

    # merge: 3 runs + 1 seed average, out-of-fold predictions cover every image exactly once
    out = run(fake_data, str(ROOT / "scripts/merge_folds.py"), "runs/full")
    assert "resnet18_64__seedavg" in out
    oof = np.load(fake_data / "results/oof_resnet18_64__s42.npy")
    assert oof.shape == (40,) and not np.isnan(oof).any()
    test = np.load(fake_data / "results/testpred_resnet18_64__seedavg.npy")
    assert test.shape == (12,)
    sub = next((fake_data / "results").glob("submission_scratch__s42__cv*.csv"))
    assert list(pd.read_csv(sub).columns) == ["id", "log10_mass"]

    # blend with a fake Kaggle model
    (fake_data / "kaggle").mkdir()
    y = pd.read_csv(fake_data / "data/train_labels.csv")["log10_mass"].to_numpy()
    np.save(fake_data / "kaggle/oof_mt_w2.0_1000.npy", y + 0.01)
    np.save(fake_data / "kaggle/testpred_mt_w2.0_1000.npy", np.full(12, 11.5))
    out = run(fake_data, str(ROOT / "scripts/blend.py"))
    assert "mt_w2.0_1000" in out and "WARNING" in out          # val copies not exported in this test
    subs = sorted((fake_data / "results").glob("submission_blend*.csv"))
    assert len(subs) == 4
    for s in subs:
        assert len(pd.read_csv(s)) == 12


def test_sweep_ranking_writes_full_stage(fake_data):
    common = ["--epochs", "2", "--batch", "16", "--img-size", "64", "--pretrained", "0", "--out-dir", "runs/sweep"]
    for fold in ["0", "1"]:
        for backbone in ["resnet18", "efficientnet_b0"]:
            run(fake_data, "-m", "lens.train", "--name", f"{backbone}_64_x__s42", "--backbone", backbone,
                "--fold", fold, *common)
    (fake_data / "slurm/configs").mkdir(parents=True)
    out = run(fake_data, str(ROOT / "scripts/pick_full.py"), "--k", "2", "--seeds", "42", "43")
    assert "2 configs x 2 seeds x 5 folds = 20 jobs" in out
    lines = (fake_data / "slurm/configs/full.txt").read_text().strip().split("\n")
    assert len(lines) == 20 and all("--epochs 1000" in x and "runs/full" in x for x in lines)
    assert (fake_data / "runs/sweep_table.csv").exists()
