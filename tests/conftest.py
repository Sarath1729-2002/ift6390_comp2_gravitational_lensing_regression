# Shared test helpers: a tiny fake dataset with the competition's file layout, and the repo root.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def ring_image(radius, cx=31.5, cy=31.5, width=1.5):
    # a bright ring (like an Einstein ring) plus a central blob
    yy, xx = np.mgrid[0:64, 0:64]
    r = np.hypot(xx - cx, yy - cy)
    return (np.exp(-((r - radius) / width) ** 2) + 2 * np.exp(-(r / 2) ** 2)).astype(np.float32)


@pytest.fixture
def fake_data(tmp_path):
    # 40 clean centred training images, 12 noisy shifted test images, labels that grow with ring radius
    rng = np.random.default_rng(0)
    radii = rng.uniform(5, 15, 40)
    train = np.stack([ring_image(r) for r in radii])
    labels = 11 + radii / 20
    test = np.stack([ring_image(r, 31.5 + dx, 31.5 + dy)
                     for r, dx, dy in zip(rng.uniform(5, 15, 12), rng.uniform(-5, 5, 12), rng.uniform(-5, 5, 12))])
    test = test + 0.13 * rng.standard_normal(test.shape).astype(np.float32)
    data = tmp_path / "data"
    data.mkdir()
    np.save(data / "train_images.npy", train)
    np.save(data / "test_images.npy", test)
    pd.DataFrame({"id": np.arange(40), "log10_mass": labels}).to_csv(data / "train_labels.csv", index=False)
    return tmp_path


def real_data_dir():
    hits = sorted((ROOT / "data").rglob("train_images.npy"))
    return hits[0].parent if hits else None
