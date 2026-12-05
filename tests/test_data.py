# The simulation must match what we measured on the test images, and the validation copies must be stable.
import numpy as np
import pytest
import torch
from conftest import real_data_dir, ring_image
from sklearn.model_selection import KFold

from lens.data import LensData, kfold_splits, measure_test_noise


@pytest.fixture(scope="module")
def real():
    d = real_data_dir()
    if d is None:
        pytest.skip("real data not unzipped")
    return LensData(d, "cpu", val_copies=None)


def test_test_noise_level_matches_measurement():
    d = real_data_dir()
    if d is None:
        pytest.skip("real data not unzipped")
    noise = measure_test_noise(np.load(d / "test_images.npy"))
    assert abs(np.median(noise) - 0.1346) < 0.002          # measured on Kaggle: 0.1346 (0.128 - 0.141)
    assert 0.12 < noise.min() and noise.max() < 0.15


@pytest.mark.parametrize("aug", ["bilinear", "exact", "bicubic", "fourier"])
def test_move_puts_lens_where_it_says(fake_data, aug):
    # move a ring centred at the image centre; its light-weighted centroid must land on centre_px
    data = LensData(fake_data / "data", "cpu", aug=aug)
    x = torch.tensor(np.stack([ring_image(8)] * 64)).unsqueeze(1)
    moved, centre_px = data.move(x, torch.Generator().manual_seed(1))
    yy, xx = np.mgrid[0:64, 0:64]
    img = moved[:, 0].numpy()
    cx = (img * xx).sum((1, 2)) / img.sum((1, 2)) - 31.5
    cy = (img * yy).sum((1, 2)) / img.sum((1, 2)) - 31.5
    err = np.hypot(cx - centre_px[:, 0].numpy(), cy - centre_px[:, 1].numpy())
    assert err.max() < 0.3, err.max()
    assert centre_px.abs().max() <= 10.0                     # +-10 px square shifts


def test_noise_has_test_like_levels(fake_data):
    data = LensData(fake_data / "data", "cpu")
    noisy = data.add_noise(torch.zeros(200, 1, 64, 64), torch.Generator().manual_seed(0))
    stds = noisy.std(dim=(1, 2, 3)).numpy()
    pool = data.noise_pool.numpy()
    assert pool.min() * 0.95 < stds.min() and stds.max() < pool.max() * 1.05


def test_validation_copies_are_identical_every_time(fake_data):
    a = LensData(fake_data / "data", "cpu")
    b = LensData(fake_data / "data", "cpu")
    assert torch.equal(a.x_val, b.x_val) and torch.equal(a.centre_val, b.centre_val)
    assert not torch.equal(a.x_val, a.normalise(a.raw_train))      # they really are moved + noisy


def test_validation_copies_load_from_kaggle_export(fake_data):
    a = LensData(fake_data / "data", "cpu")
    noisy = np.random.default_rng(0).standard_normal((40, 1, 64, 64)).astype(np.float32)
    centre = np.zeros((40, 2), dtype=np.float32)
    np.savez(fake_data / "copies.npz", noisy=noisy, centre=centre)
    b = LensData(fake_data / "data", "cpu", val_copies=fake_data / "copies.npz")
    assert "Kaggle" in b.val_source
    assert torch.allclose(b.x_val, a.normalise(torch.tensor(noisy)))


def test_folds_are_the_kaggle_folds():
    ours = kfold_splits(2000)
    kaggle = list(KFold(5, shuffle=True, random_state=42).split(np.arange(2000)))
    for (a_tr, a_va), (b_tr, b_va) in zip(ours, kaggle):
        assert np.array_equal(a_va, b_va) and np.array_equal(a_tr, b_tr)
    assert np.array_equal(np.sort(np.concatenate([va for _, va in ours])), np.arange(2000))


def test_real_validation_copies_look_like_test(real):
    # noise level of the simulated validation images ~ test noise level (corner pixels, raw units)
    raw_val = torch.sinh(real.x_val * real.pix_std + real.pix_mean) * real.scale
    sim_noise = measure_test_noise(raw_val[:, 0].numpy())
    assert abs(np.median(sim_noise) - real.scale) < 0.005


def test_exact_moves_copy_pixels(fake_data):
    # no interpolation: the moved image holds exactly the same pixel values (just rearranged, plus black border)
    data = LensData(fake_data / "data", "cpu", aug="exact")
    x = torch.rand(16, 1, 64, 64)
    moved, _ = data.move(x, torch.Generator().manual_seed(3))
    for i in range(16):
        vals = set(np.round(moved[i].flatten().numpy(), 6)) - {0.0}
        assert vals <= set(np.round(x[i].flatten().numpy(), 6))
