# Every backbone builds with 1 input channel and gives the right output shapes; local weights load correctly;
# test-time averaging over the 8 symmetries is really symmetric; weight averaging (EMA) does what it says.
import pytest
import timm
import torch

from lens.grid import BACKBONES
from lens.models import LensRegressor
from lens.train import EMA, dihedral, predict


@pytest.mark.parametrize("backbone", BACKBONES + ["scratch"])
def test_forward_shapes(backbone):
    model = LensRegressor(backbone, img_size=128, pretrained=False).eval()
    mass, centre = model(torch.randn(2, 1, 64, 64))
    assert mass.shape == (2,) and centre.shape == (2, 2)


def test_pretrained_weights_load_from_local_file(tmp_path):
    # a stand-in for weights/resnet18.pth (3-channel ImageNet model with classifier, as fetch_weights saves it)
    src = timm.create_model("resnet18", pretrained=False)
    torch.save(src.state_dict(), tmp_path / "resnet18.pth")
    model = LensRegressor("resnet18", 128, pretrained=True, weights_dir=tmp_path)
    first = model.encoder.conv1.weight
    assert first.shape[1] == 1
    assert torch.allclose(first, src.conv1.weight.sum(1, keepdim=True))       # RGB filters summed
    assert torch.equal(model.encoder.layer4[1].conv2.weight, src.layer4[1].conv2.weight)


def test_missing_weights_give_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_weights"):
        LensRegressor("resnet18", 128, pretrained=True, weights_dir=tmp_path)


def test_scratch_model_ignores_img_size():
    assert LensRegressor("scratch", img_size=224, pretrained=False).img_size == 64


def test_eight_symmetries_are_distinct_and_tta_is_invariant():
    x = torch.randn(3, 1, 64, 64)
    versions = [dihedral(x, k, f) for k in range(4) for f in range(2)]
    for i in range(8):
        for j in range(i + 1, 8):
            assert not torch.equal(versions[i], versions[j])
    model = LensRegressor("resnet18", 64, pretrained=False).eval()
    a, _ = predict(model, x, use_amp=False)
    b, _ = predict(model, dihedral(x, 1, 1), use_amp=False)    # rotated + mirrored input, same prediction
    assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-4)


def test_ema_averages_weights():
    model = torch.nn.Linear(2, 1)
    ema = EMA(model, decay=0.5)
    ema.steps = 100                                        # past the warm-up
    before = ema.model.weight.clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    ema.update(model)
    assert torch.allclose(ema.model.weight, 0.5 * before + 0.5 * model.weight)
