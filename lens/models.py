# Models: an ImageNet-pretrained timm backbone (or our small from-scratch ResNet, for comparison) with
#   - a mass head (the competition target), from average + max pooled features
#   - a lens-centre head (helper target we know for free from the simulation), from a 4x4 pooled map
# The 64x64 single-band image is enlarged to img_size before the backbone, because ImageNet networks shrink
# the image 32 times: 64 px would leave a 2x2 feature map.
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    # two 3x3 convolutions with a shortcut; stride 2 halves the image size (same as the Kaggle model)
    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(out)) + self.shortcut(x))


class ScratchEncoder(nn.Module):
    # the encoder of our Kaggle multi-task model: 64 -> 32 -> 16 -> 8 -> 4, width w
    def __init__(self, w=32):
        super().__init__()
        self.num_features = 8 * w
        self.net = nn.Sequential(
            nn.Conv2d(1, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
            ResBlock(w, w),
            ResBlock(w, 2 * w, 2), ResBlock(2 * w, 2 * w),
            ResBlock(2 * w, 4 * w, 2), ResBlock(4 * w, 4 * w),
            ResBlock(4 * w, 8 * w, 2), ResBlock(8 * w, 8 * w),
            ResBlock(8 * w, 8 * w, 2),
        )

    def forward_features(self, x):
        return self.net(x)


def make_backbone(name, pretrained, weights_dir="weights", drop_path=0.0):
    # timm network with 1 input channel and no classifier; returns a feature map (n, C, h, w).
    # Pretrained weights come from a local file (weights/<name>.pth, saved by scripts/fetch_weights.py on the
    # login node), because compute nodes have no internet. timm adapts the 3-channel first layer to 1 channel
    # by summing its RGB filters.
    if not pretrained:
        return timm.create_model(name, pretrained=False, in_chans=1, num_classes=0, global_pool="",
                                 drop_path_rate=drop_path)
    path = Path(weights_dir) / f"{name}.pth"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run  python scripts/fetch_weights.py {name}  on the login node")
    return timm.create_model(name, pretrained=True, in_chans=1, num_classes=0, global_pool="",
                             drop_path_rate=drop_path,
                             pretrained_cfg_overlay=dict(file=str(path)))


class LensRegressor(nn.Module):
    def __init__(self, backbone="resnet18", img_size=128, pretrained=True, width=32, weights_dir="weights",
                 drop_path=0.0):
        super().__init__()
        if backbone == "scratch":
            self.encoder = ScratchEncoder(width)
            self.img_size = 64                            # the scratch network was designed for 64 px
        else:
            self.encoder = make_backbone(backbone, pretrained, weights_dir, drop_path)
            self.img_size = img_size
        c = self.encoder.num_features
        self.mass_head = nn.Sequential(nn.Linear(2 * c, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))
        self.centre_head = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                         nn.Linear(16 * c, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x):
        if self.img_size != x.shape[-1]:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        f = self.encoder.forward_features(x)
        pooled = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        mass = self.mass_head(pooled).squeeze(1)
        centre = self.centre_head(f)                       # in units of 10 px
        return mass, centre
