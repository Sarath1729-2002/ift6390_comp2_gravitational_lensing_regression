# Download the ImageNet weights once, on the LOGIN node (compute nodes have no internet), and save each as
# weights/<name>.pth. Training then loads these files offline.
#   python scripts/fetch_weights.py            (all backbones of the sweep)
#   python scripts/fetch_weights.py resnet18   (just one)
import sys
from pathlib import Path

import timm
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lens.grid import BACKBONES  # noqa: E402

names = sys.argv[1:] or BACKBONES
out = Path("weights")
out.mkdir(exist_ok=True)
for name in names:
    path = out / f"{name}.pth"
    if path.exists():
        print(f"{name}: already there")
        continue
    model = timm.create_model(name, pretrained=True)          # 3-channel ImageNet model, as published
    torch.save(model.state_dict(), path)
    print(f"{name}: saved {path} ({path.stat().st_size / 1e6:.0f} MB, {model.pretrained_cfg.get('hf_hub_id')})")
