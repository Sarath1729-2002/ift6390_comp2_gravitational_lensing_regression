# The experiments: which backbones and settings the sweep tries, and how runs are named.
# A "config" is one set of settings; a "run" is a config with one seed; a run has 5 folds.

BACKBONES = ["resnet18", "resnet34", "resnet50", "efficientnet_b0", "efficientnet_b2",
             "convnext_nano", "convnext_tiny", "regnety_016"]
SWEEP_EPOCHS = 300           # short runs to rank configs; the full stage uses 1000
SWEEP_FOLDS = [0, 1]         # two folds, so a ranking is not decided by one noisy split of 400 images


def config_name(c):
    # e.g. resnet18_128_lr1e-03_pre1_ema0.999_wc1.0
    if c["backbone"] == "scratch":
        base = f"scratch_w{c['width']}"
    else:
        base = f"{c['backbone']}_{c['img_size']}"
    name = f"{base}_lr{c['lr']:.0e}_pre{c['pretrained']}_ema{c['ema']}_wc{c['w_centre']}"
    if c.get("wd", 1e-4) != 1e-4:
        name += f"_wd{c['wd']}"
    if c.get("drop_path", 0.0) > 0:
        name += f"_dp{c['drop_path']}"
    if c.get("clip", 0.0) > 0:
        name += f"_clip{c['clip']}"
    if c.get("pseudo"):
        name += "_pl"
    if c.get("aug", "bilinear") != "bilinear":
        name += f"_{c['aug']}"
    return name


def train_args(c, seed, fold, epochs, out_dir):
    # the command-line arguments of lens.train for one fold of one run
    name = f"{config_name(c)}__s{seed}"
    return (f"--name {name} --backbone {c['backbone']} --img-size {c['img_size']} --pretrained {c['pretrained']}"
            f" --width {c['width']} --lr {c['lr']} --ema {c['ema']} --w-centre {c['w_centre']}"
            f" --epochs {epochs} --fold {fold} --seed {seed} --out-dir {out_dir}"
            f" --wd {c.get('wd', 1e-4)} --drop-path {c.get('drop_path', 0.0)} --clip {c.get('clip', 0.0)}"
            + (f" --pseudo {c['pseudo']}" if c.get("pseudo") else "")
            + f" --aug {c.get('aug', 'bilinear')}")


def make_config(backbone, img_size=128, lr=1e-3, pretrained=1, ema=0.999, w_centre=1.0, width=32,
                wd=1e-4, drop_path=0.0, clip=0.0, pseudo="", aug="bilinear"):
    return {"backbone": backbone, "img_size": img_size, "lr": lr, "pretrained": pretrained,
            "ema": ema, "w_centre": w_centre, "width": width, "wd": wd, "drop_path": drop_path, "clip": clip,
            "pseudo": pseudo, "aug": aug}


def sweep_configs():
    configs = []
    # 1) the main question: pretrained backbones, two image sizes, two learning rates
    for backbone in BACKBONES:
        for img_size in [128, 224]:
            for lr in [3e-4, 1e-3]:
                configs.append(make_config(backbone, img_size, lr))
    # 2) controls on the same budget
    configs.append(make_config("scratch", 64, 2e-3, pretrained=0, ema=0.0, w_centre=2.0))   # = Kaggle mt_w2.0
    configs.append(make_config("scratch", 64, 2e-3, pretrained=0))                          # + weight averaging
    configs.append(make_config("scratch", 64, 2e-3, pretrained=0, width=64))                # wider
    for backbone in ["resnet18", "convnext_nano", "efficientnet_b0"]:                       # does pretraining help?
        configs.append(make_config(backbone, 128, 1e-3, pretrained=0))
    configs.append(make_config("resnet18", 128, 1e-3, ema=0.0))                             # does averaging help?
    configs.append(make_config("resnet18", 128, 1e-3, w_centre=0.0))                        # does the centre help?
    return configs
