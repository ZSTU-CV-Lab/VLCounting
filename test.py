import argparse
import datetime
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import os

from config import cfg
import util.misc as utils
from FSC147_dataset import build_dataset, batch_collate_fn
from engine import evaluate, visualization
from models import build_model
from vgmodels import build_model as build_model_vg

import matplotlib.pyplot as plt
plt.switch_backend('agg')


def main(cfg):
    print(cfg)

    device = torch.device(cfg.TRAIN.device)

    # ---------------------------
    # fix seed
    # ---------------------------
    seed = 100
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # ---------------------------
    # build model
    # ---------------------------
    model = build_model(cfg)
    model_vg = build_model_vg(cfg.VG)

    model.to(device)
    model_vg.to(device)

    # ---------------------------
    # build dataset (val only)
    # ---------------------------
    dataset_val = build_dataset(cfg, is_train=False)
    data_loader_val = DataLoader(
        dataset_val,
        batch_size=1,
        shuffle=False,
        collate_fn=batch_collate_fn
    )

    output_dir = Path(cfg.DIR.output_dir)

    # =========================================================
    # EVALUATE ONLY
    # =========================================================
    if cfg.VAL.evaluate_only:
        print("Running in EVALUATE ONLY mode")

        # ---- load counting model ----
        if os.path.isfile(cfg.VAL.resume):
            print(f"Loading counting model from {cfg.VAL.resume}")
            checkpoint = torch.load(cfg.VAL.resume, map_location='cpu')
            model.load_state_dict(checkpoint['model'])
        else:
            raise FileNotFoundError(f"Counting model not found: {cfg.VAL.resume}")

        # ---- load VG model ----
        vg_resume = cfg.VAL.resume.replace(
            'model_ckpt.pth', 'model_vg_best.pth'
        ).replace(
            'model_best.pth', 'model_vg_best.pth'
        )

        if os.path.isfile(vg_resume):
            print(f"Loading VG model from {vg_resume}")
            checkpoint_vg = torch.load(vg_resume, map_location='cpu')
            model_vg.load_state_dict(checkpoint_vg['model'])
        else:
            raise FileNotFoundError(f"VG model not found: {vg_resume}")

        # ---- evaluation ----
        if cfg.VAL.visualization:
            mae = visualization(
                cfg,
                model,
                model_vg,
                dataset_val,
                data_loader_val,
                device,
                cfg.DIR.output_dir
            )
            print(f"Visualization MAE: {mae:.2f}")
        else:
            mae, mse = evaluate(
                model,
                model_vg,
                data_loader_val,
                device,
                cfg.DIR.output_dir
            )
            print(f"Test MAE: {mae:.2f}, MSE: {mse:.2f}")

        return

    # =========================================================
    # TRAINING (kept for compatibility, normally unused here)
    # =========================================================
    raise RuntimeError(
        "cfg.VAL.evaluate_only is False. "
        "This script is intended for evaluation only."
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Class Agnostic Object Counting (Evaluate Only)"
    )
    parser.add_argument(
        "--cfg",
        default="config/test.yaml",
        metavar="FILE",
        help="path to config file",
        type=str,
    )

    args = parser.parse_args()

    cfg.merge_from_file(args.cfg)

    cfg.DIR.output_dir = os.path.join(cfg.DIR.snapshot, cfg.DIR.exp)
    os.makedirs(cfg.DIR.output_dir, exist_ok=True)

    cfg.VAL.resume = os.path.join(cfg.DIR.output_dir, cfg.VAL.resume)

    with open(os.path.join(cfg.DIR.output_dir, 'config.yaml'), 'w') as f:
        f.write("{}".format(cfg))

    main(cfg)
