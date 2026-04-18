#!/usr/bin/env python3
"""Train paper stage1 on MEAD using the release code path."""

import os
import sys
import math
import yaml
import random
import numpy as np
from argparse import ArgumentParser
from shutil import copy

import torch
import torch.backends.cudnn as cudnn


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class Logger(object):
    def __init__(self, filename="default.log", stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, "w", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--gpu", default="1", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--random-seed", type=int, default=1234)
    parser.add_argument("--config", required=True, help="path to yaml config")
    parser.add_argument("--log-dir", required=True, help="output directory")
    parser.add_argument("--checkpoint", default="", help="optional init checkpoint (.pth)")
    parser.add_argument("--device-ids", default="0", help="device ids within visible devices, e.g. 0 or 0,1")
    parser.add_argument("--set-start", action="store_true", help="resume step/epoch from checkpoint metadata")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cudnn.enabled = True
    cudnn.benchmark = True
    setup_seed(args.random_seed)

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    ref_root = os.path.join(root, "shared_reference")
    stage1_dir = os.path.join(root, "stage1_core")

    for pth in (root, ref_root, stage1_dir):
        if pth not in sys.path:
            sys.path.insert(0, pth)

    this_dir = os.path.dirname(os.path.abspath(__file__))
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)

    from stage1_core.modules.generator import Generator
    from stage1_core.modules.bg_motion_predictor import BGMotionPredictor
    from stage1_core.modules.region_predictor import RegionPredictor
    from stage1_core.train import train
    from mead_stage1_dataset import FramesDataset

    with open(args.config) as f:
        config = yaml.safe_load(f)

    log_dir = args.log_dir
    os.makedirs(log_dir, exist_ok=True)

    config["snapshots"] = os.path.join(log_dir, "snapshots")
    config["imgshots"] = os.path.join(log_dir, "imgshots")
    os.makedirs(config["snapshots"], exist_ok=True)
    os.makedirs(config["imgshots"], exist_ok=True)
    config["set_start"] = bool(args.set_start)

    cfg_dst = os.path.join(log_dir, os.path.basename(args.config))
    if not os.path.exists(cfg_dst):
        copy(args.config, cfg_dst)

    sys.stdout = Logger(os.path.join(log_dir, "train.log"), sys.stdout)

    device_ids = list(map(int, args.device_ids.split(",")))

    generator = Generator(
        num_regions=config["model_params"]["num_regions"],
        num_channels=config["model_params"]["num_channels"],
        revert_axis_swap=config["model_params"]["revert_axis_swap"],
        **config["model_params"]["generator_params"],
    )

    region_predictor = RegionPredictor(
        num_regions=config["model_params"]["num_regions"],
        num_channels=config["model_params"]["num_channels"],
        estimate_affine=config["model_params"]["estimate_affine"],
        **config["model_params"]["region_predictor_params"],
    )

    bg_predictor = BGMotionPredictor(
        num_channels=config["model_params"]["num_channels"],
        **config["model_params"]["bg_predictor_params"],
    )

    if torch.cuda.is_available():
        generator.to(device_ids[0])
        region_predictor.to(device_ids[0])
        bg_predictor.to(device_ids[0])

    dataset_root = config["dataset_params"]["root_dir"]
    aug_params = config["dataset_params"].get("augmentation_params", None)

    dataset = FramesDataset(
        root_dir=dataset_root,
        split="train",
        frame_shape=config["dataset_params"]["frame_shape"],
        augmentation_params=aug_params,
    )

    num_example_per_epoch = config["train_params"]["num_repeats"] * len(dataset)
    num_step_per_epoch = int(math.ceil(num_example_per_epoch / float(config["train_params"]["batch_size"])))
    config["num_example_per_epoch"] = num_example_per_epoch
    config["num_step_per_epoch"] = num_step_per_epoch
    config["save_ckpt_freq"] = num_step_per_epoch * max(1, (config["train_params"]["max_epochs"] // 10))

    print("MEAD stage1 training")
    print("config:", args.config)
    print("dataset_root:", dataset_root)
    print("len(dataset):", len(dataset))
    print("log_dir:", log_dir)
    print("init checkpoint:", args.checkpoint if args.checkpoint else "(none)")
    print("num_step_per_epoch:", config["num_step_per_epoch"])
    print("save_ckpt_freq:", config["save_ckpt_freq"])
    print(
        "pair_sampling:",
        {
            "mode": os.environ.get("MEAD_STAGE1_PAIR_MODE", os.environ.get("STAGE1_PAIR_MODE", "random")),
            "min_gap": os.environ.get("MEAD_STAGE1_MIN_GAP", os.environ.get("STAGE1_MIN_GAP", "1")),
            "max_gap": os.environ.get("MEAD_STAGE1_MAX_GAP", os.environ.get("STAGE1_MAX_GAP", "0")),
            "source_window": os.environ.get("MEAD_STAGE1_SOURCE_WINDOW", os.environ.get("STAGE1_SOURCE_WINDOW", "8")),
            "driving_topk": os.environ.get("MEAD_STAGE1_DRIVING_TOPK", os.environ.get("STAGE1_DRIVING_TOPK", "8")),
            "score_mode": os.environ.get("MEAD_STAGE1_SCORE_MODE", os.environ.get("STAGE1_SCORE_MODE", "global")),
            "global_weight": os.environ.get("MEAD_STAGE1_GLOBAL_WEIGHT", os.environ.get("STAGE1_GLOBAL_WEIGHT", "1.0")),
            "mouth_weight": os.environ.get("MEAD_STAGE1_MOUTH_WEIGHT", os.environ.get("STAGE1_MOUTH_WEIGHT", "1.8")),
            "eye_weight": os.environ.get("MEAD_STAGE1_EYE_WEIGHT", os.environ.get("STAGE1_EYE_WEIGHT", "1.2")),
        },
    )

    ckpt = args.checkpoint if args.checkpoint else None
    train(config, generator, region_predictor, bg_predictor, ckpt, log_dir, dataset, device_ids)


if __name__ == "__main__":
    main()
