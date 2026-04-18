#!/usr/bin/env python3
import os
import sys
import yaml
import math
import random
import shutil
import argparse

import numpy as np
import torch
import torch.backends.cudnn as cudnn

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REF_ROOT = os.path.join(REPO_ROOT, "shared_reference")
REF_LFAE = os.path.join(REF_ROOT, "stage1_core")
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path = [REPO_ROOT, REF_LFAE, REF_ROOT] + [p for p in sys.path if p not in (REPO_ROOT, REF_LFAE, REF_ROOT, SCRIPT_DIR)]

import stage1_core.modules.model  # noqa: F401,E402
from stage1_core.mhad_dataset import FramesDataset  # noqa: E402
from stage1_core.modules.generator import Generator  # noqa: E402
from stage1_core.modules.bg_motion_predictor import BGMotionPredictor  # noqa: E402
from stage1_core.modules.region_predictor import RegionPredictor  # noqa: E402
from stage1_core.train import train  # noqa: E402


class Logger:
    def __init__(self, filename: str, stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def parse_int_list(text: str):
    if text is None or text == "":
        return None
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def maybe_override(train_params: dict, key: str, value):
    if value is not None:
        train_params[key] = value


def main():
    parser = argparse.ArgumentParser("Stage1 RegionMM reproduction on MHAD")
    parser.add_argument("--config", default="shared_reference/base_configs/mhad128.yaml")
    parser.add_argument("--frames-dir", default="Dataset/UTD-MHAD/frames_lfdm_crop")
    parser.add_argument("--out-dir", default="paper_mhad/outputs/stage1_regionmm_lfdm_crop")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--set-start", action="store_true")
    parser.add_argument("--deterministic-cudnn", action="store_true",
                        help="Enable deterministic cudnn (slower but stabler/reproducible).")
    parser.add_argument("--no-benchmark", action="store_true",
                        help="Disable cudnn benchmark.")

    # Optional overrides to build stable Stage1 variants without touching base yaml.
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--num-repeats", type=int, default=None)
    parser.add_argument("--epoch-milestones", type=str, default=None,
                        help="Comma-separated epochs, e.g. 70,100")
    parser.add_argument("--dataloader-workers", type=int, default=None)
    parser.add_argument("--print-freq", type=int, default=None)
    parser.add_argument("--save-img-freq", type=int, default=None)
    parser.add_argument("--update-ckpt-freq", type=int, default=None)

    # Seedance-inspired structural stabilization losses (all optional).
    parser.add_argument("--motion-roi-weight", type=float, default=None,
                        help="Weight of motion-region L1 reconstruction.")
    parser.add_argument("--motion-roi-topk", type=float, default=None,
                        help="Top-k ratio of motion pixels used as ROI mask.")
    parser.add_argument("--motion-roi-dilate", type=int, default=None,
                        help="Dilation kernel for motion ROI mask.")
    parser.add_argument("--edge-loss-weight", type=float, default=None,
                        help="Weight of Sobel edge consistency loss.")
    parser.add_argument("--edge-use-motion-mask", action="store_true",
                        help="Apply edge loss only on motion ROI mask.")
    parser.add_argument("--occ-limb-keep-weight", type=float, default=None,
                        help="Penalize too-low occlusion values in motion ROI.")
    parser.add_argument("--occ-limb-min", type=float, default=None,
                        help="Minimum desired occlusion-map value in motion ROI.")
    parser.add_argument("--occ-sparse-weight", type=float, default=None,
                        help="Encourage sparse occlusion map globally.")

    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    cudnn.enabled = True
    cudnn.benchmark = not args.no_benchmark
    if args.deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    setup_seed(args.seed)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    config["dataset_params"]["root_dir"] = args.frames_dir
    config["set_start"] = args.set_start

    maybe_override(config["train_params"], "batch_size", args.batch_size)
    maybe_override(config["train_params"], "lr", args.lr)
    maybe_override(config["train_params"], "max_epochs", args.max_epochs)
    maybe_override(config["train_params"], "num_repeats", args.num_repeats)
    maybe_override(config["train_params"], "dataloader_workers", args.dataloader_workers)
    maybe_override(config["train_params"], "print_freq", args.print_freq)
    maybe_override(config["train_params"], "save_img_freq", args.save_img_freq)
    maybe_override(config["train_params"], "update_ckpt_freq", args.update_ckpt_freq)

    maybe_override(config["train_params"], "motion_roi_weight", args.motion_roi_weight)
    maybe_override(config["train_params"], "motion_roi_topk", args.motion_roi_topk)
    maybe_override(config["train_params"], "motion_roi_dilate", args.motion_roi_dilate)
    maybe_override(config["train_params"], "edge_loss_weight", args.edge_loss_weight)
    maybe_override(config["train_params"], "occ_limb_keep_weight", args.occ_limb_keep_weight)
    maybe_override(config["train_params"], "occ_limb_min", args.occ_limb_min)
    maybe_override(config["train_params"], "occ_sparse_weight", args.occ_sparse_weight)
    if args.edge_use_motion_mask:
        config["train_params"]["edge_use_motion_mask"] = True

    milestones = parse_int_list(args.epoch_milestones)
    if milestones is not None:
        config["train_params"]["epoch_milestones"] = milestones

    os.makedirs(args.out_dir, exist_ok=True)
    cfg_out = os.path.join(args.out_dir, os.path.basename(args.config))
    if not os.path.exists(cfg_out):
        shutil.copy(args.config, cfg_out)

    config["snapshots"] = os.path.join(args.out_dir, "snapshots")
    config["imgshots"] = os.path.join(args.out_dir, "imgshots")
    os.makedirs(config["snapshots"], exist_ok=True)
    os.makedirs(config["imgshots"], exist_ok=True)

    log_file = os.path.join(args.out_dir, "train.log")
    sys.stdout = Logger(log_file, sys.stdout)

    print("=== Stage1 RegionMM Repro ===")
    print(f"repo_root: {REPO_ROOT}")
    print(f"frames_dir: {args.frames_dir}")
    print(f"config: {args.config}")
    print(f"out_dir: {args.out_dir}")
    print(f"checkpoint: {args.checkpoint if args.checkpoint else None}")
    print(f"cudnn_benchmark: {torch.backends.cudnn.benchmark}")
    print(f"cudnn_deterministic: {torch.backends.cudnn.deterministic}")

    tp = config["train_params"]
    print("effective train_params:")
    print(f"  batch_size={tp['batch_size']}, lr={tp['lr']}, max_epochs={tp['max_epochs']}, num_repeats={tp['num_repeats']}")
    print(f"  epoch_milestones={tp['epoch_milestones']}, dataloader_workers={tp['dataloader_workers']}")
    print(f"  print_freq={tp['print_freq']}, save_img_freq={tp['save_img_freq']}, update_ckpt_freq={tp['update_ckpt_freq']}")
    print("  extra_losses:")
    print(f"    motion_roi_weight={tp.get('motion_roi_weight', 0.0)}, motion_roi_topk={tp.get('motion_roi_topk', 0.2)}, motion_roi_dilate={tp.get('motion_roi_dilate', 3)}")
    print(f"    edge_loss_weight={tp.get('edge_loss_weight', 0.0)}, edge_use_motion_mask={tp.get('edge_use_motion_mask', True)}")
    print(f"    occ_limb_keep_weight={tp.get('occ_limb_keep_weight', 0.0)}, occ_limb_min={tp.get('occ_limb_min', 0.35)}, occ_sparse_weight={tp.get('occ_sparse_weight', 0.0)}")

    generator = Generator(num_regions=config["model_params"]["num_regions"],
                          num_channels=config["model_params"]["num_channels"],
                          revert_axis_swap=config["model_params"]["revert_axis_swap"],
                          **config["model_params"]["generator_params"])
    region_predictor = RegionPredictor(num_regions=config["model_params"]["num_regions"],
                                       num_channels=config["model_params"]["num_channels"],
                                       estimate_affine=config["model_params"]["estimate_affine"],
                                       **config["model_params"]["region_predictor_params"])
    bg_predictor = BGMotionPredictor(num_channels=config["model_params"]["num_channels"],
                                     **config["model_params"]["bg_predictor_params"])

    if torch.cuda.is_available():
        generator.to(0)
        region_predictor.to(0)
        bg_predictor.to(0)

    dataset = FramesDataset(**config["dataset_params"])
    config["num_example_per_epoch"] = config["train_params"]["num_repeats"] * len(dataset)
    config["num_step_per_epoch"] = math.ceil(config["num_example_per_epoch"] / float(config["train_params"]["batch_size"]))
    config["save_ckpt_freq"] = config["num_step_per_epoch"] * max(1, (config["train_params"]["max_epochs"] // 10))

    print(f"dataset_size(train videos): {len(dataset)}")
    print(f"num_step_per_epoch: {config['num_step_per_epoch']}")
    print(f"save_ckpt_freq: {config['save_ckpt_freq']}")

    ckpt = args.checkpoint if (args.checkpoint and os.path.isfile(args.checkpoint)) else None
    train(config, generator, region_predictor, bg_predictor, ckpt, args.out_dir, dataset, [0])


if __name__ == "__main__":
    main()
