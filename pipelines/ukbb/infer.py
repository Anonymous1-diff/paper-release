#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipelines.runtime import load_yaml, print_header, repo_path
from paper_ukbb.datasets_ukbb import MRECGFromSingleCache
from paper_ukbb.models.stage2_flow_diffusion_model import FlowDiffusion


def load_split_pids(split_json: Path, split_key: str) -> list[str]:
    with open(split_json, "r", encoding="utf-8") as f:
        split = json.load(f)
    pids = []
    for fullpath in split[split_key]:
        name = Path(fullpath).name
        pids.append(name[len("MR_") :].split("_", 1)[0])
    return sorted(set(pids))


def save_4d_nii(path: Path, seq_dthw: torch.Tensor) -> None:
    arr = seq_dthw.detach().cpu().numpy().transpose(2, 3, 0, 1).astype(np.float32)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="UKBB stage2 inference")
    parser.add_argument("--config-file", default="run_configs/ukbb.yaml")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_yaml(args.config_file)
    infer = cfg["infer"]
    print_header("UKBB Inference")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    os.environ["UKBB_ECG_ENCODER"] = str(repo_path(infer["stmem_encoder_path"]))
    split_json = repo_path(infer["split_json"])
    test_pids = load_split_pids(split_json, infer.get("split", "test"))
    dataset = MRECGFromSingleCache(
        cache_dir=str(repo_path(infer["cache_root"])),
        z_mode="first_k",
        z_k=int(infer.get("z_k", 8)),
        split_pids=test_pids,
    )

    model = FlowDiffusion(
        is_train=True,
        img_size=int(infer.get("image_size", 128)),
        num_frames=int(infer.get("num_frames", 11)),
        null_cond_prob=0.0,
        sampling_timesteps=1000,
        only_use_flow=True,
        use_residual_flow=False,
        config_pth=str(repo_path(infer["config"])),
        pretrained_pth="",
        flow_ckpt_path=str(repo_path(infer["flow_ckpt_path"])),
    ).to(device)
    checkpoint = torch.load(repo_path(infer["stage2_checkpoint"]), map_location="cpu")
    model_ckpt = model.flowmatch.state_dict()
    for name in model_ckpt:
        model_ckpt[name].copy_(checkpoint["diffusion"][name])
    model.flowmatch.load_state_dict(model_ckpt)
    model.eval()

    out_dir = repo_path(infer["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(min(args.num_samples, len(dataset))):
        mr_video, ecg_signal, sample_name = dataset[idx]
        gt_seq, teacher_seq, student_seq = model.infer_one(
            mr_video.unsqueeze(0).to(device),
            ecg_signal.unsqueeze(0).to(device),
        )
        case_dir = out_dir / Path(sample_name).stem
        case_dir.mkdir(parents=True, exist_ok=True)
        save_4d_nii(case_dir / "gt.nii.gz", gt_seq[0])
        save_4d_nii(case_dir / "teacher_pred.nii.gz", teacher_seq[0])
        save_4d_nii(case_dir / "student_pred.nii.gz", student_seq[0])
        print(f"[saved] {case_dir}")


if __name__ == "__main__":
    main()
