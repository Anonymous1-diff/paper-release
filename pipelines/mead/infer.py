#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import imageio
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipelines.runtime import load_yaml, print_header, repo_path
from paper_mead.code.stage2_original_diffusion_mead.mead_stage2_dataset_original import MEADStage2Original
from paper_mhad.flow_matching_dtw_model import FlowMatchingDTW


def sample_img(rec_img_batch: torch.Tensor, idx: int = 0) -> np.ndarray:
    rec_img = rec_img_batch[idx].permute(1, 2, 0).detach().cpu().numpy().copy()
    rec_img = np.clip(rec_img, 0.0, 1.0)
    rec_img = (rec_img * 255.0).astype(np.uint8)
    return rec_img


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MEAD stage2 inference")
    parser.add_argument("--config-file", default="run_configs/mead.yaml")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_yaml(args.config_file)
    infer = cfg["infer"]
    print_header("MEAD Inference")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dataset = MEADStage2Original(
        data_dir=str(repo_path(infer["frames_dir"])),
        num_frames=int(infer.get("n_frames", 40)),
        image_size=int(infer.get("image_size", 128)),
        mean=(0.0, 0.0, 0.0),
        color_jitter=False,
        split_train_test=False,
        sampling=infer.get("sampling", "uniform"),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    model = FlowMatchingDTW(
        is_train=False,
        img_size=int(infer.get("image_size", 128)) // 4,
        num_frames=int(infer.get("n_frames", 40)),
        config_pth=str(repo_path(infer["config"])),
        pretrained_pth=str(repo_path(infer["ae_checkpoint"])),
        only_use_flow=True,
        device=device,
    ).to(device)
    checkpoint = torch.load(repo_path(infer["stage2_checkpoint"]), map_location="cpu")
    model.flowmatch.load_state_dict(checkpoint["flowmatch"])
    if "aux_state" in checkpoint:
        model.load_aux_state_dict(checkpoint["aux_state"])
    model.eval()

    out_dir = repo_path(infer["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (real_vids, ref_texts, real_names) in enumerate(loader):
        if idx >= args.num_samples:
            break
        ref_imgs = real_vids[:, :, 0, :, :].clone().detach().to(device)
        real_vids = real_vids.to(device)
        model.set_sample_input(sample_img=ref_imgs, sample_text=list(ref_texts))
        model.sample_one_video(cond_scale=float(infer.get("cond_scale", 1.0)), steps=int(infer.get("sample_ode_steps", 20)))

        frames = []
        for t in range(real_vids.size(2)):
            msz = ref_imgs.shape[-1]
            canvas = Image.new("RGB", (msz * 3, msz))
            canvas.paste(Image.fromarray(sample_img(ref_imgs), "RGB"), (0, 0))
            canvas.paste(Image.fromarray(sample_img(real_vids[:, :, t, :, :]), "RGB"), (msz, 0))
            canvas.paste(Image.fromarray(sample_img(model.sample_out_vid[:, :, t, :, :]), "RGB"), (msz * 2, 0))
            frames.append(np.array(canvas))

        run_name = Path(real_names[0]).stem
        gif_path = out_dir / f"{run_name}_gt_pred.gif"
        imageio.mimsave(gif_path, frames, fps=int(infer.get("fps", 8)))
        print(f"[saved] {gif_path}")


if __name__ == "__main__":
    main()
