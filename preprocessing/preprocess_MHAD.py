#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import imageio
import scipy.io


DEPTH_X_MIN = 78
DEPTH_X_MAX = 246
DEPTH_Y_MIN = 0
DEPTH_Y_MAX = 240


def import_depth_data(depth_dir: Path, action: int, subject: int, trial: int):
    filename = depth_dir / f"a{action}_s{subject}_t{trial}_depth.mat"
    if not filename.is_file():
        return None
    mat = scipy.io.loadmat(filename)
    return mat["d_depth"]


def import_rgb_frames(rgb_dir: Path, action: int, subject: int, trial: int):
    filename = rgb_dir / f"a{action}_s{subject}_t{trial}_color.avi"
    if not filename.is_file():
        return None
    frame_list = []
    cap = cv2.VideoCapture(str(filename))
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_list.append(frame[:, :, ::-1])
    return frame_list


def crop_bounds():
    rgb_h = 480
    rgb_w = 640
    y_min = max(0, DEPTH_Y_MIN * 2)
    y_max = min(rgb_h, DEPTH_Y_MAX * 2)
    x_min = max(0, DEPTH_X_MIN * 2)
    x_max = min(rgb_w, DEPTH_X_MAX * 2)
    return x_min, x_max, y_min, y_max


def save_crop_frames(dataset_root: Path, out_dir: Path):
    rgb_dir = dataset_root / "RGB"
    depth_dir = dataset_root / "Depth"
    out_dir.mkdir(parents=True, exist_ok=True)
    x_min, x_max, y_min, y_max = crop_bounds()

    saved = 0
    for action in range(1, 28):
        for subject in range(1, 9):
            for trial in range(1, 5):
                if import_depth_data(depth_dir, action, subject, trial) is None:
                    continue
                frames = import_rgb_frames(rgb_dir, action, subject, trial)
                if not frames:
                    continue
                sample_dir = out_dir / f"a{action}_s{subject}_t{trial}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                for idx, frame in enumerate(frames):
                    crop = frame[y_min:y_max, x_min:x_max, :]
                    imageio.imsave(sample_dir / f"a{action}_s{subject}_t{trial}_{idx:03d}.png", crop)
                saved += 1
                if saved % 25 == 0:
                    print(f"[progress] saved={saved}")
    print(f"[done] saved_sequences={saved} out_dir={out_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MHAD crop preprocessing")
    parser.add_argument("--dataset-root", default="data/mhad/raw")
    parser.add_argument("--out-dir", default="data/mhad/frames_lfdm_crop")
    parser.add_argument("--mode", choices=["frames"], default="frames")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset_root = Path(args.dataset_root)
    out_dir = Path(args.out_dir)
    save_crop_frames(dataset_root, out_dir)


if __name__ == "__main__":
    main()
