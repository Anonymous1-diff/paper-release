#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal as sps


IMAGE_SIZE = 128
CHANNELS = 11
NUM_FRAMES = 11
ECG_TARGET_LEN = 2250


def z_normalize_arr(x, axis=-1, eps=1e-8):
    mu = x.mean(axis=axis, keepdims=True)
    sd = x.std(axis=axis, keepdims=True)
    return (x - mu) / (sd + eps)


def preprocess_seg_mask_for_cache(nii_path: Path, image_size=IMAGE_SIZE, channels=CHANNELS, num_frames=NUM_FRAMES):
    img = nib.load(str(nii_path))
    arr = img.get_fdata()
    if arr.ndim == 3:
        x, y, zorig = arr.shape
        arr = arr.reshape(x, y, zorig, 1)
    elif arr.ndim != 4:
        raise RuntimeError(f"Unexpected SEG shape: {nii_path} -> {arr.shape}")

    arr = np.transpose(arr, (2, 3, 0, 1))
    z, told, h0, w0 = arr.shape
    if z >= channels:
        arr = arr[:channels]
    else:
        pad = np.zeros((channels - z, told, h0, w0), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
    ten = torch.from_numpy(arr).float()
    if told != num_frames:
        ten = ten.unsqueeze(1)
        ten = F.interpolate(ten, size=(num_frames, h0, w0), mode="nearest")
        ten = ten.squeeze(1)
    ten = ten.reshape(channels * num_frames, 1, h0, w0)
    ten = F.interpolate(ten, size=(image_size, image_size), mode="nearest")
    return ten.reshape(channels, num_frames, image_size, image_size)


def preprocess_ecg_like_old(npy_path: Path, target_len=ECG_TARGET_LEN):
    arr = np.load(str(npy_path)).astype(np.float32)
    if arr.ndim == 2 and arr.shape[0] != 12 and arr.shape[1] == 12:
        arr = arr.T
    if arr.ndim != 2 or arr.shape[0] != 12:
        raise RuntimeError(f"Unexpected ECG shape: {npy_path} -> {arr.shape}")
    arr = z_normalize_arr(arr, axis=1)
    if arr.shape[1] != target_len:
        arr = sps.resample(arr, target_len, axis=1).astype(np.float32)
    return torch.from_numpy(arr).float()


def build_seg_cache(match_root: Path, cache_dir: Path):
    seg_dir = match_root / "seg"
    ecg_dir = match_root / "ecg"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ecg_by_pid = defaultdict(list)
    for fname in os.listdir(ecg_dir):
        if fname.endswith(".npy"):
            pid = fname.split("_", 1)[0]
            if pid.isdigit():
                ecg_by_pid[pid].append(ecg_dir / fname)

    seg_by_pid = {}
    for fname in os.listdir(seg_dir):
        if fname.endswith(".nii.gz"):
            pid = fname.split("_", 1)[0]
            if pid.isdigit():
                seg_by_pid[pid] = seg_dir / fname

    common_pids = sorted(set(ecg_by_pid.keys()) & set(seg_by_pid.keys()))
    for pid in common_pids:
        ecg_path = sorted(ecg_by_pid[pid])[0]
        seg_path = seg_by_pid[pid]
        seg_tensor = preprocess_seg_mask_for_cache(seg_path)
        torch.save(seg_tensor, cache_dir / f"MR_{pid}_{seg_path.stem.replace('.nii', '')}.pt")
        ecg_tensor = preprocess_ecg_like_old(ecg_path)
        torch.save(ecg_tensor, cache_dir / f"ECG_{pid}_{ecg_path.stem}.pt")
        print(f"[saved] pid={pid}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build UKBB matched segmentation cache")
    parser.add_argument("--match-root", default="data/ukbb/matched_seg")
    parser.add_argument("--cache-dir", default="data/ukbb/matched_seg_cache")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    build_seg_cache(Path(args.match_root), Path(args.cache_dir))


if __name__ == "__main__":
    main()
