import os
import json
import hashlib
import argparse
from pathlib import Path
from typing import List, Set

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F


# ============================================================
# 和 ECGDataset_from_4DMR 保持一致的一些超参数
# ============================================================

IMAGE_SIZE  = 128    # image_size
CHANNELS_Z  = 11     # channels (Z)
NUM_FRAMES  = 11     # num_frames
CACHE_VER   = "mr_v3_normpct1_99_timeinterp_lin_spatial_bilinear"


# ============================================================
# 基础工具
# ============================================================

def list_groups(root: Path) -> Set[str]:
    return {p.name for p in root.iterdir() if p.is_dir()}


def build_pairs(mr_root: Path, ecg_root: Path, strict_prefix_check: bool = True):
    """
    完全复刻 ECGDataset_from_4DMR._build_pairs 的配对逻辑：
    返回列表 [(mr_path, ecg_path, group, pid), ...]
    """
    groups = sorted(list_groups(mr_root) & list_groups(ecg_root))
    if not groups:
        raise RuntimeError(f"No common groups under {mr_root} and {ecg_root}")

    pairs = []

    for g in groups:
        mr_dir = mr_root / g
        ecg_dir = ecg_root / g
        if (not mr_dir.exists()) or (not ecg_dir.exists()):
            continue

        mr_files = sorted([p for p in mr_dir.glob("*.nii*")])
        ecg_files = sorted([p for p in ecg_dir.glob("*.npy")])

        if len(mr_files) == 0 or len(ecg_files) == 0:
            continue

        n_pairs = min(len(mr_files), len(ecg_files))
        for i in range(n_pairs):
            mr_p = mr_files[i]
            ecg_p = ecg_files[i]
            pid_mr  = mr_p.name.split("_")[0]
            pid_ecg = ecg_p.stem.split("_")[0]
            if pid_mr != pid_ecg:
                msg = f"[WARN] group {g} index {i}: prefix mismatch MR={pid_mr} vs ECG={pid_ecg}"
                if strict_prefix_check:
                    raise RuntimeError(msg)
                else:
                    print(msg + " -> skipping")
                    continue
            pairs.append((mr_p, ecg_p, g, pid_mr))

    print(f"[INFO] total pairs: {len(pairs)}")
    return pairs


def mr_cache_key(nii_path: Path, cache_dir: Path) -> Path:
    """
    仿照 ECGDataset_from_4DMR._mr_cache_key:
    MR_{stem}_{md5}.pt  （保证和 Dataset 的缓存命名完全兼容）
    """
    cfg = dict(
        ver=CACHE_VER,
        imgsize=IMAGE_SIZE,
        Z=CHANNELS_Z,
        T=NUM_FRAMES,
        slice=None,
    )
    try:
        mtime = os.path.getmtime(nii_path)
    except Exception:
        mtime = 0.0

    payload = json.dumps(cfg, sort_keys=True) + f"|{str(nii_path)}|{mtime}"
    h = hashlib.md5(payload.encode("utf-8")).hexdigest()

    stem = nii_path.name.replace(".nii.gz", "").replace(".nii", "")
    fname = f"MR_{stem}_{h}.pt"
    return cache_dir / fname


# ============================================================
# 完全复刻 _load_mr_as_tensor（只加“记录变换信息”的逻辑）
# ============================================================

def load_mr_and_record_transform(nii_path: Path):
    """
    输入：原始 4D CMR NIfTI 路径
    输出：
      mr_tensor: (Z', T', H', W') = (CHANNELS_Z, NUM_FRAMES, IMAGE_SIZE, IMAGE_SIZE)
      transform_info: dict，记录从原始 -> 预处理的几何映射参数，用于以后反变换
    """
    img = nib.load(str(nii_path))
    arr = img.get_fdata(dtype=np.float32)  # (X,Y,Z,T) 或 (X,Y,T)

    orig_shape = arr.shape
    orig_affine = img.affine

    # 确保有 T 维
    if arr.ndim == 3:
        X, Y, tframes = arr.shape
        arr = arr.reshape(X, Y, 1, tframes)  # -> (X,Y,1,T)
    else:
        X, Y, Zorig, tframes = arr.shape

    if arr.ndim != 4:
        raise RuntimeError(f"{nii_path} has unexpected ndim={arr.ndim}, shape={arr.shape}")

    X, Y, Zorig, Told = arr.shape

    # ------- intensity 归一化（几何不关心，但这里保持一致） -------
    p1, p99 = np.percentile(arr, 1), np.percentile(arr, 99)
    arr = np.clip(arr, p1, p99)
    arr = (arr - p1) / (p99 - p1 + 1e-8)

    # 变成 (Z, T, X, Y)
    arr = np.transpose(arr, (2, 3, 0, 1))          # (Z, T, X, Y)
    Z, Told, H0, W0 = arr.shape

    # ------- Z 维处理：截断 / 填零 -------
    target_Z = int(CHANNELS_Z)
    if Z >= target_Z:
        # 这里就是“保留原始前 target_Z 个 slice”
        kept_indices = list(range(target_Z))
        arr = arr[:target_Z]
        z_mode = "truncate_front"
    else:
        kept_indices = list(range(Z))  # 原始有多少就多少
        pad = np.zeros((target_Z - Z, Told, H0, W0), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
        z_mode = "pad_zero_tail"
    Z = target_Z

    ten = torch.from_numpy(arr).float()             # (Z, T, H0, W0)

    # ------- 时间重采样到 NUM_FRAMES -------
    new_T = int(NUM_FRAMES)
    if new_T != Told:
        ten = ten.unsqueeze(1)                      # (Z, 1, T, H0, W0)
        ten = F.interpolate(
            ten, size=(new_T, H0, W0),
            mode="trilinear", align_corners=False
        )
        ten = ten.squeeze(1)                        # (Z, new_T, H0, W0)
    else:
        new_T = Told

    # ------- 空间 resize 到 (IMAGE_SIZE, IMAGE_SIZE) -------
    H1, W1 = IMAGE_SIZE, IMAGE_SIZE
    ten = ten.reshape(Z * new_T, 1, H0, W0)         # (Z*T, 1, H0, W0)
    ten = F.interpolate(
        ten, size=(H1, W1),
        mode="bilinear", align_corners=False
    )
    ten = ten.reshape(Z, new_T, H1, W1)             # (Z, T, H, W)

    mr_tensor = ten  # (Z', T', H', W')

    # ------- 记录几何变换信息（用来以后反变换 segmentation） -------

    # 注意：这里我们只关心“坐标映射”，不在意 intensity 的 p1/p99
    transform_info = {
        "orig_shape":      list(orig_shape),      # 原始 NIfTI shape（可能是 3D 或 4D）
        "orig_affine":     orig_affine.tolist(),  # 以后如果要回 NIfTI 空间，可以用
        "orig_XY_shape":   [int(X), int(Y)],
        "orig_Z":          int(Zorig),
        "orig_T":          int(Told),

        "pre_shape":       [int(Z), int(new_T), int(H1), int(W1)],
        "pre_Z":           int(Z),
        "pre_T":           int(new_T),
        "pre_XY_shape":    [int(H1), int(W1)],

        # Z 轴截断/补零信息
        "z_mode":          z_mode,                # "truncate_front" 或 "pad_zero_tail"
        "z_kept_indices":  kept_indices,          # 对应原始 Z 的 index（如果有用）

        # 空间缩放信息（大致 scale，严格映射可再用 F.interpolate 逆向）
        "scale_h":         float(H1 / H0),
        "scale_w":         float(W1 / W0),
    }

    return mr_tensor, transform_info


# ============================================================
# 主函数：批量生成 MR 缓存 + 变换 JSON
# ============================================================

def build_mr_cache_with_transform(
    mr_root: str,
    ecg_root: str,
    cache_dir: str = "data/ukbb/cache_transform",
):
    mr_root = Path(mr_root)
    ecg_root = Path(ecg_root)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(mr_root, ecg_root, strict_prefix_check=True)

    print(f"[INFO] cache dir: {cache_dir}")
    n_done = 0

    for (mr_path, ecg_path, group, pid) in pairs:
        cache_path = mr_cache_key(mr_path, cache_dir)
        tfm_path   = cache_path.with_suffix(".json")  # 同名 json

        if cache_path.exists() and tfm_path.exists():
            # 已经处理过，跳过
            continue

        print(f"[{n_done:05d}] MR: {mr_path.name}  ->  {cache_path.name}")

        # 1) 做和 Dataset 中 _load_mr_as_tensor 一样的预处理
        mr_tensor, tfm_info = load_mr_and_record_transform(mr_path)

        # 2) 保存 .pt 缓存（和 Dataset 完全兼容）
        tmp_pt = cache_path.with_suffix(".tmp_pt")
        torch.save(mr_tensor, tmp_pt)
        os.replace(tmp_pt, cache_path)

        # 3) 保存几何变换 JSON
        tfm_info.update({
            "mr_path": str(mr_path),
            "ecg_path": str(ecg_path),
            "pid": pid,
            "group": group,
            "cache_version": CACHE_VER,
        })
        tmp_json = tfm_path.with_suffix(".tmp_json")
        with open(tmp_json, "w") as f:
            json.dump(tfm_info, f, indent=2)
        os.replace(tmp_json, tfm_path)

        n_done += 1

    print(f"\n[DONE] total processed MR volumes: {n_done}")
    print(f"[INFO] All caches + transform JSON are in: {cache_dir}")


# ============================================================
# 直接跑脚本
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build UKBB MR cache with transform metadata")
    parser.add_argument("--mr-root", default="data/ukbb/matched/MR")
    parser.add_argument("--ecg-root", default="data/ukbb/matched/ECG")
    parser.add_argument("--cache-dir", default="data/ukbb/cache_transform")
    cli_args = parser.parse_args()
    build_mr_cache_with_transform(
        mr_root=cli_args.mr_root,
        ecg_root=cli_args.ecg_root,
        cache_dir=cli_args.cache_dir,
    )
