# Minimal dataset for MEAD stage1 training using the release stage1 core.
# It expects the extracted frame-folders layout:
#   root_dir/train/<clip_id>/*.jpg
#   root_dir/test/<clip_id>/*.jpg
# and returns the same keys as mug_dataset.FramesDataset so that the original
# stage1_core/train.py can save visualizations without changes.

import math
import os
from functools import partial

import imageio
import numpy as np
from torch.utils.data import Dataset

import cv2

from augmentation import AllAugmentationTransform


def _env(default, *names):
    for name in names:
        value = os.environ.get(name)
        if value is not None:
            return value
    return default


def _resize_pad_square(im, desired_size=128, interpolation=cv2.INTER_AREA):
    old_size = im.shape[:2]
    ratio = float(desired_size) / max(old_size)
    new_size = tuple(int(x * ratio) for x in old_size)

    im = cv2.resize(im, (new_size[1], new_size[0]), interpolation=interpolation)
    delta_w = desired_size - new_size[1]
    delta_h = desired_size - new_size[0]
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    color = [0, 0, 0]
    new_im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return new_im


def _resize_stretch_square(im, desired_size=128, interpolation=cv2.INTER_AREA):
    return cv2.resize(im, (desired_size, desired_size), interpolation=interpolation)


def _resize_center_crop_square(im, desired_size=128, interpolation=cv2.INTER_AREA):
    h, w = im.shape[:2]
    side = min(h, w)
    top = max(0, (h - side) // 2)
    left = max(0, (w - side) // 2)
    cropped = im[top : top + side, left : left + side]
    return cv2.resize(cropped, (desired_size, desired_size), interpolation=interpolation)


class FramesDataset(Dataset):
    def __init__(self, root_dir, split="train", frame_shape=128, augmentation_params=None):
        self.root_dir = root_dir
        self.split = split
        self.frame_shape = frame_shape

        split_dir = os.path.join(root_dir, split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Missing split dir: {split_dir}")

        self.video_dirs = [os.path.join(split_dir, d) for d in os.listdir(split_dir)]
        self.video_dirs = [d for d in self.video_dirs if os.path.isdir(d)]
        self.video_dirs.sort()
        self.pair_mode = _env("random", "STAGE1_PAIR_MODE", "MEAD_STAGE1_PAIR_MODE").strip().lower()
        self.min_gap = max(0, int(_env("0", "STAGE1_MIN_GAP", "MEAD_STAGE1_MIN_GAP")))
        self.max_gap = max(0, int(_env("0", "STAGE1_MAX_GAP", "MEAD_STAGE1_MAX_GAP")))
        # Allow source_window=1 so a probe can truly mimic "first-frame anchor"
        # behavior instead of silently widening the source pool to 2+ frames.
        self.source_window = max(1, int(_env("12", "STAGE1_SOURCE_WINDOW", "MEAD_STAGE1_SOURCE_WINDOW")))
        self.driving_topk = min(1.0, max(0.05, float(_env("0.35", "STAGE1_DRIVING_TOPK", "MEAD_STAGE1_DRIVING_TOPK"))))
        self.resize_mode = _env("pad", "STAGE1_RESIZE_MODE", "MEAD_STAGE1_RESIZE_MODE").strip().lower()
        self.score_mode = _env("global", "STAGE1_SCORE_MODE", "MEAD_STAGE1_SCORE_MODE").strip().lower()
        self.global_weight = float(_env("1.0", "STAGE1_GLOBAL_WEIGHT", "MEAD_STAGE1_GLOBAL_WEIGHT"))
        self.mouth_weight = float(_env("1.8", "STAGE1_MOUTH_WEIGHT", "MEAD_STAGE1_MOUTH_WEIGHT"))
        self.eye_weight = float(_env("1.2", "STAGE1_EYE_WEIGHT", "MEAD_STAGE1_EYE_WEIGHT"))
        self._clip_score_cache = {}

        if augmentation_params is None:
            augmentation_params = {
                "flip_param": {"horizontal_flip": True, "time_flip": True},
                "jitter_param": {"brightness": 0.1, "contrast": 0.1, "saturation": 0.1, "hue": 0.1},
            }
        self.transform = AllAugmentationTransform(**augmentation_params)

    def __len__(self):
        return len(self.video_dirs)

    def _sample_gap_pair(self, num_frames):
        if num_frames < 2:
            raise RuntimeError(f"Too few frames: {num_frames}")
        for _ in range(24):
            a, b = np.random.choice(num_frames, replace=False, size=2)
            a, b = int(min(a, b)), int(max(a, b))
            gap = b - a
            if gap < max(1, self.min_gap):
                continue
            if self.max_gap > 0 and gap > self.max_gap:
                continue
            return np.array([a, b], dtype=np.int64)
        a = np.random.randint(0, max(1, num_frames - max(1, self.min_gap)))
        b = min(num_frames - 1, a + max(1, self.min_gap))
        return np.array([a, b], dtype=np.int64)

    @staticmethod
    def _roi_mean(delta, y0, y1, x0, x1):
        h, w = delta.shape
        ys = max(0, min(h - 1, int(round(y0 * h))))
        ye = max(ys + 1, min(h, int(round(y1 * h))))
        xs = max(0, min(w - 1, int(round(x0 * w))))
        xe = max(xs + 1, min(w, int(round(x1 * w))))
        return float(delta[ys:ye, xs:xe].mean())

    def _compose_score(self, global_score, mouth_score, eye_score):
        mode = self.score_mode
        if mode == "global":
            return global_score
        if mode == "mouth":
            return self.global_weight * global_score + self.mouth_weight * mouth_score
        if mode == "eye":
            return self.global_weight * global_score + self.eye_weight * eye_score
        if mode in {"mouth_eye", "face_expr", "expression"}:
            return (
                self.global_weight * global_score
                + self.mouth_weight * mouth_score
                + self.eye_weight * eye_score
            )
        return global_score

    def _get_clip_delta_scores(self, path, frames):
        cache_key = (
            path,
            len(frames),
            self.score_mode,
            self.global_weight,
            self.mouth_weight,
            self.eye_weight,
        )
        cached = self._clip_score_cache.get(cache_key)
        if cached is not None:
            return cached

        ref = imageio.imread(os.path.join(path, frames[0]))[:, :, :3]
        ref = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)
        ref = cv2.resize(ref, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)

        scores = []
        for name in frames:
            arr = imageio.imread(os.path.join(path, name))[:, :, :3]
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            arr = cv2.resize(arr, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
            delta = np.abs(arr - ref)
            global_score = float(delta.mean())
            eye_score = self._roi_mean(delta, 0.16, 0.50, 0.18, 0.82)
            mouth_score = self._roi_mean(delta, 0.56, 0.90, 0.22, 0.78)
            scores.append(self._compose_score(global_score, mouth_score, eye_score))

        self._clip_score_cache[cache_key] = scores
        return scores

    def _sample_anchor_peak_pair(self, path, frames):
        num_frames = len(frames)
        if num_frames < 2:
            raise RuntimeError(f"Too few frames in {path}")
        deltas = self._get_clip_delta_scores(path, frames)
        source_span = min(num_frames - 1, self.source_window)
        source_pool = list(range(source_span))
        if not source_pool:
            return self._sample_gap_pair(num_frames)
        source_pool = sorted(source_pool, key=lambda i: deltas[i])[: max(2, min(4, len(source_pool)))]
        src = int(source_pool[np.random.randint(len(source_pool))])
        candidates = [i for i in range(num_frames) if i - src >= max(1, self.min_gap)]
        if self.max_gap > 0:
            candidates = [i for i in candidates if i - src <= self.max_gap]
        if not candidates:
            return self._sample_gap_pair(num_frames)
        candidates = sorted(candidates, key=lambda i: deltas[i], reverse=True)
        keep = max(1, int(math.ceil(len(candidates) * self.driving_topk)))
        dst = int(candidates[np.random.randint(keep)])
        return np.array([src, dst], dtype=np.int64)

    def _sample_pair(self, path, frames):
        num_frames = len(frames)
        if self.pair_mode == "random":
            return np.sort(np.random.choice(num_frames, replace=False, size=2))
        if self.pair_mode == "gap":
            return self._sample_gap_pair(num_frames)
        if self.pair_mode == "anchor_peak":
            return self._sample_anchor_peak_pair(path, frames)
        if self.pair_mode == "uniform":
            return np.linspace(0, num_frames - 1, 2, dtype=np.int64)
        raise ValueError(f"Unknown pair mode={self.pair_mode}")

    def __getitem__(self, idx):
        path = self.video_dirs[idx]
        video_name = os.path.basename(path)

        frames = os.listdir(path)
        frames = [x for x in frames if x.lower().endswith(".jpg") or x.lower().endswith(".png")]
        frames.sort()
        num_frames = len(frames)
        if num_frames < 2:
            raise RuntimeError(f"Too few frames in {path}")

        frame_idx = self._sample_pair(path, frames)
        if self.resize_mode == "stretch":
            resize_base = _resize_stretch_square
        elif self.resize_mode in {"crop", "center_crop"}:
            resize_base = _resize_center_crop_square
        else:
            resize_base = _resize_pad_square
        resize_fn = partial(resize_base, desired_size=self.frame_shape, interpolation=cv2.INTER_AREA)

        frame_names = [frames[i] for i in frame_idx]
        video_array = [resize_fn(imageio.imread(os.path.join(path, x))[:, :, :3]) for x in frame_names]
        video_array = self.transform(video_array)

        out = {}
        source = np.array(video_array[0], dtype="float32")
        driving = np.array(video_array[1], dtype="float32")
        out["driving"] = driving.transpose((2, 0, 1))
        out["source"] = source.transpose((2, 0, 1))
        out["name"] = video_name
        out["frame"] = frame_names
        out["id"] = idx
        return out
