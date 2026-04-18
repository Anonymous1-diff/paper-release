import os
import random
import re

import cv2
import imageio
import numpy as np
import torch.utils.data as data
import torchvision.transforms.functional as TF
from PIL import Image


_EMO_MAP = {
    "angry": "anger",
    "anger": "anger",
    "disgusted": "disgust",
    "disgust": "disgust",
    "fear": "fear",
    "fearful": "fear",
    "happy": "happiness",
    "happiness": "happiness",
    "neutral": "neutral",
    "sad": "sadness",
    "sadness": "sadness",
    "surprised": "surprise",
    "surprise": "surprise",
}


def _extract_emotion(video_name: str) -> str:
    m = re.search(r"_front_([^_]+)_level_", video_name)
    if m:
        return m.group(1).lower()
    m = re.search(r"_([^_]+)_level_", video_name)
    if m:
        return m.group(1).lower()
    return ""


def _resize_pad_square(im, desired_size=128, interpolation=cv2.INTER_AREA):
    old_size = im.shape[:2]
    ratio = float(desired_size) / max(old_size)
    new_size = tuple(int(x * ratio) for x in old_size)

    im = cv2.resize(im, (new_size[1], new_size[0]), interpolation=interpolation)
    delta_w = desired_size - new_size[1]
    delta_h = desired_size - new_size[0]
    top, bottom = delta_h // 2, delta_h - (delta_h // 2)
    left, right = delta_w // 2, delta_w - (delta_w // 2)

    return cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])


class MEADStage2Original(data.Dataset):
    """MEAD loader aligned to original MUG stage2 assumptions.

    - Uses the same text label space as original MUG (`anger/disgust/...`).
    - Drops clips with unmapped emotions (e.g., contempt).
    - Uses the same resize policy as original MUG pipeline: keep aspect ratio + black padding to square.
    """

    def __init__(
        self,
        data_dir,
        num_frames=40,
        image_size=128,
        transform=None,
        mean=(0, 0, 0),
        color_jitter=True,
        split_train_test=True,
        sampling="random",
    ):
        super().__init__()
        self.mean = mean
        self.is_jitter = color_jitter
        self.sampling = sampling
        self.num_frames = int(num_frames)
        self.image_size = int(image_size)

        names = sorted(os.listdir(data_dir))
        self.video_path_list = []
        self.video_text_list = []
        for n in names:
            p = os.path.join(data_dir, n)
            if not os.path.isdir(p):
                continue
            emo_raw = _extract_emotion(n)
            emo_text = _EMO_MAP.get(emo_raw, None)
            if emo_text is None:
                continue
            self.video_path_list.append(p)
            self.video_text_list.append(emo_text)

        if len(self.video_path_list) == 0:
            raise RuntimeError(f"No valid MEAD clip folders found in {data_dir}")

    def __len__(self):
        return len(self.video_path_list)

    def __getitem__(self, index):
        video_path = self.video_path_list[index]
        text_label = self.video_text_list[index]
        video_name = os.path.basename(video_path)

        frame_name_list = sorted(
            [f for f in os.listdir(video_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        )
        frame_path_list = [os.path.join(video_path, f) for f in frame_name_list]
        total_num_frames = len(frame_path_list)
        if total_num_frames < 1:
            raise RuntimeError(f"No frames in {video_path}")

        if total_num_frames >= self.num_frames:
            if self.sampling == "uniform":
                sample_idx_list = np.linspace(0, total_num_frames - 1, self.num_frames, dtype=int)
            elif self.sampling == "very_random":
                sample_idx_list = np.sort(np.random.choice(total_num_frames, self.num_frames, replace=True))
                sample_idx_list[0] = 0
            else:
                # "random": keep behavior close to original MUG random-uniform jitter sampling
                uniform_idx_list = np.linspace(0, total_num_frames - 1, self.num_frames, dtype=int)
                step_list = uniform_idx_list[1:] - uniform_idx_list[:-1]
                sample_idx_list = uniform_idx_list.copy()
                for ii in range(1, self.num_frames - 1):
                    low = 1 - step_list[ii - 1]
                    high = +step_list[ii]
                    sample_idx_list[ii] = sample_idx_list[ii] + np.random.randint(low=low, high=high)
                sample_idx_list = np.sort(sample_idx_list)
        else:
            sample_idx_list = np.pad(list(range(total_num_frames)), (0, self.num_frames - total_num_frames), "edge")

        sample_frame_path_list = [frame_path_list[x] for x in sample_idx_list]
        sample_frame_list = [imageio.imread(x) for x in sample_frame_path_list]
        sample_frame_list = [Image.fromarray(x[:, :, :3]) for x in sample_frame_list]

        if self.is_jitter:
            bright = 64.0 / 255.0
            contrast = 0.25
            sat = 0.25
            hue = 0.04
            bright_f = random.uniform(max(0, 1 - bright), 1 + bright)
            contrast_f = random.uniform(max(0, 1 - contrast), 1 + contrast)
            sat_f = random.uniform(max(0, 1 - sat), 1 + sat)
            hue_f = random.uniform(-hue, hue)
            sample_frame_list = [TF.adjust_brightness(x, bright_f) for x in sample_frame_list]
            sample_frame_list = [TF.adjust_contrast(x, contrast_f) for x in sample_frame_list]
            sample_frame_list = [TF.adjust_saturation(x, sat_f) for x in sample_frame_list]
            sample_frame_list = [TF.adjust_hue(x, hue_f) for x in sample_frame_list]

        sample_frame_list = [np.asarray(x, np.float32) for x in sample_frame_list]
        # IMPORTANT: original MUG uses misc.resize -> keep aspect ratio + black padding.
        sample_frame_list = [_resize_pad_square(x, desired_size=self.image_size, interpolation=cv2.INTER_AREA)
                             for x in sample_frame_list]
        sample_frame_list = [x - self.mean for x in sample_frame_list]
        sample_frame_list = [np.transpose(x, (2, 0, 1)) for x in sample_frame_list]
        sample_frame_list_npy = np.stack(sample_frame_list, axis=1)
        sample_frame_list_npy = np.array(sample_frame_list_npy / 255.0, dtype=np.float32)

        return sample_frame_list_npy, text_label, video_name
