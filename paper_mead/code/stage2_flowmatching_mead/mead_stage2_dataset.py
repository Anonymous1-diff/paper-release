import io
import os
import random
import re
import subprocess
import tarfile

import cv2
import imageio
import numpy as np
import torch.utils.data as data
import torchvision.transforms.functional as F
from PIL import Image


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


def _emotion_from_clip_name(video_name):
    m = re.search(r"_front_([^_]+)_level_", video_name)
    if m:
        return m.group(1)
    m = re.search(r"_([^_]+)_level_", video_name)
    if m:
        return m.group(1)
    return video_name


def _parse_clip_meta(video_name):
    m = re.match(r"^(M\d+)_video_front_([^_]+)_level_(\d+)_(\d+)$", video_name)
    if m:
        return {
            "subject": m.group(1),
            "emotion": m.group(2),
            "level": int(m.group(3)),
            "clip_id": m.group(4),
        }
    m = re.match(r"^(M\d+)_front_([^_]+)_level_(\d+)_(\d+)$", video_name)
    if m:
        return {
            "subject": m.group(1),
            "emotion": m.group(2),
            "level": int(m.group(3)),
            "clip_id": m.group(4),
        }
    m = re.match(r"^(M\d+)_([^_]+)_level_(\d+)_(\d+)$", video_name)
    if m:
        return {
            "subject": m.group(1),
            "emotion": m.group(2),
            "level": int(m.group(3)),
            "clip_id": m.group(4),
        }
    raise RuntimeError(f"Unexpected MEAD clip name: {video_name}")


def _repo_root_from_file():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def _default_audio_root():
    return os.path.join(_repo_root_from_file(), "paper_mead", "dataset", "part0_gdrive")


def _default_audio_cache_dir():
    return os.path.join(_repo_root_from_file(), "paper_mead", "dataset", "audio_cache_eataudio_v1")


def _ensure_parent(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _extract_audio_member(meta, audio_root, audio_cache_dir):
    tar_path = os.path.join(audio_root, meta["subject"], "audio.tar")
    if not os.path.isfile(tar_path):
        raise FileNotFoundError(f"audio tar not found: {tar_path}")
    rel = os.path.join("audio", meta["emotion"], f"level_{meta['level']}", f"{meta['clip_id']}.m4a")
    cache_path = os.path.join(
        audio_cache_dir,
        "m4a",
        meta["subject"],
        meta["emotion"],
        f"level_{meta['level']}",
        f"{meta['clip_id']}.m4a",
    )
    if os.path.isfile(cache_path):
        return cache_path
    _ensure_parent(cache_path)
    with tarfile.open(tar_path, "r") as tf:
        try:
            member = tf.getmember(rel)
        except KeyError as exc:
            raise FileNotFoundError(f"audio member not found: {tar_path}:{rel}") from exc
        with tf.extractfile(member) as fobj:
            data = fobj.read()
    with open(cache_path, "wb") as fout:
        fout.write(data)
    return cache_path


def _decode_audio_float32(audio_path, sample_rate):
    ffmpeg_bin = os.environ.get("MEAD_FFMPEG_BIN", "/usr/bin/ffmpeg")
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        audio_path,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    pcm = subprocess.check_output(cmd)
    audio = np.frombuffer(pcm, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"Decoded empty audio: {audio_path}")
    return audio


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10 ** (mel / 2595.0) - 1.0)


def _build_mel_filterbank(sample_rate, n_fft, n_mels):
    fmin = 0.0
    fmax = sample_rate * 0.5
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2, dtype=np.float32)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(np.int32)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left = bins[i]
        center = bins[i + 1]
        right = bins[i + 2]
        if right <= left:
            continue
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for j in range(left, min(center, fb.shape[1])):
            fb[i, j] = (j - left) / float(center - left)
        for j in range(center, min(right, fb.shape[1])):
            fb[i, j] = (right - j) / float(right - center)
    return fb


def _simple_audio_features(audio, sample_rate, feature_dim):
    n_mels = max(4, feature_dim // 2)
    win = int(sample_rate * 0.025)
    hop = int(sample_rate * 0.010)
    n_fft = 1
    while n_fft < win:
        n_fft *= 2
    if audio.size < win:
        audio = np.pad(audio, (0, win - audio.size), mode="edge")
    n_frames = 1 + max(0, (audio.size - win) // hop)
    window = np.hanning(win).astype(np.float32)
    frames = np.stack([audio[i * hop:i * hop + win] for i in range(n_frames)], axis=0).astype(np.float32)
    frames = frames * window[None]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    mel_fb = _build_mel_filterbank(sample_rate, n_fft, n_mels)
    mel = np.maximum(power @ mel_fb.T, 1e-6)
    log_mel = np.log(mel)
    delta = np.diff(log_mel, axis=0, prepend=log_mel[:1])
    feat = np.concatenate([log_mel, delta], axis=1).astype(np.float32)
    mean = feat.mean(axis=0, keepdims=True)
    std = feat.std(axis=0, keepdims=True)
    feat = (feat - mean) / (std + 1e-6)
    if feat.shape[1] > feature_dim:
        feat = feat[:, :feature_dim]
    elif feat.shape[1] < feature_dim:
        feat = np.pad(feat, ((0, 0), (0, feature_dim - feat.shape[1])), mode="constant")
    return feat.astype(np.float32)


def _resample_feature_sequence(feat, target_len):
    if feat.shape[0] == target_len:
        return feat.astype(np.float32)
    xs = np.linspace(0.0, 1.0, feat.shape[0], dtype=np.float32)
    xt = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    out = []
    for dim in range(feat.shape[1]):
        out.append(np.interp(xt, xs, feat[:, dim]).astype(np.float32))
    return np.stack(out, axis=1).astype(np.float32)


def load_mead_audio_features(
    video_name,
    num_frames,
    audio_root=None,
    audio_cache_dir=None,
    feature_dim=28,
    sample_rate=16000,
):
    audio_root = audio_root or _default_audio_root()
    audio_cache_dir = audio_cache_dir or _default_audio_cache_dir()
    meta = _parse_clip_meta(video_name)
    cache_feat = os.path.join(
        audio_cache_dir,
        "feat",
        meta["subject"],
        meta["emotion"],
        f"level_{meta['level']}",
        f"{meta['clip_id']}_sr{sample_rate}_fd{feature_dim}_t{num_frames}.npy",
    )
    if os.path.isfile(cache_feat):
        return np.load(cache_feat).astype(np.float32)
    try:
        audio_path = _extract_audio_member(meta, audio_root=audio_root, audio_cache_dir=audio_cache_dir)
        audio = _decode_audio_float32(audio_path, sample_rate=sample_rate)
        feat = _simple_audio_features(audio, sample_rate=sample_rate, feature_dim=feature_dim)
        feat = _resample_feature_sequence(feat, target_len=num_frames)
        _ensure_parent(cache_feat)
        np.save(cache_feat, feat.astype(np.float32))
        return feat.astype(np.float32)
    except Exception as exc:
        print(
            f"[warn] audio source missing/invalid for {video_name}: {exc}; "
            f"fallback to zero audio feature (T={num_frames}, D={feature_dim})"
        )
        return np.zeros((num_frames, feature_dim), dtype=np.float32)


class MEADStage2(data.Dataset):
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
        return_audio_features=False,
        audio_root=None,
        audio_cache_dir=None,
        audio_feature_dim=28,
        audio_sample_rate=16000,
    ):
        super().__init__()
        self.mean = mean
        self.is_jitter = color_jitter
        self.sampling = sampling
        self.num_frames = int(num_frames)
        self.image_size = int(image_size)
        self.return_audio_features = bool(return_audio_features)
        self.audio_root = audio_root or _default_audio_root()
        self.audio_cache_dir = audio_cache_dir or _default_audio_cache_dir()
        self.audio_feature_dim = int(audio_feature_dim)
        self.audio_sample_rate = int(audio_sample_rate)

        names = sorted(os.listdir(data_dir))
        self.video_path_list = [os.path.join(data_dir, n) for n in names if os.path.isdir(os.path.join(data_dir, n))]
        if len(self.video_path_list) == 0:
            raise RuntimeError(f"No clip folders found in {data_dir}")

    def __len__(self):
        return len(self.video_path_list)

    def __getitem__(self, index):
        video_path = self.video_path_list[index]
        video_name = os.path.basename(video_path)
        action_name = _emotion_from_clip_name(video_name)

        frame_name_list = sorted([f for f in os.listdir(video_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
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
            sample_frame_list = [F.adjust_brightness(x, bright_f) for x in sample_frame_list]
            sample_frame_list = [F.adjust_contrast(x, contrast_f) for x in sample_frame_list]
            sample_frame_list = [F.adjust_saturation(x, sat_f) for x in sample_frame_list]
            sample_frame_list = [F.adjust_hue(x, hue_f) for x in sample_frame_list]

        sample_frame_list = [np.asarray(x, np.float32) for x in sample_frame_list]
        sample_frame_list = [_resize_pad_square(x, desired_size=self.image_size, interpolation=cv2.INTER_AREA) for x in sample_frame_list]
        sample_frame_list = [x - self.mean for x in sample_frame_list]
        sample_frame_list = [np.transpose(x, (2, 0, 1)) for x in sample_frame_list]
        sample_frame_list_npy = np.stack(sample_frame_list, axis=1)
        sample_frame_list_npy = np.array(sample_frame_list_npy / 255.0, dtype=np.float32)

        if not self.return_audio_features:
            return sample_frame_list_npy, action_name, video_name

        audio_feat = load_mead_audio_features(
            video_name=video_name,
            num_frames=self.num_frames,
            audio_root=self.audio_root,
            audio_cache_dir=self.audio_cache_dir,
            feature_dim=self.audio_feature_dim,
            sample_rate=self.audio_sample_rate,
        )
        return sample_frame_list_npy, action_name, video_name, audio_feat
