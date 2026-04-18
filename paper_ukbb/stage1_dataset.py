# # build MHAD dataset for RegionMM


import os
from pathlib import Path
from typing import Union, Sequence
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Union

class MRPairDatasetFromZTHWCache(Dataset):
    """
    从缓存目录中读取 (Z, T, H, W) .pt 张量，
    并随机/均匀采样两帧时间点，返回：
      - x['source']:  (C=Z,H,W)
      - x['driving']: (C=Z,H,W)
    可通过 `truncate_z` 参数控制深度层截断，例如 truncate_z=10。
    """
    def __init__(
        self,
        cache_dir: Union[str, Path],
        channels: int = 11,
        num_frames: int = 11,
        sampling: str = "random",          # "random" | "uniform"
        file_exts: Sequence[str] = (".pt",),
        truncate_z: Union[int, None] = None   # 👈 新增：截断层数，例如 10
    ):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.channels = int(channels)
        self.num_frames = int(num_frames)
        self.sampling = sampling
        self.truncate_z = truncate_z

        assert self.cache_dir.exists(), f"cache_dir 不存在: {self.cache_dir}"
        files = []
        for ext in file_exts:
            files.extend(sorted(self.cache_dir.glob(f"*{ext}")))
        if not files:
            raise RuntimeError(f"在 {self.cache_dir} 下找不到缓存（扩展名 {file_exts}）。")
        self.files = files

    def __len__(self):
        return len(self.files)

    def _sample_two_times(self, T: int):
        if self.sampling == "uniform":
            return 0, T - 1
        ts = sorted(np.random.choice(T, size=2, replace=True).tolist())
        return ts[0], ts[1]

    def __getitem__(self, idx: int):
        p = self.files[idx]
        vid = torch.load(p, map_location='cpu')        # (Z,T,H,W)
        if not isinstance(vid, torch.Tensor):
            vid = torch.as_tensor(vid)

        assert vid.dim() == 4, f"{p.name} 不是 4D 张量，拿到的是 {tuple(vid.shape)}"
        Z, T, H, W = vid.shape
        assert T == self.num_frames, f"{p.name}: T={T} 与期望 num_frames={self.num_frames} 不符"

        # --- 截断 Z 维 ---
        if self.truncate_z is not None:
            if Z < self.truncate_z:
                raise ValueError(f"{p.name}: Z={Z} 小于指定 truncate_z={self.truncate_z}")
            vid = vid[:self.truncate_z, :, :, :]   # 👈 直接裁掉多余层
            Z = self.truncate_z

        assert Z == self.channels or self.truncate_z is not None, \
            f"{p.name}: Z={Z} 与期望 channels={self.channels} 不符（或请设置 truncate_z）"

        # --- 采样两个时间点 ---
        t_src, t_drv = self._sample_two_times(T)

        # --- 提取帧 ---
        source  = vid[:, t_src, :, :].to(torch.float32).contiguous()  # (C=Z,H,W)
        driving = vid[:, t_drv, :, :].to(torch.float32).contiguous()

        return {
            'source' : source,
            'driving': driving,
            'name'   : p.name,
            'frame'  : [f"t{t_src:03d}", f"t{t_drv:03d}"],
            'id'     : idx
        }


# class MRPairDatasetFromZTHWCache(Dataset):
#     """
#     从缓存目录中读取 (Z, T, H, W) .pt 张量，
#     并随机/均匀采样两帧时间点，返回：
#         - x['source']:  (C=Z,H,W)
#         - x['driving']: (C=Z,H,W)
#         - x['name']:    文件名
#         - x['frame']:   [t_src, t_drv]
#         - x['id']:      索引编号

#     参数：
#         cache_dir  : 缓存目录，包含若干形如 MR_*.pt 的文件
#         channels   : 期望的 Z 通道数（默认 11）
#         num_frames : 每个样本的时间帧数 T（默认 11）
#         sampling   : "random" 或 "uniform"
#         file_exts  : 文件扩展名（默认 .pt）
#         truncate_z : 截断 Z 层数，例如 8
#     """
#     def __init__(
#         self,
#         cache_dir: Union[str, Path],
#         channels: int = 11,
#         num_frames: int = 11,
#         sampling: str = "random",          # "random" | "uniform"
#         file_exts: Sequence[str] = (".pt",),
#         truncate_z: Union[int, None] = None
#     ):
#         super().__init__()
#         self.cache_dir = Path(cache_dir)
#         self.channels = int(channels)
#         self.num_frames = int(num_frames)
#         self.sampling = sampling
#         self.truncate_z = truncate_z

#         assert self.cache_dir.exists(), f"cache_dir 不存在: {self.cache_dir}"

#         # 扫描缓存文件
#         files = []
#         for ext in file_exts:
#             files.extend(sorted(self.cache_dir.glob(f"MR_*{ext}")))
#         if not files:
#             raise RuntimeError(f"在 {self.cache_dir} 下找不到 MR_* 文件（扩展名 {file_exts}）。")
#         self.files = files
#         print(f"[MRPairDatasetFromZTHWCache] 共加载 {len(self.files)} 个样本。")

#     def __len__(self):
#         return len(self.files)

#     def _sample_two_times(self, T: int):
#         """
#         随机或均匀选择两个时间帧下标。
#         """
#         if self.sampling == "uniform":
#             return 0, T - 1
#         ts = sorted(np.random.choice(T, size=2, replace=True).tolist())
#         return ts[0], ts[1]

#     def __getitem__(self, idx: int):
#         p = self.files[idx]
#         vid = torch.load(p, map_location='cpu')        # (Z,T,H,W)
#         if not isinstance(vid, torch.Tensor):
#             vid = torch.as_tensor(vid)

#         assert vid.dim() == 4, f"{p.name} 不是 4D 张量，实际形状 {tuple(vid.shape)}"
#         Z, T, H, W = vid.shape
#         assert T == self.num_frames, f"{p.name}: T={T} 与期望 num_frames={self.num_frames} 不符"

#         # --- 截断 Z 维 ---
#         if self.truncate_z is not None:
#             if Z < self.truncate_z:
#                 raise ValueError(f"{p.name}: Z={Z} 小于指定 truncate_z={self.truncate_z}")
#             vid = vid[:self.truncate_z, :, :, :]   # 直接裁掉多余层
#             Z = self.truncate_z

#         # --- 检查 Z 通道 ---
#         assert Z == self.channels or self.truncate_z is not None, \
#             f"{p.name}: Z={Z} 与期望 channels={self.channels} 不符（或请设置 truncate_z）"

#         # --- 采样两个时间点 ---
#         t_src, t_drv = self._sample_two_times(T)

#         # --- 提取帧 ---
#         source  = vid[:, t_src, :, :].to(torch.float32).contiguous()  # (C=Z,H,W)
#         driving = vid[:, t_drv, :, :].to(torch.float32).contiguous()

#         return {
#             'source' : source,
#             'driving': driving,
#             'name'   : p.name,
#             'frame'  : [f"t{t_src:03d}", f"t{t_drv:03d}"],
#             'id'     : idx
#         }
    
class MRPairDatasetFromList(Dataset):
    """
    从 JSON 提供的文件路径列表构造数据集。
    每个文件形状为 (Z,T,H,W)
    """
    def __init__(self, file_list: List[str], truncate_z=None, num_frames=11):
        super().__init__()
        self.files = [str(Path(f)) for f in file_list]
        self.truncate_z = truncate_z
        self.num_frames = num_frames

    def __len__(self):
        return len(self.files)

    def _sample_two_times(self, T):
        ts = sorted(np.random.choice(T, size=2, replace=True).tolist())
        return ts[0], ts[1]

    def __getitem__(self, idx: int):
        p = self.files[idx]
        vid = torch.load(p, map_location='cpu')  # (Z,T,H,W)
        if not isinstance(vid, torch.Tensor):
            vid = torch.as_tensor(vid)
        Z, T, H, W = vid.shape
        assert T == self.num_frames, f"{p}: T={T} != {self.num_frames}"

        if self.truncate_z is not None:
            assert Z >= self.truncate_z, f"{p}: Z={Z} < truncate_z={self.truncate_z}"
            vid = vid[:self.truncate_z]

        t_src, t_drv = self._sample_two_times(T)
        source  = vid[:, t_src].float().contiguous()
        driving = vid[:, t_drv].float().contiguous()

        return {'source': source, 'driving': driving, 'name': Path(p).name, 'id': idx}
    

class MRPairWithSegDatasetFromList(Dataset):
    """
    从 JSON 提供的 MR 图像 cache 列表构造数据集，
    只确保这些病人有原始 seg NIfTI（不再加载 seg 的 .pt）。

    MR cache 例子（4D，经预处理后）：
        <cache_dir>/MR_1252472_20209_2_0_CINE_SAX_4D_xxxxx.pt   (Z,T,H,W)

    原始 seg NIfTI 例子：
        <seg_cache_root>/1252472_label_sa_pseudo.nii.gz

    通过病人 ID（这里是 1252472）关联。

    __getitem__ 返回：
        {
            'source':   (Z,H,W) 图像 source 帧（预处理空间）
            'driving':  (Z,H,W) 图像 driving 帧（预处理空间）
            'name':     图像 cache 文件名（MR_xxx_...pt，用于找 transform json）
            'pid':      病人 ID 字符串，例如 "1252472"
            't_src':    源帧时间索引
            't_drv':    驱动帧时间索引
            'id':       索引
        }
    """

    def __init__(
        self,
        file_list: List[str],
        seg_cache_root: str,
        truncate_z: int = None,
        num_frames: int = 11,
    ):
        super().__init__()
        self.truncate_z = truncate_z
        self.num_frames = num_frames

        # 1) 图像文件列表（MR cache .pt 路径）
        self.img_files = [str(Path(f)) for f in file_list]

        # 2) 读取原始 seg NIfTI 目录，建立 pid -> True
        seg_cache_root = str(seg_cache_root)
        self.seg_index = {}  # pid -> True
        n_seg_files = 0

        for fname in os.listdir(seg_cache_root):
            # 例：1000846_label_sa_pseudo.nii.gz
            if not fname.endswith(".nii.gz"):
                continue
            if "label_sa_pseudo" not in fname:
                continue
            pid = fname.split("_", 1)[0]  # "1000846"
            if not pid.isdigit():
                continue
            self.seg_index[pid] = True
            n_seg_files += 1

        print(f"[MRPairWithSeg] seg_index 中共有 {len(self.seg_index)} 个 pid（共 {n_seg_files} 个 NIfTI 文件）")

        # 3) 根据 img_files 过滤出“有对应 seg 的样本”
        self.items = []  # list of (img_path, pid)
        n_missing_seg = 0

        for p in self.img_files:
            name = os.path.basename(p)
            if not name.startswith("MR_"):
                print(f"[WARN] 图像文件名不符合 MR_* 格式，跳过: {name}")
                continue

            # MR_1252472_20209_2_0_CINE_SAX_4D_xxx.pt -> pid=1252472
            rest = name[3:]
            pid = rest.split("_", 1)[0]
            if not pid.isdigit():
                print(f"[WARN] 无法从文件名解析 pid，跳过: {name}")
                continue

            if pid not in self.seg_index:
                n_missing_seg += 1
                continue

            self.items.append((p, pid))

        print(f"[MRPairWithSeg] 有效样本数: {len(self.items)}，缺少 seg 的样本数: {n_missing_seg}")

    def __len__(self):
        return len(self.items)

    def _sample_two_times(self, T: int):
        ts = sorted(np.random.choice(T, size=2, replace=True).tolist())
        return ts[0], ts[1]

    def __getitem__(self, idx: int):
        img_path, pid = self.items[idx]

        # -------- 1) 读图像 cache --------
        vid_img = torch.load(img_path, map_location="cpu")  # (Z,T,H,W)
        if not isinstance(vid_img, torch.Tensor):
            vid_img = torch.as_tensor(vid_img)
        Z_img, T_img, H_img, W_img = vid_img.shape

        # 时间维必须和配置一致
        assert T_img == self.num_frames, f"{img_path}: T_img={T_img} != num_frames={self.num_frames}"

        # Z 截断（如果需要）
        if self.truncate_z is not None:
            assert Z_img >= self.truncate_z, f"{img_path}: Z_img={Z_img} < truncate_z={self.truncate_z}"
            vid_img = vid_img[:self.truncate_z]
            Z_img = self.truncate_z

        # -------- 2) 采两个时间帧 --------
        t_src, t_drv = self._sample_two_times(self.num_frames)

        source_img   = vid_img[:, t_src].float().contiguous()   # (Z,H,W)
        driving_img  = vid_img[:, t_drv].float().contiguous()   # (Z,H,W)

        return {
            "source":      source_img,
            "driving":     driving_img,
            "name":        Path(img_path).name,   # 用于找 transform json
            "pid":         pid,                   # 用于找 GT seg NIfTI
            "t_src":       t_src,
            "t_drv":       t_drv,
            "id":          idx,
        }
