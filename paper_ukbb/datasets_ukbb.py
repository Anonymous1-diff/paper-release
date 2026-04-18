import re
import time
from pathlib import Path
from typing import Optional, Union, Sequence, List, Tuple
import torch
from torch.utils.data import Dataset

PID_RE = re.compile(r'^(MR|ECG)_(?P<pid>[^_]+)_')  # 取前缀后的第一段作为 pid

class MRECGFromSingleCache(Dataset):
    """
    从一个 cache 目录读取 MR / ECG 配套样本对：
    - MR 缓存文件名以 'MR_' 开头，保存 torch.Tensor，形状 (Z,T,H,W)
    - ECG 缓存文件名以 'ECG_' 开头，保存 torch.Tensor，形状 (12,L)
    - 二者通过文件名前缀中的 pid 对齐（比如 MR_1461465_... <-> ECG_1461465_...）

    返回: (mr_video, ecg, name)
      mr_video: torch.float32, (Z, T, H, W)
      ecg     : torch.float32, (12, L)
      name    : str，MR 缓存文件名
    """

    def __init__(
        self,
        cache_dir: Union[str, Path],
        z_mode: Optional[str] = None,     # None | 'first_k' | 'indices'
        z_k: Optional[int] = None,        # z_mode='first_k' 时使用
        z_indices: Optional[Sequence[int]] = None,   # z_mode='indices' 时使用
        enforce_same_pid_only: bool = True,
        allow_missing: bool = False,      # True 则允许没有 ECG 或 MR 的样本被跳过
        split_pids: Optional[Sequence[str]] = None,  # 若提供，仅保留这些 pid
        seg_cache_dir: Optional[Union[str, Path]] = None,  # 若提供，仅保留有 seg 的 pid
    ):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        assert self.cache_dir.is_dir(), f"cache_dir 不存在: {self.cache_dir}"

        self.z_mode = z_mode
        self.z_k = z_k
        self.z_indices = list(z_indices) if z_indices is not None else None
        self.enforce_same_pid_only = bool(enforce_same_pid_only)
        self.allow_missing = bool(allow_missing)

        # 扫描所有缓存文件
        all_files = sorted(self.cache_dir.glob("*.pt"))
        mr_files, ecg_files = {}, {}

        for p in all_files:
            m = PID_RE.match(p.name)
            if not m:
                continue
            pid = m.group("pid")
            if p.name.startswith("MR_"):
                # 如果一个 pid 有多个 MR_ 文件，默认取“字典序最晚的一个”
                mr_files[pid] = p
            elif p.name.startswith("ECG_"):
                ecg_files[pid] = p

        # 取交集（只保留 MR 与 ECG 都同时存在的 pid）
        pids = sorted(set(mr_files.keys()) & set(ecg_files.keys())) if self.enforce_same_pid_only \
               else sorted(set(mr_files.keys()) | set(ecg_files.keys()))

        if split_pids is not None:
            keep = set(map(str, split_pids))
            pids = [pid for pid in pids if pid in keep]

        if seg_cache_dir is not None:
            seg_root = Path(seg_cache_dir)
            if not seg_root.exists():
                raise RuntimeError(f"seg_cache_dir 不存在: {seg_root}")
            seg_pids = set()
            for p in seg_root.glob("*_label_sa_pseudo*.nii.gz"):
                seg_pids.add(p.name.split("_")[0])
            total_before = len(pids)
            pids = [pid for pid in pids if pid in seg_pids]
            missing = total_before - len(pids)
            ratio = (missing / max(total_before, 1)) * 100.0
            print(f"[MRECGFromSingleCache] seg filter: keep {len(pids)}/{total_before}, missing {missing} ({ratio:.1f}%)")

        # 组成样本列表
        pairs = []
        for pid in pids:
            mp = mr_files.get(pid)
            ep = ecg_files.get(pid)
            if mp is None or ep is None:
                if self.allow_missing:
                    # 允许缺失就跳过
                    continue
                else:
                    # 不允许缺失则报错
                    missing = "MR" if mp is None else "ECG"
                    raise RuntimeError(f"pid={pid} 缺少 {missing} 缓存：cache_dir={self.cache_dir}")
            pairs.append((pid, mp, ep))

        if len(pairs) == 0:
            raise RuntimeError(f"在 {self.cache_dir} 找不到配套的 MR_*.pt 与 ECG_*.pt")

        self.pairs = pairs
        print(f"[MRECGFromSingleCache] 共构造样本对: {len(self.pairs)}")

    def __len__(self):
        return len(self.pairs)

    def _maybe_select_z(self, mr: torch.Tensor) -> torch.Tensor:
        """
        mr: (Z,T,H,W)
        """
        if self.z_mode is None:
            return mr

        Z, T, H, W = mr.shape
        if self.z_mode == 'first_k':
            assert self.z_k is not None and self.z_k > 0, "z_mode='first_k' 需要提供 z_k>0"
            k = min(self.z_k, Z)
            return mr[:k]
        elif self.z_mode == 'indices':
            assert self.z_indices is not None and len(self.z_indices) > 0, "z_mode='indices' 需要 z_indices"
            idx = torch.as_tensor(self.z_indices, dtype=torch.long)
            return mr.index_select(0, idx.clamp(max=Z-1))
        else:
            raise ValueError(f"未知 z_mode: {self.z_mode}")

    def __getitem__(self, idx: int):
        pid, mr_path, ecg_path = self.pairs[idx]

        # 只从缓存读取，不做任何额外预处理
        t0 = time.perf_counter()
        mr: torch.Tensor = torch.load(mr_path, map_location='cpu')    # 期望 (Z,T,H,W), float32
        t1 = time.perf_counter()
        ecg: torch.Tensor = torch.load(ecg_path, map_location='cpu')  # 期望 (12,L),   float32
        t2 = time.perf_counter()

        if not isinstance(mr, torch.Tensor):
            mr = torch.as_tensor(mr)
        if not isinstance(ecg, torch.Tensor):
            ecg = torch.as_tensor(ecg)

        # 可选：Z 维挑选/截断（T 一律全保留）
        t3 = time.perf_counter()
        mr = self._maybe_select_z(mr).contiguous()
        t4 = time.perf_counter()

        name = mr_path.name  # 当作样本名
        # if idx < 3:
        #     print(
        #         f"[MRECGFromSingleCache] idx={idx} pid={pid} "
        #         f"load_mr={t1 - t0:.3f}s load_ecg={t2 - t1:.3f}s "
        #         f"to_tensor={t3 - t2:.3f}s select_z={t4 - t3:.3f}s"
        #     )
        return mr, ecg, name
    
