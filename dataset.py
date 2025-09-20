# dataset_paderborn.py（修改后）
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Callable, Optional, List, Tuple
from scipy.io import sio


def load_signal(path: str) -> np.ndarray:
    """
    读取 .mat 文件并返回 1D numpy array
    """
    mat = sio.loadmat(path)
    signal = None
    # 提取 .mat 文件中含有信号数据的字段
    for key in mat:
        if isinstance(mat[key], np.ndarray) and mat[key].ndim == 1:
            signal = mat[key]
            break
    if signal is None:
        raise RuntimeError(f"No valid signal found in {path}")
    return signal


def sliding_windows(signal: np.ndarray, window_size: int, step: int) -> List[np.ndarray]:
    """
    将 1D 信号切成长度为 window_size 的滑动窗口，步长为 step
    """
    L = signal.shape[0]
    if L < window_size:
        return []
    windows = []
    for start in range(0, L - window_size + 1, step):
        windows.append(signal[start:start + window_size].copy())
    return windows


class PaderbornDataset(Dataset):
    """
    加载 .mat 文件的 Paderborn 数据集
    """
    def __init__(
        self,
        root_dir: str,
        split: str = "train",  # "train" 或 "val"
        window_size: int = 2800,
        step: int = 2048,
        train_ratio: float = 0.7,
        random_seed: int = 42,
        label_extractor: Optional[Callable[[str], int]] = None,
    ):
        """
        初始化数据集
        """
        assert split in ("train", "val"), "split must be 'train' or 'val'"
        self.root_dir = root_dir
        self.split = split
        self.window_size = window_size
        self.step = step
        self.train_ratio = train_ratio
        self.random_seed = random_seed
        self.label_extractor = label_extractor

        # 获取文件夹中所有数据
        windows, labels = self._gather_all_windows_and_labels()

        if len(windows) == 0:
            raise RuntimeError("No windows were found. Check your root_dir / file extensions / window_size.")

        windows = np.stack(windows, axis=0)  # (N, window_size)
        labels = np.array(labels, dtype=int)  # (N,)

        # 随机划分训练集和验证集
        rng = np.random.RandomState(self.random_seed)
        indices = np.arange(len(windows))
        rng.shuffle(indices)
        split_idx = int(len(indices) * self.train_ratio)
        train_idx = indices[:split_idx]
        val_idx = indices[split_idx:]

        self.global_min = float(windows[train_idx].min())
        self.global_max = float(windows[train_idx].max())
        if np.isclose(self.global_max, self.global_min):
            self.global_max = self.global_min + 1.0

        windows = (windows - self.global_min) / (self.global_max - self.global_min)
        windows = np.clip(windows, 0.0, 1.0)

        # 划分数据集
        if self.split == "train":
            sel = train_idx
        else:
            sel = val_idx

        self.data = windows[sel].astype(np.float32)  # (N_split, window_size)
        self.targets = labels[sel].astype(np.int64)

    def _gather_all_windows_and_labels(self) -> Tuple[List[np.ndarray], List[int]]:
        windows: List[np.ndarray] = []
        labels: List[int] = []

        # 加载 K001-K006 中的 .mat 文件
        for folder in ["K001", "K002", "K003", "K004", "K005", "K006"]:
            folder_path = os.path.join(self.root_dir, folder)
            mat_files = glob.glob(os.path.join(folder_path, "*.mat"))
            for file in mat_files:
                try:
                    sig = load_signal(file)
                except Exception as e:
                    print(f"[Warning] failed to load {file}: {e}")
                    continue
                w = sliding_windows(sig, self.window_size, self.step)
                if len(w) == 0:
                    continue
                windows.extend(w)

                label = self.label_extractor(file) if self.label_extractor else self._extract_label_from_filename(file)
                labels.extend([label] * len(w))

        return windows, labels

    def _extract_label_from_filename(self, filename: str) -> int:
        """
        提取文件名中的标签
        """
        # 通过文件名提取标签（如 N09_M07_F10+_001.mat -> label=0）
        base_name = os.path.basename(filename)
        parts = base_name.split('_')
        label = int(parts[2][1:])  # 提取 F10 形式的标签
        return label

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        x = self.data[idx]  # (window_size,)
        x = torch.from_numpy(x).unsqueeze(0)  # (1, window_size)
        y = int(self.targets[idx])
        return x, y

    def get_scaler(self) -> Tuple[float, float]:
        """返回训练集 global min, max"""
        return self.global_min, self.global_max
