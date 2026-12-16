#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · 新增文件，不改原版 dataset.py】

2.5D 切片数据集（无数据增强）

和原版 MedicalDataSets 的差别：
    原版  : 一个样本 = 一张 2D PNG，返回 (3,H,W) float + (1,H,W) float
    本文件: 一个样本 = 一整卷中的一个 z，取前后 K 层堆叠成 (K,H,W)，
            标签是中间那一层的 (H,W) int64（值域 0..13）

不做数据增强（按项目要求）。只做三件必要的事：
    1. 整卷 npy 用 mmap 打开并按病例缓存，不会每次采样都重读 23MB 文件
    2. z 轴边界用 edge padding（复制边缘层），不用零填充
       —— 零填充会让体积首尾层的预测崩掉
    3. 训练时按 pos_ratio 加权采样「含前景的切片」
       —— 全身 CT 里纯背景切片占比很高

用法：
    from src.dataloader.dataset_phone import SliceDataset25D, load_meta
    stats = load_meta(stats_json)
    ds = SliceDataset25D(cases, npy_dir, stats, k=5, mode="train")
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

__all__ = ["SliceDataset25D", "load_meta", "read_list"]


def load_meta(stats_json):
    """读 prepare_data_phone.py 生成的 dataset_stats.json -> {case: stats}"""
    with open(stats_json, "r", encoding="utf-8") as f:
        lst = json.load(f)
    return {s["case"]: s for s in lst}


def read_list(txt_path):
    """读 train.txt / val.txt（一行一个 case id）"""
    with open(txt_path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


class SliceDataset25D(Dataset):
    """
    Args:
        cases:            病例 id 列表
        npy_dir:          整卷 npy 目录（含 sXXXX_img.npy / sXXXX_lbl.npy）
        stats:            {case: {"depth":..., "fg_z":[...]}}
        k:                堆叠层数（奇数）
        mode:             'train' 或 'val'
        samples_per_case: 训练模式下每例每 epoch 采多少切片
        pos_ratio:        采到含前景切片的概率
        fg_margin:        前景索引前后各扩展几层
        seed:             随机种子
        val_stride:       验证模式下每隔多少个 z 取一个（1 = 全部）
    """

    def __init__(self, cases, npy_dir, stats, k=5, mode="train",
                 samples_per_case=40, pos_ratio=0.75, fg_margin=2,
                 seed=0, val_stride=1):
        assert k % 2 == 1, "K 必须是奇数，才能取到中间层"
        self.cases = list(cases)
        self.npy_dir = Path(npy_dir)
        self.stats = stats
        self.k = k
        self.half = k // 2
        self.mode = mode
        self.samples_per_case = samples_per_case
        self.pos_ratio = pos_ratio
        self.val_stride = max(1, int(val_stride))
        self.rng = random.Random(seed)

        # 每例深度 + 前景候选池
        self.depth = {}
        self.fg_pool = {}
        for c in self.cases:
            st = stats[c]
            self.depth[c] = int(st["depth"])
            fg = np.asarray(st["fg_z"], dtype=np.int64)
            if fg.size and fg_margin > 0:
                lo = max(int(fg.min()) - fg_margin, 0)
                hi = min(int(fg.max()) + fg_margin, self.depth[c] - 1)
                fg = np.arange(lo, hi + 1, dtype=np.int64)
            self.fg_pool[c] = fg

        if mode == "val":
            self.index = []
            for c in self.cases:
                for z in range(0, self.depth[c], self.val_stride):
                    self.index.append((c, z))
            self.length = len(self.index)
        else:
            self.length = len(self.cases) * samples_per_case

        # mmap 句柄缓存（每个 DataLoader worker 各有一份，惰性打开）
        self._vol = {}

    # ------------------------------------------------------------------
    def __len__(self):
        return self.length

    def _get_vol(self, case):
        if case not in self._vol:
            self._vol[case] = (
                np.load(self.npy_dir / f"{case}_img.npy", mmap_mode="r"),
                np.load(self.npy_dir / f"{case}_lbl.npy", mmap_mode="r"),
            )
        return self._vol[case]

    def _pick_train_z(self, case):
        d = self.depth[case]
        pool = self.fg_pool[case]
        if pool.size and self.rng.random() < self.pos_ratio:
            return int(pool[self.rng.randrange(pool.size)])
        return int(self.rng.randrange(d))

    def _gather_stack(self, vol, z):
        """取 z 前后各 half 层，越界复制边缘层"""
        D = vol.shape[0]
        idx = np.clip(np.arange(z - self.half, z + self.half + 1), 0, D - 1)
        return vol[idx]                       # (K, H, W)

    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        if self.mode == "val":
            case, z = self.index[idx]
        else:
            case = self.cases[idx % len(self.cases)]
            z = self._pick_train_z(case)

        img_vol, lbl_vol = self._get_vol(case)

        stack = self._gather_stack(img_vol, z).astype(np.float32) / 255.0   # (K,H,W)
        label = np.asarray(lbl_vol[z]).astype(np.int64)                     # (H,W)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32)),
            "label": torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64)),
            "case": case,
            "z": z,
        }


# ----------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--npy_dir", default="./data/ts/npy")
    ap.add_argument("--stats", default="./data/ts/npy/dataset_stats.json")
    ap.add_argument("--train_list", default="./data/ts/train.txt")
    ap.add_argument("--val_list", default="./data/ts/val.txt")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    stats = load_meta(args.stats)

    for tag, list_path, mode in (("train", args.train_list, "train"),
                                 ("val", args.val_list, "val")):
        cases = read_list(list_path)[:2]
        ds = SliceDataset25D(cases, args.npy_dir, stats, k=args.k, mode=mode,
                             samples_per_case=2, seed=0)
        print(f"\n--- {tag} 模式（{len(cases)} 例，共 {len(ds)} 个样本）---")
        for i in range(min(2, len(ds))):
            s = ds[i]
            img, lbl = s["image"], s["label"]
            assert img.shape == (args.k, 256, 256), img.shape
            assert lbl.shape == (256, 256), lbl.shape
            assert img.dtype == torch.float32 and lbl.dtype == torch.int64
            assert 0.0 <= float(img.min()) and float(img.max()) <= 1.0
            assert int(lbl.min()) >= 0 and int(lbl.max()) <= 13
            print(f"  [{i}] case={s['case']} z={s['z']:3d} "
                  f"img={tuple(img.shape)} [{float(img.min()):.2f},{float(img.max()):.2f}] "
                  f"lbl 类别={sorted(set(lbl.flatten().tolist()))[:6]}")
    print("\nOK: dataset 自检通过（无数据增强）")
