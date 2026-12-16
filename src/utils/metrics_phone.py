#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · 新增文件，不改原版 metrics.py】

多类分割评估：逐类 Dice（累积混淆矩阵）

为什么原版 metrics.py 不能直接用：
    原版所有函数都是二分类语义
    （GT = GT == torch.max(GT)、output > 0.5、返回 iou/dice/SE/PC/F1/SP/ACC 七个值）。
    14 类互斥分割下这些定义全部失效。

本文件的 DiceMeter：
    - 在 batch 之间累积混淆矩阵，最后一次性算全局逐类 Dice
    - 用 np.bincount 一次算完整个矩阵，比逐类做逻辑与快几十倍
    - 不会因为「某个切片里没有某器官」把该类 Dice 拉到 0
      （这是逐图平均 Dice 的经典陷阱）

用法：
    meter = DiceMeter(num_classes=14)
    for batch in val_loader:
        meter.update(logits.argmax(1), target)
    dice = meter.compute()      # (14,)  numpy，index 0 是背景
    meter.reset()
"""
import torch
import numpy as np

__all__ = ["DiceMeter", "per_class_dice"]


class DiceMeter:
    """累积混淆矩阵，算全局逐类 Dice"""

    def __init__(self, num_classes, include_background=False):
        self.num_classes = num_classes
        self.include_background = include_background
        # conf[pred, gt]
        self.conf = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, gt):
        """
        pred / gt: (B, H, W) 或 (H, W)，int64
        """
        if torch.is_tensor(pred):
            pred = pred.detach().cpu().numpy()
        if torch.is_tensor(gt):
            gt = gt.detach().cpu().numpy()

        pred = pred.astype(np.int64).ravel()
        gt = gt.astype(np.int64).ravel()

        idx = pred * self.num_classes + gt
        counts = np.bincount(idx, minlength=self.num_classes ** 2)
        self.conf += counts.reshape(self.num_classes, self.num_classes)

    def compute(self):
        """
        返回 (num_classes,) 的逐类 Dice，index 0 是背景。
        分母为 0 的类（该验证集里完全没出现）返回 nan。
        """
        tp = np.diag(self.conf).astype(np.float64)
        # gt 总数 = 按行求和（对 pred 求和）；pred 总数 = 按列求和（对 gt 求和）
        gt_sum = self.conf.sum(axis=0).astype(np.float64)
        pred_sum = self.conf.sum(axis=1).astype(np.float64)
        denom = gt_sum + pred_sum

        dice = np.full(self.num_classes, np.nan, dtype=np.float64)
        valid = denom > 0
        dice[valid] = (2.0 * tp[valid] + 1e-5) / (denom[valid] + 1e-5)
        return dice

    def mean_foreground(self):
        """前景（不含背景）平均 Dice，忽略 nan"""
        d = self.compute()
        start = 0 if self.include_background else 1
        vals = d[start:]
        return float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else 0.0

    def reset(self):
        self.conf[:] = 0


def per_class_dice(pred, gt, num_classes, include_background=False):
    """
    一次性算（不累积），适合快速自检。
    pred / gt: (B, H, W) 或 (H, W)
    """
    meter = DiceMeter(num_classes, include_background)
    meter.update(pred, gt)
    return meter.compute()


if __name__ == "__main__":
    N = 14
    m = DiceMeter(N)
    # 造一个「背景占绝大多数、小器官只有几十个像素」的验证集
    gt = np.zeros((4, 32, 32), dtype=np.int64)
    gt[:, 10:14, 10:14] = 1        # 类 1 只占 16 像素
    gt[:, 20:30, 20:30] = 5        # 类 5 占 100 像素
    pred = gt.copy()
    pred[:, 10:12, 10:12] = 0      # 故意把类 1 错一半

    m.update(pred, gt)
    d = m.compute()
    print("逐类 Dice（index 0 = 背景）：")
    for i, v in enumerate(d):
        if not np.isnan(v):
            print(f"  class {i:2d}: {v:.4f}")
    print(f"\n前景平均 Dice = {m.mean_foreground():.4f}")
