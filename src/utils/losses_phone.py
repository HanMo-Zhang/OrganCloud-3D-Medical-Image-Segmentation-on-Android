#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · 新增文件，不改原版 losses.py】

多类分割损失：Dice + CrossEntropy

为什么原版 BCEDiceLoss 不能直接用：
    原版是 binary_cross_entropy_with_logits + sigmoid，二分类语义
    （每个像素独立判断前景/背景）。
    我们是 14 类互斥分割，必须是 softmax + 多类 CE。

用法：
    from src.utils.losses_phone import build_loss
    criterion = build_loss(num_classes=14)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DiceCELoss", "build_loss", "HAS_MONAI"]

try:
    from monai.losses import DiceCELoss as _MonaiDiceCELoss
    HAS_MONAI = True
except Exception:
    _MonaiDiceCELoss = None
    HAS_MONAI = False


class DiceCELoss(nn.Module):
    """
    Args:
        num_classes:  类别数（含背景）
        ce_weight:    CrossEntropy 权重
        dice_weight:  Dice 权重
        include_background: Dice 部分是否把背景类算进去。
                            默认 False —— 背景占比极大，算进去会稀释前景的梯度。
        smooth:       Dice 平滑项，避免空集时为 0
    """

    def __init__(self, num_classes, ce_weight=0.5, dice_weight=0.5,
                 include_background=False, smooth=1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.include_background = include_background
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, target):
        """
        logits: (B, C, H, W) float
        target: (B, H, W) int64  值域 [0, C-1]
        """
        # ---- CrossEntropy（对全部类别）----
        ce = self.ce(logits, target)

        # ---- 逐类 soft Dice ----
        # 注意：autocast 下 logits 可能是 fp16，先转 float 再 softmax，避免数值问题
        probs = F.softmax(logits.float(), dim=1)
        onehot = F.one_hot(target.clamp(min=0), self.num_classes)      # (B,H,W,C)
        onehot = onehot.permute(0, 3, 1, 2).to(probs.dtype)            # (B,C,H,W)

        if not self.include_background:
            probs = probs[:, 1:]
            onehot = onehot[:, 1:]

        dims = (0, 2, 3)   # 在 batch 和空间维上累加 -> 全局 Dice
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice.mean()

        return self.ce_weight * ce + self.dice_weight * dice_loss


def build_loss(num_classes, ce_weight=0.5, dice_weight=0.5,
               include_background=False, prefer_monai=False):
    """
    默认用本文件内置的实现，原因：
        MONAI 的 DiceCELoss 在 to_onehot_y=True 时期望 target 形状是 (B,1,H,W)，
        而我们的 Dataset 返回 (B,H,W)。内置实现直接吃 (B,H,W)，行为可控。

    如果你一定想用 MONAI，把 prefer_monai 改成 True，并在 trainer 里把
    label 从 (B,H,W) unsqueeze 成 (B,1,H,W) 再传进来。
    """
    if prefer_monai and HAS_MONAI:
        print("[loss ] 使用 MONAI DiceCELoss（注意 target 需为 (B,1,H,W)）")
        return _MonaiDiceCELoss(
            include_background=include_background,
            to_onehot_y=True,
            softmax=True,
            lambda_dice=dice_weight,
            lambda_ce=ce_weight,
        )

    print("[loss ] 使用内置 DiceCELoss")
    return DiceCELoss(num_classes, ce_weight=ce_weight,
                      dice_weight=dice_weight,
                      include_background=include_background)


if __name__ == "__main__":
    # 自检：形状 + 数值合理性
    B, C, H, W = 2, 14, 32, 32
    logits = torch.randn(B, C, H, W)
    target = torch.randint(0, C, (B, H, W))
    loss_fn = build_loss(C)
    print("logits", tuple(logits.shape), "target", tuple(target.shape))
    print("loss =", float(loss_fn(logits, target)))
    print("HAS_MONAI =", HAS_MONAI)
