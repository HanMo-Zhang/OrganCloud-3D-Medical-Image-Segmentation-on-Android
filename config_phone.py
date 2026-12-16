#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · 新增文件，不改原版】

训练配置 —— 所有超参集中在这里

用法：
    python trainer.py
    python trainer.py --model U_Net --epochs 50
    python trainer.py --model CMUNeXt --save_dir ./runs_test

支持的 6 个模型（都是纯卷积，算子干净，端侧可部署）：
    U_Net / AttU_Net / UNetplus / UNet3plus / CMUNet / CMUNeXt
"""
from pathlib import Path


class Config:
    # ==================================================================
    # 1. 模型
    # ==================================================================
    MODEL = "UNet3plus"

    SAVE_DIR = "./runs_phone"
    """权重保存目录。
       只保存最佳模型，每个 epoch 若刷新最好成绩就覆盖同一个文件：
           <SAVE_DIR>/<MODEL>_best.pth
       不保存中间 checkpoint。"""

    # ==================================================================
    # 2. 数据
    # ==================================================================
    NPY_DIR = "./data/ts/npy"
    TRAIN_LIST = "./data/ts/train.txt"
    VAL_LIST = "./data/ts/val.txt"
    STATS_JSON = "./data/ts/npy/dataset_stats.json"

    K = 5
    """2.5D 堆叠层数（奇数）。
       UNetplus 会自动切到 3（见 K_BY_MODEL），因为它的 ResNet34 骨干
       硬编码 3 通道，用 3 才能加载 ImageNet 预训练。"""

    IMG_SIZE = 256
    NUM_CLASSES = 14          # 背景 + 13 器官

    # ==================================================================
    # 3. 训练
    # ==================================================================
    EPOCHS = 200

    BATCH_SIZE = None
    """None = 按模型自动选（见 BATCH_SIZE_BY_MODEL）。
       手动填一个数字则覆盖分档表。"""

    LR = 3e-4
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 1.0
    AMP = True                # 混合精度，仅 CUDA 生效
    SEED = 42

    # ==================================================================
    # 4. 采样（2.5D 切片怎么选）
    # ==================================================================
    SAMPLES_PER_CASE = 40
    """每个病例每个 epoch 采多少个切片。80 例 × 40 = 3200 个训练样本/epoch"""

    POS_RATIO = 0.75
    """采样时选中「含前景切片」的比例。
       全身 CT 里纯背景切片很多，不加权模型会偏向预测背景。"""

    FOREGROUND_MARGIN = 2
    """前景切片索引前后各扩展几层，避免边缘处漏采样。"""

    # ==================================================================
    # 5. 运行时
    # ==================================================================
    NUM_WORKERS = 4
    PIN_MEMORY = True
    USE_PBAR = True


# ======================================================================
# 每个模型的 batch_size 分档（按参数量，参考 Benchmarks 官方表格）
# ======================================================================
BATCH_SIZE_BY_MODEL = {
    "CMUNeXt":   8,      # 3.14 M
    "UNetplus":  4,      # 26.90 M
    "UNet3plus": 4,      # 26.97 M
    "U_Net":     4,      # 34.52 M
    "AttU_Net":  4,      # 34.87 M
    "CMUNet":    4,      # 49.93 M
}

# ======================================================================
# 每个模型的 K 覆盖（未列出的用 Config.K）
# ======================================================================
K_BY_MODEL = {
    "UNetplus": 3,       # ResNet34 骨干硬编码 3 通道
}


def get_batch_size(cfg, model_name):
    """取最终 batch_size：命令行 > Config.BATCH_SIZE > 分档表 > 默认 4"""
    if cfg.BATCH_SIZE is not None:
        return cfg.BATCH_SIZE
    return BATCH_SIZE_BY_MODEL.get(model_name, 4)


def get_k(cfg, model_name):
    """取最终 K：命令行 > K_BY_MODEL > Config.K"""
    if getattr(cfg, "_k_override", None) is not None:
        return cfg._k_override
    return K_BY_MODEL.get(model_name, cfg.K)


def ensure_dirs(cfg):
    Path(cfg.SAVE_DIR).mkdir(parents=True, exist_ok=True)
    return Path(cfg.SAVE_DIR)
