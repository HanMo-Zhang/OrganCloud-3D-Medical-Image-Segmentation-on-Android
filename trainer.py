#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练入口（相当于原版 main.py，拆出 config）

用法：
    python trainer.py
    python trainer.py --model U_Net --epochs 50
    python trainer.py --model CMUNeXt --save_dir ./runs_phone --k 5

输出：
    <SAVE_DIR>/<MODEL>_best.pth        只保存最佳模型，刷新时覆盖同一个文件
    <SAVE_DIR>/<MODEL>_result.json     逐类 Dice + 逐 epoch 历史

关于导入：
    11 个模型的依赖各不相同（TransUnet 需要 ml_collections，SwinUnet 需要 mmcv...），
    所以全部改成「用到时才 import」——缺哪个依赖只影响那个模型，
    训其他模型完全不受影响。
"""
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_phone import Config, get_batch_size, get_k, ensure_dirs
from src.dataloader.dataset_phone import SliceDataset25D, load_meta, read_list
from src.utils.losses_phone import build_loss
from src.utils.metrics_phone import DiceMeter

# 器官名（和 prepare_data_phone.py 保持一致）
ORGANS = [
    "spleen", "kidney_right", "kidney_left", "gallbladder", "liver",
    "stomach", "pancreas", "adrenal_gland_right", "adrenal_gland_left",
    "esophagus", "duodenum", "colon", "urinary_bladder",
]

SUPPORTED_MODELS = [
    "U_Net", "AttU_Net", "UNetplus", "UNet3plus", "CMUNet", "CMUNeXt",
]


# ----------------------------------------------------------------------
# 进度条
# ----------------------------------------------------------------------
try:
    from tqdm import tqdm as _tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    _tqdm = None


class _DummyPbar:
    def __init__(self, it, **kw):
        self.it = it

    def __iter__(self):
        return iter(self.it)

    def set_postfix(self, *a, **k):
        pass

    def close(self):
        pass


def make_pbar(it, enabled=True, **kw):
    if enabled and HAS_TQDM:
        return _tqdm(it, **kw)
    return _DummyPbar(it)


# ----------------------------------------------------------------------
# 模型构建：全部延迟导入，缺依赖只影响当前模型
# ----------------------------------------------------------------------
def build_model(name, num_classes, in_ch, img_size=256):
    from src.utils.models_phone import instantiate_model
    return instantiate_model(name, num_classes, in_ch, img_size)


# ----------------------------------------------------------------------
# 参数
# ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default=None, choices=SUPPORTED_MODELS)
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--k", type=int, default=None, help="2.5D 层数（奇数）")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_pbar", action="store_true")
    return p.parse_args()


def apply_overrides(cfg, a):
    if a.model is not None:
        cfg.MODEL = a.model
    if a.save_dir is not None:
        cfg.SAVE_DIR = a.save_dir
    if a.epochs is not None:
        cfg.EPOCHS = a.epochs
    if a.batch_size is not None:
        cfg.BATCH_SIZE = a.batch_size
    if a.lr is not None:
        cfg.LR = a.lr
    if a.k is not None:
        cfg._k_override = a.k
    if a.seed is not None:
        cfg.SEED = a.seed
    if a.num_workers is not None:
        cfg.NUM_WORKERS = a.num_workers
    if a.no_amp:
        cfg.AMP = False
    if a.no_pbar:
        cfg.USE_PBAR = False
    return cfg


# ----------------------------------------------------------------------
# 单 epoch
# ----------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device,
                    use_amp, use_pbar, epoch, total_epochs, grad_clip):
    model.train()
    run_loss, nb = 0.0, 0

    pbar = make_pbar(loader, enabled=use_pbar,
                     desc=f"ep {epoch:3d}/{total_epochs}",
                     ncols=110, leave=False, dynamic_ncols=True, mininterval=0.3)
    for batch in pbar:
        img = batch["image"].to(device, non_blocking=True)     # (B,K,H,W)
        lbl = batch["label"].to(device, non_blocking=True)     # (B,H,W) int64

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(img)                                # (B,C,H,W)
            loss = criterion(logits, lbl)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        run_loss += float(loss.detach())
        nb += 1
        pbar.set_postfix({"loss": f"{run_loss / nb:.4f}",
                          "lr": f"{optimizer.param_groups[0]['lr']:.1e}"})
    pbar.close()
    return run_loss / max(nb, 1)


@torch.no_grad()
def evaluate(model, loader, num_classes, device, use_amp, use_pbar):
    model.eval()
    meter = DiceMeter(num_classes)

    pbar = make_pbar(loader, enabled=use_pbar, desc="  val",
                     ncols=110, leave=False, dynamic_ncols=True, mininterval=0.3)
    for batch in pbar:
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(img)
        meter.update(logits.argmax(dim=1), lbl)
    pbar.close()
    return meter.compute()      # (num_classes,)，含背景，可能含 nan


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main():
    cfg = apply_overrides(Config(), parse_args())
    model_name = cfg.MODEL
    k = get_k(cfg, model_name)
    batch_size = get_batch_size(cfg, model_name)

    torch.manual_seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_dir = ensure_dirs(cfg)

    print("=" * 78)
    print(f"  模型          : {model_name}")
    print(f"  输入          : (1, {k}, {cfg.IMG_SIZE}, {cfg.IMG_SIZE})   2.5D K={k}")
    print(f"  类别          : {cfg.NUM_CLASSES}")
    print(f"  batch / epoch : {batch_size} / {cfg.EPOCHS}")
    print(f"  lr / wd       : {cfg.LR:.1e} / {cfg.WEIGHT_DECAY:.1e}")
    print(f"  amp / seed    : {cfg.AMP} / {cfg.SEED}")
    print(f"  保存目录      : {save_dir}")
    print(f"  device        : {device}"
          + (f" | {torch.cuda.get_device_name(0)}" if device.type == "cuda" else ""))
    print("=" * 78)

    # ---- 数据 ----
    stats = load_meta(cfg.STATS_JSON)
    train_cases = read_list(cfg.TRAIN_LIST)
    val_cases = read_list(cfg.VAL_LIST)
    print(f"[data ] train {len(train_cases)} 例 | val {len(val_cases)} 例")

    ds_tr = SliceDataset25D(train_cases, cfg.NPY_DIR, stats, k=k, mode="train",
                            samples_per_case=cfg.SAMPLES_PER_CASE,
                            pos_ratio=cfg.POS_RATIO, fg_margin=cfg.FOREGROUND_MARGIN,
                            seed=cfg.SEED)
    ds_va = SliceDataset25D(val_cases, cfg.NPY_DIR, stats, k=k, mode="val")

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,
                       num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY,
                       drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False,
                       num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY)
    print(f"[data ] train {len(ds_tr)} samples/epoch | val {len(ds_va)} slices")

    # ---- 模型 ----
    model = build_model(model_name, cfg.NUM_CLASSES, k, cfg.IMG_SIZE).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[model] params = {n_par / 1e6:.3f} M")

    # ---- 训练组件 ----
    criterion = build_loss(cfg.NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR,
                                  weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
    use_amp = cfg.AMP and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    use_pbar = cfg.USE_PBAR

    # ---- 只保留一个最佳权重文件，每次刷新就覆盖 ----
    best_path = save_dir / f"{model_name}_best.pth"
    best_dice = -1.0
    history = []

    for epoch in range(1, cfg.EPOCHS + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(model, dl_tr, criterion, optimizer, scaler,
                                  device, use_amp, use_pbar, epoch, cfg.EPOCHS,
                                  cfg.GRAD_CLIP)
        scheduler.step()

        dice = evaluate(model, dl_va, cfg.NUM_CLASSES, device, use_amp, use_pbar)
        fg = dice[1:]
        mean_dice = float(np.nanmean(fg)) if np.any(~np.isnan(fg)) else 0.0

        improved = mean_dice > best_dice
        if improved:
            best_dice = mean_dice
            torch.save(model.state_dict(), best_path)   # 覆盖同一个文件

        history.append({
            "epoch": epoch,
            "loss": tr_loss,
            "mean_dice": mean_dice,
            "per_class_dice": [None if np.isnan(v) else float(v) for v in fg],
        })

        print(f"  ep {epoch:3d}/{cfg.EPOCHS} | loss {tr_loss:.4f} | "
              f"mDice {mean_dice:.4f} | {time.time()-t0:6.1f}s"
              + ("  *best(saved)" if improved else ""))

    # ---- 最终结果 ----
    final_dice = np.array([v if v is not None else np.nan
                           for v in history[-1]["per_class_dice"]])
    result = {
        "model": model_name,
        "k": k,
        "batch_size": batch_size,
        "params_M": round(n_par / 1e6, 3),
        "best_mean_dice": best_dice,
        "best_weight": str(best_path),
        "final_epoch_dice": {
            ORGANS[i]: (None if np.isnan(final_dice[i]) else float(final_dice[i]))
            for i in range(len(ORGANS))
        },
        "history": history,
    }
    result_path = save_dir / f"{model_name}_result.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 78)
    print(f"[done] 最佳 mDice = {best_dice:.4f}")
    print(f"[done] 权重 -> {best_path}  (只此一份，训练中不断覆盖)")
    print(f"[done] 结果 -> {result_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
