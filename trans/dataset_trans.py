#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · trans/ 目录】

数据集转换：服务器 npy -> 手机端可读的裸二进制

⚠ 只处理验证集（val.txt），训练集不导出
   手机端只需要"推理 → 展示"，训练集只有在服务器上训练时才用得到。

输出结构：
    deploy_data/
    ├── s0011/
    │   ├── volume.bin      uint8  [Z, 256, 256]  推理输入（必出）
    │   ├── label.bin       uint8  [Z, 256, 256]  GT（可选，手机端算 Dice 用）
    │   ├── gt_points.bin   uint16 [N, 4]         GT 点云（可选，调 UI 用）
    │   └── meta.json       形状 / 物理间距 / 器官体素统计
    ├── s0058/
    └── index.json          病例清单

为什么 % 要在这里先算一份 GT 点云：
    它**不是**给手机端推理用的（推理结果在手机端自己提点云）。
    用途是让你开发 3D 渲染界面时不用等推理跑完，
    面试时可以并排对比「GT 点云 vs 预测点云」。

用法：
    cd /home/server4090/hmzhang/MobileSeg

    # 先导 3 例试（省时间）
    python trans/dataset_trans.py --max_cases 3 --with_points

    # 导全部 22 例验证集
    python trans/dataset_trans.py --with_points
"""
import argparse
import json
from pathlib import Path

import numpy as np

# trans/ 的上一级就是项目根（MobileSeg/）
ROOT = Path(__file__).resolve().parents[1]

ORGANS = [
    "spleen", "kidney_right", "kidney_left", "gallbladder", "liver",
    "stomach", "pancreas", "adrenal_gland_right", "adrenal_gland_left",
    "esophagus", "duodenum", "colon", "urinary_bladder",
]
NUM_CLASSES = len(ORGANS) + 1


def read_list(p):
    with open(p, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]


def get_physical_spacing(case, data_root, resized_hw):
    """
    resize 之后的物理间距。

    prepare_data_phone.py 只做了 in-plane resize，z 没动，所以：
        spacing_x_after = spacing_x_orig * size_x_orig / resized_hw
        spacing_z_after = spacing_z_orig

    拿不到原始 header 时返回 None（手机端不做 z 拉伸）。
    """
    if not data_root:
        return None
    ct = Path(data_root) / case / "ct.nii.gz"
    if not ct.exists():
        return None
    try:
        import nibabel as nib
        hdr = nib.load(str(ct)).header
        zooms = hdr.get_zooms()[:3]
        shape = hdr.get_data_shape()[:3]
        sx_after = zooms[0] * shape[0] / resized_hw
        sy_after = zooms[1] * shape[1] / resized_hw
        sz_after = zooms[2]
        return [round(float(sx_after), 4),
                round(float(sy_after), 4),
                round(float(sz_after), 4)]
    except Exception as e:
        print(f"[warn] {case}: 读原始 header 失败（{e}），跳过物理间距")
        return None


def extract_surface_points(label, downsample=1):
    """
    label: (Z, H, W) uint8
    返回 (N, 4) uint16：每行 [x, y, z, organ_id]

    用 numpy 向量化做 6 邻域判断，比 Python 循环快两个数量级。
    和手机端 Kotlin 版是同一个算法（那边要逐体素循环）。
    """
    if downsample > 1:
        label = label[::downsample, ::downsample, ::downsample]

    if label.max() == 0:
        return np.zeros((0, 4), dtype=np.uint16)

    padded = np.pad(label, 1, mode="constant", constant_values=0)
    center = padded[1:-1, 1:-1, 1:-1]

    surface = np.zeros(label.shape, dtype=bool)
    for dz, dy, dx in ((1, 0, 0), (-1, 0, 0),
                       (0, 1, 0), (0, -1, 0),
                       (0, 0, 1), (0, 0, -1)):
        nb = padded[1 + dz: padded.shape[0] - 1 + dz,
                    1 + dy: padded.shape[1] - 1 + dy,
                    1 + dx: padded.shape[2] - 1 + dx]
        surface |= (center != nb)
    surface &= (label > 0)

    zz, yy, xx = np.nonzero(surface)
    ids = label[zz, yy, xx]
    return np.stack([xx, yy, zz, ids], axis=1).astype(np.uint16)


def process_one(case, npy_dir, out_dir, data_root, hw, with_points,
                with_label, point_downsample):
    img_p = Path(npy_dir) / f"{case}_img.npy"
    lbl_p = Path(npy_dir) / f"{case}_lbl.npy"
    if not img_p.exists():
        print(f"[skip] {case}: 缺 {img_p.name}")
        return None

    out_case = Path(out_dir) / case
    out_case.mkdir(parents=True, exist_ok=True)

    img = np.load(img_p)                     # (Z, H, W) uint8
    D, H, W = img.shape

    # ---- 1. 推理输入 ----
    vol_path = out_case / "volume.bin"
    img.astype(np.uint8).tofile(vol_path)

    info = {
        "case": case,
        "depth": int(D),
        "height": int(H),
        "width": int(W),
        "num_classes": NUM_CLASSES,
        "organs": ORGANS,
        "volume_bytes": int(vol_path.stat().st_size),
    }

    # ---- 2. 物理间距（手机端按这个比例缩 z，否则器官会变形）----
    sp = get_physical_spacing(case, data_root, hw)
    if sp:
        info["spacing_after"] = sp
        info["z_scale"] = round(sp[2] / ((sp[0] + sp[1]) / 2.0), 4)
    else:
        info["spacing_after"] = None
        info["z_scale"] = 1.0

    # ---- 3. GT 标签（可选）----
    if lbl_p.exists():
        lbl = np.load(lbl_p).astype(np.uint8)
        if with_label:
            lbl.tofile(out_case / "label.bin")
            info["label_bytes"] = int((out_case / "label.bin").stat().st_size)

        counts = np.bincount(lbl.ravel(), minlength=NUM_CLASSES)
        info["organ_voxels"] = {ORGANS[i - 1]: int(counts[i])
                                for i in range(1, NUM_CLASSES)}

        # ---- 4. GT 点云（可选，调 UI 用）----
        if with_points:
            pts = extract_surface_points(lbl, downsample=point_downsample)
            pts.tofile(out_case / "gt_points.bin")
            info["gt_points"] = int(len(pts))
            info["gt_points_bytes"] = int(pts.nbytes)
            info["point_downsample"] = point_downsample

    with open(out_case / "meta.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"[ok] {case}: depth={D}, volume={info['volume_bytes']/1e6:.1f}MB"
          + (f", gt_points={info.get('gt_points', 0)/1e4:.1f}万" if with_points else "")
          + (f", z_scale={info['z_scale']}" if sp else ""))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_list", type=str, default=str(ROOT / "data/ts/val.txt"),
                    help="只用验证集列表；训练集不导出")
    ap.add_argument("--npy_dir", type=str, default=str(ROOT / "data/ts/npy"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "dataset_phone"),
                    help="输出目录，默认 <项目根>/dataset_phone")
    ap.add_argument("--data_root", type=str,
                    default="/home/server4090/hmzhang/Totalsegmentator_dataset_small_v201",
                    help="原始数据集，用来读物理 spacing；传空字符串则跳过")
    ap.add_argument("--hw", type=int, default=256, help="resize 后的边长")
    ap.add_argument("--max_cases", type=int, default=None, help="只导前 N 例")
    ap.add_argument("--with_label", action="store_true", default=True)
    ap.add_argument("--with_points", action="store_true", help="生成 GT 点云")
    ap.add_argument("--point_downsample", type=int, default=1,
                    help="点云降采样倍数（1=全分辨率，2=每2个体素取1个）")
    args = ap.parse_args()

    # ---- 硬性检查：只允许验证集 ----
    val_name = Path(args.val_list).name.lower()
    if "train" in val_name:
        print(f"[FATAL] {args.val_list} 看起来是训练集列表。")
        print("        本脚本只导出验证集（手机端只做推理，不训练）。")
        return

    cases = read_list(args.val_list)
    if args.max_cases:
        cases = cases[:args.max_cases]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"数据来源   : {args.val_list}（验证集）")
    print(f"病例数     : {len(cases)}")
    print(f"npy 目录   : {args.npy_dir}")
    print(f"输出       : {out_dir}")
    print(f"GT 点云    : {args.with_points}（降采样 x{args.point_downsample}）")
    print("=" * 70)

    all_info = []
    for c in cases:
        info = process_one(c, args.npy_dir, out_dir, args.data_root, args.hw,
                           args.with_points, args.with_label, args.point_downsample)
        if info:
            all_info.append(info)

    index = {
        "split": "val",
        "num_cases": len(all_info),
        "num_classes": NUM_CLASSES,
        "organs": ORGANS,
        "height": all_info[0]["height"] if all_info else 0,
        "width": all_info[0]["width"] if all_info else 0,
        "cases": [i["case"] for i in all_info],
        "details": all_info,
    }
    with open(out_dir / "index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    total_mb = sum(i["volume_bytes"] for i in all_info) / 1e6
    print("\n" + "=" * 70)
    print(f"[done] {len(all_info)} 例 -> {out_dir}")
    print(f"[done] volume 总量 {total_mb:.1f} MB")
    print(f"[done] 索引 -> {out_dir/'index.json'}")

    if all_info and "organ_voxels" in all_info[0]:
        print("\n[info] 验证集各器官总体素数：")
        for o in ORGANS:
            n = sum(i.get("organ_voxels", {}).get(o, 0) for i in all_info)
            print(f"   {o:22s} {n/1e6:8.2f} M")
    print("=" * 70)


if __name__ == "__main__":
    main()
