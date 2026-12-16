#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · 新增文件，不改任何原版】

TotalSegmentator 102 例子集 -> 整卷 npy 缓存

和 MyNet/prepare_data.py 的差别：
    - 只做「预处理」，不做划分（划分交给 split_phone.py，按 study_type 分层）
    - 输出到 MobileSeg/data/ts/npy/
    - 保留每个病例的 depth / fg_z，供 2.5D 采样用

关键实现说明（都是踩过的坑）：
    1. 用 nibabel 读，不用 sitk.ReadImage
       部分病例的 NIfTI 头 direction cosines 不严格正交，ITK 会直接拒绝：
       "ITK only supports orthonormal direction cosines"
       SimpleITK 只在内存 resize 时使用（GetImageFromArray，不经过 NIfTI reader）
    2. 只做 in-plane resize，z 轴不动
       2.5D 只需要 H×W 一致，层间信息由 K 层堆叠提供
    3. 单例容错 + 完整性校验
       任何一个病例读失败都不影响整体，但成功率低于 90% 会拒绝继续

用法（在 MobileSeg/ 目录下）：
    python prepare_data_phone.py \
        --data_root /home/server4090/hmzhang/Totalsegmentator_dataset_small_v201 \
        --out_dir ./data/ts/npy
"""
import json
import argparse
import traceback
from pathlib import Path

import numpy as np
import nibabel as nib
import SimpleITK as sitk

# ---- 13 个腹部器官，label 依次 1..13（0 = 背景）----
ORGANS = [
    "spleen",
    "kidney_right",
    "kidney_left",
    "gallbladder",
    "liver",
    "stomach",
    "pancreas",
    "adrenal_gland_right",
    "adrenal_gland_left",
    "esophagus",
    "duodenum",
    "colon",
    "urinary_bladder",
]
NUM_CLASSES = len(ORGANS) + 1   # 14


def read_volume(path, dtype=np.float32):
    """nibabel 读 NIfTI -> (Z, Y, X) 数组 + spacing"""
    nii = nib.load(str(path))
    arr = np.asanyarray(nii.dataobj)                        # (X, Y, Z)
    arr = np.transpose(arr, (2, 1, 0))                      # -> (Z, Y, X)
    arr = arr.astype(dtype, copy=False)
    spacing = tuple(float(z) for z in nii.header.get_zooms()[:3])
    return np.ascontiguousarray(arr), spacing


def resample_inplane(arr, spacing, out_xy, interpolator, default_value=0):
    """只改 (X,Y) 尺寸，z 不变。direction 用默认 identity"""
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing([float(spacing[0]), float(spacing[1]), float(spacing[2])])
    size = img.GetSize()

    r = sitk.ResampleImageFilter()
    r.SetSize([out_xy, out_xy, size[2]])
    r.SetOutputSpacing([
        size[0] * spacing[0] / out_xy,
        size[1] * spacing[1] / out_xy,
        spacing[2],
    ])
    r.SetInterpolator(interpolator)
    r.SetDefaultPixelValue(default_value)
    r.SetOutputPixelType(img.GetPixelID())
    return sitk.GetArrayFromImage(r.Execute(img))


def stats_from_existing(case, out_dir):
    """已有 npy 时重建 stats（保证 --skip_existing 不会丢病例）"""
    img = np.load(out_dir / f"{case}_img.npy", mmap_mode="r")
    lbl = np.load(out_dir / f"{case}_lbl.npy", mmap_mode="r")

    per_slice_max = np.asarray(lbl.reshape(lbl.shape[0], -1).max(axis=1))
    fg_z = np.where(per_slice_max > 0)[0].tolist()

    cls = set()
    for z in fg_z:
        cls.update(int(v) for v in np.unique(np.asarray(lbl[z])) if v > 0)

    return {
        "case": case,
        "depth": int(img.shape[0]),
        "shape": list(img.shape),
        "classes_present": sorted(cls),
        "fg_slices": len(fg_z),
        "fg_z": fg_z,
    }


def process_case(case_dir, out_dir, size, hu_min, hu_max, skip_existing=False):
    case = case_dir.name
    ct_path = case_dir / "ct.nii.gz"
    if not ct_path.exists():
        print(f"[skip] {case}: no ct.nii.gz")
        return None

    if skip_existing and (out_dir / f"{case}_img.npy").exists() \
            and (out_dir / f"{case}_lbl.npy").exists():
        try:
            st = stats_from_existing(case, out_dir)
            print(f"[reuse] {case}: depth={st['depth']}, fg={st['fg_slices']}")
            return st
        except Exception as e:
            print(f"[warn] {case}: 复用失败 ({e})，重新处理")

    # 1. 读 CT
    ct_arr, spacing = read_volume(ct_path, dtype=np.float32)

    # 2. 合并 13 个器官 mask
    label = np.zeros(ct_arr.shape, dtype=np.uint8)
    missing, broken = [], []
    for idx, name in enumerate(ORGANS, start=1):
        mpath = case_dir / "segmentations" / f"{name}.nii.gz"
        if not mpath.exists():
            missing.append(name)
            continue
        try:
            marr, _ = read_volume(mpath, dtype=np.uint8)
        except Exception as e:
            broken.append(f"{name}({type(e).__name__})")
            continue
        if marr.shape != label.shape:
            missing.append(name)
            continue
        label[marr > 0] = idx

    if missing:
        print(f"[warn] {case} 缺失 {len(missing)}/{len(ORGANS)}: {missing}")
    if broken:
        print(f"[warn] {case} 读失败: {broken}")
    if label.max() == 0:
        print(f"[skip] {case}: 标签全空")
        return None

    # 3. in-plane resize（图线性 / 标签最近邻）
    if size and (ct_arr.shape[1] != size or ct_arr.shape[2] != size):
        ct_arr = resample_inplane(ct_arr, spacing, size, sitk.sitkLinear, -1024)
        label = resample_inplane(label, spacing, size, sitk.sitkNearestNeighbor, 0)

    # 4. HU 裁剪 + 归一化到 uint8
    ct_arr = np.clip(ct_arr, hu_min, hu_max)
    ct_arr = (ct_arr - hu_min) / (hu_max - hu_min)
    img_u8 = (ct_arr * 255.0).round().astype(np.uint8)

    # 5. 存盘
    np.save(out_dir / f"{case}_img.npy", img_u8)
    np.save(out_dir / f"{case}_lbl.npy", label)

    per_slice_max = label.reshape(label.shape[0], -1).max(axis=1)
    fg_z = np.where(per_slice_max > 0)[0].tolist()

    return {
        "case": case,
        "depth": int(img_u8.shape[0]),
        "shape": list(img_u8.shape),
        "spacing": [round(float(s), 4) for s in spacing],
        "missing_organs": missing,
        "broken_masks": broken,
        "classes_present": sorted(int(v) for v in np.unique(label) if v > 0),
        "fg_slices": len(fg_z),
        "fg_z": fg_z,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str,
                    default="/home/server4090/hmzhang/Totalsegmentator_dataset_small_v201")
    ap.add_argument("--out_dir", type=str, default="./data/ts/npy")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--hu_min", type=float, default=-200.0)
    ap.add_argument("--hu_max", type=float, default=300.0)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = sorted(d for d in data_root.iterdir()
                       if d.is_dir() and d.name.startswith("s"))
    print(f"[info] 找到 {len(case_dirs)} 个病例目录：{data_root}")
    print(f"[info] 13 个器官：{ORGANS}")

    all_stats, failed = [], []
    for i, cd in enumerate(case_dirs, 1):
        try:
            st = process_case(cd, out_dir, args.size, args.hu_min, args.hu_max,
                              skip_existing=args.skip_existing)
            if st:
                all_stats.append(st)
        except Exception as e:
            print(f"[ERROR] {cd.name}: {type(e).__name__}: {e}")
            traceback.print_exc()
            failed.append(cd.name)
        if i % 10 == 0:
            print(f"[progress] {i}/{len(case_dirs)}")

    cases = [s["case"] for s in all_stats]
    print(f"\n[info] 成功 {len(cases)} 例，失败 {len(failed)} 例")
    if failed:
        print(f"[info] 失败列表: {failed}")

    n_dirs = len(case_dirs)
    if n_dirs and len(cases) < 0.9 * n_dirs:
        print("=" * 70)
        print(f"[FATAL] 只成功 {len(cases)}/{n_dirs} "
              f"({100.0*len(cases)/n_dirs:.1f}%)，拒绝写 stats。")
        print("        常见原因：--skip_existing 但 npy 不完整 / 路径错 / 部分病例读失败")
        print("=" * 70)
        return

    # 每类覆盖统计
    cls_count = {i: 0 for i in range(1, NUM_CLASSES)}
    for s in all_stats:
        for c in s["classes_present"]:
            cls_count[c] += 1
    print("\n[info] 包含各器官的病例数：")
    for idx, name in enumerate(ORGANS, start=1):
        print(f"   {idx:2d}. {name:22s} {cls_count[idx]:4d}/{len(cases)}")

    stats_path = out_dir / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)
    print(f"\n[done] stats -> {stats_path}")
    print(f"[done] 下一步：python split_phone.py --data_root {data_root}")


if __name__ == "__main__":
    main()
