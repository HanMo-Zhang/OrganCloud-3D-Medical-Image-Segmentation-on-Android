#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · 新增文件，不改原版】

把任意 CT 转成手机 App 能直接推理的裸二进制。
**不需要 ground truth** —— 只输出 volume.bin + meta.json。

用途：
    在 App 上跑自己的 CT（没有标注）。训练集/验证集那套流程要求
    segmentations/ 里有 13 个器官的 nii.gz，纯 CT 走不通；
    这个脚本跳过标签，直接产推理输入。

用法：
    # 1. 单个文件（病例名默认取文件名）
    python trans/case_trans.py --ct /path/to/ct.nii.gz --case mycase01

    # 2. 一个目录（里面所有 *.nii.gz 各算一例）
    python trans/case_trans.py --ct_dir /path/to/cts

    # 3. 追加到已有数据集（App 里会多出这些病例，旧的保留）
    python trans/case_trans.py --ct myct.nii.gz --case mycase01 --out_dir ./dataset_phone

    # 4. 换 HU 窗（默认腹部 -200~300；肺窗可用 -1000~400）
    python trans/case_trans.py --ct lung.nii.gz --case lung01 --hu_min -1000 --hu_max 400

输出（和 dataset_trans.py 完全一致，只是没有 label.bin）：
    <out_dir>/<case>/volume.bin    uint8 [D*H*W]   z-major
    <out_dir>/<case>/meta.json     {case, depth, height, width, num_classes, organs, z_scale, has_gt}

对齐保证：
    HU clip → 归一化 → uint8 的每一步都和 prepare_data_phone.py 逐行一致，
    所以同一个 CT 无论走哪条路径，模型看到的输入完全相同。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from prepare_data_phone import read_volume, resample_inplane, ORGANS, NUM_CLASSES
except Exception as e:                        # pragma: no cover
    print(f"[FATAL] 无法从 prepare_data_phone 导入处理函数：{e}")
    print("        请确认在项目根目录下运行，且已安装 nibabel / SimpleITK")
    sys.exit(1)

try:
    import SimpleITK as sitk
except Exception as e:                        # pragma: no cover
    print(f"[FATAL] 缺少 SimpleITK：{e}")
    sys.exit(1)


def convert_one(ct_path, case, out_root, size, hu_min, hu_max):
    """单个 CT -> volume.bin + meta.json"""
    ct_arr, spacing = read_volume(ct_path, dtype=np.float32)   # (Z,Y,X), spacing=(sx,sy,sz)
    D0, H0, W0 = ct_arr.shape
    sx, sy, sz = spacing

    # ---- 1. in-plane resize（和 prepare_data_phone.py 同一套参数）----
    if size and (H0 != size or W0 != size):
        ct_arr = resample_inplane(ct_arr, spacing, size, sitk.sitkLinear, -1024)

    # ---- 2. HU clip + 归一化到 uint8 ----
    ct_arr = np.clip(ct_arr, hu_min, hu_max)
    ct_arr = (ct_arr - hu_min) / (hu_max - hu_min)
    img_u8 = (ct_arr * 255.0).round().astype(np.uint8)

    D, H, W = img_u8.shape

    # ---- 3. 写盘 ----
    out_case = Path(out_root) / case
    out_case.mkdir(parents=True, exist_ok=True)
    vol_path = out_case / "volume.bin"
    img_u8.tofile(vol_path)

    # ---- 4. 物理间距（z_scale：让手机端按真实比例拉伸 z）----
    sx_after = sx * H0 / size if size else sx
    sy_after = sy * W0 / size if size else sy
    z_scale = sz / ((sx_after + sy_after) / 2.0)

    info = {
        "case": case,
        "depth": int(D),
        "height": int(H),
        "width": int(W),
        "num_classes": NUM_CLASSES,
        "organs": ORGANS,
        "volume_bytes": int(vol_path.stat().st_size),
        "spacing_orig": [round(float(sx), 4), round(float(sy), 4), round(float(sz), 4)],
        "spacing_after": [round(float(sx_after), 4),
                          round(float(sy_after), 4),
                          round(float(sz), 4)],
        "z_scale": round(float(z_scale), 4),
        "has_gt": False,
        "hu_window": [hu_min, hu_max],
        "source": str(ct_path),
    }

    with open(out_case / "meta.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"[ok] {case}: depth={D}, {H}x{W}, "
          f"{vol_path.stat().st_size / 1e6:.1f} MB, z_scale={info['z_scale']}")
    return info


def main():
    ap = argparse.ArgumentParser(
        description="CT -> 手机端推理输入（不需要 ground truth）"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ct", type=str, help="单个 CT 文件（.nii / .nii.gz）")
    src.add_argument("--ct_dir", type=str, help="目录，里面的 CT 各算一例")

    ap.add_argument("--pattern", type=str, default="*.nii.gz",
                    help="--ct_dir 时的文件名模式（默认 *.nii.gz）")
    ap.add_argument("--case", type=str, default=None,
                    help="病例名（--ct 时用；默认取文件名去掉扩展名）")
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "dataset_phone"),
                    help="输出根目录，默认 <项目根>/dataset_phone")
    ap.add_argument("--size", type=int, default=256, help="in-plane resize 边长")
    ap.add_argument("--hu_min", type=float, default=-200.0, help="HU 下限")
    ap.add_argument("--hu_max", type=float, default=300.0, help="HU 上限")
    args = ap.parse_args()

    # ---- 收集输入 ----
    jobs = []       # [(ct_path, case_name)]
    if args.ct:
        p = Path(args.ct)
        if not p.exists():
            print(f"[FATAL] 找不到 {p}")
            return
        case = args.case or p.name.replace(".nii.gz", "").replace(".nii", "")
        jobs.append((p, case))
    else:
        d = Path(args.ct_dir)
        if not d.is_dir():
            print(f"[FATAL] {d} 不是目录")
            return
        files = sorted(d.glob(args.pattern))
        if not files:
            print(f"[FATAL] {d} 下没有匹配 {args.pattern} 的文件")
            return
        for p in files:
            case = p.name.replace(".nii.gz", "").replace(".nii", "")
            jobs.append((p, case))

    print(f"[info] 共 {len(jobs)} 个 CT")
    print(f"[info] 输出到 {args.out_dir}")
    print(f"[info] HU 窗 [{args.hu_min}, {args.hu_max}]，resize {args.size}x{args.size}")
    print(f"[info] 这些病例**没有 GT**，手机端只能推理，不算 Dice / 不能切差异视图")
    print()

    # ---- 逐个转换 ----
    ok, fail = 0, []
    for ct_path, case in jobs:
        try:
            convert_one(ct_path, case, args.out_dir, args.size, args.hu_min, args.hu_max)
            ok += 1
        except Exception as e:
            print(f"[fail] {case}: {type(e).__name__}: {e}")
            fail.append(case)

    print()
    print(f"[done] 成功 {ok} / {len(jobs)}")
    if fail:
        print(f"[warn] 失败 {len(fail)} 个：{fail}")

    # ---- 提示下一步 ----
    print()
    print("下一步：")
    print("  1. 把整个 dataset_phone/ 目录（或单个病例目录）传到手机")
    print("  2. App 里点「导入数据」选择该目录")
    print("  3. 选病例 → 点「推理」")
    print()
    print("  注意：这些病例没有 label.bin，")
    print("        App 会显示「无 GT，跳过 Dice」，「模式」按钮置灰——这是正常的。")


if __name__ == "__main__":
    main()
