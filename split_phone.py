#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · 新增文件，不改原版 split.py】

固定 80 / 22 划分，按 study_type 分层抽样

为什么分层：
    如果 22 例验证集全来自同一类检查（比如全是 ct abdomen-pelvis），
    那模型在胸部/颈部上的表现完全没被测到，报出来的数字会虚高。

为什么不用 5 折：
    端侧项目需要一组「固定不变的验证集」反复做手机推理对比，
    变动划分会让不同模型的手机端结果失去可比性。

用法（在 MobileSeg/ 目录下）：
    python split_phone.py \
        --data_root /home/server4090/hmzhang/Totalsegmentator_dataset_small_v201 \
        --npy_dir ./data/ts/npy \
        --out_dir ./data/ts \
        --n_val 22 --seed 42
"""
import json
import random
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def load_meta(data_root):
    """读官方 meta.csv（注意分隔符是分号）"""
    p = Path(data_root) / "meta.csv"
    if not p.exists():
        raise FileNotFoundError(f"找不到 {p}")
    df = pd.read_csv(p, sep=";")
    need = {"image_id", "study_type"}
    if not need.issubset(df.columns):
        raise ValueError(f"meta.csv 缺少字段 {need - set(df.columns)}，实际字段：{list(df.columns)}")
    return df


def build_stratum(df, min_per_class=2):
    """
    长尾处理：study_type 里出现次数 < min_per_class 的合并成 'other'
    sklearn 的 stratify 要求每类至少 2 个样本
    """
    cnt = Counter(df["study_type"].fillna("unknown"))
    df = df.copy()
    df["stratum"] = df["study_type"].fillna("unknown").map(
        lambda x: x if cnt[x] >= min_per_class else "other"
    )
    return df


def stratified_split(df, n_val, seed):
    """按 stratum 分层抽 n_val 个进验证集"""
    try:
        from sklearn.model_selection import train_test_split
        train_ids, val_ids = train_test_split(
            df["image_id"].tolist(),
            test_size=n_val,
            stratify=df["stratum"].tolist(),
            random_state=seed,
            shuffle=True,
        )
        return list(train_ids), list(val_ids), "sklearn"
    except ImportError:
        pass
    except ValueError as e:
        print(f"[warn] sklearn stratify 失败（{e}），改用手写分层")

    # ---- 手写分层（无 sklearn 或分层失败时）----
    rng = random.Random(seed)
    by_stratum = defaultdict(list)
    for _, row in df.iterrows():
        by_stratum[row["stratum"]].append(row["image_id"])

    total = len(df)
    # 按比例分配名额，先取整数部分
    quota = {}
    remainders = []
    for s, ids in by_stratum.items():
        exact = n_val * len(ids) / total
        quota[s] = int(exact)
        remainders.append((exact - int(exact), s))
    # 余下的名额按小数部分从大到小分配
    left = n_val - sum(quota.values())
    remainders.sort(reverse=True)
    for _, s in remainders[:left]:
        quota[s] += 1

    val_ids = []
    for s, ids in by_stratum.items():
        k = min(quota.get(s, 0), max(len(ids) - 1, 0))   # 每层至少留 1 个给训练
        picked = rng.sample(ids, k)
        val_ids.extend(picked)

    train_ids = [i for i in df["image_id"] if i not in set(val_ids)]
    return train_ids, val_ids, "manual"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str,
                    default="/home/server4090/hmzhang/Totalsegmentator_dataset_small_v201")
    ap.add_argument("--npy_dir", type=str, default="./data/ts/npy",
                    help="prepare_data_phone.py 的输出目录")
    ap.add_argument("--out_dir", type=str, default="./data/ts")
    ap.add_argument("--n_val", type=int, default=22)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_dir = Path(args.npy_dir)
    if not npy_dir.exists():
        raise FileNotFoundError(f"{npy_dir} 不存在，先跑 prepare_data_phone.py")

    # 只保留「npy 确实存在」的病例
    available = sorted(p.stem.replace("_img", "") for p in npy_dir.glob("*_img.npy"))
    print(f"[info] npy 目录里可用病例：{len(available)}")
    if len(available) < args.n_val + 10:
        raise RuntimeError(f"可用病例太少（{len(available)}），先检查预处理结果")

    df = load_meta(args.data_root)
    df = df[df["image_id"].isin(available)].copy()
    print(f"[info] meta.csv 与 npy 交集：{len(df)}")
    if len(df) != len(available):
        only_npy = sorted(set(available) - set(df["image_id"]))
        print(f"[warn] 这些病例有 npy 但不在 meta.csv 里（将被排除）：{only_npy}")

    df = build_stratum(df)
    print("\n[info] 分层情况（stratum: 总数）：")
    for s, c in sorted(Counter(df["stratum"]).items(), key=lambda x: -x[1]):
        print(f"   {s:40s} {c:3d}")

    train_ids, val_ids, method = stratified_split(df, args.n_val, args.seed)
    print(f"\n[info] 划分方式：{method}")
    print(f"[info] train {len(train_ids)} / val {len(val_ids)}")

    # 写 txt（每行一个 case id，和原版 split.py 的格式一致）
    (out_dir / "train.txt").write_text("\n".join(sorted(train_ids)) + "\n", encoding="utf-8")
    (out_dir / "val.txt").write_text("\n".join(sorted(val_ids)) + "\n", encoding="utf-8")

    # 校验：train / val 是否有交集
    overlap = set(train_ids) & set(val_ids)
    assert not overlap, f"train/val 有重叠：{overlap}"

    # 记录划分依据
    val_df = df[df["image_id"].isin(val_ids)]
    info = {
        "seed": args.seed,
        "method": method,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_total": len(df),
        "val_ids": sorted(val_ids),
        "val_stratum_counts": dict(Counter(val_df["stratum"])),
        "val_study_type_counts": dict(Counter(val_df["study_type"].fillna("unknown"))),
        "organs": None,   # 由 prepare_data_phone 的 dataset_stats.json 提供
    }
    with open(out_dir / "split_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"\n[done] {out_dir/'train.txt'}")
    print(f"[done] {out_dir/'val.txt'}")
    print(f"[done] {out_dir/'split_info.json'}")
    print("\n[info] 验证集覆盖的 study_type：")
    for k, v in sorted(info["val_study_type_counts"].items(), key=lambda x: -x[1]):
        print(f"   {k:42s} {v:2d}")


if __name__ == "__main__":
    main()
