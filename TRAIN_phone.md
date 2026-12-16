# 训练侧完整流程

> 从 TotalSegmentator CT 原始数据，到手机可直接加载的 ONNX 模型 + 裸二进制数据。
> 本文档覆盖 **数据准备 → 划分 → 训练 → 导出** 四个阶段的每一步。

配套阅读：[`README_phone.md`](README_phone.md)（总览）、[`Android/README.md`](Android/README.md)（App 侧）

---

## 目录

1. [环境搭建](#1-环境搭建)
2. [数据集](#2-数据集)
3. [数据预处理](#3-数据预处理-prepare_data_phonepy)
4. [训练/验证划分](#4-训练验证划分-split_phonepy)
5. [训练](#5-训练-trainerpy)
6. [ONNX 导出](#6-onnx-导出-transweight_transpy)
7. [验证集数据导出](#7-验证集数据导出-transdataset_transpy)
8. [转换自己的 CT（无 GT）](#8-转换自己的-ct无-gt-transcase_transpy)
9. [设计决策](#9-设计决策)
10. [常见问题](#10-常见问题)

---

## 1. 环境搭建

> 这是 [`README_phone.md` §2](README_phone.md#2-前置条件) 的详细展开版，
> 只做一遍就行，不用重复执行。

### 1.1 创建 conda 环境

```bash
conda create -n umamba python=3.10 -y
conda activate umamba
```

> ⚠️ **Python 必须是 3.10** —— 3.8 装不上 `numpy==1.26.4`（1.26 要求 ≥ 3.9）。

**PyTorch**（按你机器实际的 CUDA 版本选一行）：

```bash
# CUDA 11.8（RTX 30/40 系列、A100 都行）
pip install torch==2.0.1 torchvision==0.8.2 --index-url https://download.pytorch.org/whl/cu118

# 其他 CUDA / CPU 版：https://pytorch.org/get-started/previous-versions/
# CPU 版（导出 ONNX 完全够用，训练会很慢）
# pip install torch==2.0.1 torchvision==0.8.2 --index-url https://download.pytorch.org/whl/cpu
```

查看本机 CUDA 版本：

```bash
nvidia-smi        # 右上角 "CUDA Version: xx.x"
```

### 1.2 安装依赖

```bash
# ⚠️ 这 4 个版本是一组，动任何一个都会炸（见 9.1）
pip install numpy==1.26.4 onnx==1.16.2 ml_dtypes==0.3.2 onnxruntime==1.17.3

# 医学影像 IO
pip install nibabel SimpleITK

# 训练辅助
pip install scikit-learn tqdm tensorboard
```

**不需要**（如果误装请卸载）：

| 包 | 为什么不要 |
|---|---|
| `albumentations` | 本项目**完全不做数据增强**，代码里已移除所有 `AUG_*` 配置 |
| `tensorflow` / `tflite` | 已放弃 TFLite 路线，只做 ONNX |
| `onnxruntime-gpu` | 只需要 CPU 版做数值校验，GPU 版会和 CUDA 版本打架 |

### 1.3 验证环境

```bash
python -c "
import torch, numpy, onnx, onnxruntime
print('torch     ', torch.__version__, 'cuda', torch.cuda.is_available())
print('numpy     ', numpy.__version__)
print('onnx      ', onnx.__version__)
print('ort       ', onnxruntime.__version__)
print('gpu       ', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')
"
```

期望输出：

```
torch      2.0.1 cuda True
numpy      1.26.4
onnx       1.16.2
ort        1.17.3
gpu        NVIDIA GeForce RTX 4090
```

---

## 2. 数据集

**TotalSegmentator**（`small v2.0.1` 子集），13 个腹部器官 + 背景 = 14 类。

```
Totalsegmentator_dataset_small_v201/
├── meta.csv                       # 官方元数据（⚠️ 分隔符是分号，不是逗号）
└── s0058/
    ├── ct.nii.gz                  # CT 体积
    └── segmentations/
        ├── spleen.nii.gz
        ├── kidney_right.nii.gz
        └── ... (13 个器官各一个)
```

**13 个器官及类别索引**：

| idx | 器官 | idx | 器官 | idx | 器官 |
|---|---|---|---|---|---|
| 0 | 背景 | 5 | liver | 10 | esophagus |
| 1 | spleen | 6 | stomach | 11 | duodenum |
| 2 | kidney_right | 7 | pancreas | 12 | colon |
| 3 | kidney_left | 8 | adrenal_gland_right | 13 | urinary_bladder |
| 4 | gallbladder | 9 | adrenal_gland_left | | |

---

## 3. 数据预处理 `prepare_data_phone.py`

把 NIfTI 转成紧凑的 `.npy`，后续训练全部走内存映射，比每次读 `.nii.gz` 快一到两个数量级。

```bash
python prepare_data_phone.py \
    --data_root $DATA_ROOT \
    --out_dir   ./data/ts/npy
```

> `$DATA_ROOT` 是你自己的数据集路径（结构见 [`README_phone.md` §2.4](README_phone.md#24-数据集获取)）。
> 后面的命令都沿用这个变量。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data_root` | `REQUIRED` | TotalSegmentator 数据集根目录 |
| `--out_dir` | `./data/ts/npy` | 输出目录 |
| `--size` | `256` | XY 平面 resize 后的边长（Z 保持原样） |
| `--hu_min` | `-200.0` | HU 下限（低于此值当软组织边界） |
| `--hu_max` | `300.0` | HU 上限（骨头/金属不影响腹部器官） |
| `--skip_existing` | off | 已有 `.npy` 就跳过（会重建 stats，见下） |

**处理步骤**：

```
ct.nii.gz
   │  nibabel 读 → (Z, Y, X) float32 + spacing
   ▼
HU clip 到 [-200, 300]     ← 腹部器官的有效 HU 范围很窄
   │
   ▼
XY resize 到 256×256         ← Z 不动，保留层间距
   │  SimpleITK（只在内存里用，不落地）
   ▼
归一化 (x - hu_min) / (hu_max - hu_min)  →  [0, 1]
   │
   ▼
s0058_img.npy  float32 (Z, 256, 256)
s0058_lbl.npy  uint8   (Z, 256, 256)   13 个器官 one-hot 合并成单通道
```

同时写 `dataset_stats.json`（全局 mean/std，**只统计训练集**，验证集不参与）。

> **`--skip_existing` 的坑**：早期版本在跳过已有 npy 时直接 `return None`，导致
> 病例被上游过滤掉，`folds.json` 只剩 11 例。现在改为调用 `_stats_from_existing()`
> 重建统计量，并在最后校验成功率 < 90% 时直接 `[FATAL]` 退出。

**输出校验**：

```bash
ls data/ts/npy/*_img.npy | wc -l        # 应该是 102
python -c "
import json; d=json.load(open('data/ts/npy/dataset_stats.json'))
print('cases:', d['num_cases'], 'mean:', d['mean'], 'std:', d['std'])
"
```

---

## 4. 训练/验证划分 `split_phone.py`

**不是 5 折交叉验证**，而是固定 80/22 的单次划分，按 `study_type` 分层，`seed=42` 保证可复现。

```bash
python split_phone.py --n_val 22 --seed 42
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data_root` | 环境变量或必需 | 数据集根目录（读 `meta.csv`） |
| `--npy_dir` | `./data/ts/npy` | 只划入已有 npy 的病例 |
| `--out_dir` | `./data/ts` | 输出 `train.txt` / `val.txt` / `split_info.json` |
| `--n_val` | `22` | 验证集病例数 |
| `--seed` | `42` | 随机种子 |

**分层策略**：

```
读取 meta.csv 的 study_type 列
   │
   ├─ 某类出现次数 >= 2  → 作为独立 stratum
   └─ 某类出现次数  < 2  → 合并进 "other"
   │
   ▼
每个 stratum 按比例抽 n_val 个进验证集
   │
   ▼
train 79 / val 22   （共 101 例进入划分）
```

> `sklearn.model_selection.train_test_split` 不可用时，脚本会自动降级到手写的
> 分层抽样实现，保证流程不中断。

**输出**：

```bash
$ cat data/ts/train.txt | wc -l      # 79
$ cat data/ts/val.txt   | wc -l      # 22
$ cat data/ts/split_info.json
{
  "n_train": 79,
  "n_val": 22,
  "seed": 42,
  "strata": {...}
}
```

---

## 5. 训练 `trainer.py`

```bash
# 默认 CMUNeXt，200 epoch
python trainer.py

# 换模型
python trainer.py --model U_Net --epochs 50

# 调整 K（2.5D 层数，必须奇数）
python trainer.py --model CMUNeXt --k 7

# 关掉 AMP（排查数值问题时）
python trainer.py --no_amp
```

### 5.1 命令行参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `CMUNeXt` | 6 选 1，见下表 |
| `--save_dir` | `./runs_phone` | 权重输出目录 |
| `--epochs` | `200` | |
| `--batch_size` | `None` | None = 按模型自动分档 |
| `--lr` | `3e-4` | AdamW 初始学习率 |
| `--k` | `None` | 覆盖 `K_BY_MODEL` |
| `--seed` | `42` | |
| `--num_workers` | `4` | |
| `--no_amp` | off | 禁用混合精度 |
| `--no_pbar` | off | 关闭进度条（写日志文件时用） |

### 5.2 六个模型

| 模型 | 参数量 | batch_size | K | 备注 |
|---|---|---|---|---|
| **CMUNeXt** | 3.15 M | 8 | 5 | 默认，最快最轻 |
| UNetplus | 26.90 M | 4 | **3** | ResNet34 骨干硬编码 3 通道 |
| UNet3plus | 26.97 M | 4 | 5 | |
| U_Net | 34.52 M | 4 | 5 | |
| AttU_Net | 34.87 M | 4 | 5 | |
| CMUNet | 49.93 M | 4 | 5 | |

**只保留这 6 个**的原因：全部是纯卷积，无 Transformer / attention 算子，ONNX 导出后
算子集干净（`Conv / BatchNorm / Relu / Erf / Mul / Div / Resize / MaxPool / Concat`），
端侧推理不会因算子不支持被切子图。

> ⚠️ **UNetplus 的 K 必须是 3**：它的 ResNet34 骨干网络第一层硬编码 3 通道，
> 用 K=3 才能加载 ImageNet 预训练权重。代码里通过 `K_BY_MODEL` 自动处理。

### 5.3 2.5D 采样策略

真 3D 训练在端侧不可行（`128³` patch 的 working set ≈ 280 MB），改用 2.5D：
**取连续 K 张切片在通道维拼接**，模型仍是 2D 卷积。

```
病例 Z=325 层
   │
   ├─ 随机采样 40 个中心层（SAMPLES_PER_CASE=40）
   │     │
   │     ├─ 75% 概率从「含前景的层」里选（POS_RATIO=0.75）
   │     └─ 25% 概率从全部层里选
   │     │
   ▼
以该层为中心取 [z-2, z-1, z, z+1, z+2] 共 5 层
   │  超出边界用 edge padding（复制首尾层，不补 0）
   ▼
(5, 256, 256)  →  模型输入
```

**为什么 `POS_RATIO=0.75`**：全身 CT 里纯背景切片占比很高（肺尖、下肢），
不加权模型会学会"全预测背景"，Dice 看起来还行但器官全是空的。

### 5.4 损失与优化

```python
Loss   = DiceCELoss(num_classes=14, ce_weight=0.5, dice_weight=0.5, include_background=False)
          # Dice 只管前 13 类，背景不参与 → 避免背景体素过多主导梯度

Optim  = AdamW(lr=3e-4, weight_decay=1e-4)
Sched  = CosineAnnealingLR(T_max=EPOCHS)
Clip   = grad_norm <= 1.0
AMP    = True（仅 CUDA）
```

### 5.5 权重保存

**每个 epoch 只在刷新最好成绩时覆盖同一个文件**，不留 checkpoint 堆积：

```
runs_phone/
└── CMUNeXt_best.pth      ← 始终只有这一个
```

判断"最好"的标准是**验证集前景平均 Dice**（不含背景）。

### 5.6 训练输出示例

```
Epoch   1/200 | loss 1.2841 | val_dice 0.1873 | 5.4s | best ↑
Epoch   2/200 | loss 0.9842 | val_dice 0.3241 | 5.3s | best ↑
...
Epoch 200/200 | loss 0.1423 | val_dice 0.8234 | 5.4s
```

---

## 6. ONNX 导出 `trans/weight_trans.py`

```bash
# 导出 CMUNeXt
python trans/weight_trans.py --model CMUNeXt

# 指定 checkpoint 和输出目录
python trans/weight_trans.py \
    --model CMUNeXt \
    --ckpt ./runs_phone/CMUNeXt_best.pth \
    --out_dir ./deploy
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `CMUNeXt` | 必须和训练时一致 |
| `--ckpt` | `./runs_phone/<MODEL>_best.pth` | |
| `--out_dir` | `./deploy` | |
| `--k` | `None` | 覆盖 `K_BY_MODEL` |
| `--size` | `256` | 输入边长 |
| `--num_classes` | `None` | 覆盖 `NUM_CLASSES` |

**脚本做的三件事**：

1. **`check_deps()`** —— 前置检查 `onnx` / `onnxruntime` / `ml_dtypes` 版本是否匹配，不匹配直接给出 `pip install` 命令
2. **`check_ops()`** —— 遍历 ONNX 计算图统计算子，对照 `RISKY_OPS` 名单标记风险算子
3. **`verify_numeric()`** —— 用 ORT 加载导出的模型跑一遍，和 PyTorch 输出比对 argmax 一致率

**输出**：

```
deploy/
├── CMUNeXt.onnx                 12.72 MB  (12.13 MiB)
├── U_Net.onnx                  138.07 MB  (131.68 MiB)
├── UNet3plus.onnx              108.01 MB  (103.00 MiB)
└── CMUNeXt_export_info.json     {model, k, num_classes, params_M, ops, ort, verify}
```

> ⚠️ **导出后一定要核对文件大小**。
> 脚本里的 `onnx_size_MB` 是**十进制 MB**（`/1e6`），`ls -lh` 显示的是 **MiB**，
> 两个数字对不上是正常的（12.72 MB = 12.13 MiB）。
> 但如果哪个 onnx 只有记录值的 1/5，那就是拷贝中断被截断了 ——
> 加载时会报 `ORT_INVALID_PROTOBUF`（本项目遇到过：U_Net 的 onnx 只传了一半，28 MB 而不是 138 MB）。

**算子统计（CMUNeXt）**：

```
Conv 44 | Erf 33 | Mul 66 | Div 33 | BatchNormalization 33
Relu 10 | MaxPool 4 | Resize 4 | Concat 4 | Add 40 | Constant 103
```

> **没有 Conv3D**，这是 2.5D 方案的关键收益 —— Conv3D 在 XNNPACK / GPU delegate
> 上都不支持，QNN 也只有 HTP-FP16 能跑，量化到 int8 会失败。

**数值校验指标**：argmax 一致率应 > 99.9%。如果低于 99%，说明导出有问题
（常见原因：忘了 `model.eval()`、输入归一化参数不一致）。

---

## 7. 验证集数据导出 `trans/dataset_trans.py`

把验证集转成手机端可直接 mmap 的裸二进制。

```bash
# 只导验证集（硬性约束，见下）
python trans/dataset_trans.py

# 顺带生成 GT 点云（用于和预测点云对比）
python trans/dataset_trans.py --with_points

# 只导前 3 例做调试
python trans/dataset_trans.py --max_cases 3
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--val_list` | `data/ts/val.txt` | **只接受验证集列表** |
| `--npy_dir` | `data/ts/npy` | |
| `--out_dir` | `dataset_phone` | |
| `--data_root` | `REQUIRED`（要读 nii header 拿 spacing） | |
| `--hw` | `256` | resize 后的边长 |
| `--max_cases` | `None` | 只导前 N 例 |
| `--with_label` | **默认 True** | 导出 GT label（算 Dice 用）。加 `--no-with_label` 可关掉 |
| `--with_points` | off | 额外生成 GT 点云 |
| `--point_downsample` | `1` | 1=每点都保留，N=N 个里取 1 个 |

> 🔒 **硬性约束**：脚本会检查 `--val_list` 的文件名，只要包含 `train` 就直接拒绝执行。
> 这是为了防止把训练集数据泄漏到演示数据里。

**什么时候不带 `label.bin`**：

`label.bin` 是**可选**的。手机 App 对两种情况都支持（没有 GT 时只是不算 Dice、
不能切换金标准/差异视图，推理和点云渲染完全不受影响）。

如果只想在客户数据上做纯推理演示，可以用 `--no-with_label` 省一半体积：

```bash
python trans/dataset_trans.py --no-with_label
# 每例从 42 MB 降到 21 MB
```

**输出结构**：

```
dataset_phone/
├── index.json                    {cases: [...], num_classes: 14, hw: 256}
└── s0058/
    ├── volume.bin    float32  Z*256*256   z-major 排列，可直接 ByteBuffer mmap
    ├── label.bin     uint8    Z*256*256   GT
    ├── gt_points.bin float32  N*6         [x,y,z,r,g,b]（--with_points 时才有）
    └── meta.json     {case, depth, height, width, num_classes, organs, z_scale}
```

**`z_scale` 是什么**：从 NIfTI header 读出的 `spacing[2] / spacing[0]`，因为 XY 被
resize 到 256 后，Z 方向的物理间距没变。渲染点云时 `z *= z_scale` 才能还原真实比例，
否则肝脏会被拉成"薄饼"。

---

## 8. 转换自己的 CT（无 GT）`trans/case_trans.py`

前面的 `dataset_trans.py` 依赖验证集 npy，而 **npy 是由 `prepare_data_phone.py` 生成的，
后者硬性要求 `segmentations/` 里有 13 个器官的 nii.gz**。

所以拿到一份**没有标注的新 CT** 时，上面两条路都走不通。用 `case_trans.py` 直接转：

```bash
# 单个文件
python trans/case_trans.py --ct /path/to/ct.nii.gz --case mycase01

# 一个目录（里面所有 *.nii.gz 各算一例）
python trans/case_trans.py --ct_dir /path/to/cts

# 换 HU 窗（默认腹部 -200~300；肺窗用 -1000~400）
python trans/case_trans.py --ct lung.nii.gz --case lung01 --hu_min -1000 --hu_max 400
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ct` / `--ct_dir` | 二选一必填 | 单个文件 或 整个目录 |
| `--pattern` | `*.nii.gz` | `--ct_dir` 时的文件名模式 |
| `--case` | 文件名 | 病例名（`--ct` 时用） |
| `--out_dir` | `dataset_phone` | 输出根目录，可直接追加到已有数据集 |
| `--size` | `256` | in-plane resize 边长 |
| `--hu_min` / `--hu_max` | `-200` / `300` | HU 窗 |

**输出**（和 `dataset_trans.py` 完全一致，只是少了 `label.bin`）：

```
dataset_phone/mycase01/
├── volume.bin    uint8  D*H*W    z-major
└── meta.json     {..., "has_gt": false, "z_scale": 1.234}
```

**为什么能保证和训练时一致**：

脚本直接 `from prepare_data_phone import read_volume, resample_inplane`，
再走同样的 `np.clip → 归一化 → ×255 → uint8`，所以同一个 CT 无论走哪条路径，
模型看到的输入**逐字节相同**。

### 8.1 无 GT 时 App 的行为

**不会崩，功能降级**：

| 功能 | 有 GT | 无 GT |
|---|---|---|
| 推理 | ✅ | ✅ |
| 点云渲染 | ✅ | ✅ |
| 器官筛选 | ✅ | ✅ |
| 平均 / 逐类 Dice | ✅ | ❌ 状态栏显示「无 GT，跳过 Dice」 |
| 体素准确率、多分/漏分 | ✅ | ❌ |
| 「模式」按钮（预测/金标准/差异） | ✅ | ❌ 置灰 + 点击弹窗说明 |

App 有 7 道防线确保不崩：

1. `VolumeLoader.loadLabelChecked()` 文件不存在 → 返回 `null` + 原因
2. `label.bin` 大小不符 → 返回 `null` + 具体字节数
3. `startPipeline()` 分支处理，状态栏写明原因
4. `cycleMode()` 弹窗说明为什么不能切换
5. `rebuildPointCloud()` 自动退回预测模式
6. `PointCloudExtractor.extract()` 内部 `hasGt` 判断，退化成纯预测
7. 导入时告知「含金标准，可算 Dice」/「无金标准，只能推理」

### 8.2 用 `--no-with_label` 省体积

如果只是纯推理演示，`dataset_trans.py` 可以不带 GT，每例体积减半：

```bash
python trans/dataset_trans.py --no-with_label
# 每例从 42 MB 降到 21 MB（22 例省 460 MB）
```

> `--with_label` 用的是 `argparse.BooleanOptionalAction`，默认开启，
> 加 `--no-with_label` 关闭。

---

## 9. 设计决策

### 8.1 为什么用 2.5D 而不是真 3D

| 维度 | 真 3D | 2.5D (K=5) |
|---|---|---|
| 输入 | `(1, 128, 128, 128)` | `(1, 5, 256, 256)` |
| Working set | **≈ 280 MB** | ≈ 20 MB |
| 边缘设备 L2 | 通常 1–4 MB，远超 | 同样超，但差一个数量级 |
| Conv3D 支持 | XNNPACK ❌ / GPU delegate ❌ / QNN 仅 FP16 | 不用 Conv3D ✅ |
| 文献支撑 | 5 项研究 | **12 项研究**（31 项系统综述里的占比） |

### 8.2 为什么只做 ONNX

TFLite 路线在一个星期里遇到三个阻塞问题：

1. `tensorflow` 和 `numpy==1.26.4` 冲突，装 `numpy2` 又会让 `onnx` 无法导入
2. TFLite 转换器对 `Erf` 算子支持不完整，需要手动替换成近似实现
3. 转换过程中出现过 numpy 版本检查的死锁（进程挂住不退出）

ONNX 路线的优势：ORT Android 对 `Erf` 原生支持，opset 13 覆盖全部算子，
且 `verify_numeric()` 能在服务器上就验证端侧能否加载。

### 8.3 为什么完全不做数据增强

- 数据量本身足够（79 例 × 40 切片 = 3160 样本/epoch，共 200 epoch）
- 腹部 CT 的几何结构固定，翻转/旋转会破坏解剖语义（肝在右、脾在左）
- 增强带来的收益低于引入 `albumentations` 的依赖复杂度

### 8.4 为什么只保存 best 权重

早期版本每个 epoch 存一个 checkpoint，200 epoch 就是 200 × 12 MB ≈ 2.4 GB，
而且大多数中间权重没有任何用处。现在只在刷新最好成绩时覆盖同一个文件。

---

## 10. 常见问题

### 9.1 numpy / onnx 版本冲突

```
ValueError: module compiled against NumPy C-API 0x12 but running 0x11
```

**根因**：`onnx` 是用 numpy 2.x 编译的 wheel，但 `torch 2.0.1` 只支持 numpy 1.x。

**修复**：四个包必须一起锁死，单独降级任何一个都不行。

```bash
pip uninstall -y numpy onnx onnxruntime ml_dtypes
pip install numpy==1.26.4 onnx==1.16.2 ml_dtypes==0.3.2 onnxruntime==1.17.3
```

### 9.2 `ITK only supports orthonormal direction cosines`

**根因**：TotalSegmentator 的部分 NIfTI 文件 direction 矩阵不正交（含微小旋转），
SimpleITK 读取时直接拒绝。

**修复**：改用 `nibabel` 读（它不校验正交性），SimpleITK 只在内存里做 resize：

```python
import nibabel as nib
img = nib.load(str(path))                      # 不抛异常
arr = np.asanyarray(img.dataobj).astype(np.float32)
spacing = img.header.get_zooms()
```

### 9.3 `ModuleNotFoundError: ml_collections` / `timm` / `einops`

**根因**：原版 `main.py` 在文件顶部 import 了所有模型，包括 TransUnet、Mobile_U_ViT
这些依赖 `ml_collections` 的 Transformer 架构。

**修复**：`src/utils/models_phone.py` 改成**延迟导入**，每个模型分支里才 import：

```python
if name == "U_Net":
    from src.network.conv_based.U_Net import U_Net
    return U_Net(...)
elif name == "CMUNeXt":
    from src.network.conv_based.CMUNeXt import CMUNeXt
    ...
```

### 9.4 `expected input[8,5,256,256] to have 3 channels`

**根因**：`CMUNeXt.py` 里的工厂函数 `cmunext(input_channel=..., num_classes=...)`
内部硬编码了 `input_channel=3, num_classes=1`，传参无效。

**修复**：绕过工厂函数，直接实例化类：

```python
model = CMUNeXt(
    input_channel=in_ch,          # 5
    num_classes=num_classes,      # 14
    dims=[16, 32, 128, 160, 256],
    depths=[1, 1, 1, 3, 1],
    kernels=[3, 3, 7, 7, 7],
)
```

### 9.5 `Module onnx is not installed`

**根因**：`torch 2.0.1` 的 `torch.onnx.export` 内部走 `_add_onnxscript_fn`，
把 `onnx` 当成硬依赖，即使只用旧版 exporter 也会检查。

**修复**：`pip install onnx`，`weight_trans.py` 已加 `check_deps()` 前置检查。

### 9.6 训练时 `folds.json` 只有 11 例

**根因**：`prepare_data_phone.py --skip_existing` 在跳过已有 npy 时返回 `None`，
被上游 `filter` 掉了。

**修复**：加 `_stats_from_existing()` 从已有 npy 重建统计量；并在最后校验
成功率 < 90% 时 `[FATAL]`，`trainer.py` 里也加了折大小校验。

---

## 11. 一键复现脚本

```bash
#!/usr/bin/env bash
# 用法：PROJECT_ROOT=... DATA_ROOT=... bash run_all_phone.sh
set -e

: "${PROJECT_ROOT:?请先设置 PROJECT_ROOT（本项目根目录）}"
: "${DATA_ROOT:?请先设置 DATA_ROOT（数据集根目录）}"

conda activate umamba
cd "$PROJECT_ROOT"

echo "=== 1/5 预处理 ==="
python prepare_data_phone.py --data_root "$DATA_ROOT"
echo "=== 2/5 划分 ==="
python split_phone.py --n_val 22 --seed 42
echo "=== 3/5 训练 ==="
python trainer.py --model CMUNeXt --epochs 200
echo "=== 4/5 导出 ONNX ==="
python trans/weight_trans.py --model CMUNeXt
echo "=== 5/5 导出手机端数据 ==="
python trans/dataset_trans.py --data_root "$DATA_ROOT"

echo "=== 产物 ==="
ls -lh deploy/*.onnx runs_phone/*_best.pth
ls -d dataset_phone/s*/ | head -5
echo ""
echo "⚠️ 检查 deploy/CMUNeXt.onnx 的大小是否 ≈ 12.7 MB（十进制）。"
echo "   如果只有几 MB，说明拷贝/写入中断，需要重新导出。"
```
