# OrganCloud: 3D Medical Image Segmentation on Android

> An Android app for 3D medical image segmentation. 2.5D U-Net models trained on 13 abdominal organs
> are exported to ONNX and run fully offline via ONNX Runtime, and the result is rendered as an
> interactive 3D point cloud with OpenGL ES. Six convolutional architectures are supported;
> three models and a sample case are bundled in the APK.

基于 **[FengheTan9/Medical-Image-Segmentation-Benchmarks](https://github.com/FengheTan9/Medical-Image-Segmentation-Benchmarks)**
（2D 医学图像分割 Benchmark）扩展。

本项目在其基础上**新增**了一条完整的端侧部署链路，所有新增文件都带 `_phone` 后缀，
**原版文件一个字节未改**。

> 原版仓库的 README 保留在 [`README_upstream.md`](README_upstream.md)，本文件是新增的端侧部署说明（GitHub 首页显示的就是这份）。

---

## 目录

| 文档 | 内容 |
|---|---|
| **本文件** | 项目总览、前置条件、快速开始、数据格式、引用与许可 |
| [`TRAIN_phone.md`](TRAIN_phone.md) | 训练侧完整流程（数据准备 → 训练 → 导出） |
| [`Android/README.md`](Android/README.md) | Android App 编译与使用 |

---

## 1. 这个项目做了什么

```
┌──────────────────────────── 服务器（RTX 4090） ────────────────────────────┐
│                                                                            │
│  TotalSegmentator CT          prepare_data_phone.py                        │
│  (102 例，13 器官)    ──────►  · nibabel 读 NIfTI                          │
│                                · XY resize 到 256                          │
│                                · HU clip [-200, 300]                       │
│                                        │                                   │
│                                        ▼                                   │
│                              data/ts/npy/*.npy  +  dataset_stats.json      │
│                                        │                                   │
│                          split_phone.py│（按 study_type 分层 79/22）        │
│                                        ▼                                   │
│                                data/ts/train.txt + val.txt                 │
│                                        │                                   │
│                         trainer.py ────┤ 6 个纯卷积模型，2.5D (K=5)        │
│                                        ▼                                   │
│                              runs_phone/CMUNeXt_best.pth (12.7 MB)         │
│                                        │                                   │
│                    trans/weight_trans.py│ 纯 ONNX 导出 + 数值校验          │
│                                        ▼                                   │
│                              deploy/CMUNeXt.onnx                           │
│                                        │                                   │
│                  trans/dataset_trans.py│ 只导验证集，转裸二进制            │
│                                        ▼                                   │
│                          dataset_phone/s00xx/{volume.bin, label.bin, ...}  │
└────────────────────────────────────────┬───────────────────────────────────┘
                                         │  （一次 adb push 或 App 内 SAF 导入）
                                         ▼
┌──────────────────────────── 手机（离线） ─────────────────────────────────┐
│  导入模型 + 导入数据（系统文件选择器，零权限）                              │
│         │                                                                  │
│         ▼                                                                  │
│  ONNX Runtime 逐层推理（2.5D，每层 5 通道）                                 │
│         │                                                                  │
│         ▼                                                                  │
│  6 邻域提表面点 → OpenGL ES 点光渲染（球面法线 + Lambert + Blinn-Phong）    │
│         │                                                                  │
│         ▼                                                                  │
│  单指旋转 / 双指缩放 / 器官筛选 / 逐类 Dice                                 │
└────────────────────────────────────────────────────────────────────────────┘
```

**核心取舍**（详见 [`TRAIN_phone.md`](TRAIN_phone.md) 的"设计决策"章节）：

| 决策 | 选择 | 理由 |
|---|---|---|
| 3D 还是 2.5D | **2.5D (K=5)** | 真 3D 的 128³ patch working set ≈ 280 MB，远超边缘设备 L2；Conv3D 在 XNNPACK / GPU delegate 上不支持 |
| 点云还是 Marching Cubes | **点云** | 服务器零计算，手机端 6 邻域判定，50 万点 VBO ≈ 12 MB，60 FPS；MC 实现要 1–2 周 |
| ONNX 还是 TFLite | **只做 ONNX** | TFLite 转换在 numpy 版本上死锁，且 ORT Android 对 Erf 等算子支持更完整 |
| 数据增强 | **完全不做** | 数据量大（3200 切片/epoch），增强的边际收益低于工程复杂度 |
| 存储位置 | **App 私有目录** | `/sdcard/Android/data/<pkg>/files/` 零权限、重启可用、卸载自动清理 |

---

## 2. 前置条件

### 2.1 你需要什么

| 项 | 要求 | 说明 |
|---|---|---|
| **服务器** | Linux + NVIDIA GPU，显存 ≥ 12 GB | 参考配置 RTX 4090 / CUDA 11.8。纯 CPU 也能跑（导出没问题，训练会慢很多） |
| **Python** | **3.10** | ⚠️ 3.8 装不上 `numpy==1.26.4`（见 §2.2） |
| **数据集** | TotalSegmentator `small v2.0.1` | 获取方式见 [§2.4](#24-数据集获取) |
| **手机** | Android 7.0+（arm64） | 实测设备：荣耀 Magic V2 (Android 14)、OnePlus 7 Pro / GM1910 (Android 10) |
| **Android 构建** | Android Studio + JDK 17 + SDK 34 | 详见 [`Android/README.md`](Android/README.md) |

> 全流程磁盘占用：数据集 ~6 GB（small 子集解压后）、中间 npy ~2 GB、模型 ~250 MB、APK ~308 MB。

### 2.2 服务器环境（训练 + 导出）

```bash
# ① 建 conda 环境（Python 必须是 3.10）
conda create -n umamba python=3.10 -y
conda activate umamba

# ② PyTorch —— 按你机器的 CUDA 版本选一行
pip install torch==2.0.1 torchvision==0.8.2 --index-url https://download.pytorch.org/whl/cu118   # CUDA 11.8
# pip install torch==2.0.1 torchvision==0.8.2 --index-url https://download.pytorch.org/whl/cpu   # 纯 CPU
# 其他 CUDA 版本去 https://pytorch.org/get-started/previous-versions/ 查

# ③ 关键依赖（这四个版本必须一起锁死）
pip install numpy==1.26.4 onnx==1.16.2 ml_dtypes==0.3.2 onnxruntime==1.17.3

# ④ 医学影像 IO
pip install nibabel SimpleITK scikit-learn tqdm
```

**为什么锁这几个版本**（这是整套流程最容易踩的坑）：

| 包 | 版本 | 不锁会怎样 |
|---|---|---|
| `numpy` | 1.26.4 | numpy 2.x → torch 2.0.1 的 C-API 检查失败 |
| `onnx` | 1.16.2 | 其他版本可能用 numpy 2.x 编译，导入就报 `module compiled against NumPy C-API` |
| `ml_dtypes` | 0.3.2 | onnx 1.16.2 的硬依赖 |
| `onnxruntime` | 1.17.3 | 要和 Android 端的 ORT 版本一致，否则数值校验对不上 |

**不需要**：
- `albumentations` —— 本项目**完全不做数据增强**
- `onnxruntime-gpu` —— 会和 CUDA 版本打架，CPU 版足够做数值校验

**验证环境**：

```bash
python -c "
import torch, numpy, onnx, onnxruntime
print('torch      ', torch.__version__, 'cuda', torch.cuda.is_available())
print('numpy      ', numpy.__version__)
print('onnx       ', onnx.__version__)
print('onnxruntime', onnxruntime.__version__)
"
```

期望输出（版本必须完全一致）：

```
torch       2.0.1+cu118 cuda True
numpy       1.26.4
onnx        1.16.2
onnxruntime 1.17.3
```

### 2.3 Android（推理 + 渲染）

| 项 | 版本 / 值 |
|---|---|
| IDE | Android Studio（Hedgehog 或更新） |
| JDK | **17**（AGP 8.1.4 要求；JBR 25 会让 `jlink.exe` 失败，见常见问题） |
| Android SDK | compileSdk 34 / minSdk 24 / targetSdk 34 |
| Build Tools | 34.0.0 |
| Gradle | 8.2（wrapper 已在仓库里） |
| AGP | 8.1.4 |
| Kotlin | 1.9.10 |

**核心依赖**：

```gradle
implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.17.3'  // 完整版，不是 mobile 版
implementation 'androidx.documentfile:documentfile:1.0.1'              // SAF 目录遍历
implementation 'org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3'
```

> ⚠️ **不要用 `onnxruntime-mobile`** —— 那是精简算子集，模型的 33 个 `Erf` 算子会加载失败。

### 2.4 数据集获取

本项目用 **TotalSegmentator**（`small v2.0.1` 子集）：102 例腹部 CT，13 个器官。

```bash
# 方式 A：下载官方 small 子集（102 例，压缩包约 3.2 GB）
wget "https://zenodo.org/records/10047263/files/Totalsegmentator_dataset_small_v201.zip?download=1"
unzip Totalsegmentator_dataset_small_v201.zip -d /path/to/   # → Totalsegmentator_dataset_small_v201/

# 完整版（1200+ 例，117 个结构，约 24 GB）：
# wget "https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip?download=1"

# 方式 B：用 TotalSegmentator 自己跑一套标注
pip install TotalSegmentator
TotalSegmentator -i ct.nii.gz -o out --task total --fast
```

**拿到别人的数据集也可以**，只要满足这个结构：

```
<DATA_ROOT>/
├── meta.csv                    # 必须有 study_type 列（分层划分用；没有也能跑，只是不分层）
├── s0001/
│   ├── ct.nii.gz               # CT 体积
│   └── segmentations/
│       ├── spleen.nii.gz       # 下面 13 个器官，缺哪个会自动跳过并告警
│       ├── kidney_right.nii.gz
│       ├── kidney_left.nii.gz
│       ├── gallbladder.nii.gz
│       ├── liver.nii.gz
│       ├── stomach.nii.gz
│       ├── pancreas.nii.gz
│       ├── adrenal_gland_right.nii.gz
│       ├── adrenal_gland_left.nii.gz
│       ├── esophagus.nii.gz
│       ├── duodenum.nii.gz
│       ├── colon.nii.gz
│       └── urinary_bladder.nii.gz
├── s0002/
└── ...
```

**没有标注的新 CT**：不需要走上面这条路，直接用
[`trans/case_trans.py`](TRAIN_phone.md#8-转换自己的-ct无-gt-transcase_transpy) 转单例。

---

## 3. 快速开始

### 3.1 先设好两个路径

整条流水线只用两个路径，**先 export 出来，后面命令直接复制粘贴**：

```bash
# 改成你自己的路径
export PROJECT_ROOT=/path/to/Medical-Image-Segmentation-Benchmarks   # 本项目根目录
export DATA_ROOT=/path/to/Totalsegmentator_dataset_small_v201       # 数据集根目录（结构见 §2.4）

cd $PROJECT_ROOT
conda activate umamba
```

### 3.2 服务器侧（训练 + 导出）

```bash
# ① 数据预处理：NIfTI → npy
python prepare_data_phone.py --data_root $DATA_ROOT
```

> 耗时 ≈ 6 分钟（102 例）。
> **预期输出**：每例一行 `[ok] s0001 depth=...`，最后 `[done] 成功 102 / 102`。
> 如果成功率 < 90% 会直接 `[FATAL]` 退出（防止用残缺数据训练）。

```bash
# ② 划分训练/验证集（按 study_type 分层）
python split_phone.py --n_val 22 --seed 42
```

> **预期输出**：`train 79 / val 22`，生成 `data/ts/train.txt`、`val.txt`、`split_info.json`。

```bash
# ③ 训练（CMUNeXt 最快；换模型见 TRAIN_phone.md）
python trainer.py --model CMUNeXt --epochs 200
```

> **预期输出**：每个 epoch 一行 `Epoch   1/200 | loss … | val_dice …`
> 产物：`runs_phone/CMUNeXt_best.pth`（12.2 MB，每 epoch 只存 best，覆盖同一文件）。

```bash
# ④ 导出 ONNX（自带 ORT 数值校验）
python trans/weight_trans.py --model CMUNeXt
```

> **预期输出**：
> ```
> [onnx ] 已导出 -> deploy/CMUNeXt.onnx  (12.72 MB)
> argmax 一致率   = 100.0000%
> ```
> ⚠️ **一定核对文件大小**。脚本报告的 MB 是十进制（`/1e6`），`ls -lh` 显示 MiB，
> 差 5% 是正常的；但如果只有记录值的 1/5，就是拷贝中断被截断了
> （加载时会 `ORT_INVALID_PROTOBUF`）。
>
> 另外两个模型：`--model U_Net`（138 MB）、`--model UNet3plus`（108 MB）。

```bash
# ⑤ 导出验证集裸二进制（只导验证集，脚本会拒绝含 train 的列表）
python trans/dataset_trans.py --data_root $DATA_ROOT
```

> **预期输出**：`dataset_phone/s0001/{volume.bin, label.bin, meta.json}` …
> 22 个病例，约 900 MB。`s0001/meta.json` 里应有 `z_scale` 字段。

**全流程跑完后应有这些产物**：

```bash
$ ls -lh deploy/*.onnx runs_phone/*_best.pth
deploy/CMUNeXt.onnx      12.72 MB
runs_phone/CMUNeXt_best.pth  12.2 MB
$ ls dataset_phone/ | head -3
s0058  s0425  s0461
```

详细参数（所有 `--flag`）和 6 个模型的对照表见 [`TRAIN_phone.md`](TRAIN_phone.md)。

### 3.3 手机侧

#### 直接下载（最快）

**不用自己编译** —— 编译好的包放在 [Releases](../../releases/latest) 里：

| 文件 | 大小 | 说明 |
|---|---|---|
| `OrganCloud-1.2.2.apk` | 308 MB | **完整版**：内置 3 个模型 + 示例病例 s0058，装完直接点「推理」 |
| `CMUNeXt_best.pth` | 12 MB | 训练好的权重（最小最快） |
| `U_Net_best.pth` | 132 MB | |
| `UNet3plus_best.pth` | 103 MB | |

> **为什么不在仓库里**：GitHub 单文件上限 100 MB —— 308 MB 的 APK 和 131 MB 的 `.pth`
> 都会被直接拒；Releases 支持单个附件 **2 GB**，是放二进制产物的标准位置。
> 详见 [§4.1](#41-仓库里不包含的东西)。

安装步骤见 [`Android/安装说明.txt`](Android/安装说明.txt)。

#### 或者：自己把产物传进手机

任选一种：

```bash
# 1) adb
adb push deploy/CMUNeXt.onnx /sdcard/Download/
adb push dataset_phone /sdcard/Download/

# 2) 或者用微信/数据线拷到 Download 目录
```

然后 App 内：点「导入模型」→ 选 `CMUNeXt.onnx`；点「导入数据」→ 选 `dataset_phone` 文件夹。

#### 或者：自己编译 APK

见 [`Android/README.md`](Android/README.md)（`.\build_apk.ps1` 一键打包）。

**方式 B：自己把产物传进手机**

任选一种：

```bash
# 1) adb
adb push deploy/CMUNeXt.onnx /sdcard/Download/
adb push dataset_phone /sdcard/Download/

# 2) 或者用微信/数据线拷到 Download 目录
```

然后 App 内：点「导入模型」→ 选 `CMUNeXt.onnx`；点「导入数据」→ 选 `dataset_phone` 文件夹。

**方式 C：自己编译 APK**

见 [`Android/README.md`](Android/README.md)（`.\build_apk.ps1` 一键打包）。

### 3.4 跑通检查

做完上面两步，用这份清单确认是不是全跑对了：

**服务器侧**：

```bash
# ① 预处理：应有 102 个 img.npy
ls data/ts/npy/*_img.npy | wc -l                # → 102

# ② 划分：79 / 22
wc -l data/ts/train.txt data/ts/val.txt         # → 79  22

# ③ 训练：权重约 12 MB
ls -lh runs_phone/CMUNeXt_best.pth              # → ~12M

# ④ 导出：onnx 约 12.7 MB，数值校验必须 100%
ls -lh deploy/CMUNeXt.onnx                      # → ~12.7M
python -c "
import json
j = json.load(open('deploy/CMUNeXt_export_info.json'))
print('argmax_agree =', j['ort']['argmax_agree'])   # → 1.0
print('k =', j['k'], ' num_classes =', j['num_classes'])  # → 5  14
"

# ⑤ 手机端数据：22 个病例 + index.json
ls dataset_phone | wc -l                        # → 23
head -12 dataset_phone/s0058/meta.json          # → 应有 z_scale
```

**手机侧**：

- [ ] 桌面出现 **OrganCloud** 图标
- [ ] 打开后模型下拉框有 3 项：`CMUNeXt [内置]` / `U_Net [内置]` / `UNet3plus [内置]`
- [ ] 病例下拉框有 `s0058 [内置]`
- [ ] 点「推理」→ 进度条走完 → 出现 3D 器官点云
- [ ] 状态栏显示 `平均 Dice: 0.xxxx`
- [ ] 点「模式」能切到「金标准」和「差异」（差异模式有红/蓝/黄三色）
- [ ] 点「器官筛选」→ 顶部「全选 / 取消全选」有效

任何一项对不上 → 去 [§7 常见问题](#7-常见问题) 找对应条目。

---

## 4. 目录结构

```
Medical-Image-Segmentation-Benchmarks/
├── README.md                    # ← 本文件（项目总览）
├── README_upstream.md           # 原版仓库说明（未改动，保留存档）
├── TRAIN_phone.md               # ← 训练侧完整流程
│
├── config_phone.py              # 所有超参集中在这里
├── prepare_data_phone.py        # ① NIfTI → npy
├── split_phone.py               # ② 分层划分 79/22
├── trainer.py                   # ③ 训练（文件名必须叫 trainer.py）
│
├── trans/
│   ├── weight_trans.py          # ④ 权重 → ONNX + 数值校验
│   ├── dataset_trans.py         # ⑤ 验证集 → 裸二进制
│   └── case_trans.py            # ⑤' 任意 CT → 裸二进制（无 GT，可省 label.bin）
│
├── src/
│   ├── dataloader/dataset_phone.py    # 2.5D 切片采样（无增强）
│   └── utils/
│       ├── models_phone.py            # 6 个模型的统一入口
│       ├── losses_phone.py            # DiceCE
│       └── metrics_phone.py           # 累积混淆矩阵算 Dice
│
├── data/ts/                     # npy + train.txt + val.txt + stats
├── runs_phone/                  # 权重（只存 best，覆盖同一文件）
├── deploy/                      # ONNX + export_info.json
├── dataset_phone/               # 给手机的裸二进制（只含验证集）
│
└── Android/                     # 手机 App
    └── README.md
```

**命名约定**：原版文件一律不加后缀且**不允许修改**；新增逻辑一律以 `_phone` 为后缀。
唯一例外是 `trainer.py`（保持原名）。

### 4.1 仓库里**不包含**的东西

下面这些是**故意没提交**的（根 `.gitignore` 里排掉了）。
实际提交的只有 **95 个文件 / 0.75 MiB**（代码 + 文档 + 配置），其余全部由你本地生成：

| 路径 | 大小 | 怎么恢复 |
|---|---|---|
| `data/ts/npy/` | ~4.4 GB | `python prepare_data_phone.py --data_root $DATA_ROOT` |
| `dataset_phone/` | ~880 MB | `python trans/dataset_trans.py --data_root $DATA_ROOT` |
| `deploy/*.onnx` | ~247 MB | `python trans/weight_trans.py --model <NAME>` |
| `runs_phone/*.pth` | ~247 MB | `python trainer.py --model <NAME>`（或保留现成的，别删） |
| `Android/app/src/main/assets/` | ~287 MB | **`cd Android && .\restore_assets.ps1`** ← 从 APK 里 1 秒恢复 |
| `Android/app/build/` | ~1.0 GB | `cd Android && .\gradlew.bat assembleRelease` |
| `Android/OrganCloud-*.apk` | ~308 MB | `cd Android && .\build_apk.ps1` |

**本地仓库现在只有 0.55 GiB**（= APK 308 MB + `runs_phone/*.pth` 247 MB + 代码/文档）。

**APK 是留在仓库目录里的** —— 它既是交付物，也是 assets 的备份：
`restore_assets.ps1` 从它里面把 3 个模型 + s0058 提取回来。
所以**删 assets 之前先确认 `Android/OrganCloud-*.apk` 还在**。

**为什么不提交 Git**：

1. **GitHub 单文件硬上限 100 MB** —— `U_Net.onnx`（131 MB）、`UNet3plus.onnx`（103 MB）、
   APK（308 MB）都会被直接拒绝推送
2. **仓库建议 < 1 GB** —— 光是 `data/ts/npy/` 就 4.4 GB
3. **它们都是可从原始数据重建的产物** —— 给代码 + 流程就够了

**要分发 APK / 模型**：用
[GitHub Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
（单个附件最大 2 GB），**不要**塞进 repo。

**想要开箱即用**：clone 后按 [§3.2](#32-服务器侧训练--导出) 跑五步，
产物就是 `deploy/` 和 `dataset_phone/`，然后：

```bash
cd Android
.\restore_assets.ps1     # 或者手动拷 assets（见 Android/README.md §2.5）
.\build_apk.ps1          # 打包 APK
```

---

## 5. 数据格式

### 5.1 服务器侧 `.npy`

```
data/ts/npy/s0058_img.npy    float32  (Z, 256, 256)   HU 归一化到 [0,1]
data/ts/npy/s0058_lbl.npy    uint8    (Z, 256, 256)   0=背景, 1..13=器官
data/ts/npy/dataset_stats.json                         全局 mean/std（算自训练集）
```

### 5.2 手机侧裸二进制

```
dataset_phone/
├── index.json                 病例索引
└── s0058/
    ├── volume.bin   float32  (Z*256*256)   z-major，直接 mmap
    ├── label.bin    uint8    (Z*256*256)   GT，用于算 Dice
    └── meta.json    {case, depth, height, width, num_classes, organs, z_scale}
```

### 5.3 ONNX 模型

```
输入  input   float32  (1, K, 256, 256)   K=5（UNetplus 为 3）
输出  logits  float32  (1, 14, 256, 256)  未过 softmax，App 内做 argmax
```

| 模型 | 参数量 | batch_size | K |
|---|---|---|---|
| CMUNeXt | 3.15 M | 8 | 5 |
| UNetplus | 26.90 M | 4 | **3**（ResNet34 硬编码 3 通道） |
| UNet3plus | 26.97 M | 4 | 5 |
| U_Net | 34.52 M | 4 | 5 |
| AttU_Net | 34.87 M | 4 | 5 |
| CMUNet | 49.93 M | 4 | 5 |

---

## 6. 端侧优化要点

| 手段 | 说明 |
|---|---|
| **2.5D 而非 3D** | 一次只处理 5 个相邻切片，模型仍是 2D 卷积，算子集干净 |
| **纯卷积架构** | 6 个模型全部无 Transformer，无需 attention 算子支持 |
| **ONNX opset 13** | 覆盖 `Conv/BatchNorm/Relu/Erf/Mul/Div/Resize/MaxPool/Concat`，无 Conv3D |
| **assets 不压缩** | `androidResources { noCompress 'onnx', 'bin', 'json' }`，否则 ORT 无法直接 mmap |
| **NNAPI 默认关闭** | 模型有 33 个 `Erf`，NNAPI 不支持会切子图，实测反而更慢 |
| **点云而非网格** | 50 万点 VBO ≈ 12 MB，`GL_POINTS` 一次 draw call |
| **球面法线着色** | 从 `gl_PointCoord` 反推法线做光照，无需额外法线数据 |
| **并行提点云** | 按 Z 层切 8 块 `async`，2130 万次迭代从 300 ms 降到 60 ms |
| **argmax 连续访问** | 逐类扫描代替逐像素跨类跳读，避免 cache miss |

---

## 7. 常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| `ITK only supports orthonormal direction cosines` | TotalSegmentator 的部分 NIfTI direction 不正交 | 改用 **nibabel** 读，SimpleITK 只做内存 resize |
| `ModuleNotFoundError: ml_collections` | 原版 `main.py` 会 import TransUnet 相关依赖 | `models_phone.py` 里改成**延迟导入**，只有用到才 import |
| `expected input[8,5,256,256] to have 3 channels` | `cmunext()` 工厂函数硬编码 `input_channel=3` | 绕过工厂函数，直接 `CMUNeXt(input_channel=in_ch, ...)` |
| `module compiled against NumPy C-API 0x12 but running 0x11` | onnx 用 numpy2 编译，torch 2.0.1 要 numpy1 | 锁 `numpy==1.26.4` + `onnx==1.16.2` |
| `Module onnx is not installed` | torch 2.0.1 的 `_add_onnxscript_fn` 硬依赖 onnx | `pip install onnx`，脚本已加前置检查 |
| `JdkImageTransform / jlink.exe failed` | Android Studio 自带 JBR 是 JDK 25，AGP 8.1.4 要 JDK 17 | 用 **Android Studio GUI 构建**（能过），或装 JDK 17 后命令行构建 |
| `NoSuchMethodException: CloudGLSurfaceView.<init>[Context, AttributeSet]` | 自定义 View 缺 `(Context, AttributeSet)` 构造 | 加 `@JvmOverloads constructor(context, attrs: AttributeSet? = null)` |
| 16 KB page size 警告 | Android 15 上架合规要求 | 荣耀 Magic V2 是 4 KB page，本地运行无影响 |

---

## 8. 引用与许可

### 8.1 原版代码：

仓库根目录的 `LICENSE`（原版自带，**本项目未改动**）：

```
MIT License

Copyright (c) 2023 Fenghe Tang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, ...
```

**MIT 的要求**：保留版权声明和许可声明即可。允许修改、商用、再分发。
本项目新增的 `*_phone.*` 文件沿用同一许可证。

### 8.2 数据集：TotalSegmentator

数据来自 **TotalSegmentator** 的 small v2.0.1 子集：

| 项 | 值 |
|---|---|
| Zenodo | [records/10047263](https://zenodo.org/records/10047263)（DOI `10.5281/zenodo.10047263`） |
| 文件 | `Totalsegmentator_dataset_small_v201.zip`（3.2 GB，**102 例** CT） |
| 我们用的部分 | 13 个腹部器官，合并为单通道标签（0=背景，1..13=器官） |
| 完整版 | [records/10047292](https://zenodo.org/records/10047292)（~24 GB，1200+ 例） |

**数据集页面的要求：使用该数据集请引用这篇论文**

> Wasserthal J, Breit H-C, Meyer MT, Pradella M, Hinck D, Sauter AW, Heye T, Boll DT, Cyriac J, Yang S, Bach M, Segeroth M.
> **TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images**.
> *Radiology: Artificial Intelligence*, 2023;**5(5)**:e230024.
> DOI: [10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024) · PMID 37795137

```bibtex
@article{wasserthal2023totalsegmentator,
  title   = {TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images},
  author  = {Wasserthal, Jakob and Breit, Hanns-Christian and Meyer, Manuel T. and
             Pradella, Maurice and Hinck, Daniel and Sauter, Alexander W. and
             Heye, Tobias and Boll, Daniel T. and Cyriac, Joy and Yang, Shan and
             Bach, Michael and Segeroth, Martin},
  journal = {Radiology: Artificial Intelligence},
  volume  = {5},
  number  = {5},
  pages   = {e230024},
  year    = {2023},
  doi     = {10.1148/ryai.230024}
}
```

> 这篇论文描述的是 v1（104 个结构），我们用的 v2.0.1 扩到了 117 个结构；
> 官方说明仍然是"用了这个数据集就引用这篇论文"。

**我们对数据的预处理**（详见 [§3.2](#32-服务器侧训练--导出)）：
XY resize 到 256×256 · HU clip `[-200, 300]` · 13 个器官合并成单通道标签 · 6 邻域提表面点。
原始 `.nii.gz` 文件未修改。

**TotalSegmentator 代码仓库**（`wasserth/TotalSegmentator`）是 Apache 2.0 ——
`total` / `total_mr` / `lung_vessels` 等任务开放，`tissue_types` / `heartchambers_highres`
需单独申请。**本项目只用了 `total` 任务**（13 个腹部器官）。

### 8.3 分发 APK 时

`Android/OrganCloud-1.2.2.apk` 里打包了一份真实病例
（`assets/dataset_phone/s0058`）和三个在该数据上训练的模型。

**分发时请保留 §8.2 的论文引用**（数据集页面的要求）。

### 8.4 引用清单

**原版仓库**：

- [FengheTan9/Medical-Image-Segmentation-Benchmarks](https://github.com/FengheTan9/Medical-Image-Segmentation-Benchmarks)
  — **MIT**，2D 医学图像分割 U-shape 架构 Benchmark

**数据集**：

- [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) — 代码 Apache 2.0
- small v2.0.1 子集：[Zenodo record 10047263](https://zenodo.org/records/10047263)
- 完整 v2.0.1：[Zenodo record 10047292](https://zenodo.org/records/10047292)

**用到的网络结构**（均来自原版仓库内的实现）：

- [CMUNeXt](https://github.com/FengheTan9/CMUNeXt) / [CMU-Net](https://github.com/FengheTan9/CMU-Net) / [Mobile-U-ViT](https://github.com/FengheTan9/Mobile-U-ViT)
- [U-Net](https://github.com/LeeJunHyun/Image_Segmentation) / [Attention U-Net](https://github.com/ozan-oktay/Attention-Gated-Networks) / [UNet++](https://github.com/MrGiovanni/UNetPlusPlus) / [UNet 3+](https://github.com/ZJUGiveLab/UNet-Version)
