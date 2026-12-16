# OrganCloud：Android App

> 离线 3D 医学影像分割：ONNX Runtime 逐层推理 + OpenGL ES 点光渲染。
> 无需网络、无需存储权限，所有数据放在 App 私有目录。
>
> `applicationId = com.example.mobileseg`（沿用原工程，未改动）；显示名和图标为 OrganCloud。

**图标设计**：深蓝黑底 + 青蓝渐变椭圆（器官主体）+ 16 个环绕点（点云表面）。
完全用 VectorDrawable 绘制，没有位图资源，任意分辨率都清晰。
配色和 App 内的球面法线光照一致（`ic_launcher_foreground.xml`）。

---

## 目录

1. [环境要求](#1-环境要求)
2. [编译](#2-编译)
3. [使用流程](#3-使用流程)
4. [界面说明](#4-界面说明)
5. [代码结构](#5-代码结构)
6. [数据格式](#6-数据格式)
7. [关键实现](#7-关键实现)
8. [常见问题](#8-常见问题)
9. [性能参考](#9-性能参考)
10. [相关文档](#10-相关文档)
11. [许可与数据来源](#11-许可与数据来源)

---

## 1. 环境要求

| 项 | 要求 | 说明 |
|---|---|---|
| **Android Studio** | Hedgehog (2023.1.1) 或更新 | |
| **JDK** | **17** | ⚠️ AGP 8.1.4 硬性要求，见 [8.1](#81-jdkimagetransform--jlinkexe-failed) |
| **Android SDK** | Platform 34 + Build-Tools 34.0.0 | |
| **minSdk** | 24 (Android 7.0) | |
| **targetSdk** | 34 (Android 14) | |
| **Gradle** | 8.2 | wrapper 已配好，无需手动装 |

### 依赖版本

```gradle
// ONNX Runtime —— 必须是完整版，不能是 mobile 版
implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.17.3'

// SAF 目录遍历（导入数据）
implementation 'androidx.documentfile:documentfile:1.0.1'

implementation 'androidx.core:core-ktx:1.12.0'
implementation 'androidx.appcompat:appcompat:1.6.1'
implementation 'com.google.android.material:material:1.11.0'
implementation 'androidx.constraintlayout:constraintlayout:2.1.4'
implementation 'androidx.lifecycle:lifecycle-runtime-ktx:2.7.0'
implementation 'org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3'
```

> ⚠️ **不要用 `onnxruntime-mobile`**：那是精简算子集，模型里的 33 个 `Erf` 算子
> 会加载失败。完整版 APK 会大 ~10 MB，但能跑。

### 资源配置

`app/build.gradle` 里有这一段，**不能删**：

```gradle
androidResources {
    // assets 里的 .onnx 不能被 AAPT 压缩
    // 压缩过的 assets 无法直接 mmap，ORT 读取会失败
    noCompress 'onnx', 'bin', 'json'
}
```

---

## 2. 编译

### 2.1 首次准备

`local.properties` 是**本机私有配置**（不进 git），里面只有一个 SDK 路径：

```properties
# Windows
sdk.dir=C:/Users/<你的用户名>/AppData/Local/Android/Sdk
# 或者你自己放的位置
sdk.dir=D:/Android/Sdk

# macOS / Linux
sdk.dir=/Users/<你的用户名>/Library/Android/sdk
sdk.dir=/home/<你的用户名>/Android/Sdk
```

> **通常不用手写**：用 Android Studio 打开 `Android/` 目录，Sync 一次就会自动生成。

**SDK 里需要装**（Android Studio → SDK Manager）：

| 组件 | 版本 |
|---|---|
| Android SDK Platform | **34** |
| Android SDK Build-Tools | **34.0.0** |
| Android SDK Platform-Tools | 最新 |

或者命令行装：

```bash
sdkmanager "platforms;android-34" "build-tools;34.0.0" "platform-tools"
```

### 2.2 构建

**推荐：用 Android Studio GUI**
```
File → Open → 选择 Android 目录
等待 Gradle Sync 完成（首次约 3–5 分钟，要从阿里云镜像拉依赖）
Run → Run 'app'
```

**命令行**（需要 JDK 17）：
```bash
# Windows
set JAVA_HOME=C:\Program Files\Java\jdk-17
gradlew.bat assembleDebug

# Linux / macOS
export JAVA_HOME=/path/to/jdk-17
./gradlew assembleDebug

# 产物
app/build/outputs/apk/debug/app-debug.apk
```

### 2.3 安装

```bash
# USB
adb install -r app/build/outputs/apk/debug/app-debug.apk

# 或直接 Run，Android Studio 会自动装
```

### 2.4 打包 release APK

**一键脚本**（推荐）：

```powershell
cd Android
.\build_apk.ps1                          # 自动在常见位置找 JDK 17
.\build_apk.ps1 -Jdk "C:\JDK\jdk-17"     # 或手动指定 JDK 17 的路径
.\build_apk.ps1 -Clean                   # 先 clean 再打包
```

**手动**：

```powershell
# 先设 JAVA_HOME 到你的 JDK 17（不是 JBR 25！）
$env:JAVA_HOME = "C:\JDK\jdk-17"
$env:PATH = "$env:JAVA_HOME\bin;$env:PATH"

.\gradlew.bat assembleRelease

# 产物
app/build/outputs/apk/release/app-release.apk
```

> **JDK 从哪来**：<https://aka.ms/download-jdk/microsoft-jdk-17-windows-x64.zip>
> （解压即用，不用装）或者用系统包管理器 / Android Studio 的 `jbr-17`。
>
> ⚠️ **不能用 Android Studio 自带的 JBR 25** —— AGP 8.1.4 会在
> `jlink.exe` 那一步失败。如果只跑 Android Studio GUI 的 Run，它是能过的
> （走另一条路径）；但命令行 `gradlew` 必须指定 JDK 17。

**签名配置**：存在 `Android/keystore.properties`（**不在 git 里**）

```properties
storeFile=keystore/organcloud.jks
storePassword=<你的密码>
keyAlias=organcloud
keyPassword=<你的密码>
```

`app/build.gradle` 会读它：

```gradle
def keystorePropsFile = rootProject.file("keystore.properties")
def keystoreProps = new Properties()
if (keystorePropsFile.exists()) {
    keystorePropsFile.withInputStream { keystoreProps.load(it) }
}

signingConfigs {
    release {
        if (keystorePropsFile.exists()) {
            storeFile file(keystoreProps['storeFile'])
            storePassword keystoreProps['storePassword']
            keyAlias keystoreProps['keyAlias']
            keyPassword keystoreProps['keyPassword']
        }
    }
}

buildTypes {
    release { signingConfig keystorePropsFile.exists() ? signingConfigs.release : null }
    debug   { signingConfig keystorePropsFile.exists() ? signingConfigs.release : signingConfigs.debug }
}
```

**没有 `keystore.properties` 时**（比如刚 clone 下来）：

| 命令 | 结果 |
|---|---|
| `gradlew assembleDebug` | ✅ 用 Android 默认 debug key |
| `gradlew assembleRelease` | ⚠️ 产 `app-release-unsigned.apk`（无签名，装不上） |

**要自己签名**：

```bash
keytool -genkeypair -v -keystore keystore/my.jks -alias mykey \
    -keyalg RSA -keysize 2048 -validity 10000 \
    -storepass <密码> -keypass <密码> \
    -dname "CN=YourName, O=Org, C=CN"
```

然后写 `Android/keystore.properties` 指向它。

> ⚠️ **keystore 和密码不要进 git** —— `.gitignore` 已经排掉 `Android/keystore/` 和
> `Android/keystore.properties`。
>
> **Releases 里那个 APK 是用另一把密钥签的**，你新生成的 keystore 签出来的包
> 不能覆盖安装它（`INSTALL_FAILED_UPDATE_INCOMPATIBLE`）—— 要先卸载旧版。

**APK 特点**：

- **308 MB**（1.2.2）：3 个内置模型 246.8 MB + s0058 40.6 MB + onnxruntime.so 16 MB + 代码
- 只保留 `arm64-v8a`（1.2.0 起，省 ~25 MB）
- 未开 minify —— ORT 的 JNI 类名是运行时反射查找的，混淆风险大于收益

```gradle
defaultConfig {
    ndk { abiFilters 'arm64-v8a' }   // 要 x86 模拟器就注释掉
}
```

**从 debug 版切到 release 版**：签名不同，覆盖安装会失败，需要先卸载。
卸载会删掉 `Android/data/<pkg>/` 下的所有数据，建议先备份：

```bash
adb pull /sdcard/Android/data/com.example.mobileseg/files ./backup
adb uninstall com.example.mobileseg
adb install app-release.apk
adb push ./backup/files /sdcard/Android/data/com.example.mobileseg/
```

> 注意：`adb push` 推回去的文件属主是 `shell`，App 无法覆盖写入这些文件。
> 如果只用模型文件（只读）没问题；`dataset_phone/` 建议在 App 里重新「导入数据」，
> 让 App 自己创建文件，权限才正确。

### 2.5 填充内置资源（assets）

APK 会打包 **3 个模型 + 1 个示例病例**（约 287 MB）。
这些文件**不在 git 仓库里**
（见 [`../README.md` §4.1](../README.md#41-仓库里不包含的东西)）。

#### 最快：从 APK 里提取（1 秒）

只要 `Android/OrganCloud-*.apk` 还在，一条命令就能恢复：

```powershell
cd Android
.\restore_assets.ps1
```

它会自动找最新的 `OrganCloud-*.apk`，把 `assets/` 提取回 `app/src/main/assets/`。
也可以指定：`.\restore_assets.ps1 -Apk OrganCloud-1.2.2.apk`

**为什么能这么干**：那个 APK 就是从完整的 assets 打出来的，里面有一份备份。

#### 或者从流水线产物拷（约 15 分钟）

```bash
# 假设 PROJECT_ROOT / DATA_ROOT 已设置（见 ../README.md §3.1）
cd Android/app/src/main/assets

# 1) 三个 ONNX 模型
mkdir -p models
cp $PROJECT_ROOT/deploy/CMUNeXt.onnx    models/
cp $PROJECT_ROOT/deploy/U_Net.onnx      models/
cp $PROJECT_ROOT/deploy/UNet3plus.onnx  models/

# 2) 一个示例病例
mkdir -p dataset_phone/s0058
cp $PROJECT_ROOT/dataset_phone/s0058/{volume.bin,label.bin,meta.json} dataset_phone/s0058/

# 3) ⚠️ 别忘了内置病例清单（少了它界面显示「数据: 未导入」，见 §8.10）
echo '{"cases": ["s0058"]}' > dataset_phone/index.json
```

> Windows PowerShell 等价写法：
> ```powershell
> cd Android\app\src\main\assets
> mkdir models, dataset_phone\s0058 -Force
> Copy-Item $env:PROJECT_ROOT\deploy\*.onnx models\
> Copy-Item $env:PROJECT_ROOT\dataset_phone\s0058\* dataset_phone\s0058\
> ```

| 资源 | 大小 | 来源 |
|---|---|---|
| `assets/models/CMUNeXt.onnx` | 12 MB | `trans/weight_trans.py --model CMUNeXt` |
| `assets/models/U_Net.onnx` | 131 MB | `trans/weight_trans.py --model U_Net` |
| `assets/models/UNet3plus.onnx` | 103 MB | `trans/weight_trans.py --model UNet3plus` |
| `assets/dataset_phone/s0058/` | 41 MB | `trans/dataset_trans.py` 产出的 `dataset_phone/s0058/` |

**不填也能编译** —— 只是 APK 里没有内置模型和病例，App 仍然可以用
「导入模型」「导入数据」手动添加（那部分功能不依赖 assets）。

---

## 3. 使用流程

### 3.0 开箱即用（1.1.0 起）

**APK 里已经内置 3 个模型 + 1 个示例病例**，装完直接能跑，不用传任何文件：

| 类型 | 内置内容 | 大小 |
|---|---|---|
| 模型 | `CMUNeXt` / `U_Net` / `UNet3plus` | **246.8 MB** |
| 病例 | `s0058`（volume + label + meta） | 40.6 MB |

打开 App 后：

```
[病例: s0058 [内置] ▼]           [ 推理 ]
[模型: CMUNeXt [内置] ▼]  [导入模型] [导入数据]
```

**直接点「推理」就行**。模型下拉框可以切到 U_Net 或 UNet3plus 对比效果。

> 内置内容在 APK 的 `assets/` 里，**只读**；用户导入的东西在
> `files/` 下，读取优先级 `files/ > assets/`（同名时用用户的）。

### 3.1 准备数据（可选）

从服务器拿到两个东西（见 [`../TRAIN_phone.md`](../TRAIN_phone.md) 第 6、7 节）：

```
CMUNeXt.onnx          12.7 MB
dataset_phone/        验证集数据（约 130 MB / 22 例）
```

### 3.2 传到手机

**方式 A：手动拖文件（推荐）**
1. USB 连电脑 → 手机通知栏选「传输文件」
2. 把 `CMUNeXt.onnx` 和 `dataset_phone/` 拷到手机 `Download/` 目录

**方式 B：adb**
```bash
adb push ../deploy/CMUNeXt.onnx       /sdcard/Download/
adb push ../dataset_phone             /sdcard/Download/
```

### 3.3 App 内导入

```
① 打开 App
② 点「导入模型」→ 系统文件选择器 → 选 .onnx 文件
③ 点「导入数据」→ 选 dataset_phone 文件夹 → 点「使用此文件夹」
④ 顶部状态行显示「模型: 内置 3 个，导入 1 个    数据: 1 内置 + 22 导入」→ 成功
⑤ 在模型下拉框里选刚导入的那个 → 点「推理」
```

**关于「导入数据」的两种模式**：

| 你选中的目录 | App 的行为 |
|---|---|
| 整个 `dataset_phone/`（含多个 `s00xx`） | 清空重导全部病例 |
| 单个 `s00xx/`（里面有 `volume.bin`） | **弹框问你**：<br>`仅保留这一个` — 删掉其他病例<br>`添加到现有` — 保留旧的，加进去 |

> 目录可以任意层级选 —— App 会自动往下找 3 层，所以你选 `Download` 也能找到里面的
> `dataset_phone`。

### 3.4 推理与查看

```
推理进度条 → 点云渲染 → 单指旋转 / 双指缩放 → 点「器官筛选」切换显示
```

推理完成后状态栏会显示：

```
点云 482,391 点  (312 ms)
平均 Dice: 0.7832  (点「器官筛选」看逐类)
单指拖动旋转 | 双指缩放
```

---

## 4. 界面说明

```
┌──────────────────────────────────────────┐
│  [病例: s0058 [内置] ▼]       [ 推理 ]    │  ← 病例选择 + 推理
│  [模型: CMUNeXt [内置] ▼]  [导入模型] [导入数据]  │  ← 模型选择 + SAF 导入
│  模型: 内置 3 个，导入 0 个    数据: 1 个内置  │  ← 导入状态
├──────────────────────────────────────────┤
│  就绪                                     │  ← 状态栏（推理进度 / Dice）
├──────────────────────────────────────────┤
│                                          │
│            （3D 点云视图）                │  ← GLSurfaceView
│                                          │
│      ① 导入模型                           │  ← 空状态提示
│      ② 导入数据                           │
│      ③ 点「推理」生成点云                  │
│                                          │
├──────────────────────────────────────────┤
│             [ 器官筛选 ]                  │
└──────────────────────────────────────────┘
```

### 交互

| 手势 / 操作 | 效果 |
|---|---|
| 单指拖动 | 绕 X/Y 轴旋转 |
| 双指捏合 | 缩放（0.3× ~ 5×） |
| 「推理」 | 单病例全卷推理 + 提点云 |
| 「模式」 | `预测 → 金标准 → 差异` 循环切换 |
| 「器官筛选」 | 勾选对话框：顶部「全选 / 取消全选」，每项显示该类 Dice |

**三种点云显示模式**：

| 模式 | 显示内容 | 用途 |
|---|---|---|
| **预测** | 模型输出的器官表面 | 看模型效果 |
| **金标准** | GT 标注的器官表面 | 对照"应该是什么样" |
| **差异** | 红=多分 蓝=漏分 黄=类别错 其余=正确 | 直观看哪里分错了 |

> 没有 `label.bin` 时「模式」按钮保持禁用。

---

## 5. 代码结构

```
app/src/main/java/com/example/mobileseg/
├── MainActivity.kt          主流程编排 + UI 绑定（约 300 行）
├── Importer.kt              SAF 导入：模型文件 / 数据目录
├── VolumeLoader.kt          读 dataset_phone：listCases / loadMeta / loadVolume / loadLabel
├── ModelRunner.kt           ORT Session 管理 + 单次推理
├── InferenceEngine.kt       全卷逐层推理 + 单层基准测试
├── PointCloudExtractor.kt   6 邻域提表面点 + 器官配色
├── PointCloudRenderer.kt    GLES20 渲染管线 + 光照 shader
└── CloudGLSurfaceView.kt    手势处理 + 渲染循环
```

### 各文件职责

| 文件 | 关键内容 |
|---|---|
| **MainActivity** | `registerForActivityResult` 注册两个 launcher；`startPipeline()` 串起 7 个步骤；`computeDice()` 累积统计法算逐类 Dice |
| **Importer** | `importModel()` 先写 `.tmp` 再 rename（防中断留半个文件）；`importDataset()` 递归 3 层找数据根，区分单病例/多病例 |
| **VolumeLoader** | 从 `getExternalFilesDir(null)/dataset_phone/` 读；`loadVolume()` 返回 `ByteArray`，`loadMeta()` 解析 `meta.json` |
| **ModelRunner** | 外部 `files/models/CMUNeXt.onnx` 优先，缺失则回落 `assets/`；`OptLevel.ALL_OPT`；NNAPI 默认注释掉 |
| **InferenceEngine** | `runVolume()` 每层构造 `(1,K,256,256)` 输入，argmax 写 `ByteArray`；`benchmarkOneSlice()` 测单层延迟 |
| **PointCloudExtractor** | `CloudMode` 三模式（PRED/GT/DIFF）；**按 Z 层切块并行**提取；6 邻域判表面；14 类配色 + 差异高亮色 |
| **PointCloudRenderer** | `GL_POINTS` + `GL_DEPTH_TEST`；顶点步长 24 B（`xyz` + `rgb`）；球面法线光照 |
| **CloudGLSurfaceView** | `@JvmOverloads constructor`（缺这个会 `NoSuchMethodException`）；`RENDERMODE_WHEN_DIRTY` |

---

## 6. 数据格式

### 6.1 模型

```
CMUNeXt.onnx
  输入  input   float32  (1, 5, 256, 256)
  输出  logits  float32  (1, 14, 256, 256)    未过 softmax，App 内 argmax
```

### 6.2 数据目录

```
/sdcard/Android/data/com.example.mobileseg/files/
├── models/
│   └── CMUNeXt.onnx                     ← 「导入模型」放这里
└── dataset_phone/
    ├── index.json
    └── s0058/
        ├── volume.bin   float32  Z*256*256   z-major，可直接 mmap  【必需】
        ├── label.bin    uint8    Z*256*256   GT（算 Dice / 对比用）【可选】
        └── meta.json    {case, depth, height, width, num_classes, organs, z_scale}  【必需】
```

**只有 `volume.bin` 和 `meta.json` 是必需的** —— 没有 `label.bin` 一样能推理和渲染。

### 6.3 `meta.json` 示例

```json
{
  "case": "s0058",
  "depth": 325,
  "height": 256,
  "width": 256,
  "num_classes": 14,
  "z_scale": 1.6,
  "organs": [
    "spleen", "kidney_right", "kidney_left", "gallbladder",
    "liver", "stomach", "pancreas", "adrenal_gland_right",
    "adrenal_gland_left", "esophagus", "duodenum", "colon",
    "urinary_bladder"
  ]
}
```

### 6.4 `z_scale` 的作用

服务器读 NIfTI header 算出 `spacing_z / spacing_xy`。XY 被 resize 到 256 后，
Z 方向的物理间距没变，所以渲染时必须 `z *= z_scale` 才能还原真实比例 ——
否则肝脏会被拉成"薄饼"。

### 6.5 没有 `label.bin` 时会发生什么

**不会崩，功能降级**。这是设计上明确支持的场景（推理新病人时本来就没有 GT）。

| 功能 | 有 GT | 无 GT |
|---|---|---|
| 推理 | ✅ | ✅ |
| 点云渲染 | ✅ | ✅ |
| 器官筛选（全选/取消全选） | ✅ | ✅ |
| 平均 Dice | ✅ | ❌ 状态栏显示「无 GT，跳过 Dice」 |
| 逐类 Dice（筛选对话框里） | ✅ | ❌ 不显示 Dice 列 |
| 体素准确率 / 多分 / 漏分数 | ✅ | ❌ |
| 「模式」按钮（预测/金标准/差异） | ✅ 可切换 | ❌ 置灰，点了弹窗说明原因 |

**状态栏在无 GT 时会显示**：

```
推理完成 18.2 秒
无 GT，跳过 Dice
不使用金标准：没有 label.bin
点云 482,391 点 (58 ms) | 单指旋转 双指缩放
```

如果 `label.bin` 存在但**大小不对**（传输中断、服务器导错分辨率），提示会明确写出来：

```
不使用金标准：label.bin 大小不符（期望 21299200 字节，实际 10485760）
```

**导入时也会告知**：

| 情况 | 导入后提示 |
|---|---|
| 单病例，有 GT | `已导入病例 s0058（4 个文件）` / `含金标准，可算 Dice` |
| 单病例，无 GT | `已导入病例 s0058（3 个文件）` / `无金标准，只能推理` |
| 整个数据集 | `22 个病例，88 个文件` / `22/22 含金标准`（或 `15/22 含金标准`） |

> 服务器端 `trans/dataset_trans.py` 的 `--with_label` **默认开启**，所以正常导出的数据都带 GT。

---

## 7. 关键实现

### 7.1 为什么复制数据而不是直接读 SAF Uri

`Importer` 把文件从 SAF 复制到 App 私有目录，原因：

1. SAF 的 `DocumentFile` 每次读都走 ContentProvider，比直接 `File` IO 慢 3–5 倍
2. 推理要反复读 `volume.bin`（325 层循环），用 SAF 会直接拖垮性能
3. 复制一次后 `VolumeLoader` / `ModelRunner` 完全不用改
4. 不需要任何存储权限，重启后也不会因 Uri 失效读不到

### 7.2 ORT Session 配置

```kotlin
val opts = OrtSession.SessionOptions()
opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
// opts.addNnapi()   ← 默认关闭，见下
val session = env.createSession(modelBytes, opts)
```

**为什么 NNAPI 默认关闭**：模型有 33 个 `Erf`（GELU 激活），NNAPI 不支持这个算子，
会把图切成很多子图来回在 CPU / NNAPI 之间拷贝，实测反而比纯 CPU 慢。

### 7.3 点光渲染

**顶点着色器**加全局方向光（上亮下暗，制造体积感）：

```glsl
float shade = 0.62 + 0.38 * (aPos.y * 0.5 + 0.5);
vColor = aColor * shade;
```

**片元着色器**把每个点当成一个球，从 `gl_PointCoord` 反推球面法线：

```glsl
vec2 d = gl_PointCoord - vec2(0.5);
float r2 = dot(d, d);
if (r2 > 0.25) discard;                     // 裁成圆形

// 球面法线：圆心朝屏幕外，边缘朝侧向
vec3 n = vec3(d.x * 2.0, -d.y * 2.0, sqrt(max(1.0 - r2 * 4.0, 0.0)));

float diff = max(dot(n, L), 0.0);           // Lambert
float spec = pow(max(dot(n, H), 0.0), 22.0); // Blinn-Phong

vec3 color = vColor * (0.42 + 0.72 * diff) + vec3(0.42 * spec);
```

这是点云渲染的经典技巧（**splatting with spherical normals**）——
不需要额外法线数据，每个点看起来就是一颗带明暗的小球，整体立刻有立体感。

### 7.4 表面点提取

```kotlin
// 6 邻域：只要有一个邻居是背景（或越界），就把当前点标记为表面点
for (z in 0 until depth) for (y in 0 until height) for (x in 0 until width) {
    val v = label[idx(z, y, x)]
    if (v == 0.toByte()) continue                  // 背景跳过
    if (!mask[v.toInt()]) continue                 // 器官被筛选掉
    if (isSurface(label, z, y, x, v)) {
        // 输出 6 个 float: [x, y, z, r, g, b]
    }
}
```

坐标归一化到 `[-1, 1]`，z 轴乘 `zScale`。50 万点 = 50万 × 6 × 4 B = **12 MB VBO**。

### 7.5 Dice 计算

用**累积统计法**，不是逐切片平均：

```kotlin
dice[c] = 2 * intersection[c] / (gtSum[c] + predSum[c])
```

为什么不用逐切片平均：小器官（如十二指肠）在大部分切片里都是空的，
逐图算 Dice 会得到一堆 0 或 1 的噪声，平均后严重失真。
累积统计法等价于"把整个体积当成一个整体算"，是医学分割的标准做法。

### 7.6 并行点云提取

表面点提取是 `325 × 256 × 256 = 2130 万` 次迭代，单线程约 300–500 ms。

**优化：按 Z 层切块并行**：

```kotlin
val cores = Runtime.getRuntime().availableProcessors().coerceIn(1, 8)
val chunk = (d + cores - 1) / cores

coroutineScope {
    val jobs = (0 until cores).map { ci ->
        async(Dispatchers.Default) {
            extractRange(..., z0 = ci * chunk, z1 = minOf((ci + 1) * chunk, d), ...)
        }
    }
    val pieces = jobs.awaitAll()
    // 拼接成一个大数组，只分配一次
}
```

**为什么按 Z 切不会出错**：6 邻域判定要读 `label[i ± plane]`，跨块边界时会读到相邻块的数据 ——
但 `label` 是**共享只读**的，所以没有数据竞争。

实测 8 核降到 **50–80 ms**。

### 7.7 argmax 的 cache 优化

朴素写法逐像素跨类读：

```kotlin
for (p in 0 until plane) {          // 65536
    for (ci in 1 until 14) {
        outBuf[ci * plane + p]      // ← 每次跳 256 KB，必然 cache miss
    }
}
```

改成逐类连续扫描：

```kotlin
for (p in 0 until plane) { best[p] = outBuf[p]; label[labelOff + p] = 0 }
for (ci in 1 until c) {
    val off = ci * plane
    for (p in 0 until plane) {
        val v = outBuf[off + p]      // ← 连续读，命中 cache
        if (v > best[p]) { best[p] = v; label[labelOff + p] = ci.toByte() }
    }
}
```

多一个 `FloatArray(plane)`（256 KB）的临时数组，但访存全部连续，实测快 **15–25%**。

---

## 8. 常见问题

### 8.1 `JdkImageTransform ... jlink.exe failed`

```
Execution failed for task ':app:processDebugResources'
> JdkImageTransform ... jlink.exe exited with code 1
```

**根因**：Android Studio 自带的 JBR 是 **JDK 25**，而 AGP 8.1.4 只支持 JDK 17。

**解决**（三选一）：

1. **用 Android Studio GUI 构建** —— 实测能过（IDE 内部走的是不同路径）
2. `File → Settings → Build, Execution, Deployment → Build Tools → Gradle`
   → `Gradle JDK` 改成 `17`（需要先装 JDK 17）
3. 命令行构建前设 `JAVA_HOME` 指向 JDK 17

### 8.2 `NoSuchMethodException: CloudGLSurfaceView.<init>[Context, AttributeSet]`

**根因**：布局 XML 加载自定义 View 时会调用 `(Context, AttributeSet)` 构造函数，
如果只写了 `(Context)` 那个，运行时直接崩。

**修复**：

```kotlin
class CloudGLSurfaceView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : GLSurfaceView(context, attrs)
```

### 8.3 `UnsatisfiedLinkError: onnxruntime4j_jni`

**根因**：用的是 `onnxruntime-mobile` 精简版，或者 ABI 不匹配。

**修复**：

```gradle
// 换成完整版
implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.17.3'
```

### 8.4 模型加载失败 / `InvalidProtobuf`

**根因**：`assets/` 里的 `.onnx` 被 AAPT 压缩了。

**修复**：确认 `app/build.gradle` 里有：

```gradle
androidResources {
    noCompress 'onnx', 'bin', 'json'
}
```

### 8.5 16 KB page size 警告

```
Warning: libonnxruntime4j_jni.so is not 16 KB aligned
```

**影响**：只影响 Android 15+ 上架 Google Play 的合规性。
荣耀 Magic V2 是 4 KB page size，本地运行完全不受影响。可忽略。

### 8.6 界面一片黑 / 看不到按钮

**根因**：主题是 `Theme.Material3.DayNight`，在**系统浅色模式**下走浅色分支
→ 文字/按钮配色是深色 → 画在硬编码的深色背景 `#101014` 上完全看不见。
（GM1910 / Android 10 实测，Magic V2 因为系统是深色模式所以没暴露）

**修复**：`values/themes.xml` 改成 `Theme.Material3.Dark.NoActionBar`，强制深色。

### 8.7 `ORT_INVALID_PROTOBUF: Failed to load model because protobuf parsing failed`

**根因**：`assets.open().readBytes()` 对 >1 MB 的 asset 在某些 Android 版本上会短读
（APK 里的 onnx 字节是对的，SHA256 校验过；但读出来的不完整）。

**修复**：`ModelRunner.readAssetByFd()` 用 `assets.openFd()` + `FileChannel`
直接从 APK 的 fd 读原始字节（依赖 `noCompress 'onnx'`），
读不全就抛 `IOException` 而不是把半截数据喂给 ORT。

```kotlin
val afd = ctx.assets.openFd(assetPath)
FileInputStream(afd.fileDescriptor).use { fis ->
    val ch = fis.channel
    ch.position(afd.startOffset)          // asset 在 APK 里的偏移，不能漏
    ...读满 afd.length 字节...
}
```

> ⚠️ 这个偏移量 `startOffset` 很关键 —— 直接读 fd 会从 APK 开头读，
> 拿到的是 zip 头部而不是 onnx 内容。

### 8.8 导入数据时提示「没找到病例数据」

App 会逐层搜索（深度 3），并把每层的扫描结果打在错误弹窗里：

```
选中的目录里没找到病例数据
选中的是「Download」
  「Download」: 12 项（3 个目录，其中 0 个含 volume.bin）
  「Download/dataset_phone」: 4 项（4 个目录，其中 4 个含 volume.bin）

需要选中的目录里直接包含 s00xx 这样的病例子目录，
且每个病例目录里有 volume.bin
```

按这个提示检查手机上文件结构是否正确。

### 8.9 点云看起来是扁的 / 分不清器官

1. **确认光照生效** —— 新版 shader 有明暗变化，如果全是同色说明 shader 没加载
2. **调整器官筛选** —— 默认全开，点「器官筛选」可以关掉大面积器官（如肝）突出小器官
3. **缩放** —— 双指放大后能看清单个器官的表面细节

### 8.10 内置病例显示「数据: 未导入」/ 模型大小 `0.0 MB`

**现象**：

```
模型: 内置 3 个，导入 0 个    数据: 未导入
已切换到 CMUNeXt   0.0 MB
```

**两个独立的坑**：

**坑 1 —— `assets.list()` 在 APK 模式下返回空**

`VolumeLoader` 原来用 `assets.list("dataset_phone")` 拿内置病例列表。
但 AAPT2 **不写目录条目**（zip 里只有 `assets/dataset_phone/s0058/label.bin`
这种完整路径，没有 `assets/dataset_phone/` 这一条），
`AssetManager.list()` 在 APK 模式下返回 null/空 → 病例列表变成空的。

`ModelRunner` 用 `assets.openFd()` 直接读文件，所以模型能读到，
只有**病例列表**受影响（模型名还在是因为硬编码 `BUILT_IN` 列表）。

**修复**：改成读 `assets/dataset_phone/index.json`：

```json
{"cases": ["s0058"]}
```

```kotlin
private val builtInCases: List<String> by lazy {
    try {
        assets.open("dataset_phone/index.json").use { ins ->
            val j = JSONObject(ins.readBytes().toString(Charsets.UTF_8))
            val arr = j.optJSONArray("cases")
            if (arr == null) emptyList() else (0 until arr.length()).map { arr.getString(it) }
        }
    } catch (e: Exception) {
        listOf("s0058")     // 兜底
    }
}
```

`Importer.datasetStatus()` 也改成调 `VolumeLoader.builtInCount()`（原来也是 `assets.list`）。

**坑 2 —— 装了个「空包」**

如果 APK 是**在 `assets/` 被清空之后**构建的（比如重新 `git clone` 后忘了按
[§2.5](#25-填充内置资源assets) 填 assets），APK 里根本没有模型/数据。

**怎么判断**：看界面里模型大小是不是 **`0.0 MB`** —— 是的话就是空包。

**修复**：按 [§2.5](#25-填充内置资源assets) 把 `assets/` 填好，重新 `assembleRelease`。

---

## 9. 性能参考

在 **荣耀 Magic V2**（骁龙 8 Gen 2）上实测：

| 指标 | 数值 |
|---|---|
| 模型大小 | CMUNeXt 12.1 MB / U_Net 131.7 MB / UNet3plus 103.0 MB |
| 单层推理 | CMUNeXt 最快；U_Net / UNet3plus 参数是其 11 倍，慢很多 |
| 全卷推理（325 层） | 见 App 状态栏「推理完成」 |
| 点云提取 | ~60 ms（并行化后，50 万点） |
| 渲染帧率 | 60 FPS（`RENDERMODE_WHEN_DIRTY`，静止时不重绘） |

> **U_Net / UNet3plus 为什么慢**：参数量 34.5M / 27.0M，是 CMUNeXt（3.15M）的 11 倍 / 9 倍。
> 325 层在手机 CPU 上可能要几分钟，这是正常的，不是卡死。
> 演示建议用 CMUNeXt，另外两个用来对比"更大模型的效果"。

---

## 10. 相关文档

- [`../README.md`](../README.md) —— 项目总览、环境、快速开始
- [`../TRAIN_phone.md`](../TRAIN_phone.md) —— 训练侧完整流程
- [`安装说明.txt`](安装说明.txt) —— 给最终用户的纯文本安装/使用说明

---

## 11. 引用与许可

| 对象 | 许可 |
|---|---|
| 本 App 代码（基于 FengheTang 的仓库） | **MIT License**（Copyright (c) 2023 Fenghe Tang） |
| TotalSegmentator 代码 | Apache 2.0（本项目只用了 `total` 任务） |

**APK 里打包了 `assets/dataset_phone/s0058`（真实病例）和三个训练出来的模型。
数据集页面要求使用该数据时引用这篇论文**：

> Wasserthal J, Breit H-C, Meyer MT, et al.
> **TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images**.
> *Radiology: Artificial Intelligence*, 2023;**5(5)**:e230024.
> DOI: [10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024)
> — 数据源：[Zenodo record 10047263](https://zenodo.org/records/10047263)

完整说明（含本项目对数据的预处理）见
[`../README.md` §8](../README.md#8-引用与许可)。
