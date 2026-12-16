此目录原本放打包进 APK 的大资源（287 MB），**已从仓库里移除**。

## 恢复（1 秒）

```powershell
cd Android
.\restore_assets.ps1
```

它会从 `Android/OrganCloud-*.apk` 里提取回来：

```
assets/
├── models/CMUNeXt.onnx          12 MB
├── models/U_Net.onnx           131 MB
├── models/UNet3plus.onnx       103 MB
├── dataset_phone/s0058/volume.bin   20 MB
├── dataset_phone/s0058/label.bin    20 MB
├── dataset_phone/s0058/meta.json
└── dataset_phone/index.json     ← 内置病例清单
```

## `dataset_phone/index.json` 是必须的

`VolumeLoader` 靠它拿内置病例列表 —— `assets.list()` 在 APK 模式下返回空
（AAPT2 打包不写目录条目，详见 `Android/README.md` §8.10）。
少了它界面会显示「数据: 未导入」。

## 手动填（APK 也没了的话）

按 `Android/README.md` §2.5 的说明，从流水线产物拷进来：

```bash
cd Android/app/src/main/assets
mkdir -p models dataset_phone/s0058

cp $PROJECT_ROOT/deploy/CMUNeXt.onnx    models/
cp $PROJECT_ROOT/deploy/U_Net.onnx      models/
cp $PROJECT_ROOT/deploy/UNet3plus.onnx  models/
cp $PROJECT_ROOT/dataset_phone/s0058/{volume.bin,label.bin,meta.json} dataset_phone/s0058/
echo '{"cases": ["s0058"]}' > dataset_phone/index.json
```

## 不填也能编译

只是 APK 里没有内置模型/病例 —— App 仍然可以用「导入模型」「导入数据」手动添加。
