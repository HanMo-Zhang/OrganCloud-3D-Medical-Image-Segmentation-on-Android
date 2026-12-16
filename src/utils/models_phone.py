#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · 新增文件】

6 个模型的统一构造入口 + 延迟导入

为什么延迟导入：
    UNetplus 依赖 torchvision 的 resnet34，其他模型各有依赖差异。
    改成「用到才 import」，缺依赖只影响那一个模型。

支持的 6 个模型（都是纯卷积，算子干净，端侧可部署）：
    U_Net / AttU_Net / UNetplus / UNet3plus / CMUNet / CMUNeXt

用法：
    from src.utils.models_phone import instantiate_model
    model = instantiate_model("CMUNeXt", num_classes=14, in_ch=5)
"""
__all__ = ["instantiate_model", "SUPPORTED_MODELS", "check_available"]


SUPPORTED_MODELS = [
    "U_Net",
    "AttU_Net",
    "UNetplus",
    "UNet3plus",
    "CMUNet",
    "CMUNeXt",
]


def instantiate_model(name, num_classes, in_ch, img_size=256):
    """
    Args:
        name:        模型名（见 SUPPORTED_MODELS）
        num_classes: 输出类别数（含背景）
        in_ch:       输入通道数（= 2.5D 的 K）
        img_size:    保留参数，当前 6 个模型不需要
    """
    if name == "U_Net":
        from src.network.conv_based.U_Net import U_Net
        return U_Net(img_ch=in_ch, output_ch=num_classes)

    if name == "AttU_Net":
        from src.network.conv_based.AttU_Net import AttU_Net
        return AttU_Net(img_ch=in_ch, output_ch=num_classes)

    if name == "UNetplus":
        if in_ch != 3:
            raise ValueError(
                f"UNetplus 的 ResNet34 骨干硬编码 3 通道，当前 K={in_ch}。\n"
                f"  解决：config_phone.K_BY_MODEL 里应有 'UNetplus': 3"
            )
        from src.network.conv_based.UNetplus import ResNet34UnetPlus
        return ResNet34UnetPlus(num_class=num_classes)

    if name == "UNet3plus":
        from src.network.conv_based.UNet3plus import UNet3plus
        return UNet3plus(in_channels=in_ch, n_classes=num_classes)

    if name == "CMUNet":
        from src.network.conv_based.CMUNet import CMUNet
        return CMUNet(img_ch=in_ch, output_ch=num_classes)

    if name == "CMUNeXt":
        # 注意：本库的 cmunext() / cmunext_s() / cmunext_l() 工厂函数有 bug ——
        # 它们签名里有 input_channel / num_classes，但内部硬编码成
        #     return CMUNeXt(..., input_channel=3, num_classes=1)
        # 传进去的参数被直接丢弃（会导致 K=5 时报 3 通道不匹配）。
        # 这里绕过工厂函数，直接实例化类 —— 类的 __init__ 是正确的。
        from src.network.conv_based.CMUNeXt import CMUNeXt
        return CMUNeXt(
            input_channel=in_ch,
            num_classes=num_classes,
            dims=[16, 32, 128, 160, 256],
            depths=[1, 1, 1, 3, 1],
            kernels=[3, 3, 7, 7, 7],
        )

    raise ValueError(f"未知模型 '{name}'。可选：{SUPPORTED_MODELS}")


def check_available(in_ch=5, num_classes=14, img_size=256):
    """
    体检：逐个尝试构造模型，报告参数量。
    不加载权重，纯 CPU 构造后立即释放。

    用法：
        python -m src.utils.models_phone
    """
    import gc
    ok, fail = [], []
    print(f"检查 {len(SUPPORTED_MODELS)} 个模型"
          f"（in_ch={in_ch}, classes={num_classes}）\n")
    for name in SUPPORTED_MODELS:
        try:
            m = instantiate_model(name, num_classes, in_ch, img_size)
            n = sum(p.numel() for p in m.parameters())
            ok.append((name, n))
            print(f"  ✅ {name:12s} {n/1e6:7.2f} M")
            del m
        except Exception as e:
            fail.append((name, f"{type(e).__name__}: {e}"))
            print(f"  ❌ {name:12s} {type(e).__name__}: {str(e).splitlines()[0]}")
        gc.collect()

    print(f"\n可用 {len(ok)} / {len(SUPPORTED_MODELS)}")
    if fail:
        print("\n不可用的模型及原因：")
        for n, e in fail:
            print(f"  - {n}: {e.splitlines()[0]}")
    return ok, fail


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    check_available()
