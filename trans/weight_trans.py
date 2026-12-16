#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
【MobileSeg · trans/ 目录】

模型导出：.pth -> ONNX（Android 端用 ONNX Runtime 直接加载）

只做四件事：
    1. 按 config 构建模型并加载 best.pth
    2. 导出 ONNX（静态 shape，移动端必需）
    3. 打印算子清单，标出移动端不友好的算子
    4. 用 onnxruntime 跑一遍做数值对齐（等价于 Android 端的加载测试）

为什么用 ONNX 而不是 TFLite：
    TFLite 依赖 TensorFlow，而 TF 2.16+ 强制 numpy>=2，
    torch 2.0.1 又只能 numpy<2 —— 版本死锁。
    ONNX Runtime 的 Android AAR 可以直接吃 .onnx，依赖干净。

依赖（只需这些）：
    pip install "numpy==1.26.4" "onnx==1.16.2" "ml_dtypes==0.3.2" "onnxruntime==1.17.3"

用法：
    cd /home/server4090/hmzhang/MobileSeg
    python trans/weight_trans.py --model CMUNeXt

产出：
    deploy/<MODEL>.onnx
    deploy/<MODEL>_export_info.json     <- Android 端读这个拿 I/O 名称和形状
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# trans/ 的上一级就是项目根（MobileSeg/）
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_phone import Config, get_k
from src.utils.models_phone import instantiate_model

# 移动端 runtime 里风险较高的算子
RISKY_OPS = {
    "Conv3D": "ONNX Runtime Mobile / NNAPI 均不支持 5D 卷积",
    "ConvTranspose3D": "同上",
    "DFT": "移动端无实现",
    "Einsum": "ORT Mobile 支持但性能差",
    "LayerNormalization": "ORT 支持，NNAPI 可能回退到 CPU",
    "Softmax": "ORT 支持，NNAPI 支持有限",
    "Erf": "GELU 展开产生。ORT 支持，但 NNAPI 大概率回退到 CPU",
}


def check_deps():
    """torch 2.x 的 torch.onnx.export 把 onnx 当硬依赖"""
    missing = []

    try:
        import onnx  # noqa: F401
    except ImportError:
        missing.append(("onnx", "pip install onnx==1.16.2"))

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        missing.append(("onnxruntime", "pip install onnxruntime==1.17.3"))

    if missing:
        print("=" * 70)
        print("[FATAL] 缺少依赖：")
        for m, h in missing:
            print(f"    {m:14s} -> {h}")
        print()
        print("  推荐一次性装齐（兼容 torch 2.0.1 + numpy 1.x）：")
        print('    pip install --force-reinstall "numpy==1.26.4" \\')
        print('        "onnx==1.16.2" "ml_dtypes==0.3.2" "onnxruntime==1.17.3"')
        print("=" * 70)
        return False
    return True


def load_model(model_name, k, num_classes, ckpt_path, device="cpu"):
    """构建模型并加载权重。兼容 state_dict 和 {'state_dict': ...} 两种格式"""
    model = instantiate_model(model_name, num_classes, k).to(device)

    sd = torch.load(str(ckpt_path), map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[ckpt ] 已加载 {ckpt_path}")
    if missing:
        print(f"[ckpt ] ⚠ 缺少 {len(missing)} 个 key（前 5 个）：{missing[:5]}")
    if unexpected:
        print(f"[ckpt ] ⚠ 多余 {len(unexpected)} 个 key（前 5 个）：{unexpected[:5]}")
    if missing or unexpected:
        print("[ckpt ] ⚠ 权重没有完全对上，导出的模型可能不准")

    model.eval()
    return model


def export_onnx(model, dummy, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=["input"], output_names=["logits"],
        opset_version=13,
        do_constant_folding=True,
        dynamic_axes=None,          # 静态 shape：移动端必需
    )
    size_mb = out_path.stat().st_size / 1e6
    print(f"[onnx ] 已导出 -> {out_path}  ({size_mb:.2f} MB)")
    return size_mb


def check_ops(onnx_path):
    import onnx
    m = onnx.load(str(onnx_path))
    counts = {}
    for node in m.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1

    print("\n" + "=" * 70)
    print("ONNX 算子清单")
    print("=" * 70)
    for op, c in sorted(counts.items(), key=lambda x: -x[1]):
        mark = f"   ⚠ {RISKY_OPS[op]}" if op in RISKY_OPS else ""
        print(f"  {op:24s} x{c:<5d}{mark}")

    bad = [k for k in counts if k in ("Conv3D", "ConvTranspose3D", "DFT")]
    print()
    if bad:
        print(f"❌ 有移动端不支持的算子：{bad}")
        print("   ONNX Runtime Mobile 加载会直接失败。")
    else:
        print("✅ 所有算子 ONNX Runtime Mobile 都能加载")

    # GELU 成本估算（Erf 在 NNAPI 上会回退到 CPU）
    if counts.get("Erf", 0):
        print(f"\nℹ️  Erf x{counts['Erf']}（来自 GELU）")
        print("    在 NNAPI 上大概率回退到 CPU 执行，会拖慢推理。")
        print("    若要根治：把模型里的 nn.GELU() 换成 nn.ReLU6() 后重训。")

    return counts


def verify_numeric(model, onnx_path, dummy):
    """用 ORT 跑一遍，等价于验证 Android 端能否加载"""
    import onnxruntime as ort

    print("\n" + "=" * 70)
    print("ONNX Runtime 加载测试（模拟 Android 端）")
    print("=" * 70)
    print(f"  ort 版本 : {ort.__version__}")
    print(f"  可用 EP  : {ort.get_available_providers()}")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    print(f"  输入     : name='{inp.name}'  shape={inp.shape}  dtype={inp.type}")
    print(f"  输出     : name='{out.name}'  shape={out.shape}  dtype={out.type}")

    onnx_out = sess.run(None, {inp.name: dummy.numpy()})[0]

    with torch.no_grad():
        torch_out = model(dummy).numpy()

    max_abs = float(np.max(np.abs(torch_out - onnx_out)))
    mean_abs = float(np.mean(np.abs(torch_out - onnx_out)))
    agree = float((torch_out.argmax(1) == onnx_out.argmax(1)).mean())

    print("\n  数值对齐（PyTorch vs ONNX Runtime）")
    print(f"    max  |diff|     = {max_abs:.3e}")
    print(f"    mean |diff|     = {mean_abs:.3e}")
    print(f"    argmax 一致率   = {agree*100:.4f}%")

    if max_abs < 1e-4:
        print("    ✅ 对齐良好")
    elif max_abs < 1e-2:
        print("    ⚠ 轻微偏差（通常是 Resize 上采样差异），可接受")
    else:
        print("    ❌ 偏差过大，导出可能有问题")

    if agree < 0.999:
        print(f"    ⚠ argmax 一致率低于 99.9%，说明有像素的分类被改变了")

    return {
        "ort_version": ort.__version__,
        "providers": ort.get_available_providers(),
        "input_name": inp.name,
        "input_shape": inp.shape,
        "input_dtype": inp.type,
        "output_name": out.name,
        "output_shape": out.shape,
        "output_dtype": out.type,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "argmax_agree": agree,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--ckpt", type=str, default=None,
                    help="训练好的 .pth；默认 <ROOT>/runs_phone/<MODEL>_best.pth")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="默认 <ROOT>/deploy")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--num_classes", type=int, default=None)
    args = ap.parse_args()

    cfg = Config()
    model_name = args.model or cfg.MODEL
    k = args.k if args.k is not None else get_k(cfg, model_name)
    num_classes = args.num_classes or cfg.NUM_CLASSES

    if not check_deps():
        return

    ckpt = Path(args.ckpt) if args.ckpt else ROOT / "runs_phone" / f"{model_name}_best.pth"
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "deploy"

    if not ckpt.exists():
        print(f"[FATAL] 找不到权重：{ckpt}")
        return

    device = torch.device("cpu")   # 导出用 CPU，避免混入 CUDA 算子

    print("=" * 70)
    print(f"模型   : {model_name}")
    print(f"输入   : (1, {k}, {args.size}, {args.size})")
    print(f"类别   : {num_classes}")
    print(f"权重   : {ckpt}")
    print(f"输出   : {out_dir}")
    print("=" * 70)

    model = load_model(model_name, k, num_classes, ckpt, device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[model] params = {n_par/1e6:.3f} M")

    dummy = torch.randn(1, k, args.size, args.size)
    with torch.no_grad():
        out = model(dummy)
    print(f"[shape] in {tuple(dummy.shape)} -> out {tuple(out.shape)}")

    onnx_path = out_dir / f"{model_name}.onnx"
    size_mb = export_onnx(model, dummy, onnx_path)
    ops = check_ops(onnx_path)
    ort_info = verify_numeric(model, onnx_path, dummy)

    info = {
        "model": model_name,
        "k": k,
        "num_classes": num_classes,
        "params_M": round(n_par / 1e6, 3),
        "onnx_file": onnx_path.name,
        "onnx_size_MB": round(size_mb, 2),
        "opset": 13,
        "dynamic_axes": None,
        "ops": ops,
        "ort": ort_info,
    }
    info_path = out_dir / f"{model_name}_export_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"[done] ONNX -> {onnx_path}")
    print(f"[done] 信息 -> {info_path}")
    print()
    print("Android 端需要的信息（已写进上面的 json）：")
    print(f"  输入  : \"{ort_info['input_name']}\"  {ort_info['input_shape']}  {ort_info['input_dtype']}")
    print(f"  输出  : \"{ort_info['output_name']}\"  {ort_info['output_shape']}  {ort_info['output_dtype']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
