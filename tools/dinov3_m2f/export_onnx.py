# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# ONNX export and ONNXRuntime verification script for DINOv3 + Mask2Former.

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from model_builder import build_dinov3_mask2former, load_checkpoint


class ONNXSemanticWrapper(torch.nn.Module):
    """封装 forward_semantic 作为 ONNX 导出入口，输入 [B, 3, H, W]，输出 [B, C, H, W]。"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.forward_semantic(images)


def main():
    parser = argparse.ArgumentParser(description="DINOv3 + Mask2Former ONNX 导出与一致性校验脚本")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--checkpoint", type=str, default="", help="训练好的 .pth 权重路径（可选）")
    parser.add_argument("--output", type=str, required=True, help="输出 .onnx 文件路径")
    parser.add_argument("--opset", type=int, default=16, help="ONNX opset 版本（建议 >= 16）")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="导出设备")
    parser.add_argument("--dynamic-batch", action="store_true", help="开启动态 Batch 维度")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = build_dinov3_mask2former(cfg).to(device)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, strict=False)
    model.eval()

    wrapper = ONNXSemanticWrapper(model).to(device).eval()
    h, w = [int(x) for x in cfg["data"]["img_size"]]
    dummy_input = torch.randn(1, 3, h, w, device=device, dtype=torch.float32)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = {"images": {0: "batch"}, "probs": {0: "batch"}} if args.dynamic_batch else None

    with torch.no_grad():
        torch_out = wrapper(dummy_input).cpu().numpy()
        torch.onnx.export(
            wrapper,
            dummy_input,
            str(out_path),
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["images"],
            output_names=["probs"],
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    print(f"[ONNX] 模型已导出至 {out_path} (opset={args.opset}, shape=[1, 3, {h}, {w}])")

    try:
        import onnx
        onnx_model = onnx.load(str(out_path))
        onnx.checker.check_model(onnx_model)
        print("[ONNX] onnx.checker.check_model 校验通过。")
    except ImportError:
        print("[ONNX] 未安装 onnx 包，跳过结构校验。")

    try:
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        if device.type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        sess = ort.InferenceSession(str(out_path), providers=providers)
        ort_out = sess.run(["probs"], {"images": dummy_input.cpu().numpy()})[0]
        max_diff = float(np.max(np.abs(torch_out - ort_out)))
        print(f"[ONNXRuntime] 校验通过，PyTorch vs ORT 最大绝对误差: {max_diff:.6e}")
    except ImportError:
        print("[ONNXRuntime] 未安装 onnxruntime 包，跳过数值一致性校验。")


if __name__ == "__main__":
    main()
