# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Standalone inference script for DINOv3 + Mask2Former semantic segmentation.

import argparse
import json
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import yaml

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from dataset import IMAGENET_MEAN, IMAGENET_STD, IMAGE_EXTS
from instance_metrics import decode_instance_predictions, render_instance_overlay
from model_builder import build_dinov3_mask2former, load_checkpoint


def make_palette(num_classes: int) -> np.ndarray:
    """生成固定可复现的 RGB 调色板（索引 0 背景为黑色）。"""
    rng = np.random.default_rng(42)
    palette = rng.integers(32, 255, size=(max(num_classes, 256), 3), dtype=np.uint8)
    palette[0] = [0, 0, 0]
    return palette


def preprocess_image(img: Image.Image) -> torch.Tensor:
    tensor = TF.to_tensor(img.convert("RGB"))
    return TF.normalize(tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD).unsqueeze(0)


@torch.no_grad()
def predict_whole(model, img_tensor: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
    """整图推理：先缩放到可被 32 整除的推理尺寸，再插值回原图尺寸。"""
    orig_h, orig_w = img_tensor.shape[-2:]
    resized = F.interpolate(img_tensor, size=target_size, mode="bilinear", align_corners=False)
    probs = model.forward_semantic(resized)
    return F.interpolate(probs, size=(orig_h, orig_w), mode="bilinear", align_corners=False)


@torch.no_grad()
def predict_slide(
    model,
    img_tensor: torch.Tensor,
    crop_size: Tuple[int, int],
    stride: Tuple[int, int],
    num_classes: int,
) -> torch.Tensor:
    """滑窗重叠推理：对高分辨率图像分块推理并加权平均。"""
    _, _, h_img, w_img = img_tensor.shape
    h_crop, w_crop = crop_size
    h_stride, w_stride = stride

    # 若原图小于 crop_size，先 pad 到至少 crop_size
    pad_h = max(h_crop - h_img, 0)
    pad_w = max(w_crop - w_img, 0)
    padded = F.pad(img_tensor, (0, pad_w, 0, pad_h), value=0.0) if (pad_h > 0 or pad_w > 0) else img_tensor
    _, _, h_pad, w_pad = padded.shape

    h_grids = max(h_pad - h_crop + h_stride - 1, 0) // h_stride + 1
    w_grids = max(w_pad - w_crop + w_stride - 1, 0) // w_stride + 1

    preds = padded.new_zeros((1, num_classes, h_pad, w_pad), dtype=torch.float32)
    count_mat = padded.new_zeros((1, 1, h_pad, w_pad), dtype=torch.float32)

    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1 = h_idx * h_stride
            x1 = w_idx * w_stride
            y2 = min(y1 + h_crop, h_pad)
            x2 = min(x1 + w_crop, w_pad)
            y1 = max(y2 - h_crop, 0)
            x1 = max(x2 - w_crop, 0)

            crop = padded[:, :, y1:y2, x1:x2]
            crop_probs = model.forward_semantic(crop)
            preds[:, :, y1:y2, x1:x2] += crop_probs
            count_mat[:, :, y1:y2, x1:x2] += 1.0

    preds = preds / count_mat.clamp(min=1.0)
    return preds[:, :, :h_img, :w_img]


def main():
    parser = argparse.ArgumentParser(description="DINOv3 + Mask2Former 语义分割推理脚本")
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--checkpoint", type=str, required=True, help="训练好的 .pth 权重路径")
    parser.add_argument("--input", type=str, required=True, help="输入图片或文件夹路径")
    parser.add_argument("--output", type=str, required=True, help="输出目录")
    parser.add_argument("--mode", type=str, default="", choices=["", "whole", "slide"], help="推理模式覆盖")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_dinov3_mask2former(cfg).to(device)
    load_checkpoint(model, args.checkpoint, strict=False)
    model.eval()

    task = str(cfg.get("task", "semantic")).lower()
    icfg = cfg.get("infer", {})
    mode = args.mode or icfg.get("mode", "whole")
    img_size = tuple(cfg["data"]["img_size"])
    crop_size = tuple(icfg.get("crop_size", img_size))
    stride = tuple(icfg.get("stride", [crop_size[0] * 3 // 4, crop_size[1] * 3 // 4]))
    alpha = float(icfg.get("alpha", 0.5))
    num_classes = int(cfg["model"]["num_classes"])
    palette = make_palette(num_classes)

    in_path = Path(args.input)
    if in_path.is_file():
        img_paths = [in_path]
    elif in_path.is_dir():
        img_paths = [p for p in sorted(in_path.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        raise FileNotFoundError(f"输入路径不存在: {in_path}")

    out_dir = Path(args.output)
    vis_out_dir = out_dir / "overlay"
    vis_out_dir.mkdir(parents=True, exist_ok=True)

    if task == "instance":
        res_out_dir = out_dir / "results"
        res_out_dir.mkdir(parents=True, exist_ok=True)
        score_th = float(icfg.get("score_thresh", 0.5))
        mask_th = float(icfg.get("mask_thresh", 0.5))
        max_det = int(icfg.get("max_detections", 100))

        for p in img_paths:
            pil_img = Image.open(p).convert("RGB")
            orig_w, orig_h = pil_img.size
            img_tensor = preprocess_image(pil_img).to(device)
            resized = F.interpolate(img_tensor, size=img_size, mode="bilinear", align_corners=False)
            with torch.no_grad():
                pred_logits, pred_masks = model.forward_instance(resized)
            pred_masks_orig = F.interpolate(pred_masks, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            inst = decode_instance_predictions(
                pred_logits[0], pred_masks_orig[0], score_thresh=score_th, mask_thresh=mask_th, max_detections=max_det
            )

            orig_np = np.array(pil_img, dtype=np.uint8)
            vis_np = render_instance_overlay(
                orig_np, inst["masks"], inst["labels"], scores=inst["scores"], boxes=inst["boxes"], alpha=alpha
            )
            Image.fromarray(vis_np).save(vis_out_dir / f"{p.stem}.png")

            records = []
            for i in range(inst["scores"].shape[0]):
                records.append(
                    {
                        "class_id": int(inst["labels"][i].item()),
                        "score": round(float(inst["scores"][i].item()), 4),
                        "bbox": [round(float(v), 2) for v in inst["boxes"][i].tolist()],
                        "area": int(inst["masks"][i].sum().item()),
                    }
                )
            (res_out_dir / f"{p.stem}.json").write_text(
                json.dumps({"image": p.name, "instances": records}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        print(f"[Infer] 完成 {len(img_paths)} 张图像实例分割推理，结果已保存至 {out_dir}")
        return

    mask_out_dir = out_dir / "masks"
    mask_out_dir.mkdir(parents=True, exist_ok=True)

    for p in img_paths:
        pil_img = Image.open(p).convert("RGB")
        img_tensor = preprocess_image(pil_img).to(device)
        if mode == "slide":
            probs = predict_slide(model, img_tensor, crop_size, stride, num_classes)
        else:
            probs = predict_whole(model, img_tensor, img_size)

        pred_mask = probs.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        Image.fromarray(pred_mask, mode="L").save(mask_out_dir / f"{p.stem}.png")

        color_mask = palette[pred_mask]
        orig_np = np.array(pil_img, dtype=np.float32)
        fg = pred_mask > 0
        blended = orig_np.copy()
        blended[fg] = (1.0 - alpha) * orig_np[fg] + alpha * color_mask[fg].astype(np.float32)
        Image.fromarray(blended.clip(0, 255).astype(np.uint8)).save(vis_out_dir / f"{p.stem}.png")

    print(f"[Infer] 完成 {len(img_paths)} 张图像推理（mode={mode}），结果已保存至 {out_dir}")


if __name__ == "__main__":
    main()
