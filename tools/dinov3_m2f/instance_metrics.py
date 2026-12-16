# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Pure PyTorch/NumPy Mask AP50/AP75/mAP@[0.5:0.95] evaluator and instance visualization utilities.

from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from dataset import IMAGENET_MEAN, IMAGENET_STD


def decode_instance_predictions(
    pred_logits: torch.Tensor,
    pred_masks: torch.Tensor,
    score_thresh: float = 0.5,
    mask_thresh: float = 0.5,
    max_detections: int = 100,
) -> Dict[str, torch.Tensor]:
    """将单张图的 Mask2Former 输出解码为独立实例集合。

    Args:
        pred_logits: [Q, C + 1]
        pred_masks:  [Q, H, W] (未经过 sigmoid 的 logits)
    Returns:
        dict: {"scores": [N], "labels": [N], "masks": BoolTensor[N, H, W], "boxes": FloatTensor[N, 4]}
    """
    num_queries, num_classes_plus_1 = pred_logits.shape
    num_classes = num_classes_plus_1 - 1
    probs = F.softmax(pred_logits.float(), dim=-1)[..., :-1]  # [Q, C]

    k = min(max_detections, num_queries * num_classes)
    flat_scores = probs.reshape(-1)
    topk_scores, topk_indices = torch.topk(flat_scores, k=k)
    keep = topk_scores >= score_thresh
    topk_scores = topk_scores[keep]
    topk_indices = topk_indices[keep]

    h, w = pred_masks.shape[-2:]
    if topk_scores.numel() == 0:
        return {
            "scores": torch.empty((0,), dtype=torch.float32, device=pred_logits.device),
            "labels": torch.empty((0,), dtype=torch.long, device=pred_logits.device),
            "masks": torch.empty((0, h, w), dtype=torch.bool, device=pred_logits.device),
            "boxes": torch.empty((0, 4), dtype=torch.float32, device=pred_logits.device),
        }

    query_idx = topk_indices // num_classes
    labels = topk_indices % num_classes
    mask_probs = pred_masks[query_idx].float().sigmoid()
    masks = mask_probs >= mask_thresh

    non_empty = masks.flatten(1).any(dim=1)
    topk_scores = topk_scores[non_empty]
    labels = labels[non_empty]
    masks = masks[non_empty]

    boxes = []
    for m in masks:
        ys, xs = torch.where(m)
        boxes.append(torch.stack([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]).float())
    boxes_t = torch.stack(boxes, dim=0) if boxes else torch.empty((0, 4), dtype=torch.float32, device=pred_logits.device)

    return {
        "scores": topk_scores,
        "labels": labels,
        "masks": masks,
        "boxes": boxes_t,
    }


def _compute_mask_iou(pred_masks: torch.Tensor, gt_masks: torch.Tensor) -> np.ndarray:
    """计算 [P, H, W] 与 [G, H, W] 的 Mask IoU 矩阵 [P, G]。"""
    p = pred_masks.reshape(pred_masks.shape[0], -1).float()
    g = gt_masks.reshape(gt_masks.shape[0], -1).to(device=p.device, dtype=torch.float32)
    inter = torch.mm(p, g.t())
    area_p = p.sum(dim=1, keepdim=True)
    area_g = g.sum(dim=1, keepdim=True).t()
    union = area_p + area_g - inter
    iou = torch.where(union > 0, inter / union.clamp(min=1.0), torch.zeros_like(inter))
    return iou.cpu().numpy()


def _compute_coco_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """COCO 101 点插值 AP 计算。"""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    recall_thresholds = np.linspace(0.0, 1.0, 101)
    ap = np.mean([np.max(mpre[mrec >= r]) if np.any(mrec >= r) else 0.0 for r in recall_thresholds])
    return float(ap)


def compute_mask_map(
    all_preds: List[Dict[str, torch.Tensor]],
    all_gts: List[Dict[str, torch.Tensor]],
    num_classes: int,
) -> Dict[str, float]:
    """纯 PyTorch/NumPy 计算 Mask AP50、AP75 与 mAP@[0.5:0.95]。"""
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    aps_per_thr: Dict[float, List[float]] = {float(t): [] for t in iou_thresholds}

    for cls_id in range(num_classes):
        gt_by_img: Dict[int, torch.Tensor] = {}
        total_gt = 0
        for img_idx, gt in enumerate(all_gts):
            keep = gt["labels"] == cls_id
            if keep.any():
                gt_by_img[img_idx] = gt["masks"][keep] > 0.5
                total_gt += int(keep.sum().item())

        if total_gt == 0:
            continue

        pred_records = []
        for img_idx, pred in enumerate(all_preds):
            keep = pred["labels"] == cls_id
            if keep.any():
                scores = pred["scores"][keep].cpu().numpy()
                masks = pred["masks"][keep]
                for s, m in zip(scores, masks):
                    pred_records.append((float(s), img_idx, m))

        if not pred_records:
            for t in iou_thresholds:
                aps_per_thr[float(t)].append(0.0)
            continue

        pred_records.sort(key=lambda x: x[0], reverse=True)

        # 预计算每张图上本类预测与 GT 的 IoU
        img_iou_cache: Dict[int, np.ndarray] = {}
        img_pred_indices: Dict[int, List[int]] = {}
        for p_idx, (_, img_idx, m) in enumerate(pred_records):
            img_pred_indices.setdefault(img_idx, []).append(p_idx)
        for img_idx, p_indices in img_pred_indices.items():
            if img_idx in gt_by_img:
                p_stack = torch.stack([pred_records[i][2] for i in p_indices], dim=0)
                img_iou_cache[img_idx] = _compute_mask_iou(p_stack, gt_by_img[img_idx])

        for thr in iou_thresholds:
            matched = {img_idx: np.zeros(gt_m.shape[0], dtype=bool) for img_idx, gt_m in gt_by_img.items()}
            tp = np.zeros(len(pred_records), dtype=np.float32)
            fp = np.zeros(len(pred_records), dtype=np.float32)
            local_counters: Dict[int, int] = {img_idx: 0 for img_idx in img_pred_indices}

            for p_idx, (_, img_idx, _) in enumerate(pred_records):
                local_i = local_counters[img_idx]
                local_counters[img_idx] += 1
                if img_idx not in img_iou_cache:
                    fp[p_idx] = 1.0
                    continue
                ious = img_iou_cache[img_idx][local_i]
                best_gt = int(np.argmax(ious))
                if ious[best_gt] >= thr and not matched[img_idx][best_gt]:
                    matched[img_idx][best_gt] = True
                    tp[p_idx] = 1.0
                else:
                    fp[p_idx] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / float(total_gt)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)
            aps_per_thr[float(thr)].append(_compute_coco_ap(recalls, precisions))

    ap50 = float(np.mean(aps_per_thr[0.5])) if aps_per_thr[0.5] else 0.0
    ap75_key = min(aps_per_thr.keys(), key=lambda x: abs(x - 0.75))
    ap75 = float(np.mean(aps_per_thr[ap75_key])) if aps_per_thr[ap75_key] else 0.0
    all_aps = [float(np.mean(v)) for v in aps_per_thr.values() if v]
    m_ap = float(np.mean(all_aps)) if all_aps else 0.0
    return {"mAP": m_ap, "AP50": ap50, "AP75": ap75}


def _instance_colors(n: int) -> np.ndarray:
    rng = np.random.default_rng(123)
    return rng.integers(50, 255, size=(max(n, 1), 3), dtype=np.uint8)


def render_instance_overlay(
    img_np: np.ndarray,
    masks: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor | None = None,
    boxes: torch.Tensor | None = None,
    alpha: float = 0.5,
) -> np.ndarray:
    """在 RGB uint8 图像上绘制不同颜色的独立实例掩码与可选边界框/置信度。"""
    out = img_np.astype(np.float32).copy()
    n = masks.shape[0]
    if n == 0:
        return img_np.astype(np.uint8)

    colors = _instance_colors(n)
    masks_np = masks.detach().cpu().numpy() > 0.5
    for i in range(n):
        fg = masks_np[i]
        if np.any(fg):
            out[fg] = (1.0 - alpha) * out[fg] + alpha * colors[i].astype(np.float32)

    pil_img = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    if boxes is not None and boxes.shape[0] == n:
        draw = ImageDraw.Draw(pil_img)
        boxes_np = boxes.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy() if scores is not None else None
        for i in range(n):
            c = tuple(int(x) for x in colors[i])
            x1, y1, x2, y2 = [float(v) for v in boxes_np[i]]
            draw.rectangle([x1, y1, x2, y2], outline=c, width=2)
            txt = f"c{int(labels_np[i])}"
            if scores_np is not None:
                txt += f" {scores_np[i]:.2f}"
            draw.text((x1 + 2, max(0.0, y1 - 12)), txt, fill=c)
    return np.array(pil_img, dtype=np.uint8)


def save_instance_comparison(
    image_tensor: torch.Tensor,
    gt_target: Dict[str, torch.Tensor],
    pred_dict: Dict[str, torch.Tensor],
    save_path: Path,
    alpha: float = 0.5,
) -> None:
    """保存实例分割三联对比图：[原图 | GT 实例叠加 | Pred 实例+框叠加]。"""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    img_np = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    img_np = ((img_np * std + mean) * 255.0).clip(0, 255).astype(np.uint8)

    gt_vis = render_instance_overlay(img_np, gt_target["masks"], gt_target["labels"], alpha=alpha)
    pred_vis = render_instance_overlay(
        img_np,
        pred_dict["masks"],
        pred_dict["labels"],
        scores=pred_dict["scores"],
        boxes=pred_dict["boxes"],
        alpha=alpha,
    )
    concat = np.concatenate([img_np, gt_vis, pred_vis], axis=1)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(concat).save(save_path)
