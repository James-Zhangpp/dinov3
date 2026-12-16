# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Mask2Former HungarianMatcher and SetCriterion with point-sampling for semantic segmentation.

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def point_sample(input_tensor: torch.Tensor, point_coords: torch.Tensor, **kwargs) -> torch.Tensor:
    """在归一化坐标 [0, 1] 处对特征/掩码进行双线性采样。

    Args:
        input_tensor: [N, C, H, W]
        point_coords: [N, P, 2] (x, y in [0, 1])
    Returns:
        [N, C, P]
    """
    add_dim = False
    if point_coords.dim() == 3:
        add_dim = True
        point_coords = point_coords.unsqueeze(2)
    output = F.grid_sample(input_tensor, 2.0 * point_coords - 1.0, **kwargs)
    if add_dim:
        output = output.squeeze(3)
    return output


def get_uncertain_point_coords_with_randomness(
    coarse_logits: torch.Tensor,
    uncertainty_func,
    num_points: int,
    oversample_ratio: float,
    importance_sample_ratio: float,
) -> torch.Tensor:
    """按 Mask2Former 论文采样高不确定性点与随机点，聚焦边缘与难分类像素。"""
    assert oversample_ratio >= 1.0
    assert 0.0 <= importance_sample_ratio <= 1.0
    num_boxes = coarse_logits.shape[0]
    num_sampled = int(num_points * oversample_ratio)
    point_coords = torch.rand(num_boxes, num_sampled, 2, device=coarse_logits.device, dtype=torch.float32)
    point_logits = point_sample(coarse_logits.float(), point_coords, align_corners=False)
    point_uncertainties = uncertainty_func(point_logits)

    num_uncertain_points = int(importance_sample_ratio * num_points)
    num_random_points = num_points - num_uncertain_points
    idx = torch.topk(point_uncertainties[:, 0, :], k=num_uncertain_points, dim=1)[1]
    shift = num_sampled * torch.arange(num_boxes, dtype=torch.long, device=coarse_logits.device)
    idx += shift[:, None]
    point_coords = point_coords.view(-1, 2)[idx.view(-1), :].view(num_boxes, num_uncertain_points, 2)

    if num_random_points > 0:
        rand_coords = torch.rand(num_boxes, num_random_points, 2, device=coarse_logits.device, dtype=torch.float32)
        point_coords = torch.cat([point_coords, rand_coords], dim=1)
    return point_coords


def calculate_uncertainty(logits: torch.Tensor) -> torch.Tensor:
    """用 -|logit| 衡量二值掩码的不确定性（越接近 0 越不确定）。"""
    return -torch.abs(logits)


def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """计算成对 Dice 代价矩阵 [Q, K]，用于匈牙利匹配。"""
    inputs = inputs.sigmoid()
    if valid is not None:
        inputs = inputs * valid.unsqueeze(0)
        targets = targets * valid.unsqueeze(0)
    numerator = 2 * torch.einsum("np,mp->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    loss = 1.0 - (numerator + 1.0) / (denominator + 1.0)
    return loss


def batch_sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
    """计算成对 BCE 代价矩阵 [Q, K]，用于匈牙利匹配。"""
    hw = inputs.shape[1]
    pos = F.binary_cross_entropy_with_logits(inputs, torch.ones_like(inputs), reduction="none")
    neg = F.binary_cross_entropy_with_logits(inputs, torch.zeros_like(inputs), reduction="none")
    if valid is not None:
        pos = pos * valid.unsqueeze(0)
        neg = neg * valid.unsqueeze(0)
        denom = valid.sum().clamp(min=1.0)
    else:
        denom = float(hw)
    loss = torch.einsum("np,mp->nm", pos, targets) + torch.einsum("np,mp->nm", neg, (1.0 - targets))
    return loss / denom


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float, valid: torch.Tensor | None = None) -> torch.Tensor:
    inputs = inputs.sigmoid()
    if valid is not None:
        inputs = inputs * valid
        targets = targets * valid
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1.0 - (numerator + 1.0) / (denominator + 1.0)
    return loss.sum() / num_masks


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float, valid: torch.Tensor | None = None) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    if valid is not None:
        loss = (loss * valid).sum(1) / valid.sum(1).clamp(min=1.0)
    else:
        loss = loss.mean(1)
    return loss.sum() / num_masks


class HungarianMatcher(nn.Module):
    """Mask2Former 二分图匹配器：为每张图将 Q 个预测 Query 与 K 个 GT 类别掩码最优匹配。"""

    def __init__(self, cost_class: float = 2.0, cost_mask: float = 5.0, cost_dice: float = 5.0, num_points: int = 12544):
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice
        self.num_points = num_points

    @torch.no_grad()
    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]):
        bs, num_queries = outputs["pred_logits"].shape[:2]
        indices = []

        for b in range(bs):
            out_prob = outputs["pred_logits"][b].float().softmax(-1)  # [Q, C+1]
            tgt_ids = targets[b]["labels"]
            if tgt_ids.numel() == 0:
                empty = torch.empty((0,), dtype=torch.int64)
                indices.append((empty, empty))
                continue

            cost_class = -out_prob[:, tgt_ids]  # [Q, K]

            out_mask = outputs["pred_masks"][b].float().unsqueeze(1)  # [Q, 1, Hm, Wm]
            tgt_mask = targets[b]["masks"].float().unsqueeze(1)       # [K, 1, H, W]

            point_coords = torch.rand(1, self.num_points, 2, device=out_mask.device, dtype=torch.float32)
            tgt_pts = point_sample(tgt_mask, point_coords.repeat(tgt_mask.shape[0], 1, 1), align_corners=False).squeeze(1)
            out_pts = point_sample(out_mask, point_coords.repeat(out_mask.shape[0], 1, 1), align_corners=False).squeeze(1)

            valid_pts = None
            if "valid_mask" in targets[b]:
                vm = targets[b]["valid_mask"].float().unsqueeze(0).unsqueeze(0)
                valid_pts = point_sample(vm, point_coords, mode="nearest", align_corners=False).squeeze(0).squeeze(0)

            cost_mask = batch_sigmoid_ce_loss(out_pts, tgt_pts, valid=valid_pts)
            cost_dice = batch_dice_loss(out_pts, tgt_pts, valid=valid_pts)

            cost_matrix = self.cost_mask * cost_mask + self.cost_class * cost_class + self.cost_dice * cost_dice
            cost_matrix = cost_matrix.cpu()
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            indices.append((torch.as_tensor(row_ind, dtype=torch.int64), torch.as_tensor(col_ind, dtype=torch.int64)))

        return indices


class SetCriterion(nn.Module):
    """Mask2Former 集合损失：分类 CE + 点采样 Mask BCE + Dice + 多层辅助损失。"""

    def __init__(
        self,
        num_classes: int,
        matcher: HungarianMatcher,
        weight_dict: Dict[str, float],
        no_object_weight: float = 0.1,
        num_points: int = 12544,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio

        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = no_object_weight
        self.register_buffer("empty_weight", empty_weight)

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def loss_labels(self, outputs, targets, indices, num_masks):
        src_logits = outputs["pred_logits"].float()
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        if target_classes_o.numel() > 0:
            target_classes[idx] = target_classes_o
        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        return {"loss_ce": loss_ce}

    def loss_masks(self, outputs, targets, indices, num_masks):
        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)]), torch.cat(
            [tgt for (_, tgt) in indices]
        )

        if src_idx[0].numel() == 0:
            zero = outputs["pred_masks"].sum() * 0.0
            return {"loss_mask": zero, "loss_dice": zero}

        src_masks = outputs["pred_masks"][src_idx].float().unsqueeze(1)  # [M, 1, Hm, Wm]
        target_masks = torch.cat([t["masks"][j] for t, (_, j) in zip(targets, indices)], dim=0).float().unsqueeze(1)

        valid_masks = None
        if "valid_mask" in targets[0]:
            valid_masks = torch.stack(
                [targets[b]["valid_mask"] for b in src_idx[0].tolist()], dim=0
            ).float().unsqueeze(1)

        with torch.no_grad():
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                calculate_uncertainty,
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            point_labels = point_sample(target_masks, point_coords, align_corners=False).squeeze(1)
            point_valid = (
                point_sample(valid_masks, point_coords, mode="nearest", align_corners=False).squeeze(1)
                if valid_masks is not None
                else None
            )

        point_logits = point_sample(src_masks, point_coords, align_corners=False).squeeze(1)

        return {
            "loss_mask": sigmoid_ce_loss(point_logits, point_labels, num_masks, valid=point_valid),
            "loss_dice": dice_loss(point_logits, point_labels, num_masks, valid=point_valid),
        }

    def forward(self, outputs: Dict[str, torch.Tensor], targets: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        indices = self.matcher(outputs_without_aux, targets)

        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = torch.as_tensor([num_masks], dtype=torch.float32, device=outputs["pred_logits"].device).clamp(min=1.0)

        losses: Dict[str, torch.Tensor] = {}
        losses.update(self.loss_labels(outputs, targets, indices, num_masks))
        losses.update(self.loss_masks(outputs, targets, indices, num_masks))

        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                aux_indices = self.matcher(aux_outputs, targets)
                l_ce = self.loss_labels(aux_outputs, targets, aux_indices, num_masks)
                l_mask = self.loss_masks(aux_outputs, targets, aux_indices, num_masks)
                for k, v in {**l_ce, **l_mask}.items():
                    losses[f"{k}_{i}"] = v

        total_loss = sum(losses[k] * self.weight_dict[k] for k in losses if k in self.weight_dict)
        losses["total_loss"] = total_loss
        return losses
