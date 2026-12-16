# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Custom paired image + indexed PNG mask dataset for DINOv3 + Mask2Former semantic segmentation.

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import random

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision.transforms import ColorJitter, InterpolationMode


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class PairedMaskDataset(Dataset):
    """成对目录语义分割数据集：images/ 与 masks/ 下同名文件匹配。"""

    def __init__(
        self,
        img_dir: str,
        mask_dir: str,
        img_size: Tuple[int, int] = (512, 512),
        is_train: bool = True,
        scale_range: Tuple[float, float] = (0.5, 2.0),
        flip_prob: float = 0.5,
        ignore_index: int = 255,
        reduce_zero_label: bool = False,
    ):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.is_train = is_train
        self.scale_range = scale_range
        self.flip_prob = flip_prob
        self.ignore_index = ignore_index
        self.reduce_zero_label = reduce_zero_label
        self.color_jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

        if not self.img_dir.exists():
            raise FileNotFoundError(f"图像目录不存在: {self.img_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(f"掩码目录不存在: {self.mask_dir}")

        mask_map: Dict[str, Path] = {}
        for p in sorted(self.mask_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".bmp", ".tif", ".tiff"}:
                mask_map[p.stem] = p

        self.samples: List[Tuple[Path, Path]] = []
        for img_path in sorted(self.img_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                mask_path = mask_map.get(img_path.stem)
                if mask_path is not None:
                    self.samples.append((img_path, mask_path))

        if not self.samples:
            raise RuntimeError(f"在 {self.img_dir} 与 {self.mask_dir} 中未匹配到任何成对图像与掩码。")

    def __len__(self) -> int:
        return len(self.samples)

    def _random_resize_and_crop(self, img: Image.Image, mask: Image.Image) -> Tuple[Image.Image, Image.Image]:
        target_h, target_w = self.img_size
        w, h = img.size
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        base_scale = max(target_h / max(h, 1), target_w / max(w, 1))
        new_h = max(int(round(h * base_scale * scale)), 1)
        new_w = max(int(round(w * base_scale * scale)), 1)

        img = TF.resize(img, [new_h, new_w], interpolation=InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [new_h, new_w], interpolation=InterpolationMode.NEAREST)

        # 若缩放后小于目标尺寸，则边缘填充 ignore_index
        pad_h = max(target_h - new_h, 0)
        pad_w = max(target_w - new_w, 0)
        if pad_h > 0 or pad_w > 0:
            img = TF.pad(img, [0, 0, pad_w, pad_h], fill=0)
            mask = TF.pad(mask, [0, 0, pad_w, pad_h], fill=self.ignore_index)

        cur_w, cur_h = img.size
        top = random.randint(0, cur_h - target_h) if cur_h > target_h else 0
        left = random.randint(0, cur_w - target_w) if cur_w > target_w else 0
        img = TF.crop(img, top, left, target_h, target_w)
        mask = TF.crop(mask, top, left, target_h, target_w)
        return img, mask

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.samples[index]
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)
        if mask.mode != "L":
            mask = mask.convert("L")

        if self.is_train:
            img, mask = self._random_resize_and_crop(img, mask)
            if random.random() < self.flip_prob:
                img = TF.hflip(img)
                mask = TF.hflip(mask)
            if random.random() < 0.5:
                img = self.color_jitter(img)
        else:
            img = TF.resize(img, list(self.img_size), interpolation=InterpolationMode.BILINEAR)
            mask = TF.resize(mask, list(self.img_size), interpolation=InterpolationMode.NEAREST)

        img_tensor = TF.to_tensor(img)
        img_tensor = TF.normalize(img_tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD)

        mask_np = np.array(mask, dtype=np.int64)
        if self.reduce_zero_label:
            mask_np = np.where(mask_np == 0, self.ignore_index, mask_np - 1)
        mask_tensor = torch.from_numpy(mask_np).long()
        return img_tensor, mask_tensor


def build_semantic_targets(
    masks: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> List[Dict[str, torch.Tensor]]:
    """将逐像素语义标签 [B, H, W] 转换为 Mask2Former 按类别拆分的二值目标列表。"""
    targets: List[Dict[str, torch.Tensor]] = []
    for mask in masks:
        valid_mask = mask != ignore_index
        unique_classes = torch.unique(mask[valid_mask])
        unique_classes = unique_classes[(unique_classes >= 0) & (unique_classes < num_classes)]

        if unique_classes.numel() == 0:
            targets.append(
                {
                    "labels": torch.empty((0,), dtype=torch.long, device=mask.device),
                    "masks": torch.empty((0, mask.shape[0], mask.shape[1]), dtype=torch.float32, device=mask.device),
                    "valid_mask": valid_mask,
                }
            )
            continue

        binary_masks = (mask.unsqueeze(0) == unique_classes.view(-1, 1, 1)).to(torch.float32)
        targets.append(
            {
                "labels": unique_classes.long(),
                "masks": binary_masks,
                "valid_mask": valid_mask,
            }
        )
    return targets


class YoloSegInstanceDataset(Dataset):
    """YOLO-Seg 实例分割数据集：直接读取 images/ 与 labels/*.txt（每行多边形为一个独立实例）。"""

    def __init__(
        self,
        img_dir: str,
        label_dir: str,
        img_size: Tuple[int, int] = (512, 512),
        is_train: bool = True,
        scale_range: Tuple[float, float] = (0.5, 2.0),
        flip_prob: float = 0.5,
    ):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.is_train = is_train
        self.scale_range = scale_range
        self.flip_prob = flip_prob
        self.color_jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

        if not self.img_dir.exists():
            raise FileNotFoundError(f"图像目录不存在: {self.img_dir}")
        if not self.label_dir.exists():
            raise FileNotFoundError(f"标注目录不存在: {self.label_dir}")

        self.samples: List[Tuple[Path, Path]] = []
        for img_path in sorted(self.img_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                self.samples.append((img_path, self.label_dir / f"{img_path.stem}.txt"))

        if not self.samples:
            raise RuntimeError(f"在 {self.img_dir} 中未找到任何图像。")

    def __len__(self) -> int:
        return len(self.samples)

    def _parse_instances(self, label_path: Path, width: int, height: int) -> Tuple[List[int], List[Image.Image]]:
        labels: List[int] = []
        masks: List[Image.Image] = []
        if not label_path.exists():
            return labels, masks

        text = label_path.read_text(encoding="utf-8").strip()
        if not text:
            return labels, masks

        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            cls_id = int(float(parts[0]))
            coords = [float(v) for v in parts[1:]]
            if len(coords) % 2 != 0:
                coords = coords[:-1]
            polygon = [(coords[i] * width, coords[i + 1] * height) for i in range(0, len(coords), 2)]
            if len(polygon) < 3:
                continue
            m = Image.new("L", (width, height), 0)
            ImageDraw.Draw(m).polygon(polygon, fill=1)
            labels.append(cls_id)
            masks.append(m)
        return labels, masks

    def _random_resize_and_crop(
        self, img: Image.Image, masks: List[Image.Image]
    ) -> Tuple[Image.Image, List[Image.Image]]:
        target_h, target_w = self.img_size
        w, h = img.size
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        base_scale = max(target_h / max(h, 1), target_w / max(w, 1))
        new_h = max(int(round(h * base_scale * scale)), 1)
        new_w = max(int(round(w * base_scale * scale)), 1)

        img = TF.resize(img, [new_h, new_w], interpolation=InterpolationMode.BILINEAR)
        masks = [TF.resize(m, [new_h, new_w], interpolation=InterpolationMode.NEAREST) for m in masks]

        pad_h = max(target_h - new_h, 0)
        pad_w = max(target_w - new_w, 0)
        if pad_h > 0 or pad_w > 0:
            img = TF.pad(img, [0, 0, pad_w, pad_h], fill=0)
            masks = [TF.pad(m, [0, 0, pad_w, pad_h], fill=0) for m in masks]

        cur_w, cur_h = img.size
        top = random.randint(0, cur_h - target_h) if cur_h > target_h else 0
        left = random.randint(0, cur_w - target_w) if cur_w > target_w else 0
        img = TF.crop(img, top, left, target_h, target_w)
        masks = [TF.crop(m, top, left, target_h, target_w) for m in masks]
        return img, masks

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_path, label_path = self.samples[index]
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        labels, inst_masks = self._parse_instances(label_path, w, h)

        if self.is_train:
            img, inst_masks = self._random_resize_and_crop(img, inst_masks)
            if random.random() < self.flip_prob:
                img = TF.hflip(img)
                inst_masks = [TF.hflip(m) for m in inst_masks]
            if random.random() < 0.5:
                img = self.color_jitter(img)
        else:
            img = TF.resize(img, list(self.img_size), interpolation=InterpolationMode.BILINEAR)
            inst_masks = [TF.resize(m, list(self.img_size), interpolation=InterpolationMode.NEAREST) for m in inst_masks]

        img_tensor = TF.normalize(TF.to_tensor(img), mean=IMAGENET_MEAN, std=IMAGENET_STD)

        valid_labels: List[int] = []
        valid_masks: List[torch.Tensor] = []
        for lbl, m in zip(labels, inst_masks):
            m_arr = np.array(m, dtype=np.float32)
            if m_arr.sum() > 0:
                valid_labels.append(lbl)
                valid_masks.append(torch.from_numpy(m_arr))

        target_h, target_w = self.img_size
        if valid_masks:
            target = {
                "labels": torch.tensor(valid_labels, dtype=torch.long),
                "masks": torch.stack(valid_masks, dim=0),
            }
        else:
            target = {
                "labels": torch.empty((0,), dtype=torch.long),
                "masks": torch.empty((0, target_h, target_w), dtype=torch.float32),
            }
        return img_tensor, target


def instance_collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]]):
    """实例分割 DataLoader 打包函数：图像堆叠为 Tensor，目标保持为 List[Dict]。"""
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = [b[1] for b in batch]
    return images, targets
