# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Convert YOLO-Seg polygon labels (.txt) into single-channel indexed PNG masks (0=background, class_id+1=foreground).

import argparse
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
REPO_ROOT = Path(__file__).resolve().parents[2]

# ==================== 参数配置区 ====================
DATASET_ROOT = r"tools\datasets\Line8_FPC"  # YOLO 数据集根目录（含 images/ 与 labels/）
SPLITS = ["train", "val", "test"]           # 需要转换的子集名称
CLASS_OFFSET = 1                            # 类别偏移量（默认 +1，将 0 留给背景）
# ==================================================


def draw_yolo_seg_mask(label_path: Path, width: int, height: int, class_offset: int = 1) -> Image.Image:
    """将单个 YOLO-Seg 多边形 .txt 标签绘制为单通道索引 PNG 掩码。"""
    mask = Image.new("L", (width, height), 0)
    if not label_path.exists():
        return mask

    draw = ImageDraw.Draw(mask)
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return mask

    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 7:  # 至少需要 class_id + 3 个点 (6 个坐标)
            continue
        cls_id = int(float(parts[0])) + class_offset
        coords = [float(v) for v in parts[1:]]
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        polygon = [(coords[i] * width, coords[i + 1] * height) for i in range(0, len(coords), 2)]
        if len(polygon) >= 3:
            draw.polygon(polygon, fill=cls_id)
    return mask


def convert_dataset(dataset_root: Path, splits: Iterable[str], class_offset: int = 1) -> None:
    for split in splits:
        img_dir = dataset_root / "images" / split
        lbl_dir = dataset_root / "labels" / split
        out_dir = dataset_root / "masks" / split
        if not img_dir.exists():
            print(f"[Skip] 未找到图像目录: {img_dir}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        img_files = [p for p in sorted(img_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        converted = 0
        for img_path in img_files:
            with Image.open(img_path) as img:
                w, h = img.size
            label_path = lbl_dir / f"{img_path.stem}.txt"
            mask = draw_yolo_seg_mask(label_path, w, h, class_offset=class_offset)
            mask.save(out_dir / f"{img_path.stem}.png")
            converted += 1
        print(f"[Done] {split}: 已转换 {converted} 张掩码 -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="将 YOLO-Seg 多边形标注转换为单通道索引 PNG 掩码")
    parser.add_argument("--dataset-root", type=str, default=DATASET_ROOT, help="YOLO 数据集根目录（含 images/ 与 labels/）")
    parser.add_argument("--splits", nargs="+", default=SPLITS, help="需要转换的子集名称")
    parser.add_argument("--class-offset", type=int, default=CLASS_OFFSET, help="类别偏移量（默认 +1，将 0 留给背景）")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    if not dataset_root.is_absolute() and not dataset_root.exists():
        dataset_root = REPO_ROOT / dataset_root
    convert_dataset(dataset_root, args.splits, class_offset=args.class_offset)


if __name__ == "__main__":
    main()
