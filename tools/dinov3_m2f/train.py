# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Single-GPU Windows training script for DINOv3 + Mask2Former semantic segmentation.

import argparse
import logging
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parents[1]
DEFAULT_CONFIG = str(TOOLS_DIR / "configs" / "custom_inst_vitb16_m2f.yaml")
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))


def resolve_path(path_str: str) -> str:
    """将相对路径兼容解析（优先当前目录，其次仓库根目录）。"""
    if not path_str:
        return path_str
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return str(p)
    repo_p = REPO_ROOT / p
    return str(repo_p) if repo_p.exists() else str(REPO_ROOT / p)

from dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PairedMaskDataset,
    YoloSegInstanceDataset,
    build_semantic_targets,
    instance_collate_fn,
)
from instance_metrics import compute_mask_map, decode_instance_predictions, save_instance_comparison
from matcher_loss import HungarianMatcher, SetCriterion
from model_builder import build_dinov3_mask2former, load_checkpoint


def format_eta(seconds: float) -> str:
    """将剩余秒数格式化为可读的时分秒字符串。"""
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def setup_logger(output_dir: Path) -> logging.Logger:
    """配置同时输出到控制台与 train.log 文件的日志器。"""
    logger = logging.getLogger("dinov3_m2f")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    fh = logging.FileHandler(output_dir / "train.log", mode="a", encoding="utf-8")
    fh.setFormatter(formatter)

    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_criterion(cfg: dict, device: torch.device) -> SetCriterion:
    lcfg = cfg["loss"]
    mcfg = cfg["model"]
    dec_layers = int(mcfg.get("dec_layers", 9))

    matcher = HungarianMatcher(
        cost_class=float(lcfg["class_weight"]),
        cost_mask=float(lcfg["mask_weight"]),
        cost_dice=float(lcfg["dice_weight"]),
        num_points=int(lcfg["num_points"]),
    )
    base_weights = {
        "loss_ce": float(lcfg["class_weight"]),
        "loss_mask": float(lcfg["mask_weight"]),
        "loss_dice": float(lcfg["dice_weight"]),
    }
    weight_dict = dict(base_weights)
    for i in range(dec_layers):
        for k, v in base_weights.items():
            weight_dict[f"{k}_{i}"] = v

    criterion = SetCriterion(
        num_classes=int(mcfg["num_classes"]),
        matcher=matcher,
        weight_dict=weight_dict,
        no_object_weight=float(lcfg["no_object_weight"]),
        num_points=int(lcfg["num_points"]),
        oversample_ratio=float(lcfg["oversample_ratio"]),
        importance_sample_ratio=float(lcfg["importance_sample_ratio"]),
    ).to(device)
    return criterion


def build_optimizer(model, cfg: dict) -> torch.optim.Optimizer:
    tcfg = cfg["train"]
    mcfg = cfg["model"]
    lr = float(tcfg["lr"])
    wd = float(tcfg["weight_decay"])
    backbone_lr_scale = float(mcfg.get("backbone_lr_scale", 0.1))

    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("adapter.backbone."):
            backbone_params.append(param)
        else:
            head_params.append(param)

    param_groups = [{"params": head_params, "lr": lr, "weight_decay": wd}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_scale, "weight_decay": wd})
    return torch.optim.AdamW(param_groups, lr=lr, weight_decay=wd)


def _make_palette(num_classes: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    palette = rng.integers(32, 255, size=(max(num_classes, 256), 3), dtype=np.uint8)
    palette[0] = [0, 0, 0]
    return palette


def _save_val_vis(
    image_tensor: torch.Tensor,
    gt_mask: torch.Tensor,
    pred_mask: torch.Tensor,
    palette: np.ndarray,
    save_path: Path,
    alpha: float = 0.5,
) -> None:
    """保存验证集三联对比图：[原图 | GT 叠加 | Pred 叠加]。"""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    img_np = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    img_np = ((img_np * std + mean) * 255.0).clip(0, 255).astype(np.float32)

    def overlay(mask_t: torch.Tensor) -> np.ndarray:
        m = mask_t.detach().cpu().numpy().astype(np.int64)
        valid_fg = (m > 0) & (m < len(palette))
        out = img_np.copy()
        if np.any(valid_fg):
            color = palette[np.clip(m, 0, len(palette) - 1)].astype(np.float32)
            out[valid_fg] = (1.0 - alpha) * img_np[valid_fg] + alpha * color[valid_fg]
        return out.clip(0, 255).astype(np.uint8)

    concat = np.concatenate([img_np.astype(np.uint8), overlay(gt_mask), overlay(pred_mask)], axis=1)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(concat).save(save_path)


@torch.no_grad()
def evaluate_miou(
    model,
    val_loader: DataLoader,
    num_classes: int,
    ignore_index: int,
    device: torch.device,
    use_amp: bool,
    vis_dir: Path | None = None,
) -> dict:
    model.eval()
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    palette = _make_palette(num_classes) if vis_dir is not None else None
    val_samples = getattr(val_loader.dataset, "samples", None)

    for idx, (images, masks) in enumerate(val_loader):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            probs = model.forward_semantic(images)
        preds = probs.argmax(dim=1)

        if vis_dir is not None and palette is not None:
            stem = val_samples[idx][0].stem if val_samples and idx < len(val_samples) else f"val_{idx:04d}"
            _save_val_vis(images[0], masks[0], preds[0], palette, vis_dir / f"{stem}.png")

        valid = (masks != ignore_index) & (masks >= 0) & (masks < num_classes)
        gt_valid = masks[valid]
        pred_valid = preds[valid]
        inds = num_classes * gt_valid + pred_valid
        conf_mat += torch.bincount(inds, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

    model.train()
    tp = torch.diag(conf_mat).float()
    fp = conf_mat.sum(dim=0).float() - tp
    fn = conf_mat.sum(dim=1).float() - tp
    union = tp + fp + fn
    iou = torch.where(union > 0, tp / union.clamp(min=1.0), torch.nan)
    miou = torch.nanmean(iou).item()
    acc = (tp.sum() / conf_mat.sum().clamp(min=1)).item()
    return {"mIoU": miou, "pAcc": acc}


@torch.no_grad()
def save_train_random_vis(
    model,
    train_ds: PairedMaskDataset,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    vis_dir: Path,
    step: int,
    num_samples: int = 3,
) -> None:
    """随机抽取训练集样本保存 [原图 | GT 叠加 | Pred 叠加] 对比图。"""
    model.eval()
    palette = _make_palette(num_classes)
    indices = random.sample(range(len(train_ds)), min(num_samples, len(train_ds)))
    for idx in indices:
        img_tensor, mask_tensor = train_ds[idx]
        inp = img_tensor.unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            probs = model.forward_semantic(inp)
        pred_mask = probs.argmax(dim=1)[0]
        stem = train_ds.samples[idx][0].stem
        _save_val_vis(img_tensor, mask_tensor, pred_mask, palette, vis_dir / f"step_{step:06d}_{stem}.png")
    model.train()


@torch.no_grad()
def evaluate_instance_map(
    model,
    val_loader: DataLoader,
    num_classes: int,
    device: torch.device,
    use_amp: bool,
    score_thresh: float = 0.5,
    mask_thresh: float = 0.5,
    max_detections: int = 100,
    vis_dir: Path | None = None,
) -> dict:
    """在验证集上评估实例分割 Mask AP50/AP75/mAP，并保存三联对比图。"""
    model.eval()
    all_preds, all_gts = [], []
    val_samples = getattr(val_loader.dataset, "samples", None)

    for idx, (images, targets) in enumerate(val_loader):
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            pred_logits, pred_masks = model.forward_instance(images)

        # mAP 评估使用低阈值 0.05 保留排序候选，可视化使用配置的 score_thresh
        pred_for_map = decode_instance_predictions(
            pred_logits[0], pred_masks[0], score_thresh=0.05, mask_thresh=mask_thresh, max_detections=max_detections
        )
        all_preds.append(pred_for_map)
        all_gts.append(targets[0])

        if vis_dir is not None:
            pred_vis = decode_instance_predictions(
                pred_logits[0],
                pred_masks[0],
                score_thresh=score_thresh,
                mask_thresh=mask_thresh,
                max_detections=max_detections,
            )
            stem = val_samples[idx][0].stem if val_samples and idx < len(val_samples) else f"val_{idx:04d}"
            save_instance_comparison(images[0], targets[0], pred_vis, vis_dir / f"{stem}.png")

    model.train()
    return compute_mask_map(all_preds, all_gts, num_classes=num_classes)


@torch.no_grad()
def save_train_instance_vis(
    model,
    train_ds: YoloSegInstanceDataset,
    device: torch.device,
    use_amp: bool,
    vis_dir: Path,
    step: int,
    score_thresh: float = 0.5,
    mask_thresh: float = 0.5,
    max_detections: int = 100,
    num_samples: int = 3,
) -> None:
    """随机抽取训练集实例样本保存 [原图 | GT 实例叠加 | Pred 实例+框叠加] 对比图。"""
    model.eval()
    indices = random.sample(range(len(train_ds)), min(num_samples, len(train_ds)))
    for idx in indices:
        img_tensor, target = train_ds[idx]
        inp = img_tensor.unsqueeze(0).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            pred_logits, pred_masks = model.forward_instance(inp)
        pred_dict = decode_instance_predictions(
            pred_logits[0],
            pred_masks[0],
            score_thresh=score_thresh,
            mask_thresh=mask_thresh,
            max_detections=max_detections,
        )
        stem = train_ds.samples[idx][0].stem
        save_instance_comparison(img_tensor, target, pred_dict, vis_dir / f"step_{step:06d}_{stem}.png")
    model.train()


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    scaler,
    step: int,
    best_miou: float,
    save_path: Path,
    save_full: bool,
) -> None:
    if save_full:
        model_state = model.state_dict()
    else:
        model_state = {k: v for k, v in model.state_dict().items() if not k.startswith("adapter.backbone.")}
    payload = {
        "step": step,
        "best_miou": best_miou,
        "model": model_state,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
    }
    torch.save(payload, save_path)


def main():
    parser = argparse.ArgumentParser(description="DINOv3 + Mask2Former 语义分割训练脚本")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG, help="YAML 配置文件路径")
    parser.add_argument("--resume", type=str, default="", help="断点续训 checkpoint 路径")
    args = parser.parse_args()

    config_path = resolve_path(args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    task = str(cfg.get("task", "semantic")).lower()
    if task not in {"semantic", "instance"}:
        raise ValueError(f"不支持的 task 类型: {task}（可选: semantic, instance）")

    tcfg = cfg["train"]
    dcfg = cfg["data"]
    mcfg = cfg["model"]
    icfg = cfg.get("infer", {})
    set_seed(int(tcfg.get("seed", 42)))

    bw = mcfg.get("backbone_weights")
    if bw and str(bw).lower() not in {"auto", "hf"} and not str(bw).startswith(("facebook/", "hf:")):
        mcfg["backbone_weights"] = resolve_path(bw)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    out_raw = Path(tcfg["output_dir"])
    output_dir = out_raw if out_raw.is_absolute() else (REPO_ROOT / out_raw)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir)
    logger.info(f"任务模式: {task} | 配置文件: {config_path}")

    batch_size = int(tcfg["batch_size"])
    num_workers = int(dcfg.get("num_workers", 4))

    if task == "instance":
        train_ds = YoloSegInstanceDataset(
            img_dir=resolve_path(dcfg["train_img_dir"]),
            label_dir=resolve_path(dcfg["train_label_dir"]),
            img_size=tuple(dcfg["img_size"]),
            is_train=True,
            scale_range=tuple(dcfg.get("scale_range", [0.5, 2.0])),
            flip_prob=float(dcfg.get("flip_prob", 0.5)),
        )
        val_ds = YoloSegInstanceDataset(
            img_dir=resolve_path(dcfg["val_img_dir"]),
            label_dir=resolve_path(dcfg["val_label_dir"]),
            img_size=tuple(dcfg["img_size"]),
            is_train=False,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=instance_collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=min(2, num_workers),
            pin_memory=True,
            collate_fn=instance_collate_fn,
        )
    else:
        train_ds = PairedMaskDataset(
            img_dir=resolve_path(dcfg["train_img_dir"]),
            mask_dir=resolve_path(dcfg["train_mask_dir"]),
            img_size=tuple(dcfg["img_size"]),
            is_train=True,
            scale_range=tuple(dcfg.get("scale_range", [0.5, 2.0])),
            flip_prob=float(dcfg.get("flip_prob", 0.5)),
            ignore_index=int(dcfg.get("ignore_index", 255)),
            reduce_zero_label=bool(dcfg.get("reduce_zero_label", False)),
        )
        val_ds = PairedMaskDataset(
            img_dir=resolve_path(dcfg["val_img_dir"]),
            mask_dir=resolve_path(dcfg["val_mask_dir"]),
            img_size=tuple(dcfg["img_size"]),
            is_train=False,
            ignore_index=int(dcfg.get("ignore_index", 255)),
            reduce_zero_label=bool(dcfg.get("reduce_zero_label", False)),
        )
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_ds, batch_size=1, shuffle=False, num_workers=min(2, num_workers), pin_memory=True
        )

    model = build_dinov3_mask2former(cfg).to(device)
    criterion = build_criterion(cfg, device)
    optimizer = build_optimizer(model, cfg)

    max_iters = int(tcfg["max_iters"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: max(0.0, (1.0 - step / max(max_iters, 1)) ** 0.9)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 0
    best_miou = -1.0
    if args.resume:
        ckpt = load_checkpoint(model, args.resume, strict=False)
        start_step = int(ckpt.get("step", 0))
        best_miou = float(ckpt.get("best_miou", -1.0))
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"[Train] Device={device}, AMP={use_amp}, Trainable={trainable_params:,} / Total={total_params:,}")
    logger.info(f"[Train] Train samples={len(train_ds)}, Val samples={len(val_ds)}, MaxIters={max_iters}")

    model.train()
    train_iter = iter(train_loader)
    grad_clip = float(tcfg.get("grad_clip", 0.01))
    log_interval = int(tcfg.get("log_interval", 20))
    eval_interval = int(tcfg.get("eval_interval", 500))
    save_full = bool(tcfg.get("save_full_checkpoint", True))
    num_classes = int(mcfg["num_classes"])
    ignore_index = int(dcfg.get("ignore_index", 255))

    step_w = len(str(max_iters))
    train_start = time.time()
    t0 = time.time()
    for step in range(start_step + 1, max_iters + 1):
        try:
            images, batch_targets = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, batch_targets = next(train_iter)

        images = images.to(device, non_blocking=True)
        if task == "instance":
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in batch_targets]
        else:
            masks = batch_targets.to(device, non_blocking=True)
            targets = build_semantic_targets(masks, num_classes=num_classes, ignore_index=ignore_index)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            losses = criterion(outputs, targets)
            loss = losses["total_loss"]

        if not math.isfinite(loss.item()):
            logger.warning(f"[Warning] Step {step}: 非有限损失 {loss.item()}，跳过本步。")
            continue

        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:
            scheduler.step()

        if step % log_interval == 0 or step == 1:
            dt = time.time() - t0
            elapsed = time.time() - train_start
            done_steps = max(step - start_step, 1)
            eta_str = format_eta((elapsed / done_steps) * (max_iters - step))
            lr_now = optimizer.param_groups[0]["lr"]
            mem_str = (
                f" | mem={torch.cuda.max_memory_allocated(device) / (1024 ** 3):.2f}G"
                if device.type == "cuda"
                else ""
            )
            pct = 100.0 * step / max(max_iters, 1)
            logger.info(
                f"[{step:>{step_w}}/{max_iters} | {pct:5.1f}%] "
                f"loss={loss.item():7.4f} (ce={losses['loss_ce'].item():.3f} "
                f"mask={losses['loss_mask'].item():.3f} dice={losses['loss_dice'].item():.3f}) | "
                f"lr={lr_now:.2e}{mem_str} | dt={dt:5.1f}s | eta={eta_str}"
            )
            t0 = time.time()

        if step % eval_interval == 0 or step == max_iters:
            latest_vis_dir = output_dir / "val_vis" / "latest"
            if task == "instance":
                score_th = float(icfg.get("score_thresh", 0.5))
                mask_th = float(icfg.get("mask_thresh", 0.5))
                max_det = int(icfg.get("max_detections", 100))
                save_train_instance_vis(
                    model,
                    train_ds,
                    device,
                    use_amp,
                    output_dir / "train_vis",
                    step,
                    score_thresh=score_th,
                    mask_thresh=mask_th,
                    max_detections=max_det,
                    num_samples=3,
                )
                metrics = evaluate_instance_map(
                    model,
                    val_loader,
                    num_classes,
                    device,
                    use_amp,
                    score_thresh=score_th,
                    mask_thresh=mask_th,
                    max_detections=max_det,
                    vis_dir=latest_vis_dir,
                )
                main_metric_name = "mAP"
                main_metric_val = metrics["mAP"]
                logger.info(
                    f"[Eval] Step {step:>{step_w}}/{max_iters} | "
                    f"mAP={metrics['mAP']:.4f} | AP50={metrics['AP50']:.4f} | AP75={metrics['AP75']:.4f}"
                )
            else:
                save_train_random_vis(
                    model, train_ds, num_classes, device, use_amp, output_dir / "train_vis", step, num_samples=3
                )
                metrics = evaluate_miou(
                    model, val_loader, num_classes, ignore_index, device, use_amp, vis_dir=latest_vis_dir
                )
                main_metric_name = "mIoU"
                main_metric_val = metrics["mIoU"]
                logger.info(
                    f"[Eval] Step {step:>{step_w}}/{max_iters} | mIoU={metrics['mIoU']:.4f} | pAcc={metrics['pAcc']:.4f}"
                )

            save_checkpoint(model, optimizer, scheduler, scaler, step, best_miou, output_dir / "last_m2f.pth", save_full)
            if main_metric_val >= best_miou:
                best_miou = main_metric_val
                save_checkpoint(
                    model, optimizer, scheduler, scaler, step, best_miou, output_dir / "best_m2f.pth", save_full
                )
                best_vis_dir = output_dir / "val_vis" / "best"
                best_vis_dir.mkdir(parents=True, exist_ok=True)
                for vis_file in latest_vis_dir.glob("*.png"):
                    (best_vis_dir / vis_file.name).write_bytes(vis_file.read_bytes())
                logger.info(f"[Save] ★ 新最佳模型 ({main_metric_name}={best_miou:.4f}) -> {output_dir / 'best_m2f.pth'}")


if __name__ == "__main__":
    main()
