# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Single-GPU Windows training script for DINOv3 + Mask2Former semantic segmentation.

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from dataset import PairedMaskDataset, build_semantic_targets
from matcher_loss import HungarianMatcher, SetCriterion
from model_builder import build_dinov3_mask2former, load_checkpoint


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


@torch.no_grad()
def evaluate_miou(
    model,
    val_loader: DataLoader,
    num_classes: int,
    ignore_index: int,
    device: torch.device,
    use_amp: bool,
) -> dict:
    model.eval()
    conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    for images, masks in val_loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            probs = model.forward_semantic(images)
        preds = probs.argmax(dim=1)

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
    parser.add_argument("--config", type=str, required=True, help="YAML 配置文件路径")
    parser.add_argument("--resume", type=str, default="", help="断点续训 checkpoint 路径")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tcfg = cfg["train"]
    dcfg = cfg["data"]
    mcfg = cfg["model"]
    set_seed(int(tcfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    output_dir = Path(tcfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = PairedMaskDataset(
        img_dir=dcfg["train_img_dir"],
        mask_dir=dcfg["train_mask_dir"],
        img_size=tuple(dcfg["img_size"]),
        is_train=True,
        scale_range=tuple(dcfg.get("scale_range", [0.5, 2.0])),
        flip_prob=float(dcfg.get("flip_prob", 0.5)),
        ignore_index=int(dcfg.get("ignore_index", 255)),
        reduce_zero_label=bool(dcfg.get("reduce_zero_label", False)),
    )
    val_ds = PairedMaskDataset(
        img_dir=dcfg["val_img_dir"],
        mask_dir=dcfg["val_mask_dir"],
        img_size=tuple(dcfg["img_size"]),
        is_train=False,
        ignore_index=int(dcfg.get("ignore_index", 255)),
        reduce_zero_label=bool(dcfg.get("reduce_zero_label", False)),
    )

    batch_size = int(tcfg["batch_size"])
    num_workers = int(dcfg.get("num_workers", 4))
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
    print(f"[Train] Device={device}, AMP={use_amp}, Trainable={trainable_params:,} / Total={total_params:,}")
    print(f"[Train] Train samples={len(train_ds)}, Val samples={len(val_ds)}, MaxIters={max_iters}")

    model.train()
    train_iter = iter(train_loader)
    grad_clip = float(tcfg.get("grad_clip", 0.01))
    log_interval = int(tcfg.get("log_interval", 20))
    eval_interval = int(tcfg.get("eval_interval", 500))
    save_full = bool(tcfg.get("save_full_checkpoint", True))
    num_classes = int(mcfg["num_classes"])
    ignore_index = int(dcfg.get("ignore_index", 255))

    t0 = time.time()
    for step in range(start_step + 1, max_iters + 1):
        try:
            images, masks = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            images, masks = next(train_iter)

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        targets = build_semantic_targets(masks, num_classes=num_classes, ignore_index=ignore_index)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images)
            losses = criterion(outputs, targets)
            loss = losses["total_loss"]

        if not math.isfinite(loss.item()):
            print(f"[Warning] Step {step}: 非有限损失 {loss.item()}，跳过本步。")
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
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Step [{step}/{max_iters}] loss={loss.item():.4f} "
                f"(ce={losses['loss_ce'].item():.3f}, mask={losses['loss_mask'].item():.3f}, "
                f"dice={losses['loss_dice'].item():.3f}) lr={lr_now:.2e} time={dt:.1f}s"
            )
            t0 = time.time()

        if step % eval_interval == 0 or step == max_iters:
            metrics = evaluate_miou(model, val_loader, num_classes, ignore_index, device, use_amp)
            print(f"[Eval] Step {step}: mIoU={metrics['mIoU']:.4f}, pAcc={metrics['pAcc']:.4f}")
            save_checkpoint(model, optimizer, scheduler, scaler, step, best_miou, output_dir / "last_m2f.pth", save_full)
            if metrics["mIoU"] >= best_miou:
                best_miou = metrics["mIoU"]
                save_checkpoint(
                    model, optimizer, scheduler, scaler, step, best_miou, output_dir / "best_m2f.pth", save_full
                )
                print(f"[Save] 新最佳模型已保存至 {output_dir / 'best_m2f.pth'} (mIoU={best_miou:.4f})")


if __name__ == "__main__":
    main()
