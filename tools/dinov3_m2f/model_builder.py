# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Model builder for DINOv3 + DINOv3_Adapter + Mask2FormerHead.

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dinov3.hub import backbones as dinov3_backbones
from dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter
from dinov3.eval.segmentation.models.heads.mask2former_head import Mask2FormerHead


def get_backbone_out_indices(model: nn.Module, mode: str = "FOUR_EVEN_INTERVALS"):
    """计算 ViT 骨干中间特征提取层索引。"""
    n_blocks = getattr(model, "n_blocks", 1)
    if mode == "LAST":
        return [n_blocks - 1]
    if mode == "FOUR_LAST":
        return list(range(n_blocks - 4, n_blocks))
    if mode == "FOUR_EVEN_INTERVALS":
        if n_blocks == 24:
            return [4, 11, 17, 23]
        return [i * (n_blocks // 4) - 1 for i in range(1, 5)]
    raise ValueError(f"不支持的 backbone_out_layers 模式: {mode}")


HF_REPO_MAP = {
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}


def convert_hf_dinov3_state_dict(hf_sd: Dict[str, torch.Tensor], backbone: nn.Module) -> Dict[str, torch.Tensor]:
    """将 HuggingFace transformers 格式的 DINOv3 safetensors 权重映射为 dinov3 原生键名。"""
    mapped: Dict[str, torch.Tensor] = {}
    direct = {
        "embeddings.cls_token": "cls_token",
        "embeddings.register_tokens": "storage_tokens",
        "embeddings.mask_token": "mask_token",
        "embeddings.patch_embeddings.weight": "patch_embed.proj.weight",
        "embeddings.patch_embeddings.bias": "patch_embed.proj.bias",
        "norm.weight": "norm.weight",
        "norm.bias": "norm.bias",
    }
    for hf_k, d_k in direct.items():
        if hf_k in hf_sd:
            val = hf_sd[hf_k]
            if d_k == "mask_token" and val.ndim == 3 and val.shape[1] == 1:
                val = val.squeeze(1)
            mapped[d_k] = val

    n_blocks = getattr(backbone, "n_blocks", 12)
    for i in range(n_blocks):
        p = f"layer.{i}"
        d = f"blocks.{i}"
        for sub_hf, sub_d in [
            ("norm1.weight", "norm1.weight"),
            ("norm1.bias", "norm1.bias"),
            ("norm2.weight", "norm2.weight"),
            ("norm2.bias", "norm2.bias"),
            ("attention.o_proj.weight", "attn.proj.weight"),
            ("attention.o_proj.bias", "attn.proj.bias"),
            ("layer_scale1.lambda1", "ls1.gamma"),
            ("layer_scale2.lambda1", "ls2.gamma"),
            ("mlp.up_proj.weight", "mlp.fc1.weight"),
            ("mlp.up_proj.bias", "mlp.fc1.bias"),
            ("mlp.down_proj.weight", "mlp.fc2.weight"),
            ("mlp.down_proj.bias", "mlp.fc2.bias"),
        ]:
            if f"{p}.{sub_hf}" in hf_sd:
                mapped[f"{d}.{sub_d}"] = hf_sd[f"{p}.{sub_hf}"]

        q_w = hf_sd.get(f"{p}.attention.q_proj.weight")
        k_w = hf_sd.get(f"{p}.attention.k_proj.weight")
        v_w = hf_sd.get(f"{p}.attention.v_proj.weight")
        if q_w is not None and k_w is not None and v_w is not None:
            mapped[f"{d}.attn.qkv.weight"] = torch.cat([q_w, k_w, v_w], dim=0)

        q_b = hf_sd.get(f"{p}.attention.q_proj.bias")
        k_b = hf_sd.get(f"{p}.attention.k_proj.bias")
        v_b = hf_sd.get(f"{p}.attention.v_proj.bias")
        if q_b is not None and v_b is not None:
            if k_b is None:
                k_b = torch.zeros_like(q_b)
            mapped[f"{d}.attn.qkv.bias"] = torch.cat([q_b, k_b, v_b], dim=0)

    return mapped


def load_dinov3_backbone(arch: str, weights_path: str = "") -> nn.Module:
    """构建 DINOv3 骨干并加载权重（支持本地 .pth/.safetensors、'auto'/'hf' 从 HuggingFace 下载或留空随机初始化）。"""
    if not hasattr(dinov3_backbones, arch):
        raise ValueError(f"不支持的 DINOv3 骨干架构: {arch}")

    backbone = getattr(dinov3_backbones, arch)(pretrained=False)
    if not weights_path:
        print(f"[Backbone] 未指定本地权重，使用随机初始化 {arch}。")
        return backbone

    if weights_path.lower() in {"auto", "hf"} or weights_path.startswith(("facebook/", "hf:")):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        repo_id = (
            HF_REPO_MAP[arch]
            if weights_path.lower() in {"auto", "hf"}
            else weights_path.removeprefix("hf:")
        )
        print(f"[Backbone] 正在从 HuggingFace ({repo_id}) 下载/加载 {arch} 权重...")
        sf_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        hf_sd = load_file(sf_path)
        mapped = convert_hf_dinov3_state_dict(hf_sd, backbone)
        missing, unexpected = backbone.load_state_dict(mapped, strict=False)
        non_buf_missing = [k for k in missing if not k.endswith(("rope_embed.periods", "bias_mask"))]
        print(
            f"[Backbone] 已从 HuggingFace 加载 {repo_id} "
            f"(missing={len(non_buf_missing)}, unexpected={len(unexpected)})"
        )
        return backbone

    ckpt_path = Path(weights_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"骨干权重文件不存在: {ckpt_path}")
    if ckpt_path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(ckpt_path))
        if "embeddings.cls_token" in state:
            state = convert_hf_dinov3_state_dict(state, backbone)
    else:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            for key in ("model", "teacher", "state_dict"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
    cleaned = {k.replace("module.", "").replace("backbone.", ""): v for k, v in state.items()}
    missing, unexpected = backbone.load_state_dict(cleaned, strict=False)
    print(f"[Backbone] 已加载 {ckpt_path.name} (missing={len(missing)}, unexpected={len(unexpected)})")
    return backbone


class DINOv3Mask2Former(nn.Module):
    """DINOv3 + DINOv3_Adapter + Mask2FormerHead 语义分割联合模型。"""

    def __init__(self, adapter: DINOv3_Adapter, head: Mask2FormerHead, freeze_backbone: bool = True):
        super().__init__()
        self.adapter = adapter
        self.head = head
        self.freeze_backbone = freeze_backbone
        if self.freeze_backbone:
            self.adapter.backbone.requires_grad_(False)
            self.adapter.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.adapter.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> Dict[str, Any]:
        """训练前向：返回 Mask2Former 原始预测字典 (pred_logits, pred_masks, aux_outputs)。"""
        features = self.adapter(images)
        return self.head(features)

    def forward_semantic(self, images: torch.Tensor) -> torch.Tensor:
        """推理 / ONNX 导出前向：聚合 100 个 Query 为逐像素语义概率图 [B, num_classes, H, W]。"""
        features = self.adapter(images)
        outputs = self.head(features)
        mask_cls = F.softmax(outputs["pred_logits"], dim=-1)[..., :-1]  # [B, Q, C]
        mask_pred = outputs["pred_masks"].sigmoid()                      # [B, Q, Hm, Wm]
        sem_seg = torch.einsum("bqc,bqhw->bchw", mask_cls.float(), mask_pred.float())
        if sem_seg.shape[-2:] != images.shape[-2:]:
            sem_seg = F.interpolate(sem_seg, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return sem_seg

    def forward_instance(self, images: torch.Tensor):
        """实例分割推理 / ONNX 导出前向：返回 (pred_logits [B, Q, C+1], pred_masks [B, Q, H, W])。"""
        features = self.adapter(images)
        outputs = self.head(features)
        pred_logits = outputs["pred_logits"].float()
        pred_masks = outputs["pred_masks"].float()
        if pred_masks.shape[-2:] != images.shape[-2:]:
            pred_masks = F.interpolate(pred_masks, size=images.shape[-2:], mode="bilinear", align_corners=False)
        return pred_logits, pred_masks


def build_dinov3_mask2former(cfg: Dict[str, Any]) -> DINOv3Mask2Former:
    """根据配置字典构建完整的 DINOv3 + Mask2Former 模型。"""
    mcfg = cfg["model"]
    backbone = load_dinov3_backbone(mcfg["backbone_arch"], mcfg.get("backbone_weights", ""))

    out_layers = mcfg.get("backbone_out_layers", "FOUR_EVEN_INTERVALS")
    interaction_indexes = get_backbone_out_indices(backbone, out_layers)
    adapter = DINOv3_Adapter(backbone, interaction_indexes=interaction_indexes)

    embed_dim = adapter.backbone.embed_dim
    patch_size = adapter.patch_size
    hidden_dim = int(mcfg.get("hidden_dim", 256))
    nheads = int(mcfg.get("nheads", 8))
    dim_feedforward = int(mcfg.get("dim_feedforward", 2048))

    head = Mask2FormerHead(
        input_shape={
            "1": [embed_dim, patch_size * 4, patch_size * 4, 4],
            "2": [embed_dim, patch_size * 2, patch_size * 2, 4],
            "3": [embed_dim, patch_size, patch_size, 4],
            "4": [embed_dim, int(patch_size / 2), int(patch_size / 2), 4],
        },
        hidden_dim=hidden_dim,
        num_classes=int(mcfg["num_classes"]),
        ignore_value=int(cfg.get("data", {}).get("ignore_index", 255)),
        transformer_nheads=nheads,
        transformer_dim_feedforward=dim_feedforward,
        transformer_enc_layers=int(mcfg.get("enc_layers", 6)),
        num_queries=int(mcfg.get("num_queries", 100)),
        nheads=nheads,
        dim_feedforward=dim_feedforward,
        dec_layers=int(mcfg.get("dec_layers", 9)),
    )
    return DINOv3Mask2Former(
        adapter=adapter,
        head=head,
        freeze_backbone=bool(mcfg.get("freeze_backbone", True)),
    )


def load_checkpoint(model: DINOv3Mask2Former, ckpt_path: str, strict: bool = False) -> Dict[str, Any]:
    """加载训练保存的 checkpoint（兼容完整权重或仅可训练部分权重）。"""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint 不存在: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    print(f"[Checkpoint] 已加载 {path.name} (missing={len(missing)}, unexpected={len(unexpected)})")
    return ckpt if isinstance(ckpt, dict) else {}
