# DINOv3 + Mask2Former 自定义语义分割工具集

本目录提供面向 **Windows 单卡环境** 的 **DINOv3 + Mask2Former** 语义分割完整训练、推理与 ONNX 导出管线，免除 C++/CUDA `MultiScaleDeformableAttention` 算子编译，支持自定义成对目录数据集与本地 `.pth` 骨干权重加载。

---

## 1. 训练方式与核心原理

本工具采用 **“通用视觉骨干 + 多尺度适配器 + Mask2Former 集合预测”** 的语义分割训练范式：

### 1.1 网络架构
- **特征提取（Backbone）**：`DINOv3 ViT`（支持 `dinov3_vits16`、`dinov3_vitb16`、`dinov3_vitl16`），从等间隔的 4 个中间 Block（`FOUR_EVEN_INTERVALS`）提取特征。
- **多尺度适配（`DINOv3_Adapter`）**：通过空间先验模块（SPM）与多层交叉注意力交互，将 ViT 单尺度特征转换为 `1/4, 1/8, 1/16, 1/32` 多尺度特征金字塔。
- **分割解码（`Mask2FormerHead`）**：
  - `MSDeformAttnPixelDecoder`：融合多尺度特征生成高分辨率逐像素特征图 `mask_features`。
  - `MultiScaleMaskedTransformerDecoder`：使用 `num_queries`（默认 `100`）个可学习 Query 与 Masked Attention，并行预测每个 Query 的类别分布 `pred_logits` 与二值掩码 `pred_masks`。
  - **算子兼容**：当未编译 CUDA 扩展或处于 ONNX 导出模式时，`MSDeformAttn` 自动回退至纯 PyTorch `F.grid_sample` 实现，支持自动求导与 ONNX opset 16+ 导出。

### 1.2 骨干微调策略（可配置）
在 [custom_seg_vitb16_m2f.yaml](configs/custom_seg_vitb16_m2f.yaml) 中通过 `model.freeze_backbone` 切换两种训练模式：

| 模式 | 配置 | 训练参数范围 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **冻结骨干微调（默认）** | `freeze_backbone: true` | 冻结 DINOv3 Backbone（保持 `.eval()`），**仅训练 `DINOv3_Adapter` + `Mask2FormerHead`** | 中小规模自定义数据集、单卡显存有限、希望保留 DINOv3 通用表征 |
| **分层学习率全量微调** | `freeze_backbone: false` | 全量参数解冻；Backbone 使用 `lr * backbone_lr_scale`（默认 `0.1x`），Adapter/Head 使用 `1.0x lr` | 大规模数据集或域差异较大场景（如工业显微、红外、X 光图像） |

### 1.3 损失函数与优化策略
- **二分图最优匹配（`HungarianMatcher`）**：将每张图的语义掩码按前景/背景类别拆分为二值目标集合，基于点采样的 **分类代价 + BCE 代价 + Dice 代价**，通过匈牙利算法为每个真实类别匹配最优 Query。
- **集合损失（`SetCriterion`）**：
  - **分类损失**：Cross-Entropy Loss（未匹配到的 Query 归为 `no_object` 类，权重 `no_object_weight=0.1`）。
  - **掩码损失**：采用 Mask2Former 的 **不确定性重要点采样**（`num_points=12544`, `oversample_ratio=3.0`, `importance_sample_ratio=0.75`），对采样点计算 **Binary Cross-Entropy + Dice Loss**，并自动屏蔽 `ignore_index=255` 区域。
  - **深监督（Deep Supervision）**：对 Transformer 解码器所有中间层的 `aux_outputs` 均计算同等匹配损失。
- **优化器与调度**：`AdamW` + `Poly` 学习率衰减 $(1 - \text{step}/\text{max\_iters})^{0.9}$ + `torch.amp` 自动混合精度（AMP）+ 梯度裁剪（`grad_clip=0.01`）。

---

## 2. 目录结构

```text
tools/dinov3_m2f/
├── README.md                              # 本说明文档
├── configs/
│   └── custom_seg_vitb16_m2f.yaml         # 默认单卡轻量配置模板
├── dataset.py                             # 成对目录图像+PNG掩码数据集、增强与语义目标拆分
├── matcher_loss.py                        # HungarianMatcher 与 SetCriterion 集合损失
├── model_builder.py                       # DINOv3 骨干加载与 DINOv3Mask2Former 模型封装
├── train.py                               # Windows 单卡训练、mIoU 验证与断点续训脚本
├── infer.py                               # 独立推理脚本（整图 / 滑窗，输出 Mask PNG 与叠加图）
└── export_onnx.py                         # ONNX 导出与 ONNXRuntime 数值一致性校验脚本
```

---

## 3. 环境依赖

除基础 PyTorch（建议 CUDA 版）外，需要安装：
- **训练与推理**：`torch`, `torchvision`, `scipy`, `Pillow`, `pyyaml`, `numpy`
- **ONNX 导出与校验**：`onnx`, `onnxruntime`（或 `onnxruntime-gpu`）

---

## 4. 数据集准备

采用**标准成对目录**组织图像与单通道索引 PNG 掩码（按文件名 stem 一一对应）：

```text
data/
├── train/
│   ├── images/    # 支持 .jpg/.jpeg/.png/.bmp/.tif 等
│   │   ├── 0001.jpg
│   │   └── ...
│   └── masks/     # 单通道灰度 PNG，像素值为类别 ID
│       ├── 0001.png
│       └── ...
└── val/
    ├── images/
    └── masks/
```

**掩码像素值约定**：
- `0`：背景类
- `1 .. N`：前景类别（此时配置中 `num_classes` 设为 `N + 1`）
- `255`：忽略区域（不参与匹配、损失计算与 mIoU 统计）
- 若使用 ADE20K 风格（`0` 为忽略、`1..150` 为前景），可将配置中 `data.reduce_zero_label` 设为 `true`。

---

## 5. 关键配置说明

编辑 [custom_seg_vitb16_m2f.yaml](configs/custom_seg_vitb16_m2f.yaml)：

- `model.backbone_arch`：骨干型号，可选 `dinov3_vits16` / `dinov3_vitb16` / `dinov3_vitl16`。
- `model.backbone_weights`：本地 DINOv3 官方预训练骨干 `.pth` 路径（**注意**：加载对应型号骨干权重即可，不需要加载 7B 的 ADE20K `m2f_head` 权重）。
- `model.num_classes`：总类别数（含背景）。
- `model.hidden_dim` / `nheads` / `dim_feedforward`：Mask2Former 内部通道维度。默认 `256 / 8 / 2048` 适配单卡 8GB~12GB 显存；若显存更紧张可降至 `128 / 4 / 1024`。
- `data.img_size`：训练与整图推理输入分辨率 `[H, W]`，**必须为 32 的倍数**（如 `[512, 512]`、`[640, 640]`）。
- `train.save_full_checkpoint`：`true` 时保存完整模型单文件（推理/导出 ONNX 只需传入该文件）；`false` 时仅保存可训练的 Adapter + Mask2FormerHead 参数（体积更小，推理时需同时在配置中保留 `backbone_weights`）。

---

## 6. 使用命令

在仓库根目录执行以下命令（以 `dinov3` 根目录为工作目录）：

### 6.1 训练
```powershell
python tools/dinov3_m2f/train.py --config tools/dinov3_m2f/configs/custom_seg_vitb16_m2f.yaml
```
断点续训：
```powershell
python tools/dinov3_m2f/train.py --config tools/dinov3_m2f/configs/custom_seg_vitb16_m2f.yaml --resume outputs/dinov3_m2f_vitb16/last_m2f.pth
```
训练过程中会按 `eval_interval` 计算验证集 `mIoU` 与 `pAcc`，自动保存 `best_m2f.pth` 与 `last_m2f.pth`。

### 6.2 推理（单图 / 文件夹批量）
- **整图推理（`whole`）**：
```powershell
python tools/dinov3_m2f/infer.py `
  --config tools/dinov3_m2f/configs/custom_seg_vitb16_m2f.yaml `
  --checkpoint outputs/dinov3_m2f_vitb16/best_m2f.pth `
  --input data/val/images `
  --output outputs/infer_vis `
  --mode whole
```
- **滑窗重叠推理（`slide`，适合高分辨率大图）**：
```powershell
python tools/dinov3_m2f/infer.py `
  --config tools/dinov3_m2f/configs/custom_seg_vitb16_m2f.yaml `
  --checkpoint outputs/dinov3_m2f_vitb16/best_m2f.pth `
  --input data/val/images `
  --output outputs/infer_slide `
  --mode slide
```
输出目录下会生成 `masks/`（单通道索引 PNG，保持原图尺寸）和 `overlay/`（彩色半透明叠加可视化图）。

### 6.3 导出 ONNX 与一致性校验
```powershell
python tools/dinov3_m2f/export_onnx.py `
  --config tools/dinov3_m2f/configs/custom_seg_vitb16_m2f.yaml `
  --checkpoint outputs/dinov3_m2f_vitb16/best_m2f.pth `
  --output outputs/dinov3_m2f_vitb16/model.onnx `
  --opset 16
```
- 输入节点：`images`，形状 `[B, 3, H, W]`（已完成 ImageNet 均值方差归一化的 FP32 张量；如需动态 Batch 可加 `--dynamic-batch`）。
- 输出节点：`probs`，形状 `[B, num_classes, H, W]`（逐像素类别概率图，取 `argmax(dim=1)` 即得分割结果）。
- 脚本会自动运行 `onnx.checker.check_model` 与 `onnxruntime` 推理对比，输出 PyTorch 与 ONNXRuntime 的最大绝对误差。
