# VGGT-Ω × nuScenes 实验指南

> 本指南介绍如何使用 nuScenes 数据集对 VGGT-Ω 进行推理评估和微调，面向自动驾驶场景（相机位姿估计 + 深度估计）。

---

## 目录

1. [文件结构](#文件结构)
2. [环境准备](#环境准备)
3. [Step 1：下载模型权重](#step-1下载模型权重)
4. [Step 2：下载 nuScenes 数据集](#step-2下载-nuscenes-数据集)
5. [Step 3：零样本推理（Baseline）](#step-3零样本推理baseline)
6. [Step 4：微调训练](#step-4微调训练)
7. [Step 5：微调后推理](#step-5微调后推理)
8. [Step 6：对比可视化](#step-6对比可视化)
9. [评估指标说明](#评估指标说明)
10. [损失函数设计](#损失函数设计)
11. [常见问题](#常见问题)

---

## 文件结构

```
vggt-omega/
├── nuscenes_tools/
│   ├── __init__.py
│   ├── nuscenes_loader.py        # 数据加载：图像序列、GT 相机位姿、LiDAR 深度
│   └── metrics.py                # 评估指标：相机位姿误差、深度误差
│
├── scripts/
│   ├── download_weights.sh       # HuggingFace 权重下载脚本
│   ├── download_nuscenes.sh      # nuScenes 数据集下载说明脚本
│   ├── run_inference_nuscenes.py # 零样本推理 + 评估 + 可视化
│   ├── finetune_nuscenes.py      # 微调训练脚本
│   └── visualize_comparison.py  # 微调前后对比可视化
│
├── requirements_nuscenes.txt     # 本实验额外所需依赖
├── NUSCENES_GUIDE.md             # 本文件
│
├── outputs/                      # 推理输出（运行后自动生成）
│   ├── baseline/                 # 零样本推理结果
│   └── finetuned/                # 微调后推理结果
│
└── checkpoints/                  # 模型权重（需手动放置）
    ├── vggt_omega_1b_512.pt      # 预训练权重
    └── finetuned_nuscenes/
        └── best.pt               # 微调后最佳权重
```

---

## 环境准备

确保已按照原始 `README.md` 安装了基础依赖：

```bash
pip install -r requirements.txt
pip install -e .
```

然后安装本实验的额外依赖：

```bash
pip install -r requirements_nuscenes.txt
```

`requirements_nuscenes.txt` 包含：`nuscenes-devkit`、`pyquaternion`、`matplotlib`、`scipy`、`trimesh`、`tqdm`、`huggingface_hub` 等。

---

## Step 1：下载模型权重

### 前置条件

1. 在 [HuggingFace](https://huggingface.co/facebook/VGGT-Omega) 申请访问 `facebook/VGGT-Omega` 权重（审核是自动化的，通常几分钟内完成）。
2. 生成 HuggingFace Access Token：[https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

### 下载命令

```bash
# 登录 HuggingFace CLI
huggingface-cli login
# 粘贴你的 Access Token，回车确认

# 运行下载脚本（约 4GB，下载到 ./checkpoints/ 目录）
chmod +x scripts/download_weights.sh
bash scripts/download_weights.sh
```

下载完成后，权重文件位于：`./checkpoints/vggt_omega_1b_512.pt`

---

## Step 2：下载 nuScenes 数据集

### 方式一：官网手动下载（推荐）

1. 在 [https://www.nuscenes.org/sign-up](https://www.nuscenes.org/sign-up) 注册账号（免费）
2. 登录后访问 [https://www.nuscenes.org/nuscenes#download](https://www.nuscenes.org/nuscenes#download)
3. 在下载页面选择 **`v1.0-mini`**（约 4GB，包含 10 个场景，适合快速实验）

```bash
# 下载完成后解压（修改路径为你的实际位置）
NUSCENES_ROOT=/data/nuscenes
mkdir -p $NUSCENES_ROOT
tar -xzf /tmp/v1.0-mini.tgz -C $NUSCENES_ROOT

# 验证目录结构
ls $NUSCENES_ROOT
# 应看到: maps/  samples/  sweeps/  v1.0-mini/
```

### 方式二：若实验室服务器已有 nuScenes

直接使用已有数据集路径，后续所有脚本的 `--dataroot` 指向该路径即可。

### 验证安装

```python
# 在 Python 中快速验证
from nuscenes.nuscenes import NuScenes
nusc = NuScenes(version='v1.0-mini', dataroot='/data/nuscenes', verbose=True)
print(f"场景数量: {len(nusc.scene)}")   # 应输出 10
print(f"样本数量: {len(nusc.sample)}")  # 应输出 404
```

---

## Step 3：零样本推理（Baseline）

使用预训练权重对 nuScenes 进行推理，建立基线指标。

### 快速测试（单个场景）

```bash
python scripts/run_inference_nuscenes.py \
    --checkpoint checkpoints/vggt_omega_1b_512.pt \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --scene scene-0061 \
    --camera CAM_FRONT \
    --num_frames 10 \
    --output_dir outputs/baseline \
    --save_depth_vis \
    --save_trajectory \
    --device cuda
```

### 完整评估（全部场景）

```bash
python scripts/run_inference_nuscenes.py \
    --checkpoint checkpoints/vggt_omega_1b_512.pt \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --camera CAM_FRONT \
    --num_frames 10 \
    --output_dir outputs/baseline \
    --save_depth_vis \
    --save_trajectory \
    --eval_depth \
    --device cuda
```

### 输出文件

```
outputs/baseline/
├── metrics_results.json          # ← 所有场景定量指标（微调后对比用）
├── scene-0061/
│   ├── scene-0061_depth_000.png  # 每帧深度图可视化（输入图 + 深度图 + 置信度）
│   ├── scene-0061_depth_001.png
│   └── scene-0061_trajectory.png # 相机轨迹对比图（GT vs 预测，俯视+侧视）
└── ...（其余场景同上）
```

### 主要参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--scene` | None | 指定场景名称，None 则评估所有场景 |
| `--num_frames` | 10 | 每个场景取多少帧 |
| `--camera` | `CAM_FRONT` | 使用的相机通道（共 6 个可选） |
| `--frame_stride` | 1 | 帧间隔（1=连续帧，2=隔帧采样） |
| `--eval_depth` | True | 是否用 LiDAR 评估深度 |
| `--save_depth_vis` | True | 保存深度图可视化 |
| `--save_trajectory` | True | 保存相机轨迹对比图 |
| `--save_glb` | False | 保存 3D 点云 GLB 文件（需要 trimesh） |

---

## Step 4：微调训练

在 nuScenes mini 上微调 VGGT-Ω，使用 GT 相机位姿和 LiDAR 深度作为监督信号。

### 推荐命令（4 × 4090）

```bash
python scripts/finetune_nuscenes.py \
    --checkpoint checkpoints/vggt_omega_1b_512.pt \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --camera CAM_FRONT \
    --num_frames 10 \
    --epochs 20 \
    --batch_size 2 \
    --lr 1e-4 \
    --backbone_lr 1e-5 \
    --unfreeze_epoch 10 \
    --pose_weight 1.0 \
    --depth_weight 0.5 \
    --use_conf_weight \
    --num_gpus 4 \
    --output_dir checkpoints/finetuned_nuscenes \
    --eval_every 5 \
    --device cuda
```

### 训练策略（两阶段）

| 阶段 | Epoch 范围 | 训练部分 | 学习率 |
|------|-----------|----------|--------|
| 阶段一 | 1 ~ 9 | Aggregator + CameraHead + DenseHead | `1e-4` |
| 阶段二 | 10 ~ 20 | 全部参数（backbone 解冻） | backbone: `1e-5`，其余: `1e-4` |

> **阶段一**：冻结 DINOv3 backbone，防止少量数据破坏预训练特征；  
> **阶段二**：解冻 backbone，端到端微调，进一步提升领域适应效果。

### 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 20 | 训练总轮数 |
| `--batch_size` | 2 | Batch 大小（多卡时总 batch） |
| `--lr` | 1e-4 | 主学习率（Aggregator + Heads） |
| `--backbone_lr` | 1e-5 | backbone 解冻后学习率 |
| `--unfreeze_epoch` | 10 | 第几个 epoch 解冻 backbone（-1=始终冻结） |
| `--pose_weight` | 1.0 | 位姿损失权重 |
| `--depth_weight` | 0.5 | 深度损失权重 |
| `--use_conf_weight` | True | 使用置信度加权深度 loss |
| `--num_gpus` | 1 | GPU 数量（DataParallel 多卡训练） |
| `--eval_every` | 5 | 每隔多少 epoch 在验证集上评估 |

### 训练输出

```
checkpoints/finetuned_nuscenes/
├── best.pt                       # 验证集最佳模型（AbsRel 最低）← 后续推理用这个
├── epoch_005.pt                  # 中间 checkpoint
├── epoch_010.pt
├── epoch_015.pt
├── epoch_020.pt
├── train_config.json             # 训练配置记录
└── training_history.json         # 每个 epoch 的 loss / 指标历史
```

---

## Step 5：微调后推理

用微调权重重新推理同一批数据，生成对比指标。

```bash
python scripts/run_inference_nuscenes.py \
    --checkpoint checkpoints/finetuned_nuscenes/best.pt \
    --dataroot /data/nuscenes \
    --version v1.0-mini \
    --camera CAM_FRONT \
    --num_frames 10 \
    --output_dir outputs/finetuned \
    --save_depth_vis \
    --save_trajectory \
    --eval_depth \
    --device cuda
```

> ⚠️ 注意：`--num_frames`、`--camera` 等参数要与 Step 3 保持一致，才能公平对比。

---

## Step 6：对比可视化

生成微调前后的指标对比图和 HTML 报告。

```bash
python scripts/visualize_comparison.py \
    --baseline_results outputs/baseline/metrics_results.json \
    --finetuned_results outputs/finetuned/metrics_results.json \
    --output_dir outputs/comparison
```

### 输出文件

```
outputs/comparison/
├── metrics_comparison.png        # 指标对比柱状图（4 组指标）
└── comparison_report.html        # 完整 HTML 报告（含汇总卡片 + 指标表格 + 图表）
```

用浏览器打开 `comparison_report.html` 即可查看完整可视化对比报告。

---

## 评估指标说明

### 相机位姿指标

| 指标 | 含义 | 越...越好 |
|------|------|----------|
| `Rot_Error_Mean` | 预测旋转 vs GT 旋转的角度差均值（°） | 越小越好 |
| `Rot_Error_Median` | 旋转误差中位数（更鲁棒）（°） | 越小越好 |
| `Trans_Error_Mean` | 预测位置 vs GT 位置的距离均值（m） | 越小越好 |
| `AUC@5` | 旋转 <5° 且平移 <5cm 的帧比例（%） | 越大越好 |
| `AUC@15` | 旋转 <15° 且平移 <15cm 的帧比例（%） | 越大越好 |
| `AUC@45` | 旋转 <45° 且平移 <45cm 的帧比例（%） | 越大越好 |

> 以第一帧为参考系，计算其余帧的相对位姿误差；平移做了中值尺度对齐。

### 深度估计指标

| 指标 | 含义 | 越...越好 |
|------|------|----------|
| `AbsRel` | 绝对相对误差：`mean(|pred-gt|/gt)` | 越小越好 |
| `SqRel` | 平方相对误差：`mean((pred-gt)²/gt)` | 越小越好 |
| `RMSE` | 均方根误差（m） | 越小越好 |
| `d1` | δ<1.25：满足 `max(p/g, g/p)<1.25` 的像素比例（%） | 越大越好 |
| `d2` | δ<1.25²（%） | 越大越好 |
| `d3` | δ<1.25³（%） | 越大越好 |

> 仅在 LiDAR 有效投影点处计算（稀疏评估），深度范围：0.5m ~ 80m。

---

## 损失函数设计

```
总损失 = pose_weight × L_pose + depth_weight × L_depth
```

### L_pose（相机位姿损失）

```
pose encoding 格式：[tx, ty, tz, qw, qx, qy, qz, fov_h, fov_w]（9 维）

L_pose = SmoothL1(pred_t[1:], gt_t[1:])     # 平移（跳过参考帧）
       + SmoothL1(pred_q[1:], gt_q[1:])     # 旋转（归一化 + 双重覆盖修正）
       + SmoothL1(pred_fov, gt_fov)          # 视场角（所有帧）
```

- 使用 **Smooth L1（Huber）Loss**，对异常值鲁棒
- 四元数归一化后做 **双重覆盖修正**（`q` 和 `-q` 表示同一旋转，取误差更小的方向）
- 第 0 帧为参考帧，平移/旋转 loss 从第 1 帧开始计算

### L_depth（深度损失）

```
L_depth = mean( conf × |log(pred) - log(gt)| - log(conf) )
          仅在 LiDAR 有效点（稀疏掩码）处计算
```

- **Log-scale L1**：在对数空间计算误差，尺度无关，对远处深度更友好
- **置信度加权**：参考 DUSt3R 家族的 Confidence Loss 设计，让模型学会在难以预测的区域自动降低置信度

---

## 常见问题

**Q：nuScenes 数据集下载需要付费吗？**  
A：完全免费，注册账号同意使用条款即可下载。

**Q：HuggingFace 权重申请需要等多久？**  
A：通常几分钟内自动审核完成。申请时如实填写使用目的即可。

**Q：4 × 4090 上微调需要多久？**  
A：nuScenes mini（10 个场景）训练 20 个 epoch 预计 **1~2 小时**。

**Q：GPU 内存不够怎么办？**  
A：减少 `--num_frames`（从 10 减到 5）或降低 `--batch_size 1`。

**Q：只有 1 张 GPU 可以跑吗？**  
A：可以，去掉 `--num_gpus 4`（默认 1），配合 `--batch_size 1` 使用。

**Q：想评估所有 6 个相机怎么做？**  
A：分别对 6 个 `--camera` 通道运行脚本，单独对比各相机的指标。

**Q：微调后指标没有提升怎么办？**  
A：nuScenes mini 只有 10 个场景（约 8 个训练场景），数据量极少，微调提升幅度可能有限。可尝试：
   - 增大 `--epochs`（如 40）
   - 调整损失权重（`--depth_weight 1.0`）
   - 减小学习率（`--lr 5e-5`）
   - 如有条件，使用 `v1.0-trainval` 完整数据集
