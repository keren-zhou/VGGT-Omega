# VGGT-Omega

基于 nuScenes 微调的学习与实验记录。

这个仓库是在官方 [VGGT-Omega](./README_OFFICIAL.md) 基础上的学习、复现和实验整理。我的目标是把 VGGT-Omega 在自动驾驶数据 nuScenes 上的推理、评估、微调和可视化流程完整跑通，并记录其中的数据处理、训练设计和一些后续思考。

VGGT-Omega 是一个前馈式三维视觉模型，可以从多帧图像中预测相机位姿、相机内参、稠密深度等结果。本项目主要做 nuScenes 场景适配：读取多帧相机序列，解析 GT 相机位姿，将 LiDAR 投影为稀疏深度监督，并在预训练模型上进行微调。

## 实验理解

这次实验更像是对 VGGT-Omega 的一次完整工程学习：先理解官方模型输入输出，再把它接到 nuScenes 这样的真实自动驾驶数据集上，处理坐标系、尺度、稀疏深度、评估对齐和可视化问题。

最关键的收获是：nuScenes 虽然有准确位姿和 LiDAR，但对图像深度来说仍然是稀疏监督。微调时需要在真实稀疏 GT 和原模型稠密先验之间做平衡，这也是当前 `sparse LiDAR supervision + dense base distillation` 设计的主要动机。

## 后续可以尝试

当前方法只使用 LiDAR 投影点作为真实深度监督，监督信号比较稀疏。后续可以尝试引入预训练的深度补全模型，把稀疏点云补全成稠密深度图，再用于微调 VGGT-Omega。

一个更合理的训练方式是做加权监督：LiDAR 原始有效点是真实 GT，使用高权重；深度补全出来的位置只是伪标签，使用低权重。这样既能提供更稠密的几何约束，又不会让模型过度相信补全模型可能产生的错误区域。

## 实验内容

这个版本主要围绕一条完整流程展开：先保留官方 VGGT-Omega 的模型结构和预训练权重加载方式，再补上 nuScenes 的数据读取、相机位姿解析、LiDAR 深度投影和指标评估。随后用预训练权重做零样本推理，得到 baseline 的深度图、相机轨迹和定量指标。

在微调部分，训练脚本使用 GT 相机位姿和 LiDAR 稀疏深度做监督，同时加入 frozen base teacher 的稠密深度蒸馏，尽量避免模型只拟合稀疏点、破坏原本的稠密深度能力。训练过程会保存 checkpoint、训练历史、训练曲线，并支持微调前后的指标和可视化对比。

## 数据集

nuScenes 是自动驾驶多传感器数据集，包含 6 路环视相机、LiDAR、Radar、车辆位姿和传感器标定。本项目主要使用：

- 相机图像：默认使用 `CAM_FRONT`，也可以切换到其他 5 个相机通道。
- 相机标定与 ego pose：构造每帧 GT 相机外参，并转换到 VGGT-Omega 使用的 camera-from-world / OpenCV 坐标形式。
- LiDAR 点云：投影到相机平面，得到稀疏深度图，用于训练监督和评估。

实验可以先用 `v1.0-mini` 跑通流程；正式实验建议使用 `v1.0-trainval`。

## 训练资源

本项目微调实验主要在 4 卡 4090 机器上完成，每张 GPU 48GB 显存。当前训练脚本使用 `DataParallel`，可以通过 `--num_gpus 4` 使用多卡；单卡也可以跑通小规模实验，但需要降低 `batch_size` 或 `num_frames`。

## 快速开始

安装依赖：

```bash
pip install -r requirements.txt
pip install -e .
pip install -r requirements_nuscenes.txt
```

下载 VGGT-Omega 预训练权重：

```bash
huggingface-cli login
bash scripts/download_weights.sh
```

默认权重路径：

```text
checkpoints/vggt_omega_1b_512.pt
```

## 零样本推理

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

输出包括 `metrics_results.json`、深度可视化图、相机轨迹图，以及可选的 3D 点云 GLB。评估时位姿会对齐到第一帧参考系，深度只在 LiDAR 有效投影点上计算。

## 微调设计

nuScenes 和 VGGT-Omega 原始训练数据存在明显域差异：自动驾驶图像视角固定、运动模式强、远距离区域多，而 LiDAR 投影到图像后的深度监督非常稀疏。直接用稀疏点训练 dense depth head，容易破坏预训练模型已有的稠密几何先验。

因此当前微调损失设计为：

```text
L = pose_weight * L_pose
  + depth_weight * L_sparse_depth
  + distill_weight * L_dense_distill
```

当前默认权重：

```text
pose_weight = 5.0
depth_weight = 0.05
distill_weight = 1.0
```

`L_pose` 使用 VGGT-Omega 的 9D pose encoding，对平移、四元数和 FoV 做 L1 监督。GT 位姿会先转换到第一帧相机坐标系，平移和深度再按 LiDAR 反投影点的平均距离归一化，使尺度更接近原模型训练方式。

`L_sparse_depth` 使用 LiDAR 投影得到的稀疏深度，只在有效点上计算 log-space L1。因为监督非常稀疏，所以默认深度 loss 权重较小。

`L_dense_distill` 使用一份冻结的预训练 VGGT-Omega 作为 base teacher。teacher 输入同一组图像，输出稠密深度作为软监督，通过 log depth L1 和 depth gradient L1 保持原模型的稠密深度结构，防止微调时只拟合 LiDAR 稀疏点。

默认训练范围是：

```text
--train_scope heads
```

也就是优先训练 `camera_head` 和 `dense_head`，主体特征部分保持冻结。若使用更大数据集，也可以尝试 `aggregator_heads` 或设置 `--unfreeze_epoch 10 --backbone_lr 1e-5` 做后期解冻。

## 微调命令

```bash
python scripts/finetune_nuscenes.py \
  --checkpoint checkpoints/vggt_omega_1b_512.pt \
  --dataroot /data/nuscenes \
  --version v1.0-mini \
  --camera CAM_FRONT \
  --num_frames 10 \
  --epochs 3 \
  --batch_size 1 \
  --lr 1e-4 \
  --train_scope heads \
  --pose_weight 5.0 \
  --depth_weight 0.05 \
  --distill_weight 1.0 \
  --num_gpus 4 \
  --output_dir checkpoints/finetuned_nuscenes \
  --eval_every 1 \
  --device cuda
```

训练输出：

```text
checkpoints/finetuned_nuscenes/
├── best.pt
├── epoch_001.pt
├── train_config.json
├── training_history.json
├── training_curves.png
└── runs/
```

`best.pt` 按验证集 `AbsRel` 最低保存。

## 微调后推理与对比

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

```bash
python scripts/visualize_comparison.py \
  --baseline_results outputs/baseline/metrics_results.json \
  --finetuned_results outputs/finetuned/metrics_results.json \
  --output_dir outputs/comparison
```

## 指标

- 位姿：`Rot_Error_Mean / Median`、`Trans_Error_Mean / Median`、`AUC@5 / AUC@15 / AUC@45`。
- 深度：`AbsRel`、`SqRel`、`RMSE`、`RMSE_log`、`d1 / d2 / d3`。
- 深度评估只在 LiDAR 有效投影点上进行，默认深度范围为 0.5m 到 80m。
