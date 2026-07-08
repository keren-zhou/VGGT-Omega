# VGGT-Omega 
基于nuScenes微调 学习与实验记录

这个仓库是在官方 [VGGT-Omega](./README_OFFICIAL.md) 代码基础上的学习、复现和实验整理。我的主要目标不是重新提出一个完整方法，而是把 VGGT-Omega 在自动驾驶数据 nuScenes 上的推理、评估、微调和可视化流程跑通，并记录为一个可复现的工程流程。

VGGT-Omega 本身是一个前馈式三维视觉模型，可以从多帧图像中直接预测相机位姿、相机内参、稠密深度和相关中间特征。这个项目围绕自动驾驶场景做了适配：从 nuScenes 中读取多帧相机序列，构造相对位姿监督，投影 LiDAR 作为稀疏深度监督，然后在预训练模型基础上做小规模领域微调。

## 我做了什么

- 保留官方 VGGT-Omega 模型结构和预训练权重加载方式。
- 新增 nuScenes 数据读取、相机位姿解析、LiDAR 深度投影和指标计算。
- 跑通预训练模型在 nuScenes 上的零样本推理，输出深度图、相机轨迹和定量指标。
- 设计并实现 nuScenes 微调脚本，用 GT 相机位姿和 LiDAR 稀疏深度进行监督。
- 引入 frozen base teacher 的稠密深度蒸馏，缓解只有稀疏 LiDAR 监督时稠密深度预测坍塌的问题。
- 增加训练历史、验证指标、训练曲线和微调前后对比可视化。

## 目录结构

```text
vggt-omega/
├── README.md                       # 本项目说明
├── README_OFFICIAL.md              # 官方原始 README
├── NUSCENES_GUIDE.md               # 更详细的 nuScenes 操作指南
├── requirements_nuscenes.txt       # nuScenes 实验额外依赖
├── nuscenes_tools/
│   ├── nuscenes_loader.py          # 图像序列、相机位姿、LiDAR 稀疏深度加载
│   └── metrics.py                  # 位姿和深度评估指标
├── scripts/
│   ├── download_weights.sh         # 下载 VGGT-Omega 权重
│   ├── download_nuscenes.sh        # nuScenes 下载提示
│   ├── run_inference_nuscenes.py   # nuScenes 推理、评估、可视化
│   ├── finetune_nuscenes.py        # nuScenes 微调训练
│   ├── visualize_comparison.py     # 微调前后结果对比
│   └── plot_training_curves.py     # 训练曲线绘制
├── checkpoints/                    # 本地权重和微调 checkpoint，已被 .gitignore 忽略
└── outputs/                        # 推理、评估、可视化输出，已被 .gitignore 忽略
```

## nuScenes 数据集

nuScenes 是一个面向自动驾驶的多传感器数据集，包含车载 6 路环视相机、LiDAR、Radar、车辆位姿、相机标定和场景标注。本项目主要使用其中三类信息：

- 相机图像：默认使用 `CAM_FRONT`，也可以切换到 6 个相机通道中的任意一个。
- 相机标定与 ego pose：用于构造每帧相机的 GT 外参，并转换为 VGGT-Omega 使用的 camera-from-world / OpenCV 坐标形式。
- LiDAR 点云：投影到相机平面，得到稀疏深度图，作为深度监督和评估 GT。

实验可以先用 `v1.0-mini` 快速跑通。mini 版本包含 10 个场景，数据量小，适合验证流程；正式实验建议使用 `v1.0-trainval`。

## 环境准备

先安装官方基础依赖：

```bash
pip install -r requirements.txt
pip install -e .
```

再安装 nuScenes 实验依赖：

```bash
pip install -r requirements_nuscenes.txt
```

下载 VGGT-Omega 预训练权重前，需要先在 HuggingFace 申请 `facebook/VGGT-Omega` 权限，然后运行：

```bash
huggingface-cli login
bash scripts/download_weights.sh
```

默认权重路径约定为：

```text
checkpoints/vggt_omega_1b_512.pt
```

## 零样本推理

先用官方预训练权重在 nuScenes 上做 baseline 推理：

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

脚本会输出：

- `metrics_results.json`：所有场景的位姿和深度指标。
- 深度可视化图：输入图、预测深度、置信度。
- 相机轨迹图：预测轨迹和 GT 轨迹对比。
- 可选 GLB 点云：用于查看深度反投影后的三维效果。

评估时相机位姿会先对齐到第一帧参考系；深度指标只在 LiDAR 投影的有效点上计算，并默认做尺度对齐，方便观察相对深度质量。

## 微调设计

nuScenes 和 VGGT-Omega 原始训练数据存在明显域差异：自动驾驶图像视角固定、运动模式强、远距离区域多，同时深度 GT 来自 LiDAR 投影，是非常稀疏的监督。如果只用这些稀疏点直接训练 dense depth head，模型容易只适应稀疏点，破坏原本预训练模型已有的稠密几何先验。

因此微调目标分成三部分：

```text
L = pose_weight * L_pose
  + depth_weight * L_sparse_depth
  + distill_weight * L_dense_distill
```

当前脚本默认权重为：

```text
pose_weight = 5.0
depth_weight = 0.05
distill_weight = 1.0
```

### 相机位姿监督

相机位姿使用 VGGT-Omega 的 9D pose encoding：

```text
[tx, ty, tz, qw, qx, qy, qz, fov_h, fov_w]
```

训练时将 nuScenes 的 GT 外参转换到第一帧相机坐标系下，平移和深度再按 LiDAR 反投影点到第一帧相机原点的平均距离归一化。这样做是为了让 GT 的尺度分布更接近 VGGT-Omega 训练时的归一化方式。

`L_pose` 对平移、四元数和 FoV 做 L1 监督。第 0 帧作为参考帧，平移和旋转从第 1 帧开始计算；四元数会归一化，并处理 `q` 和 `-q` 表示同一旋转的问题。

### 稀疏深度监督

`L_sparse_depth` 使用投影到图像上的 LiDAR 深度，只在有效 LiDAR 点处计算 log-space L1：

```text
|log(pred_depth) - log(lidar_depth)|
```

因为 nuScenes 的 LiDAR 投影非常稀疏，如果这个 loss 权重太大，会让模型过度拟合稀疏采样位置，所以默认使用较小的 `depth_weight=0.05`。脚本也保留了 `--use_conf_weight`，但默认关闭，避免小数据微调时置信度分支引入额外不稳定。

### Base teacher 稠密蒸馏

为了避免稀疏监督导致原本的 dense depth 能力坍塌，微调时额外加载一份冻结的预训练 VGGT-Omega 作为 base teacher。训练模型和 teacher 输入同一组图像，teacher 不反传梯度，只提供稠密深度预测作为软约束。

蒸馏项包含两部分：

- log depth L1：保持整体相对深度分布接近 base 模型。
- depth gradient L1：保持深度图局部结构和边缘变化。

这样做的直觉是：LiDAR 点负责把模型往 nuScenes 的真实尺度和场景分布上拉，base teacher 负责保住预训练模型已经学到的稠密几何先验。

### 冻结与训练范围

默认微调范围是：

```text
--train_scope heads
```

也就是优先训练 `camera_head`、`dense_head` 和可选的 `text_alignment_head`，主体特征部分保持冻结。这样更适合小数据量的 nuScenes mini 或快速实验。

脚本还支持其他范围：

- `camera_head`：只优化相机位姿头。
- `heads`：优化相机头和深度头，默认设置。
- `aggregator_heads`：冻结 patch embedding，训练 aggregator 和 heads。
- `all`：全模型训练。

如果需要后期解冻 backbone，可以设置：

```bash
--unfreeze_epoch 10 --backbone_lr 1e-5
```

但在小数据上我更倾向于先冻结大部分预训练特征，避免过拟合或破坏已有表示。

## 微调命令

快速微调示例：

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
  --num_gpus 1 \
  --output_dir checkpoints/finetuned_nuscenes \
  --eval_every 1 \
  --device cuda
```

多卡时可以设置 `--num_gpus 4`。当前实现使用 `DataParallel`，足够支撑学习和快速实验；如果要做完整大规模训练，可以进一步改成 DDP。

训练输出包括：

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

使用微调后的权重重新跑同一套评估：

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

生成微调前后对比：

```bash
python scripts/visualize_comparison.py \
  --baseline_results outputs/baseline/metrics_results.json \
  --finetuned_results outputs/finetuned/metrics_results.json \
  --output_dir outputs/comparison
```

## 指标

位姿指标：

- `Rot_Error_Mean / Median`：旋转角误差，单位为度。
- `Trans_Error_Mean / Median`：平移误差，单位为米，评估前做尺度对齐。
- `AUC@5 / AUC@15 / AUC@45`：在旋转和平移阈值内的比例。这里的阈值按驾驶场景设置，分别对应 `(5°, 0.5m)`、`(15°, 1.5m)`、`(45°, 4.5m)`。

深度指标：

- `AbsRel`、`SqRel`、`RMSE`、`RMSE_log`。
- `d1 / d2 / d3`：`δ < 1.25`、`δ < 1.25^2`、`δ < 1.25^3` 的点比例。
- 深度只在 LiDAR 有效投影点上评估，默认深度范围为 0.5m 到 80m。

## 个人理解

这次实验更像是对 VGGT-Omega 的一次完整工程学习：先理解官方模型输入输出，再把它接到一个真实自动驾驶数据集上，解决坐标系、尺度、稀疏深度、评估对齐和可视化这些实际问题。

最关键的收获是：自动驾驶数据虽然有准确的位姿和 LiDAR，但 LiDAR 对图像深度来说仍然是稀疏监督。直接用稀疏点微调 dense depth 很容易损伤原模型的稠密能力，所以需要让 base teacher 保持一个稠密先验，再用 nuScenes 的 GT 位姿和 LiDAR 点进行领域适配。这也是当前微调设计里 `sparse LiDAR supervision + dense base distillation` 的主要动机。
