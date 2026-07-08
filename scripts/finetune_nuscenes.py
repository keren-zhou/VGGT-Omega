#!/usr/bin/env python3
"""
VGGT-Omega 在 nuScenes 数据集上的微调脚本

损失函数（来自论文附录 A.1，公式 1）：
    L = λcam * L_cam + λdepth * L_depth
    λcam=5.0, λdepth=1.0（论文预训练值，nuScenes 微调沿用）

    L_cam：对 9D pose encoding 的 L1 loss（含 t, q, fov）
    L_depth：log-scale L1（仅在 LiDAR 有效点处计算，微调默认不使用 confidence weighting）
    L_distill：frozen base dense depth distillation，用于保护稠密深度先验

GT 归一化（来自论文附录 A.1）：
    将所有量转到第一帧相机坐标系，再除以所有 3D 点到原点的平均距离，
    归一化仅作用于 GT，不改变模型预测。

数据增强（来自论文附录 A.1）：
    随机矩形遮挡：高/宽从 [32, 128] 均匀采样，概率 0.05，遮挡区域置黑。

训练策略：
    默认只训练 CameraHead + DenseHead，并用 frozen base 约束 dense depth 不坍塌
    优化器：AdamW + CosineAnnealingLR
    梯度裁剪：max_norm=1.0（论文 A.1）

用法：
    python scripts/finetune_nuscenes.py \\
        --checkpoint checkpoints/vggt_omega_1b_512.pt \\
        --dataroot /data/nuscenes \\
        --version v1.0-trainval \\
        --output_dir checkpoints/finetuned_nuscenes \\
        --epochs 3 \\
        --batch_size 1 \\
        --lr 1e-4 \\
        --num_frames 10 \\
        --num_gpus 4
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).parent.parent))

from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

from nuscenes_tools import (
    load_nuscenes,
    get_scene_names,
    load_scene_sequence,
    get_lidar_depth_sequence,
    resize_depth_sequence,
    resize_intrinsics,
    relative_extrinsics_to_first,
    pose_enc_from_gt,
    compute_pose_metrics,
    compute_depth_metrics_batch,
    print_metrics_table,
)


# ============================================================
# nuScenes Dataset
# ============================================================

class NuScenesVGGTDataset(Dataset):
    """
    nuScenes 数据集封装，为 VGGT-Omega 微调提供：
    - 图像序列（N 帧）
    - GT pose encoding（9D）
    - LiDAR 稀疏深度图
    """

    def __init__(
        self,
        nusc,
        scene_names: list[str],
        camera: str = "CAM_FRONT",
        num_frames: int = 10,
        frame_stride: int = 1,
        image_resolution: int = 512,
        preload_lidar: bool = True,
    ):
        self.nusc = nusc
        self.camera = camera
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.image_resolution = image_resolution
        self.preload_lidar = preload_lidar

        # 收集有效场景的序列信息
        self.sequences = []
        print(f"加载 {len(scene_names)} 个场景...")
        for scene_name in scene_names:
            try:
                seq = load_scene_sequence(
                    nusc, scene_name,
                    camera=camera,
                    num_frames=num_frames,
                    frame_stride=frame_stride,
                )
                if seq["num_frames"] >= 2:
                    self.sequences.append(seq)
            except Exception as e:
                print(f"  跳过场景 {scene_name}: {e}")

        print(f"✓ 有效序列数: {len(self.sequences)}")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        seq = self.sequences[idx]
        scene_name = seq["scene_name"]

        # 加载并预处理图像
        images = load_and_preprocess_images(
            seq["image_paths"],
            image_resolution=self.image_resolution,
        )  # (N, 3, H, W)

        # 转换 GT 位姿为 VGGT-Ω 的 9D pose encoding
        image_size_hw = images.shape[-2:]
        resized_intrinsics = resize_intrinsics(
            seq["intrinsics"],
            seq["image_paths"],
            image_size_hw,
        )
        relative_extrinsics = relative_extrinsics_to_first(seq["extrinsics"])
        gt_pose_enc = pose_enc_from_gt(
            relative_extrinsics,
            resized_intrinsics,
            image_size_hw,
        )[0]  # (N, 9)

        # 加载 LiDAR 稀疏深度
        lidar_result = get_lidar_depth_sequence(
            self.nusc, scene_name,
            camera=self.camera,
            num_frames=seq["num_frames"],
            frame_stride=self.frame_stride,
        )

        gt_depths, gt_depth_masks = resize_depth_sequence(
            lidar_result,
            image_size_hw,
            max_frames=seq["num_frames"],
        )

        gt_depth = torch.from_numpy(np.stack(gt_depths, axis=0)).float()       # (N, H, W)
        gt_depth_mask = torch.from_numpy(np.stack(gt_depth_masks, axis=0))     # (N, H, W) bool

        # ── GT 归一化（论文 A.1）──
        # 将平移和深度缩放到单位空间：除以所有 3D 点到第一帧相机原点的平均距离
        scale = _compute_gt_scale(
            relative_extrinsics, resized_intrinsics,
            gt_depth.numpy(), gt_depth_mask.numpy()
        )
        gt_depth_raw = gt_depth.clone()
        gt_depth = gt_depth / scale          # 缩放深度
        gt_pose_enc = _scale_pose_enc(gt_pose_enc, scale)  # 缩放平移部分

        # ── 随机矩形遮挡（论文 A.1，概率 0.05）──
        images = _apply_random_rect_mask(images, prob=0.05, size_range=(32, 128))

        return {
            "images": images,                   # (N, 3, H, W)
            "gt_pose_enc": gt_pose_enc,         # (N, 9) 已归一化
            "gt_depth": gt_depth,               # (N, H, W) 已归一化
            "gt_depth_raw": gt_depth_raw,       # (N, H, W) 米制 LiDAR 深度，用于诊断
            "gt_depth_mask": gt_depth_mask,     # (N, H, W) bool
            "gt_scale": torch.tensor(scale, dtype=torch.float32),
            "eval_extrinsics": torch.from_numpy(seq["extrinsics"]).float(),
            "eval_lidar_depth": torch.from_numpy(np.stack(gt_depths, axis=0)).float(),
            "eval_lidar_mask": torch.from_numpy(np.stack(gt_depth_masks, axis=0)),
            "scene_name": scene_name,
        }

def _compute_gt_scale(
    extrinsics: np.ndarray,   # (N, 3, 4) world-to-cam
    intrinsics: np.ndarray,   # (N, 3, 3)
    gt_depth: np.ndarray,     # (N, H, W)
    gt_depth_mask: np.ndarray, # (N, H, W) bool
    trim_percentile: tuple[float, float] = (5.0, 95.0),
) -> float:
    """
    计算 GT 归一化尺度（论文附录 A.1）。

    将所有帧的 LiDAR 点反投影到各自相机坐标系，
    再通过外参矩阵全部变换到 frame 0 坐标系，
    计算这些点到 frame 0 原点的平均距离。
    """
    N, H, W = gt_depth.shape

    # frame 0 的 world-to-cam0 变换（4x4）
    E0 = np.eye(4)
    E0[:3, :4] = extrinsics[0]

    all_distances = []

    for i in range(N):
        valid = gt_depth_mask[i] & (gt_depth[i] > 0)
        n_valid = valid.sum()
        if n_valid == 0:
            continue

        d = gt_depth[i][valid]              # (M,)
        ys, xs = np.where(valid)            # 像素坐标

        # 反投影到 cam_i 坐标系
        K_i = intrinsics[i]
        fx, fy = K_i[0, 0], K_i[1, 1]
        cx, cy = K_i[0, 2], K_i[1, 2]
        x3d = (xs - cx) / fx * d
        y3d = (ys - cy) / fy * d
        z3d = d
        pts_cami = np.stack([x3d, y3d, z3d, np.ones_like(d)], axis=1)  # (M, 4)

        # cam_i → world → cam_0
        E_i = np.eye(4)
        E_i[:3, :4] = extrinsics[i]
        T_i_to_0 = E0 @ np.linalg.inv(E_i)  # (4, 4)

        pts_cam0 = (T_i_to_0[:3, :] @ pts_cami.T).T  # (M, 3)
        distances = np.linalg.norm(pts_cam0, axis=1)   # (M,)
        all_distances.append(distances)

    if len(all_distances) == 0:
        return 1.0

    distances = np.concatenate(all_distances, axis=0)
    distances = distances[np.isfinite(distances) & (distances > 0)]
    if distances.size == 0:
        return 1.0

    lo, hi = np.percentile(distances, trim_percentile)
    trimmed = distances[(distances >= lo) & (distances <= hi)]
    if trimmed.size > 0:
        distances = trimmed

    return max(float(np.mean(distances)), 1e-3)


def _scale_pose_enc(pose_enc: torch.Tensor, scale: float) -> torch.Tensor:
    """
    将 9D pose encoding 中的平移部分除以 scale（论文 A.1 的 GT 归一化）。
    pose_enc 格式：[tx, ty, tz, qw, qx, qy, qz, fov_h, fov_w]
    """
    scaled = pose_enc.clone()
    scaled[..., :3] = scaled[..., :3] / scale  # 只缩放平移，旋转和 FoV 不变
    return scaled


def _apply_random_rect_mask(
    images: torch.Tensor,  # (N, 3, H, W)
    prob: float = 0.05,
    size_range: tuple = (32, 128),
) -> torch.Tensor:
    """
    随机矩形遮挡数据增强（论文附录 A.1）。
    每帧独立以 prob 的概率应用，遮挡区域置黑（0）。
    """
    N, C, H, W = images.shape
    images = images.clone()
    for i in range(N):
        if torch.rand(1).item() < prob:
            mh = torch.randint(size_range[0], size_range[1] + 1, (1,)).item()
            mw = torch.randint(size_range[0], size_range[1] + 1, (1,)).item()
            y0 = torch.randint(0, max(H - mh, 1), (1,)).item()
            x0 = torch.randint(0, max(W - mw, 1), (1,)).item()
            images[i, :, y0:y0 + mh, x0:x0 + mw] = 0.0
    return images


# ============================================================
# 损失函数
# ============================================================

def pose_loss(
    pred_pose_enc: torch.Tensor,   # (B, N, 9) 预测的 9D pose encoding
    gt_pose_enc: torch.Tensor,     # (B, N, 9) GT 的 9D pose encoding
) -> dict[str, torch.Tensor]:
    """
    计算相机位姿损失。

    9D pose encoding 格式：[tx, ty, tz, qw, qx, qy, qz, fov_h, fov_w]

    损失策略（参考 VGGT-Ω 论文）：
    - Translation (0:3)：L1 Loss
    - Quaternion (3:7)：需要归一化后再算 L1（quaternion 有双重覆盖，取最短路径）
    - FoV (7:9)：L1 Loss

    注意：以第一帧为参考（第一帧的 loss 设为 0）
    """
    # 分解各部分
    pred_t = pred_pose_enc[..., :3]      # 平移
    pred_q = pred_pose_enc[..., 3:7]     # 四元数
    pred_fov = pred_pose_enc[..., 7:]    # FoV

    gt_t = gt_pose_enc[..., :3]
    gt_q = gt_pose_enc[..., 3:7]
    gt_fov = gt_pose_enc[..., 7:]

    # 四元数归一化
    pred_q = F.normalize(pred_q, dim=-1)
    gt_q = F.normalize(gt_q, dim=-1)

    # 四元数的双重覆盖问题：q 和 -q 表示同一旋转
    # 取使 loss 更小的符号
    dot = (pred_q * gt_q).sum(dim=-1, keepdim=True)  # (..., 1)
    gt_q = torch.where(dot < 0, -gt_q, gt_q)

    # 计算各部分的 L1 Loss（从第 1 帧开始，第 0 帧是参考帧）
    t_loss = F.l1_loss(pred_t[:, 1:], gt_t[:, 1:])
    q_loss = F.l1_loss(pred_q[:, 1:], gt_q[:, 1:])
    fov_loss = F.l1_loss(pred_fov, gt_fov)  # 所有帧都有 FoV

    total = t_loss + q_loss + fov_loss

    return {
        "pose_loss": total,
        "t_loss": t_loss,
        "q_loss": q_loss,
        "fov_loss": fov_loss,
    }


def depth_loss(
    pred_depth: torch.Tensor,      # (B, N, H, W, 1) 预测深度
    gt_depth: torch.Tensor,        # (B, N, H, W) GT 稀疏深度
    gt_depth_mask: torch.Tensor,   # (B, N, H, W) bool 有效掩码
    pred_conf: torch.Tensor = None, # (B, N, H, W) 置信度（可选）
    min_depth: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """
    计算深度估计损失（Log-scale L1 with LiDAR sparse supervision）。

    设计思路（参考 DUSt3R/VGGT 家族的 Confidence-weighted Loss）：
    - 在 log 空间计算 L1 误差（scale-invariant，对远距离友好）
    - 仅在 LiDAR 有效点处计算（稀疏监督）
    - 可选：用预测置信度加权（学习忽略难以预测的区域）
    """
    # pred_depth 形状: (B, N, H, W, 1) -> (B, N, H, W)
    pred = pred_depth[..., 0]

    # 有效点掩码只由 GT LiDAR 点决定；不能因为预测过小就跳过监督。
    valid = (
        gt_depth_mask.bool()
        & torch.isfinite(gt_depth)
        & torch.isfinite(pred)
        & (gt_depth > min_depth)
    )

    if not valid.any():
        dummy = pred.sum() * 0.0
        return {"depth_loss": dummy, "depth_log_l1": dummy}

    pred_valid = pred[valid].clamp_min(min_depth)
    gt_valid = gt_depth[valid]

    # Log-scale L1 Loss（等价于 scale-invariant depth error）
    log_pred = torch.log(pred_valid + 1e-6)
    log_gt = torch.log(gt_valid + 1e-6)
    log_l1 = torch.abs(log_pred - log_gt)

    # 置信度加权（如果提供）
    if pred_conf is not None:
        conf_valid = pred_conf[valid]
        # Confidence-weighted Loss can be unstable during small-domain fine-tuning.
        # Keep confidence positive and bounded; the default fine-tuning path disables it.
        conf_valid = conf_valid.clamp(min=1e-4, max=10.0)
        weighted_l1 = conf_valid * log_l1 - torch.log(conf_valid)
        d_loss = weighted_l1.mean()
    else:
        d_loss = log_l1.mean()

    return {
        "depth_loss": d_loss,
        "depth_log_l1": log_l1.mean().detach(),
    }


def depth_distillation_loss(
    pred_depth: torch.Tensor,       # (B, N, H, W, 1)
    teacher_depth: torch.Tensor,    # (B, N, H, W, 1)
    min_depth: float = 1e-4,
) -> dict[str, torch.Tensor]:
    """Dense base-model distillation to preserve relative depth structure."""
    pred = pred_depth[..., 0].float().clamp_min(min_depth)
    teacher = teacher_depth[..., 0].float().detach().clamp_min(min_depth)

    if pred.shape[-2:] != teacher.shape[-2:]:
        B, N, H, W = pred.shape
        teacher = F.interpolate(
            teacher.reshape(B * N, 1, teacher.shape[-2], teacher.shape[-1]),
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        ).reshape(B, N, H, W)

    valid = torch.isfinite(pred) & torch.isfinite(teacher)
    if not valid.any():
        dummy = pred.sum() * 0.0
        return {
            "distill_loss": dummy,
            "distill_log_l1": dummy,
            "distill_grad_l1": dummy,
        }

    log_pred = torch.log(pred)
    log_teacher = torch.log(teacher)
    log_l1 = torch.abs(log_pred[valid] - log_teacher[valid]).mean()

    grad_x = torch.abs((log_pred[..., :, 1:] - log_pred[..., :, :-1]) -
                       (log_teacher[..., :, 1:] - log_teacher[..., :, :-1])).mean()
    grad_y = torch.abs((log_pred[..., 1:, :] - log_pred[..., :-1, :]) -
                       (log_teacher[..., 1:, :] - log_teacher[..., :-1, :])).mean()
    grad_l1 = 0.5 * (grad_x + grad_y)
    total = log_l1 + 0.5 * grad_l1

    return {
        "distill_loss": total,
        "distill_log_l1": log_l1.detach(),
        "distill_grad_l1": grad_l1.detach(),
    }


def compute_total_loss(
    predictions: dict,
    gt_pose_enc: torch.Tensor,     # (B, N, 9)
    gt_depth: torch.Tensor,        # (B, N, H, W)
    gt_depth_mask: torch.Tensor,   # (B, N, H, W) bool
    teacher_predictions: dict = None,
    pose_weight: float = 5.0,      # λcam=5.0（论文附录 A.1）
    depth_weight: float = 0.05,    # 稀疏 LiDAR 监督权重，nuScenes 上需小于论文稠密监督权重
    distill_weight: float = 1.0,   # frozen base dense depth distillation
    use_conf_weight: bool = True,
) -> dict[str, torch.Tensor]:
    """计算总损失：pose + sparse LiDAR depth + dense base distillation。"""
    losses = {}

    # Camera Pose Loss
    pred_pose = predictions["pose_enc"]  # (B, N, 9)
    p_losses = pose_loss(pred_pose, gt_pose_enc)
    losses.update(p_losses)

    # Depth Loss
    pred_depth = predictions["depth"]        # (B, N, H, W, 1)
    pred_conf = predictions.get("depth_conf")  # (B, N, H, W)

    # resize pred_depth 到 gt_depth 的尺寸（如果不一致）
    B, N, H, W = gt_depth.shape
    pred_H, pred_W = pred_depth.shape[2], pred_depth.shape[3]
    if pred_H != H or pred_W != W:
        pred_depth_r = F.interpolate(
            pred_depth.view(B * N, 1, pred_H, pred_W),
            size=(H, W), mode="bilinear", align_corners=False,
        ).view(B, N, H, W, 1)
        if pred_conf is not None:
            pred_conf_r = F.interpolate(
                pred_conf.view(B * N, 1, pred_H, pred_W),
                size=(H, W), mode="bilinear", align_corners=False,
            ).view(B, N, H, W)
        else:
            pred_conf_r = None
    else:
        pred_depth_r = pred_depth
        pred_conf_r = pred_conf

    conf_for_loss = pred_conf_r if use_conf_weight else None
    d_losses = depth_loss(pred_depth_r, gt_depth, gt_depth_mask, conf_for_loss)
    losses.update(d_losses)

    if teacher_predictions is not None:
        teacher_depth = teacher_predictions["depth"]
        if teacher_depth.shape[2:4] != pred_depth.shape[2:4]:
            Bp, Np, Hp, Wp = pred_depth.shape[:4]
            teacher_depth = F.interpolate(
                teacher_depth.reshape(Bp * Np, 1, teacher_depth.shape[2], teacher_depth.shape[3]),
                size=(Hp, Wp),
                mode="bilinear",
                align_corners=False,
            ).reshape(Bp, Np, Hp, Wp, 1)
        distill_losses = depth_distillation_loss(pred_depth, teacher_depth)
    else:
        dummy = pred_depth.sum() * 0.0
        distill_losses = {
            "distill_loss": dummy,
            "distill_log_l1": dummy,
            "distill_grad_l1": dummy,
        }
    losses.update(distill_losses)

    # 总损失
    total = (
        pose_weight * losses["pose_loss"]
        + depth_weight * losses["depth_loss"]
        + distill_weight * losses["distill_loss"]
    )
    losses["total_loss"] = total

    return losses


# ============================================================
# 参数冻结控制
# ============================================================

def set_trainable_scope(model: VGGTOmega, scope: str):
    """Set which part of the model is trainable for fine-tuning."""
    if scope not in {"camera_head", "heads", "aggregator_heads", "all"}:
        raise ValueError(f"Unsupported train scope: {scope}")

    for param in model.parameters():
        param.requires_grad_(False)

    if scope == "camera_head":
        modules = [model.camera_head]
        for module in modules:
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad_(True)
    elif scope == "heads":
        modules = [model.camera_head, model.dense_head, model.text_alignment_head]
        for module in modules:
            if module is None:
                continue
            for param in module.parameters():
                param.requires_grad_(True)
    elif scope == "aggregator_heads":
        for name, param in model.named_parameters():
            if "patch_embed" not in name:
                param.requires_grad_(True)
    else:
        for param in model.parameters():
            param.requires_grad_(True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen = total - trainable
    print(f"训练范围: {scope}")
    print(f"可训练参数: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
    print(f"冻结参数: {frozen:,} / {total:,} ({100*frozen/total:.1f}%)")


def unfreeze_backbone(model: VGGTOmega, lr_scale: float = 0.1):
    """解冻所有参数（含 DINOv3 backbone），返回分层学习率参数组。"""
    for param in model.parameters():
        param.requires_grad_(True)

    backbone_params = [p for n, p in model.named_parameters() if "patch_embed" in n]
    other_params = [p for n, p in model.named_parameters() if "patch_embed" not in n]

    return backbone_params, other_params


# ============================================================
# 训练循环
# ============================================================

def train_epoch(
    model: VGGTOmega,
    teacher_model: VGGTOmega,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    epoch: int,
    args: argparse.Namespace,
    scaler: torch.cuda.amp.GradScaler = None,
    writer=None,
    global_step: int = 0,
) -> tuple[dict[str, float], int]:
    """单个 epoch 的训练。"""
    model.train()
    teacher_model.eval()
    total_losses = {}
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        images = batch["images"].to(device)           # (B, N, 3, H, W)
        gt_pose_enc = batch["gt_pose_enc"].to(device) # (B, N, 9)
        gt_depth = batch["gt_depth"].to(device)       # (B, N, H, W)
        gt_depth_mask = batch["gt_depth_mask"].to(device)  # (B, N, H, W)

        optimizer.zero_grad()

        # 前向传播（混合精度）
        if scaler is not None:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                predictions = model(images)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                teacher_predictions = teacher_model(images)
        else:
            predictions = model(images)
            with torch.no_grad():
                teacher_predictions = teacher_model(images)

        # 计算损失（在 float32 精度下）
        losses = compute_total_loss(
            predictions,
            gt_pose_enc,
            gt_depth,
            gt_depth_mask,
            teacher_predictions=teacher_predictions,
            pose_weight=args.pose_weight,
            depth_weight=args.depth_weight,
            distill_weight=args.distill_weight,
            use_conf_weight=args.use_conf_weight,
        )

        total = losses["total_loss"]

        # 反向传播
        if scaler is not None:
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # 累计损失
        for k, v in losses.items():
            val = v.item() if isinstance(v, torch.Tensor) else v
            total_losses[k] = total_losses.get(k, 0.0) + val
        num_batches += 1
        global_step += 1

        # 逐步写入 TensorBoard
        if writer is not None:
            lr = optimizer.param_groups[0]["lr"]
            writer.add_scalar("step/total_loss", total.item(), global_step)
            writer.add_scalar("step/pose_loss",  losses["pose_loss"].item(), global_step)
            writer.add_scalar("step/depth_loss", losses["depth_loss"].item(), global_step)
            writer.add_scalar("step/distill_loss", losses["distill_loss"].item(), global_step)
            writer.add_scalar("step/lr", lr, global_step)

        # 打印进度
        if batch_idx % 10 == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"  Epoch {epoch:3d} | Batch {batch_idx:4d}/{len(dataloader)} | "
                f"Loss: {total.item():.4f} | "
                f"Pose: {losses['pose_loss'].item():.4f} | "
                f"Depth: {losses['depth_loss'].item():.4f} | "
                f"Distill: {losses['distill_loss'].item():.4f} | "
                f"LR: {lr:.2e}"
            )

    return {k: v / max(num_batches, 1) for k, v in total_losses.items()}, global_step


@torch.inference_mode()
def validate(
    model: VGGTOmega,
    dataloader: DataLoader,
    device: str,
    args: argparse.Namespace,
) -> dict[str, float]:
    """在验证集上计算评估指标。"""
    model.eval()
    all_pose_metrics = []
    all_depth_metrics = []

    for batch in dataloader:
        images = batch["images"].to(device)
        gt_depth = batch["eval_lidar_depth"].numpy()
        gt_depth_mask = batch["eval_lidar_mask"].numpy()
        gt_extrinsics = batch["eval_extrinsics"].numpy()

        predictions = model(images)
        image_size_hw = predictions["images"].shape[-2:]

        B = images.shape[0]
        for b in range(B):
            # 位姿评估
            extrinsics, _ = encoding_to_camera(
                predictions["pose_enc"][b:b+1],
                image_size_hw,
            )
            pred_ext = extrinsics[0].cpu().numpy()  # (N, 3, 4)
            gt_ext = gt_extrinsics[b]  # (N, 3, 4), original nuScenes camera-from-world

            pm = compute_pose_metrics(pred_ext, gt_ext, scale_align=True)
            all_pose_metrics.append(pm)

            # 深度评估
            pred_depth = predictions["depth"][b].cpu().numpy()  # (N, H, W, 1)
            pred_depth_list = [pred_depth[i, :, :, 0] for i in range(pred_depth.shape[0])]
            gt_depth_list = [gt_depth[b, i] for i in range(gt_depth.shape[1])]
            gt_mask_list = [gt_depth_mask[b, i] for i in range(gt_depth_mask.shape[1])]

            dm = compute_depth_metrics_batch(pred_depth_list, gt_depth_list, gt_mask_list)
            all_depth_metrics.append(dm)

    # 汇总
    def avg_dict(dicts):
        if not dicts:
            return {}
        keys = dicts[0].keys()
        return {k: float(np.mean([d[k] for d in dicts if not np.isnan(d[k])])) for k in keys}

    metrics = {**avg_dict(all_pose_metrics), **avg_dict(all_depth_metrics)}
    return metrics


def save_training_curves(history: dict, output_dir: str) -> None:
    """Save train/validation curves as a PNG for quick experiment review."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[提示] matplotlib 未安装，跳过训练曲线图保存。运行 pip install matplotlib 开启。")
        return

    train_history = history.get("train", [])
    val_history = history.get("val", [])
    if not train_history:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("VGGT-Omega nuScenes Fine-tuning Curves", fontsize=14)

    train_epochs = [item["epoch"] for item in train_history]
    ax = axes[0, 0]
    for key, label in (
        ("total_loss", "Total"),
        ("pose_loss", "Pose"),
        ("depth_loss", "Depth"),
    ):
        values = [item.get(key) for item in train_history]
        if any(v is not None for v in values):
            ax.plot(train_epochs, values, marker="o", label=label)
    ax.set_title("Train Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()

    val_epochs = [item["epoch"] for item in val_history]
    ax = axes[0, 1]
    for key, label in (
        ("AbsRel", "AbsRel"),
        ("RMSE", "RMSE"),
        ("RMSE_log", "RMSE log"),
    ):
        values = [item.get(key) for item in val_history]
        if val_history and any(v is not None for v in values):
            ax.plot(val_epochs, values, marker="o", label=label)
    ax.set_title("Validation Depth Error")
    ax.set_xlabel("Epoch")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 0]
    for key, label in (
        ("Rot_Error_Mean", "Rot mean"),
        ("Rot_Error_Median", "Rot median"),
    ):
        values = [item.get(key) for item in val_history]
        if val_history and any(v is not None for v in values):
            ax.plot(val_epochs, values, marker="o", label=label)
    ax.set_title("Validation Rotation Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Degrees")
    ax.grid(True, alpha=0.25)
    ax.legend()

    ax = axes[1, 1]
    for key, label in (
        ("Trans_Error_Mean", "Trans mean"),
        ("Trans_Error_Median", "Trans median"),
    ):
        values = [item.get(key) for item in val_history]
        if val_history and any(v is not None for v in values):
            ax.plot(val_epochs, values, marker="o", label=label)
    ax.set_title("Validation Translation Error")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Meters")
    ax.grid(True, alpha=0.25)
    ax.legend()

    for ax in axes.flat:
        if not ax.has_data():
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()

    curve_path = os.path.join(output_dir, "training_curves.png")
    plt.tight_layout()
    plt.savefig(curve_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ 训练曲线图: {curve_path}")


# ============================================================
# 主函数
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="VGGT-Omega nuScenes 微调")

    # 模型
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--image_resolution", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_gpus", type=int, default=1,
                        help="使用的 GPU 数量（多卡用 DDP）")

    # 数据
    parser.add_argument("--dataroot", type=str, required=True)
    parser.add_argument("--version", type=str, default="v1.0-trainval")
    parser.add_argument("--camera", type=str, default="CAM_FRONT")
    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--frame_stride", type=int, default=1)
    parser.add_argument("--val_ratio", type=float, default=0.2,
                        help="验证集比例")

    # 训练
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="可训练参数的主学习率")
    parser.add_argument("--backbone_lr", type=float, default=1e-5,
                        help="解冻 backbone 后的学习率")
    parser.add_argument("--train_scope", type=str, default="heads",
                        choices=["camera_head", "heads", "aggregator_heads", "all"],
                        help="首轮训练范围：camera_head=只训相机头；heads=相机/深度头；aggregator_heads=冻结 patch_embed；all=全模型")
    parser.add_argument("--unfreeze_epoch", type=int, default=-1,
                        help="在第几个 epoch 解冻 backbone（-1 表示始终冻结，推荐先冻结微调）")
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--use_amp", action="store_true", default=True,
                        help="使用混合精度训练（AMP）")
    parser.add_argument("--no_amp", action="store_false", dest="use_amp",
                        help="关闭混合精度训练，便于排查数值问题")
    parser.add_argument("--num_workers", type=int, default=4)

    # 损失权重（来自论文附录 A.1）
    parser.add_argument("--pose_weight", type=float, default=5.0,
                        help="λcam，论文值为 5.0")
    parser.add_argument("--depth_weight", type=float, default=0.05,
                        help="稀疏 LiDAR depth loss 权重；nuScenes 稀疏监督默认使用小权重")
    parser.add_argument("--distill_weight", type=float, default=1.0,
                        help="frozen base dense depth distillation 权重，用于防止稠密深度坍塌")
    parser.add_argument("--use_conf_weight", action="store_true", default=False,
                        help="使用置信度加权深度 loss（微调默认关闭，论文建议小数据/新域先移除）")

    # 输出
    parser.add_argument("--output_dir", type=str, default="checkpoints/finetuned_nuscenes")
    parser.add_argument("--eval_every", type=int, default=1,
                        help="每隔多少个 epoch 做一次评估")
    parser.add_argument("--save_every", type=int, default=1,
                        help="每隔多少个 epoch 保存一次 checkpoint")

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 保存训练配置
    with open(os.path.join(args.output_dir, "train_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，切换到 CPU")
        device = "cpu"

    print(f"============================================")
    print(f"VGGT-Omega nuScenes 微调")
    print(f"============================================")
    print(f"GPU: {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}")
    print(f"GPU 数量: {args.num_gpus}")
    print(f"数据集: {args.dataroot} ({args.version})")
    print(f"Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print(f"训练范围: {args.train_scope}")
    if args.unfreeze_epoch > 0:
        print(f"冻结策略: epoch {args.unfreeze_epoch} 前冻结 DINOv3 backbone，epoch {args.unfreeze_epoch} 开始解冻")
    else:
        print("冻结策略: 不额外解冻 backbone")
    print(f"损失权重: pose={args.pose_weight}, depth={args.depth_weight}, distill={args.distill_weight}")
    print(f"============================================")

    # ── 加载模型 ──
    print("\n>> 加载预训练权重...")
    model = VGGTOmega().to(device)
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "model" in state_dict:
        state_dict = state_dict["model"]
    elif "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    model.load_state_dict(state_dict)
    print(f"✓ 权重加载完成")

    print(">> 加载 frozen base teacher（用于 dense depth distillation）...")
    teacher_model = VGGTOmega().to(device).eval()
    teacher_model.load_state_dict(state_dict)
    for param in teacher_model.parameters():
        param.requires_grad_(False)
    print("✓ teacher 加载完成并冻结")

    # 多卡 DataParallel（简单实现，如需 DDP 可进一步改造）
    if args.num_gpus > 1 and device == "cuda":
        gpus = list(range(args.num_gpus))
        model = nn.DataParallel(model, device_ids=gpus)
        teacher_model = nn.DataParallel(teacher_model, device_ids=gpus)
        print(f"✓ 使用 {args.num_gpus} 张 GPU: {gpus}")

    # 阶段1：设置首轮训练范围
    base_model = model.module if hasattr(model, "module") else model
    set_trainable_scope(base_model, args.train_scope)

    # ── 准备数据集 ──
    print("\n>> 准备数据集...")
    nusc = load_nuscenes(args.dataroot, args.version)
    all_scenes = get_scene_names(nusc)


    # 划分 train/val：优先使用 nuScenes 官方划分
    all_scenes_set = set(all_scenes)
    if args.version in ("v1.0-trainval", "v1.0-test"):
        from nuscenes.utils.splits import create_splits_scenes
        official_splits = create_splits_scenes()
        # 取官方 split 中与本地数据集存在的场景（防止数据不完整时报错）
        train_scenes = [s for s in official_splits["train"] if s in all_scenes_set]
        val_scenes   = [s for s in official_splits["val"]   if s in all_scenes_set]
        print(f"使用官方划分: 训练场景 {len(train_scenes)}, 验证场景 {len(val_scenes)}")
    else:
        # mini 版本没有官方 train/val split，使用随机划分
        np.random.seed(42)
        np.random.shuffle(all_scenes)
        val_n = max(1, int(len(all_scenes) * args.val_ratio))
        val_scenes   = all_scenes[:val_n]
        train_scenes = all_scenes[val_n:]
        print(f"使用随机划分 (mini): 训练场景 {len(train_scenes)}, 验证场景 {len(val_scenes)}")


    train_dataset = NuScenesVGGTDataset(
        nusc, train_scenes,
        camera=args.camera,
        num_frames=args.num_frames,
        frame_stride=args.frame_stride,
        image_resolution=args.image_resolution,
    )
    val_dataset = NuScenesVGGTDataset(
        nusc, val_scenes,
        camera=args.camera,
        num_frames=args.num_frames,
        frame_stride=args.frame_stride,
        image_resolution=args.image_resolution,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    # ── 优化器（只训练非冻结参数）──
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    # Warmup：线性从 0 → args.lr，防止 epoch 1 梯度过大导致剧烈波动
    warmup_steps = args.warmup_epochs
    def get_warmup_lr(epoch: int) -> float:
        if warmup_steps > 0 and epoch <= warmup_steps:
            return args.lr * epoch / warmup_steps
        return None  # None 表示交给 scheduler 控制

    # 混合精度 scaler
    scaler = torch.cuda.amp.GradScaler() if (args.use_amp and device == "cuda") else None

    # ── TensorBoard ──
    writer = None
    if TENSORBOARD_AVAILABLE:
        tb_log_dir = os.path.join(args.output_dir, "runs")
        writer = SummaryWriter(log_dir=tb_log_dir)
        print(f"✓ TensorBoard 日志目录: {tb_log_dir}")
        print(f"  查看方式: tensorboard --logdir {tb_log_dir} --port 6006")
        print(f"  SSH 转发: ssh -L 6006:localhost:6006 用户名@服务器IP")
    else:
        print("[提示] tensorboard 未安装，跳过可视化。运行 pip install tensorboard 开启。")

    # ── 训练记录 ──
    best_abs_rel = float("inf")
    history = {"train": [], "val": []}
    global_step = 0

    print("\n>> 开始训练...")
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        # 在 unfreeze_epoch 解冻 backbone
        if args.unfreeze_epoch > 0 and epoch == args.unfreeze_epoch:
            print(f"\n>> Epoch {epoch}: 解冻 backbone，使用学习率 {args.backbone_lr}")
            backbone_params, other_params = unfreeze_backbone(base_model)
            optimizer = AdamW(
                [
                    {"params": other_params, "lr": args.lr},
                    {"params": backbone_params, "lr": args.backbone_lr},
                ],
                weight_decay=args.weight_decay,
            )
            remaining = args.epochs - epoch + 1
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining, eta_min=1e-7)

        print(f"\n{'─'*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'─'*60}")

        # Warmup：手动调整学习率
        warmup_lr = get_warmup_lr(epoch)
        if warmup_lr is not None:
            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr
            print(f"  [Warmup] epoch {epoch}/{warmup_steps}, LR = {warmup_lr:.2e}")

        # 训练
        train_losses, global_step = train_epoch(
            model, teacher_model, train_loader, optimizer, device, epoch, args, scaler,
            writer=writer, global_step=global_step,
        )
        scheduler.step()

        epoch_time = time.time() - epoch_start
        print(f"\n  训练完成: 耗时 {epoch_time:.1f}s")
        print(f"  平均损失: total={train_losses['total_loss']:.4f}, "
              f"pose={train_losses.get('pose_loss', 0):.4f}, "
              f"depth={train_losses.get('depth_loss', 0):.4f}, "
              f"distill={train_losses.get('distill_loss', 0):.4f}")

        history["train"].append({"epoch": epoch, **train_losses})

        # 写 epoch 级别指标到 TensorBoard
        if writer is not None:
            writer.add_scalar("epoch/train_total_loss", train_losses["total_loss"], epoch)
            writer.add_scalar("epoch/train_pose_loss",  train_losses.get("pose_loss", 0), epoch)
            writer.add_scalar("epoch/train_depth_loss", train_losses.get("depth_loss", 0), epoch)
            writer.add_scalar("epoch/train_distill_loss", train_losses.get("distill_loss", 0), epoch)
            writer.add_scalar("epoch/lr", optimizer.param_groups[0]["lr"], epoch)

        # 验证
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            print(f"\n  >> 验证中...")
            val_metrics = validate(model, val_loader, device, args)
            print_metrics_table(val_metrics, title=f"Epoch {epoch} 验证结果")
            history["val"].append({"epoch": epoch, **val_metrics})

            # 写验证指标到 TensorBoard
            if writer is not None:
                for metric_name, metric_val in val_metrics.items():
                    writer.add_scalar(f"val/{metric_name}", metric_val, epoch)

            # 保存最佳模型（以 AbsRel 为准）
            abs_rel = val_metrics.get("AbsRel", float("inf"))
            if abs_rel < best_abs_rel:
                best_abs_rel = abs_rel
                best_path = os.path.join(args.output_dir, "best.pt")
                state = base_model.state_dict()
                torch.save(state, best_path)
                print(f"  ✓ 保存最佳模型: AbsRel={abs_rel:.4f} -> {best_path}")

        # 定期保存 checkpoint
        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, f"epoch_{epoch:03d}.pt")
            torch.save(base_model.state_dict(), ckpt_path)
            print(f"  ✓ 保存 checkpoint: {ckpt_path}")

    # 关闭 TensorBoard writer
    if writer is not None:
        writer.close()

    # 保存训练历史
    history_path = os.path.join(args.output_dir, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2, default=float)
    save_training_curves(history, args.output_dir)

    print(f"\n{'='*60}")
    print(f"✓ 微调完成！")
    print(f"  最佳 AbsRel: {best_abs_rel:.4f}")
    print(f"  最佳模型: {args.output_dir}/best.pt")
    print(f"  训练历史: {history_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
