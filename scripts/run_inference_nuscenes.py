#!/usr/bin/env python3
"""
VGGT-Omega 在 nuScenes 数据集上的推理评估脚本

功能：
1. 加载 nuScenes 场景的图像序列
2. 使用 VGGT-Omega 预训练权重进行推理
3. 与 GT 相机位姿比较，计算定量指标
4. 用 LiDAR 点云评估深度指标
5. 生成可视化（深度图、3D 点云 GLB、相机轨迹图）

用法：
    python scripts/run_inference_nuscenes.py \\
        --checkpoint checkpoints/vggt_omega_1b_512.pt \\
        --dataroot /data/nuscenes \\
        --version v1.0-trainval \\
        --split val \\
        --camera CAM_FRONT \\
        --num_frames 10 \\
        --output_dir outputs/baseline \\
        --device cuda
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# 添加项目根目录到 path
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
    compute_pose_metrics,
    compute_depth_metrics_batch,
    print_metrics_table,
)
from nuscenes_tools.metrics import align_predictions_to_gt, rotation_angle_error


def parse_args():
    parser = argparse.ArgumentParser(description="VGGT-Omega nuScenes 推理评估")

    # 模型相关
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型权重路径 (vggt_omega_1b_512.pt)")
    parser.add_argument("--image_resolution", type=int, default=512,
                        help="输入图像分辨率 (512 或 256)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="运行设备 (cuda / cpu)")

    # 数据相关
    parser.add_argument("--dataroot", type=str, required=True,
                        help="nuScenes 数据集根目录")
    parser.add_argument("--version", type=str, default="v1.0-trainval",
                        choices=["v1.0-mini", "v1.0-trainval", "v1.0-test"],
                        help="nuScenes 版本")
    parser.add_argument("--scene", type=str, default=None,
                        help="场景名称 (如 scene-0061)，默认评估所有场景")
    parser.add_argument("--split", type=str, default="val",
                        choices=["all", "train", "val"],
                        help="v1.0-trainval 使用的官方划分；指定 --scene 时忽略")
    parser.add_argument("--camera", type=str, default="CAM_FRONT",
                        choices=["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                                 "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"],
                        help="使用的相机通道")
    parser.add_argument("--num_frames", type=int, default=10,
                        help="每个场景评估的帧数")
    parser.add_argument("--frame_stride", type=int, default=1,
                        help="帧间隔（1=连续帧，2=隔帧）")
    parser.add_argument("--max_scenes", type=int, default=None,
                        help="最多评估的场景数（None=全部）")

    # 输出相关
    parser.add_argument("--output_dir", type=str, default="outputs/baseline",
                        help="输出目录")
    parser.add_argument("--save_glb", action="store_true",
                        help="保存 3D 点云 GLB 文件（需要 trimesh）")
    parser.add_argument("--save_depth_vis", action="store_true", default=True,
                        help="保存深度图可视化")
    parser.add_argument("--no_save_depth_vis", action="store_true",
                        help="不保存深度图可视化")
    parser.add_argument("--save_trajectory", action="store_true", default=True,
                        help="保存相机轨迹图")
    parser.add_argument("--no_save_trajectory", action="store_true",
                        help="不保存相机轨迹图")

    # 深度相关
    parser.add_argument("--min_depth", type=float, default=0.5,
                        help="最小深度评估范围（米）")
    parser.add_argument("--max_depth", type=float, default=80.0,
                        help="最大深度评估范围（米）")
    parser.add_argument("--eval_depth", action="store_true", default=True,
                        help="是否评估深度指标（需要 LiDAR 数据）")
    parser.add_argument("--diagnostic_vis", action="store_true",
                        help="额外输出 raw/aligned 深度图和未尺度对齐深度指标，用于诊断尺度问题")
    parser.add_argument("--align_depth_vis", action="store_true",
                        help="兼容旧参数；等价于 --diagnostic_vis")

    return parser.parse_args()


def load_model(checkpoint_path: str, device: str) -> VGGTOmega:
    """加载 VGGT-Omega 模型。"""
    print(f">> 加载模型权重: {checkpoint_path}")
    model = VGGTOmega().to(device).eval()

    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # 兼容不同的保存格式
    if "model" in state_dict:
        state_dict = state_dict["model"]
    elif "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    model.load_state_dict(state_dict)
    print(f"✓ 模型加载完成，参数量: {sum(p.numel() for p in model.parameters()):,}")
    return model


@torch.inference_mode()
def run_inference(
    model: VGGTOmega,
    image_paths: list[str],
    image_resolution: int,
    device: str,
) -> dict:
    """对图像序列运行 VGGT-Omega 推理。"""
    # 加载并预处理图像
    images = load_and_preprocess_images(image_paths, image_resolution=image_resolution)
    images = images.to(device)

    # 前向推理
    t0 = time.time()
    predictions = model(images)
    torch.cuda.synchronize() if device == "cuda" else None
    t1 = time.time()

    print(f"   推理耗时: {t1 - t0:.2f}s，帧数: {len(image_paths)}")

    # 解码位姿
    image_size_hw = predictions["images"].shape[-2:]
    extrinsics, intrinsics = encoding_to_camera(
        predictions["pose_enc"],
        image_size_hw,
    )

    # 转为 numpy
    result = {
        "pose_enc": predictions["pose_enc"].cpu().numpy(),         # (1, N, 9)
        "extrinsics": extrinsics[0].cpu().numpy(),                  # (N, 3, 4)
        "intrinsics": intrinsics[0].cpu().numpy(),                  # (N, 3, 3)
        "depth": predictions["depth"][0].cpu().numpy(),             # (N, H, W, 1)
        "depth_conf": predictions["depth_conf"][0].cpu().numpy(),   # (N, H, W)
        "images": predictions["images"][0].cpu().numpy(),           # (N, 3, H, W)
        "image_size_hw": image_size_hw,
        "inference_time": t1 - t0,
    }

    return result


def unproject_depth_to_world(
    depth: np.ndarray,       # (H, W, 1)
    intrinsics: np.ndarray,  # (3, 3)
    extrinsics: np.ndarray,  # (3, 4) camera-from-world
) -> np.ndarray:
    """将单帧深度图反投影为世界坐标系 3D 点。"""
    H, W = depth.shape[:2]
    d = depth[..., 0]  # (H, W)

    # 生成像素网格
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    # 相机坐标系 3D 点
    X_cam = (u - cx) / fx * d
    Y_cam = (v - cy) / fy * d
    Z_cam = d

    pts_cam = np.stack([X_cam, Y_cam, Z_cam], axis=-1).reshape(-1, 3)  # (H*W, 3)

    # 转到世界坐标系：world = inv(E) @ cam_pts
    R = extrinsics[:3, :3]
    t = extrinsics[:3, 3]
    pts_world = (pts_cam - t) @ R  # 等价于 R^T (pts_cam - t)

    return pts_world.reshape(H, W, 3)


def save_depth_visualization(
    depth: np.ndarray,       # (N, H, W, 1) 或 (H, W, 1)
    conf: np.ndarray,        # 同形状
    images: np.ndarray,      # (N, 3, H, W)
    output_dir: str,
    scene_name: str,
    depth_label: str = "Predicted Depth",
    filename_tag: str = "depth",
    depth_vis_min: float = 0.5,
    depth_vis_max: float = 80.0,
    fixed_depth_scale: bool = False,
):
    """保存深度图可视化。"""
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    N = depth.shape[0] if depth.ndim == 4 else 1
    depth_all = depth if depth.ndim == 4 else depth[None]
    images_all = images if images.ndim == 4 else images[None]

    for i in range(N):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f"{scene_name} - Frame {i:03d}", fontsize=14)

        # RGB input image (CHW -> HWC)
        img = np.transpose(images_all[i], (1, 2, 0)).clip(0, 1)
        axes[0].imshow(img)
        axes[0].set_title("Input Image")
        axes[0].axis("off")

        # Predicted depth (log scale)
        d = depth_all[i, :, :, 0]
        if fixed_depth_scale:
            d_vis = np.log(np.clip(d, depth_vis_min, depth_vis_max) + 1)
            im1 = axes[1].imshow(
                d_vis,
                cmap="plasma",
                vmin=np.log(depth_vis_min + 1),
                vmax=np.log(depth_vis_max + 1),
            )
            axes[1].set_title(
                f"{depth_label} (fixed log scale {depth_vis_min:.1f}-{depth_vis_max:.0f}m)\n"
                f"Raw range: [{d.min():.2f}, {d.max():.2f}]"
            )
        else:
            d_vis = np.log(d + 1)
            im1 = axes[1].imshow(d_vis, cmap="plasma")
            axes[1].set_title(f"{depth_label} (log scale)\nRange: [{d.min():.2f}, {d.max():.2f}] m")
        axes[1].axis("off")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # Confidence map
        c = conf[i] if conf.ndim == 3 else conf
        im2 = axes[2].imshow(c, cmap="viridis")
        axes[2].set_title("Depth Confidence")
        axes[2].axis("off")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f"{scene_name}_{filename_tag}_{i:03d}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"   {depth_label} maps saved to: {output_dir}")


def align_depth_sequence_to_lidar(
    pred_depth: np.ndarray,
    gt_depths: list[np.ndarray],
    valid_masks: list[np.ndarray],
    min_depth: float,
    max_depth: float,
) -> tuple[np.ndarray, float]:
    """Scale a predicted depth sequence by sparse LiDAR median depth."""
    pred_values = []
    gt_values = []
    count = min(len(gt_depths), pred_depth.shape[0])
    for i in range(count):
        pred = pred_depth[i, :, :, 0]
        gt = gt_depths[i]
        mask = (
            valid_masks[i].astype(bool)
            & np.isfinite(pred)
            & np.isfinite(gt)
            & (pred > 0)
            & (gt > min_depth)
            & (gt < max_depth)
        )
        if mask.any():
            pred_values.append(pred[mask])
            gt_values.append(gt[mask])

    if not pred_values:
        return pred_depth, 1.0

    pred_valid = np.concatenate(pred_values)
    gt_valid = np.concatenate(gt_values)
    scale = float(np.median(gt_valid) / (np.median(pred_valid) + 1e-8))
    aligned = pred_depth.copy()
    aligned[..., 0] *= scale
    return aligned, scale


def save_trajectory_visualization(
    pred_extrinsics: np.ndarray,  # (N, 3, 4)
    gt_extrinsics: np.ndarray,    # (N, 3, 4)
    output_path: str,
    scene_name: str,
):
    """保存相机轨迹诊断图：俯视轨迹叠加 + 逐帧位姿误差热力图。"""
    import matplotlib.pyplot as plt

    def get_camera_positions(extrinsics: np.ndarray) -> np.ndarray:
        """Camera center in the coordinate system of the given camera-from-world matrices."""
        R = extrinsics[:, :3, :3]  # (N, 3, 3)
        t = extrinsics[:, :3, 3]   # (N, 3)
        return np.einsum("nij,nj->ni", R.transpose(0, 2, 1), -t)

    pred_rel, gt_rel = align_predictions_to_gt(pred_extrinsics, gt_extrinsics)
    pred_pos = get_camera_positions(pred_rel)
    gt_pos = get_camera_positions(gt_rel)

    if len(pred_pos) > 1:
        pred_scale = np.linalg.norm(pred_pos[1:], axis=1).mean() + 1e-8
        gt_scale = np.linalg.norm(gt_pos[1:], axis=1).mean() + 1e-8
        scale_factor = gt_scale / pred_scale
        pred_pos = pred_pos * scale_factor
    else:
        scale_factor = 1.0

    rot_errors = np.zeros(len(pred_rel), dtype=np.float64)
    trans_errors = np.linalg.norm(pred_pos - gt_pos, axis=1)
    for i in range(1, len(pred_rel)):
        rot_errors[i] = rotation_angle_error(pred_rel[i, :3, :3], gt_rel[i, :3, :3])

    fig, axes = plt.subplots(
        1, 2,
        figsize=(16, 6),
        gridspec_kw={"width_ratios": [1.25, 1.0]},
        constrained_layout=True,
    )
    fig.suptitle(f"Camera Pose Diagnostics - {scene_name}", fontsize=14)

    ax = axes[0]
    # After first-frame alignment these positions live in frame-0 camera coordinates,
    # where X is lateral and Z is forward. This is the useful top-down plane.
    traj_x_idx, traj_y_idx = 0, 2
    ax.plot(
        gt_pos[:, traj_x_idx], gt_pos[:, traj_y_idx],
        "-o", color="#1f77b4", label="GT", linewidth=2.2, markersize=5,
    )
    ax.plot(
        pred_pos[:, traj_x_idx], pred_pos[:, traj_y_idx],
        "--s", color="#d62728", label="Pred", linewidth=2.0, markersize=5,
    )
    scatter = ax.scatter(
        pred_pos[:, traj_x_idx], pred_pos[:, traj_y_idx],
        c=trans_errors,
        cmap="magma",
        s=70,
        edgecolor="black",
        linewidth=0.4,
        zorder=5,
        label="Pred error",
    )
    for i, (x, y) in enumerate(gt_pos[:, [traj_x_idx, traj_y_idx]]):
        ax.text(x, y, str(i), fontsize=8, color="#1f77b4", ha="center", va="bottom")
    ax.scatter(
        gt_pos[0, traj_x_idx], gt_pos[0, traj_y_idx],
        c="#2ca02c", marker="*", s=150, zorder=6, label="Start",
    )
    ax.scatter(
        gt_pos[-1, traj_x_idx], gt_pos[-1, traj_y_idx],
        c="#111111", marker="X", s=95, zorder=6, label="End",
    )
    ax.set_xlabel("Camera X lateral (m)")
    ax.set_ylabel("Camera Z forward (m)")
    ax.set_title(f"Top-down trajectory in frame-0 camera coords (scale={scale_factor:.3f})")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    ax.set_aspect("equal", adjustable="box")
    cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Translation error (m)")

    ax = axes[1]
    error_map = np.vstack([trans_errors, rot_errors])
    row_max = np.maximum(np.nanmax(error_map, axis=1, keepdims=True), 1e-6)
    heat_map = error_map / row_max
    im = ax.imshow(heat_map, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_title("Per-frame pose error")
    ax.set_xlabel("Frame index")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Trans (m)", "Rot (deg)"])
    ax.set_xticks(np.arange(len(pred_rel)))
    for row in range(error_map.shape[0]):
        for col, value in enumerate(error_map[row]):
            text_color = "white" if heat_map[row, col] > 0.55 else "black"
            ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=8, color=text_color)
    heat_cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    heat_cbar.set_label("Row-normalized error")

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   Camera pose diagnostics saved to: {output_path}")


def save_glb_scene(predictions_dict: dict, output_path: str):
    """保存 3D 点云 GLB 文件。"""
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from visual_util import predictions_to_glb

        # 转换格式（visual_util 需要特定格式）
        N = predictions_dict["depth"].shape[0]
        all_world_points = []
        for i in range(N):
            pts = unproject_depth_to_world(
                predictions_dict["depth"][i],
                predictions_dict["intrinsics"][i],
                predictions_dict["extrinsics"][i],
            )
            all_world_points.append(pts)

        world_points = np.stack(all_world_points, axis=0)  # (N, H, W, 3)

        vis_predictions = {
            "world_points_from_depth": world_points,
            "depth_conf": predictions_dict["depth_conf"],
            "images": predictions_dict["images"],
            "extrinsic": predictions_dict["extrinsics"],
            "depth": predictions_dict["depth"][..., 0],
        }

        scene = predictions_to_glb(vis_predictions, show_cam=True)
        scene.export(output_path)
        print(f"   GLB 场景已保存到: {output_path}")
    except Exception as e:
        print(f"   GLB 保存失败: {e}")


def evaluate_scene(
    model: VGGTOmega,
    nusc,
    scene_name: str,
    args: argparse.Namespace,
) -> dict:
    """对单个场景进行完整评估。"""
    print(f"\n{'─'*50}")
    print(f"评估场景: {scene_name}")

    # 加载场景数据
    seq = load_scene_sequence(
        nusc, scene_name,
        camera=args.camera,
        num_frames=args.num_frames,
        frame_stride=args.frame_stride,
    )

    if seq["num_frames"] < 2:
        print(f"  跳过（帧数不足: {seq['num_frames']}）")
        return None

    print(f"  帧数: {seq['num_frames']}, 相机: {args.camera}")

    # 运行推理
    result = run_inference(
        model,
        seq["image_paths"],
        args.image_resolution,
        args.device,
    )

    # ── 评估相机位姿 ──
    pose_metrics = compute_pose_metrics(
        pred_extrinsics=result["extrinsics"],
        gt_extrinsics=seq["extrinsics"],
        scale_align=True,
    )

    # ── 评估深度（可选，需要 LiDAR）──
    depth_metrics = {}
    gt_depths_list = None
    valid_masks_list = None
    aligned_depth = None
    depth_align_scale = 1.0
    diagnostic_vis = args.diagnostic_vis or args.align_depth_vis
    if args.eval_depth:
        try:
            lidar_depths = get_lidar_depth_sequence(
                nusc, scene_name,
                camera=args.camera,
                num_frames=args.num_frames,
                frame_stride=args.frame_stride,
            )
            gt_depths_list, valid_masks_list = resize_depth_sequence(
                lidar_depths,
                result["image_size_hw"],
                max_frames=seq["num_frames"],
            )
            pred_depths_list = [
                result["depth"][i, :, :, 0]
                for i in range(min(len(gt_depths_list), result["depth"].shape[0]))
            ]
            depth_metrics = compute_depth_metrics_batch(
                pred_depths_list,
                gt_depths_list[:len(pred_depths_list)],
                valid_masks_list[:len(pred_depths_list)],
                min_depth=args.min_depth, max_depth=args.max_depth,
                scale_align=True,
            )

            if diagnostic_vis:
                raw_depth_metrics = compute_depth_metrics_batch(
                    pred_depths_list,
                    gt_depths_list[:len(pred_depths_list)],
                    valid_masks_list[:len(pred_depths_list)],
                    min_depth=args.min_depth, max_depth=args.max_depth,
                    scale_align=False,
                )
                depth_metrics.update({f"Raw_{k}": v for k, v in raw_depth_metrics.items()})

                aligned_depth, depth_align_scale = align_depth_sequence_to_lidar(
                    result["depth"],
                    gt_depths_list,
                    valid_masks_list,
                    min_depth=args.min_depth,
                    max_depth=args.max_depth,
                )
                depth_metrics["Depth_Align_Scale"] = depth_align_scale
        except Exception as e:
            print(f"   深度评估失败: {e}")

    all_metrics = {**pose_metrics, **depth_metrics}
    print_metrics_table(all_metrics, title=f"场景 {scene_name} 评估结果")

    # ── 可视化 ──
    scene_output_dir = os.path.join(args.output_dir, scene_name)
    os.makedirs(scene_output_dir, exist_ok=True)

    if args.save_depth_vis:
        if diagnostic_vis:
            save_depth_visualization(
                result["depth"], result["depth_conf"], result["images"],
                scene_output_dir, scene_name,
                depth_label="Raw Predicted Depth",
                filename_tag="depth_raw",
                depth_vis_min=args.min_depth,
                depth_vis_max=args.max_depth,
                fixed_depth_scale=True,
            )
            if aligned_depth is not None:
                save_depth_visualization(
                    aligned_depth, result["depth_conf"], result["images"],
                    scene_output_dir, scene_name,
                    depth_label=f"Scale-aligned Depth (scale={depth_align_scale:.2f})",
                    filename_tag="depth_aligned",
                    depth_vis_min=args.min_depth,
                    depth_vis_max=args.max_depth,
                    fixed_depth_scale=True,
                )
        else:
            save_depth_visualization(
                result["depth"], result["depth_conf"], result["images"],
                scene_output_dir, scene_name,
                depth_label="Predicted Depth",
                filename_tag="depth",
            )

    if args.save_trajectory:
        traj_path = os.path.join(scene_output_dir, f"{scene_name}_trajectory.png")
        save_trajectory_visualization(
            result["extrinsics"], seq["extrinsics"], traj_path, scene_name,
        )

    if args.save_glb:
        glb_path = os.path.join(scene_output_dir, f"{scene_name}.glb")
        save_glb_scene(result, glb_path)

    return all_metrics


def select_scenes(nusc, args: argparse.Namespace) -> list[str]:
    """Select scenes by explicit name or official nuScenes train/val split."""
    all_scene_names = get_scene_names(nusc)

    if args.scene:
        return [args.scene]

    if args.version == "v1.0-trainval" and args.split != "all":
        from nuscenes.utils.splits import create_splits_scenes

        available = set(all_scene_names)
        split_scenes = create_splits_scenes()[args.split]
        scene_names = [name for name in split_scenes if name in available]
    else:
        scene_names = all_scene_names

    if args.max_scenes:
        scene_names = scene_names[:args.max_scenes]

    return scene_names


def main():
    args = parse_args()
    if args.no_save_depth_vis:
        args.save_depth_vis = False
    if args.no_save_trajectory:
        args.save_trajectory = False

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 设置设备
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，切换到 CPU")
        args.device = "cpu"

    print(f"============================================")
    print(f"VGGT-Omega nuScenes 推理评估")
    print(f"============================================")
    print(f"设备: {args.device}")
    print(f"数据集: {args.dataroot} ({args.version})")
    print(f"相机: {args.camera}")
    print(f"帧数: {args.num_frames}")
    print(f"输出目录: {args.output_dir}")
    print(f"============================================")

    # 加载模型
    model = load_model(args.checkpoint, args.device)

    # 加载 nuScenes
    nusc = load_nuscenes(args.dataroot, args.version)
    scenes_to_eval = select_scenes(nusc, args)
    split_desc = args.scene or (args.split if args.version == "v1.0-trainval" else "all")
    print(f"\n将评估 {len(scenes_to_eval)} 个场景 (split={split_desc})")

    # 逐场景评估
    all_scene_metrics = {}
    for scene_name in scenes_to_eval:
        try:
            metrics = evaluate_scene(model, nusc, scene_name, args)
            if metrics:
                all_scene_metrics[scene_name] = metrics
        except Exception as e:
            print(f"场景 {scene_name} 评估失败: {e}")
            import traceback
            traceback.print_exc()

    # 汇总所有场景的平均指标
    if all_scene_metrics:
        print(f"\n{'='*60}")
        print(f"汇总: {len(all_scene_metrics)} 个场景的平均指标")
        print(f"{'='*60}")

        avg_metrics = {}
        all_keys = set().union(*[m.keys() for m in all_scene_metrics.values()])
        for k in all_keys:
            vals = [m[k] for m in all_scene_metrics.values() if k in m and not np.isnan(m[k])]
            avg_metrics[k] = float(np.mean(vals)) if vals else float("nan")

        print_metrics_table(avg_metrics, title="所有场景平均指标")

        # 保存结果 JSON
        results_path = os.path.join(args.output_dir, "metrics_results.json")
        save_data = {
            "config": vars(args),
            "scene_metrics": all_scene_metrics,
            "avg_metrics": avg_metrics,
        }
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False, default=float)
        print(f"\n结果已保存到: {results_path}")

    print("\n✓ 评估完成！")


if __name__ == "__main__":
    main()
