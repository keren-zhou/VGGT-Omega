#!/usr/bin/env python3
"""
VGGT-Omega 在 nuScenes 数据集上的推理评估脚本

功能：
1. 加载 nuScenes mini 场景的图像序列
2. 使用 VGGT-Omega 预训练权重进行推理
3. 与 GT 相机位姿比较，计算定量指标
4. 用 LiDAR 点云评估深度指标
5. 生成可视化（深度图、3D 点云 GLB、相机轨迹图）

用法：
    python scripts/run_inference_nuscenes.py \\
        --checkpoint checkpoints/vggt_omega_1b_512.pt \\
        --dataroot /data/nuscenes \\
        --version v1.0-mini \\
        --scene scene-0061 \\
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
    compute_pose_metrics,
    compute_depth_metrics_batch,
    print_metrics_table,
)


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
    parser.add_argument("--version", type=str, default="v1.0-mini",
                        choices=["v1.0-mini", "v1.0-trainval", "v1.0-test"],
                        help="nuScenes 版本")
    parser.add_argument("--scene", type=str, default=None,
                        help="场景名称 (如 scene-0061)，默认评估所有场景")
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
    parser.add_argument("--save_trajectory", action="store_true", default=True,
                        help="保存相机轨迹图")

    # 深度相关
    parser.add_argument("--min_depth", type=float, default=0.5,
                        help="最小深度评估范围（米）")
    parser.add_argument("--max_depth", type=float, default=80.0,
                        help="最大深度评估范围（米）")
    parser.add_argument("--eval_depth", action="store_true", default=True,
                        help="是否评估深度指标（需要 LiDAR 数据）")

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
):
    """保存深度图可视化。"""
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    os.makedirs(output_dir, exist_ok=True)

    N = depth.shape[0] if depth.ndim == 4 else 1
    depth_all = depth if depth.ndim == 4 else depth[None]
    images_all = images if images.ndim == 4 else images[None]

    for i in range(N):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle(f"{scene_name} - 帧 {i:03d}", fontsize=14)

        # 原始图像（从 CHW 转 HWC）
        img = np.transpose(images_all[i], (1, 2, 0)).clip(0, 1)
        axes[0].imshow(img)
        axes[0].set_title("输入图像")
        axes[0].axis("off")

        # 深度图
        d = depth_all[i, :, :, 0]
        d_vis = np.log(d + 1)  # log 尺度更直观
        im1 = axes[1].imshow(d_vis, cmap="plasma")
        axes[1].set_title(f"预测深度 (log scale)\n范围: [{d.min():.2f}, {d.max():.2f}] m")
        axes[1].axis("off")
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # 置信度图
        c = conf[i] if conf.ndim == 3 else conf
        im2 = axes[2].imshow(c, cmap="viridis")
        axes[2].set_title("深度置信度")
        axes[2].axis("off")
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f"{scene_name}_depth_{i:03d}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"   深度图已保存到: {output_dir}")


def save_trajectory_visualization(
    pred_extrinsics: np.ndarray,  # (N, 3, 4)
    gt_extrinsics: np.ndarray,    # (N, 3, 4)
    output_path: str,
    scene_name: str,
):
    """保存相机轨迹对比图（俯视图）。"""
    import matplotlib.pyplot as plt

    # 提取相机位置（世界坐标系下）= -R^T @ t
    def get_camera_positions(extrinsics):
        R = extrinsics[:, :3, :3]  # (N, 3, 3)
        t = extrinsics[:, :3, 3]   # (N, 3)
        # 相机在世界坐标系中的位置
        positions = np.einsum("nij,nj->ni", R.transpose(0, 2, 1), -t)
        return positions

    pred_pos = get_camera_positions(pred_extrinsics)  # (N, 3)
    gt_pos = get_camera_positions(gt_extrinsics)       # (N, 3)

    # 以第一帧为原点
    pred_pos = pred_pos - pred_pos[0]
    gt_pos = gt_pos - gt_pos[0]

    # 尺度对齐
    if len(pred_pos) > 1:
        pred_scale = np.linalg.norm(pred_pos[1:], axis=1).mean() + 1e-8
        gt_scale = np.linalg.norm(gt_pos[1:], axis=1).mean() + 1e-8
        pred_pos = pred_pos * (gt_scale / pred_scale)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"相机轨迹对比 - {scene_name}", fontsize=14)

    # 俯视图 (X-Z 平面)
    ax = axes[0]
    ax.plot(gt_pos[:, 0], gt_pos[:, 2], "b-o", label="GT 轨迹", linewidth=2, markersize=5)
    ax.plot(pred_pos[:, 0], pred_pos[:, 2], "r--s", label="预测轨迹", linewidth=2, markersize=5)
    ax.scatter(gt_pos[0, 0], gt_pos[0, 2], c="green", s=100, zorder=5, label="起点")
    ax.scatter(gt_pos[-1, 0], gt_pos[-1, 2], c="red", s=100, zorder=5, label="终点")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title("俯视图 (X-Z)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    # 侧视图 (X-Y 平面)
    ax = axes[1]
    ax.plot(gt_pos[:, 0], gt_pos[:, 1], "b-o", label="GT 轨迹", linewidth=2, markersize=5)
    ax.plot(pred_pos[:, 0], pred_pos[:, 1], "r--s", label="预测轨迹", linewidth=2, markersize=5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("侧视图 (X-Y)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   轨迹图已保存到: {output_path}")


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
    if args.eval_depth:
        try:
            lidar_depths = get_lidar_depth_sequence(
                nusc, scene_name,
                camera=args.camera,
                num_frames=args.num_frames,
                frame_stride=args.frame_stride,
            )
            # 深度图 resize 到输入图像尺寸
            import cv2
            H, W = result["image_size_hw"]
            pred_depths_list = []
            gt_depths_list = []
            valid_masks_list = []

            for i, (gt_d, gt_mask) in enumerate(lidar_depths):
                if i >= seq["num_frames"]:
                    break
                pred_d = result["depth"][i, :, :, 0]  # (H', W')

                # Resize GT 到预测分辨率
                gt_d_resized = cv2.resize(gt_d, (W, H), interpolation=cv2.INTER_NEAREST)
                gt_mask_resized = cv2.resize(
                    gt_mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
                ).astype(bool)

                pred_depths_list.append(pred_d)
                gt_depths_list.append(gt_d_resized)
                valid_masks_list.append(gt_mask_resized)

            from nuscenes_tools import compute_depth_metrics_batch
            depth_metrics = compute_depth_metrics_batch(
                pred_depths_list, gt_depths_list, valid_masks_list,
                min_depth=args.min_depth, max_depth=args.max_depth,
            )
        except Exception as e:
            print(f"   深度评估失败: {e}")

    all_metrics = {**pose_metrics, **depth_metrics}
    print_metrics_table(all_metrics, title=f"场景 {scene_name} 评估结果")

    # ── 可视化 ──
    scene_output_dir = os.path.join(args.output_dir, scene_name)
    os.makedirs(scene_output_dir, exist_ok=True)

    if args.save_depth_vis:
        save_depth_visualization(
            result["depth"], result["depth_conf"], result["images"],
            scene_output_dir, scene_name,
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


def main():
    args = parse_args()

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
    all_scene_names = get_scene_names(nusc)
    print(f"\n可用场景数量: {len(all_scene_names)}")

    # 选择要评估的场景
    if args.scene:
        scenes_to_eval = [args.scene]
    else:
        scenes_to_eval = all_scene_names
        if args.max_scenes:
            scenes_to_eval = scenes_to_eval[:args.max_scenes]

    print(f"将评估 {len(scenes_to_eval)} 个场景")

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
