# Copyright (c) Meta Platforms, Inc. and affiliates.
# VGGT-Omega nuScenes 数据加载器
# 处理 nuScenes 数据集，提供图像序列、GT 相机位姿、LiDAR 稀疏深度图

import os
from typing import Optional

import numpy as np
import torch
from PIL import Image

# nuScenes 需要 nuscenes-devkit，用时再导入（避免未安装时报错）
try:
    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion
    NUSCENES_AVAILABLE = True
except ImportError:
    NUSCENES_AVAILABLE = False
    print("警告: nuscenes-devkit 未安装，请运行: pip install nuscenes-devkit")


# nuScenes 提供的 6 个相机通道
CAMERA_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


def load_nuscenes(dataroot: str, version: str = "v1.0-mini") -> "NuScenes":
    """加载 nuScenes 数据集实例。"""
    assert NUSCENES_AVAILABLE, "请先安装: pip install nuscenes-devkit"
    return NuScenes(version=version, dataroot=dataroot, verbose=True)


def get_scene_names(nusc: "NuScenes") -> list[str]:
    """获取所有场景名称列表。"""
    return [s["name"] for s in nusc.scene]


def get_scene_by_name(nusc: "NuScenes", scene_name: str) -> dict:
    """按名称获取场景信息。"""
    for s in nusc.scene:
        if s["name"] == scene_name:
            return s
    raise ValueError(f"场景 '{scene_name}' 不存在。可用场景: {get_scene_names(nusc)}")


def get_scene_samples(nusc: "NuScenes", scene: dict) -> list[dict]:
    """获取一个场景的所有关键帧（按时间排序）。"""
    samples = []
    token = scene["first_sample_token"]
    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample["next"]
    return samples


def get_camera_intrinsics(nusc: "NuScenes", sample: dict, camera: str = "CAM_FRONT") -> np.ndarray:
    """
    从 nuScenes 获取相机内参矩阵 (3x3)。

    返回:
        K: 3x3 内参矩阵，格式为：
           [[fx,  0, cx],
            [ 0, fy, cy],
            [ 0,  0,  1]]
    """
    cam_token = sample["data"][camera]
    cam_data = nusc.get("sample_data", cam_token)
    calib = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
    K = np.array(calib["camera_intrinsic"], dtype=np.float64)  # 3x3
    return K


def get_camera_extrinsics_opencv(nusc: "NuScenes", sample: dict, camera: str = "CAM_FRONT") -> np.ndarray:
    """
    从 nuScenes 获取相机外参矩阵 (3x4)，转换为 OpenCV 坐标系。

    nuScenes 使用右手系，Z 轴朝前，X 轴朝右，Y 轴朝上。
    OpenCV 使用 Z 轴朝前，X 轴朝右，Y 轴朝下。
    VGGT-Omega 使用 OpenCV 坐标系的 camera-from-world 矩阵。

    返回:
        E: 3x4 外参矩阵 [R | t]，camera-from-world，OpenCV 坐标系
    """
    cam_token = sample["data"][camera]
    cam_data = nusc.get("sample_data", cam_token)

    # 相机在车体坐标系下的位姿（camera-from-ego）
    calib = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
    cam_from_ego_rot = Quaternion(calib["rotation"])
    cam_from_ego_trans = np.array(calib["translation"])

    # 车体在世界坐标系下的位姿（ego-from-world）
    ego_pose = nusc.get("ego_pose", cam_data["ego_pose_token"])
    ego_from_world_rot = Quaternion(ego_pose["rotation"])
    ego_from_world_trans = np.array(ego_pose["translation"])

    # 构造变换矩阵：camera-from-world = camera-from-ego @ ego-from-world
    # ego-from-world: 旋转矩阵 R_ew, 位移 t_ew (world 到 ego)
    R_ew = ego_from_world_rot.inverse.rotation_matrix  # world-to-ego 旋转
    t_ew = -R_ew @ ego_from_world_trans                 # world-to-ego 位移（注意符号）

    # camera-from-ego: 旋转矩阵 R_ce, 位移 t_ce
    R_ce = cam_from_ego_rot.inverse.rotation_matrix    # ego-to-camera 旋转
    t_ce = -R_ce @ cam_from_ego_trans                   # ego-to-camera 位移

    # 组合: R_cw = R_ce @ R_ew, t_cw = R_ce @ t_ew + t_ce
    R_cw = R_ce @ R_ew
    t_cw = R_ce @ t_ew + t_ce

    # 转换到 OpenCV 坐标系（nuScenes 相机坐标系中 Y 轴向上，OpenCV 中 Y 轴向下）
    # nuScenes -> OpenCV: 翻转 Y 和 Z 轴
    # 实际上 nuScenes calibrated_sensor 已经用的是相机坐标系（X右Y下Z前）
    # 无需额外转换，直接组合即可
    E = np.hstack([R_cw, t_cw[:, None]])  # 3x4

    return E.astype(np.float64)


def get_image_path(nusc: "NuScenes", sample: dict, camera: str = "CAM_FRONT") -> str:
    """获取样本对应的图像文件路径。"""
    cam_token = sample["data"][camera]
    cam_data = nusc.get("sample_data", cam_token)
    return os.path.join(nusc.dataroot, cam_data["filename"])


def project_lidar_to_camera(
    nusc: "NuScenes",
    sample: dict,
    camera: str = "CAM_FRONT",
    min_depth: float = 0.5,
    max_depth: float = 80.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    将 LiDAR 点云投影到相机坐标系，生成稀疏深度图。

    返回:
        depth_map: (H, W) 稀疏深度图，无效点为 0
        valid_mask: (H, W) bool 类型的有效点掩码
    """
    cam_token = sample["data"][camera]
    cam_data = nusc.get("sample_data", cam_token)
    lidar_token = sample["data"]["LIDAR_TOP"]
    lidar_data = nusc.get("sample_data", lidar_token)

    # 读取图像尺寸
    img_path = os.path.join(nusc.dataroot, cam_data["filename"])
    with Image.open(img_path) as img:
        W, H = img.size

    # 读取 LiDAR 点云 (.pcd.bin 格式)
    lidar_path = os.path.join(nusc.dataroot, lidar_data["filename"])
    points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)
    points = points[:, :3]  # 只取 XYZ

    # 坐标变换链：LiDAR → ego → world → ego(camera time) → camera
    # 1. LiDAR 标定（lidar-from-ego）
    lidar_calib = nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
    R_lidar = Quaternion(lidar_calib["rotation"]).rotation_matrix
    t_lidar = np.array(lidar_calib["translation"])

    # 2. LiDAR 帧的 ego pose（lidar ego-from-world）
    lidar_ego = nusc.get("ego_pose", lidar_data["ego_pose_token"])
    R_lidar_ego = Quaternion(lidar_ego["rotation"]).rotation_matrix
    t_lidar_ego = np.array(lidar_ego["translation"])

    # 3. 相机帧的 ego pose（camera ego-from-world）
    cam_ego = nusc.get("ego_pose", cam_data["ego_pose_token"])
    R_cam_ego = Quaternion(cam_ego["rotation"]).rotation_matrix
    t_cam_ego = np.array(cam_ego["translation"])

    # 4. 相机标定（camera-from-ego）
    cam_calib = nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
    R_cam = Quaternion(cam_calib["rotation"]).rotation_matrix
    t_cam = np.array(cam_calib["translation"])
    K = np.array(cam_calib["camera_intrinsic"])

    # 坐标变换：lidar -> lidar_ego -> world -> cam_ego -> camera
    # Step 1: lidar -> lidar_ego（world）
    pts_lidar_ego = (R_lidar @ points.T).T + t_lidar  # (N, 3)

    # Step 2: lidar_ego -> world
    pts_world = (R_lidar_ego @ pts_lidar_ego.T).T + t_lidar_ego  # (N, 3)

    # Step 3: world -> cam_ego
    pts_cam_ego = ((pts_world - t_cam_ego) @ R_cam_ego.T)  # (N, 3)

    # Step 4: cam_ego -> camera
    pts_camera = ((pts_cam_ego - t_cam) @ R_cam.T)  # (N, 3)

    # 过滤深度范围
    depths = pts_camera[:, 2]
    valid = (depths >= min_depth) & (depths <= max_depth)
    pts_camera = pts_camera[valid]
    depths = depths[valid]

    # 投影到像素坐标
    pts_img = (K @ pts_camera.T).T  # (N, 3)
    pts_img = pts_img[:, :2] / pts_img[:, 2:3]  # 归一化

    # 过滤图像范围内的点
    u = pts_img[:, 0].astype(np.int32)
    v = pts_img[:, 1].astype(np.int32)
    in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)

    u = u[in_img]
    v = v[in_img]
    d = depths[in_img]

    # 创建深度图（若有多个点映射到同一像素，取最近的）
    depth_map = np.zeros((H, W), dtype=np.float32)
    order = np.argsort(-d)  # 从远到近排序，近的覆盖远的
    depth_map[v[order], u[order]] = d[order]

    valid_mask = depth_map > 0

    return depth_map, valid_mask


def load_scene_sequence(
    nusc: "NuScenes",
    scene_name: str,
    camera: str = "CAM_FRONT",
    num_frames: Optional[int] = None,
    frame_stride: int = 1,
) -> dict:
    """
    加载一个场景的图像序列，返回训练/评估所需的所有数据。

    参数:
        nusc: NuScenes 实例
        scene_name: 场景名称（如 "scene-0001"）
        camera: 相机通道
        num_frames: 最多加载的帧数（None 表示全部）
        frame_stride: 帧间隔（1 表示连续，2 表示隔帧）

    返回:
        dict 包含:
            image_paths: list of str，图像路径
            intrinsics: (N, 3, 3) GT 内参矩阵
            extrinsics: (N, 3, 4) GT 外参矩阵（camera-from-world，OpenCV）
    """
    scene = get_scene_by_name(nusc, scene_name)
    all_samples = get_scene_samples(nusc, scene)

    # 按步长选帧
    samples = all_samples[::frame_stride]
    if num_frames is not None:
        samples = samples[:num_frames]

    image_paths = []
    intrinsics_list = []
    extrinsics_list = []

    for sample in samples:
        # 检查相机数据是否存在
        if camera not in sample["data"]:
            continue

        image_paths.append(get_image_path(nusc, sample, camera))
        intrinsics_list.append(get_camera_intrinsics(nusc, sample, camera))
        extrinsics_list.append(get_camera_extrinsics_opencv(nusc, sample, camera))

    intrinsics = np.stack(intrinsics_list, axis=0).astype(np.float32)   # (N, 3, 3)
    extrinsics = np.stack(extrinsics_list, axis=0).astype(np.float32)  # (N, 3, 4)

    return {
        "scene_name": scene_name,
        "camera": camera,
        "image_paths": image_paths,
        "intrinsics": intrinsics,   # (N, 3, 3)
        "extrinsics": extrinsics,   # (N, 3, 4) camera-from-world OpenCV
        "num_frames": len(image_paths),
    }


def get_lidar_depth_sequence(
    nusc: "NuScenes",
    scene_name: str,
    camera: str = "CAM_FRONT",
    num_frames: Optional[int] = None,
    frame_stride: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    获取一个场景序列中每帧的 LiDAR 稀疏深度图。

    返回:
        list of (depth_map, valid_mask)，每个都是 (H, W) 的 numpy 数组
    """
    scene = get_scene_by_name(nusc, scene_name)
    all_samples = get_scene_samples(nusc, scene)
    samples = all_samples[::frame_stride]
    if num_frames is not None:
        samples = samples[:num_frames]

    depth_maps = []
    for sample in samples:
        if camera not in sample["data"]:
            continue
        depth_map, valid_mask = project_lidar_to_camera(nusc, sample, camera)
        depth_maps.append((depth_map, valid_mask))

    return depth_maps


def resize_intrinsics(
    intrinsics: np.ndarray,
    image_paths: list[str],
    image_size_hw: tuple[int, int],
) -> np.ndarray:
    """Scale camera intrinsics to match the preprocessed image size."""
    target_h, target_w = image_size_hw
    scaled = intrinsics.copy().astype(np.float32)

    for i, image_path in enumerate(image_paths):
        with Image.open(image_path) as img:
            orig_w, orig_h = img.size

        sx = target_w / float(orig_w)
        sy = target_h / float(orig_h)
        scaled[i, 0, 0] *= sx
        scaled[i, 0, 2] *= sx
        scaled[i, 1, 1] *= sy
        scaled[i, 1, 2] *= sy

    return scaled


def relative_extrinsics_to_first(extrinsics: np.ndarray) -> np.ndarray:
    """Convert absolute camera-from-world extrinsics to frame-0-relative extrinsics."""
    count = extrinsics.shape[0]
    extrinsics_4x4 = np.tile(np.eye(4, dtype=np.float64), (count, 1, 1))
    extrinsics_4x4[:, :3, :4] = extrinsics.astype(np.float64)
    rel = extrinsics_4x4 @ np.linalg.inv(extrinsics_4x4[0])
    return rel[:, :3, :4].astype(np.float32)


def resize_depth_sequence(
    depth_sequence: list[tuple[np.ndarray, np.ndarray]],
    image_size_hw: tuple[int, int],
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Resize sparse depth maps and masks to a model input size."""
    import cv2

    target_h, target_w = image_size_hw
    depth_maps = []
    masks = []

    for i, (depth, mask) in enumerate(depth_sequence):
        if max_frames is not None and i >= max_frames:
            break
        depth_maps.append(cv2.resize(depth, (target_w, target_h), interpolation=cv2.INTER_NEAREST))
        masks.append(
            cv2.resize(mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST).astype(bool)
        )

    return depth_maps, masks


def pose_enc_from_gt(extrinsics: np.ndarray, intrinsics: np.ndarray, image_size_hw: tuple) -> torch.Tensor:
    """
    将 GT 外参/内参转换为 VGGT-Omega 的 9D pose encoding。

    参数:
        extrinsics: (N, 3, 4) camera-from-world 矩阵
        intrinsics: (N, 3, 3) 相机内参矩阵
        image_size_hw: (H, W) 图像尺寸

    返回:
        pose_enc: (1, N, 9) tensor，格式：[tx, ty, tz, qw, qx, qy, qz, fov_h, fov_w]
    """
    from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding

    E = torch.from_numpy(extrinsics).float().unsqueeze(0)  # (1, N, 3, 4)
    K = torch.from_numpy(intrinsics).float().unsqueeze(0)  # (1, N, 3, 3)

    # 补全为 4x4 矩阵
    N = E.shape[1]
    E_4x4 = torch.zeros(1, N, 4, 4)
    E_4x4[:, :, :3, :4] = E
    E_4x4[:, :, 3, 3] = 1.0

    pose_enc = extri_intri_to_pose_encoding(E_4x4, K, image_size_hw)
    return pose_enc  # (1, N, 9)
