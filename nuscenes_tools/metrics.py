# VGGT-Omega nuScenes 评估指标模块
# 基于论文中使用的标准评估指标
# 相机位姿: 旋转误差、平移误差、阈值准确率
# 深度估计: AbsRel、δ<1.25

import numpy as np
import torch


# ============================================================
# 相机位姿评估指标
# ============================================================

def rotation_angle_error(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    """
    计算两个旋转矩阵之间的角度误差（度）。

    使用 trace 公式：angle = arccos((trace(R_rel) - 1) / 2)

    参数:
        R_pred: (3, 3) 预测旋转矩阵
        R_gt:   (3, 3) 真实旋转矩阵
    返回:
        角度误差（度）
    """
    R_rel = R_pred @ R_gt.T  # 相对旋转矩阵
    trace = np.clip(np.trace(R_rel), -1.0, 3.0)
    angle = np.degrees(np.arccos((trace - 1.0) / 2.0))
    return float(angle)


def translation_error(t_pred: np.ndarray, t_gt: np.ndarray) -> float:
    """
    计算平移向量之间的 L2 距离误差（单位与数据集一致，nuScenes 为米）。

    注意：VGGT-Ω 预测的平移是以第一帧相机为参考系的，
    比较前需对 GT 做相同的归一化（减去第一帧位置）。

    参数:
        t_pred: (3,) 预测平移向量
        t_gt:   (3,) 真实平移向量
    返回:
        平移距离误差（米）
    """
    return float(np.linalg.norm(t_pred - t_gt))


def compute_pose_auc(rot_errors: list[float], trans_errors: list[float],
                     thresholds: list[tuple] = None) -> dict[str, float]:
    """
    计算相机位姿阈值准确率。

    为兼容历史输出字段，指标名仍为 AUC@5/15/45；这里实际表示：
    对于给定阈值 (rot_thresh, trans_thresh)，计算两个误差都在阈值内的预测比例。

    参数:
        rot_errors:   旋转误差列表（度）
        trans_errors: 平移误差列表（米，尺度对齐后）
        thresholds:   阈值列表，格式为 [(rot_deg, trans_m), ...]
                      默认使用驾驶场景合理阈值：
                      AUC@5  (5°, 0.5m)
                      AUC@15 (15°, 1.5m)
                      AUC@45 (45°, 4.5m)
    返回:
        dict: {"AUC@5": val, "AUC@15": val, "AUC@45": val}
    """
    if thresholds is None:
        # 驾驶场景阈值：旋转(度) + 平移(米)
        # 原始 VGGT 论文的 AUC 针对归一化静态场景（阈值为厘米级），
        # nuScenes 相邻帧间车辆可移动 1-5 米，需要使用更合理的平移阈值。
        thresholds_deg = [5, 15, 45]
        thresholds_m = [0.5, 1.5, 4.5]  # 0.5m, 1.5m, 4.5m
    else:
        thresholds_deg = [t[0] for t in thresholds]
        thresholds_m = [t[1] for t in thresholds]

    rot_errors = np.array(rot_errors, dtype=np.float64)
    trans_errors = np.array(trans_errors, dtype=np.float64)
    if rot_errors.size == 0:
        return {
            "AUC@5": float("nan"),
            "AUC@15": float("nan"),
            "AUC@45": float("nan"),
            "Rot_Error_Mean": float("nan"),
            "Rot_Error_Median": float("nan"),
            "Trans_Error_Mean": float("nan"),
            "Trans_Error_Median": float("nan"),
        }

    results = {}
    for deg, m in zip(thresholds_deg, thresholds_m):
        # 联合 AUC：两个误差都在阈值内才算正确
        correct = (rot_errors < deg) & (trans_errors < m)
        acc = float(correct.mean() * 100.0)  # 转为百分比
        results[f"AUC@{deg}"] = acc

    # 也计算均值旋转误差和平移误差
    results["Rot_Error_Mean"] = float(rot_errors.mean())
    results["Rot_Error_Median"] = float(np.median(rot_errors))
    results["Trans_Error_Mean"] = float(trans_errors.mean())
    results["Trans_Error_Median"] = float(np.median(trans_errors))

    return results


def align_predictions_to_gt(
    pred_extrinsics: np.ndarray,
    gt_extrinsics: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    将预测位姿与 GT 位姿对齐（以第一帧为参考系）。

    VGGT-Ω 输出的位姿是以第一帧相机坐标系为参考的相对位姿。
    GT 位姿是世界坐标系下的绝对位姿。
    我们将两者都转换为以第一帧为原点的相对位姿，然后比较。

    参数:
        pred_extrinsics: (N, 3, 4) 预测外参 camera-from-world (OpenCV)
        gt_extrinsics:   (N, 3, 4) GT 外参 camera-from-world (OpenCV)
    返回:
        pred_rel: (N, 3, 4) 对齐后的预测外参
        gt_rel:   (N, 3, 4) 对齐后的 GT 外参（相对于第一帧）
    """
    N = pred_extrinsics.shape[0]

    def to_4x4(E):
        """将 3x4 扩展为 4x4"""
        batch = E.shape[0]
        E4 = np.zeros((batch, 4, 4), dtype=np.float64)
        E4[:, :3, :4] = E
        E4[:, 3, 3] = 1.0
        return E4

    def to_3x4(E4):
        return E4[:, :3, :4]

    pred_4x4 = to_4x4(pred_extrinsics.astype(np.float64))
    gt_4x4 = to_4x4(gt_extrinsics.astype(np.float64))

    # 以第一帧为参考：相对位姿 = frame_i @ inv(frame_0)
    pred_0_inv = np.linalg.inv(pred_4x4[0:1])  # (1, 4, 4)
    gt_0_inv = np.linalg.inv(gt_4x4[0:1])

    pred_rel = pred_4x4 @ pred_0_inv  # (N, 4, 4) 相对位姿
    gt_rel = gt_4x4 @ gt_0_inv        # (N, 4, 4)

    return to_3x4(pred_rel), to_3x4(gt_rel)


def compute_pose_metrics(
    pred_extrinsics: np.ndarray,
    gt_extrinsics: np.ndarray,
    scale_align: bool = True,
) -> dict[str, float]:
    """
    计算完整的相机位姿评估指标。

    参数:
        pred_extrinsics: (N, 3, 4) 预测外参 camera-from-world (OpenCV)
        gt_extrinsics:   (N, 3, 4) GT 外参 camera-from-world (OpenCV)
        scale_align:     是否对平移做尺度对齐（推荐 True，因为 nuScenes 尺度和 VGGT 可能不同）
    返回:
        dict 包含所有评估指标
    """
    N = pred_extrinsics.shape[0]

    # 对齐到第一帧
    pred_rel, gt_rel = align_predictions_to_gt(pred_extrinsics, gt_extrinsics)

    rot_errors = []
    trans_errors = []

    # 提取旋转和平移
    pred_R = pred_rel[:, :3, :3]   # (N, 3, 3)
    pred_t = pred_rel[:, :3, 3]    # (N, 3)
    gt_R = gt_rel[:, :3, :3]       # (N, 3, 3)
    gt_t = gt_rel[:, :3, 3]        # (N, 3)

    # 尺度对齐（Procrustes 对齐平移尺度）
    if scale_align and N > 1:
        pred_scale = np.linalg.norm(pred_t[1:], axis=1).mean() + 1e-8
        gt_scale = np.linalg.norm(gt_t[1:], axis=1).mean() + 1e-8
        scale_factor = gt_scale / pred_scale
        pred_t = pred_t * scale_factor
    else:
        scale_factor = 1.0

    for i in range(1, N):  # 从第 1 帧开始（第 0 帧是参考帧，误差为 0）
        rot_err = rotation_angle_error(pred_R[i], gt_R[i])
        trans_err = translation_error(pred_t[i], gt_t[i])
        rot_errors.append(rot_err)
        trans_errors.append(trans_err)

    auc_metrics = compute_pose_auc(rot_errors, trans_errors)
    auc_metrics["scale_factor"] = float(scale_factor)
    auc_metrics["num_frames"] = N

    return auc_metrics


# ============================================================
# 深度估计评估指标
# ============================================================

def compute_depth_metrics(
    pred_depth: np.ndarray,
    gt_depth: np.ndarray,
    valid_mask: np.ndarray = None,
    min_depth: float = 0.5,
    max_depth: float = 80.0,
    scale_align: bool = True,
) -> dict[str, float]:
    """
    计算深度估计评估指标（在有 LiDAR GT 的稀疏点上计算）。

    指标包括:
    - AbsRel: |pred - gt| / gt （绝对相对误差，越低越好）
    - SqRel: |pred - gt|^2 / gt （平方相对误差）
    - RMSE: sqrt(mean((pred - gt)^2))
    - RMSE_log: sqrt(mean((log(pred) - log(gt))^2))
    - δ<1.25: max(pred/gt, gt/pred) < 1.25 的比例（越高越好）
    - δ<1.25^2: max(pred/gt, gt/pred) < 1.5625 的比例
    - δ<1.25^3: max(pred/gt, gt/pred) < 1.953125 的比例

    参数:
        pred_depth: (H, W) 预测深度图（米）
        gt_depth:   (H, W) GT 深度图（LiDAR 投影，稀疏，0 为无效）
        valid_mask: (H, W) 可选的额外有效掩码
        min_depth, max_depth: 深度评估范围
        scale_align: 是否对预测深度做中值尺度对齐
    返回:
        dict 包含所有深度评估指标
    """
    pred = pred_depth.copy().astype(np.float64)
    gt = gt_depth.copy().astype(np.float64)

    # 建立有效掩码
    mask = (gt > min_depth) & (gt < max_depth) & np.isfinite(gt) & np.isfinite(pred) & (pred > 0)
    if valid_mask is not None:
        mask = mask & valid_mask.astype(bool)

    if mask.sum() == 0:
        print("警告: 没有有效的深度点！")
        return {k: float("nan") for k in
                ["AbsRel", "SqRel", "RMSE", "RMSE_log", "d1", "d2", "d3", "num_valid_points"]}

    pred_valid = pred[mask]
    gt_valid = gt[mask]

    # 中值尺度对齐（nuScenes LiDAR 是度量深度，VGGT-Ω 也预测度量深度，但仍做对齐）
    if scale_align:
        scale = np.median(gt_valid) / (np.median(pred_valid) + 1e-8)
        pred_valid = pred_valid * scale

    # 计算各项指标
    thresh = np.maximum(gt_valid / pred_valid, pred_valid / gt_valid)

    d1 = float((thresh < 1.25).mean())          # δ<1.25
    d2 = float((thresh < 1.25**2).mean())       # δ<1.25^2
    d3 = float((thresh < 1.25**3).mean())       # δ<1.25^3

    abs_rel = float(np.mean(np.abs(gt_valid - pred_valid) / gt_valid))
    sq_rel = float(np.mean((gt_valid - pred_valid)**2 / gt_valid))
    rmse = float(np.sqrt(np.mean((gt_valid - pred_valid)**2)))

    log_diff = np.log(pred_valid + 1e-8) - np.log(gt_valid + 1e-8)
    rmse_log = float(np.sqrt(np.mean(log_diff**2)))

    return {
        "AbsRel": abs_rel,
        "SqRel": sq_rel,
        "RMSE": rmse,
        "RMSE_log": rmse_log,
        "d1": d1 * 100,  # 百分比
        "d2": d2 * 100,
        "d3": d3 * 100,
        "num_valid_points": int(mask.sum()),
    }


def compute_depth_metrics_batch(
    pred_depths: list[np.ndarray],
    gt_depths: list[np.ndarray],
    valid_masks: list[np.ndarray] = None,
    **kwargs,
) -> dict[str, float]:
    """
    对多帧深度图计算平均评估指标。

    参数:
        pred_depths: list of (H, W) 预测深度图
        gt_depths:   list of (H, W) GT 深度图
        valid_masks: list of (H, W) 有效掩码（可选）
    返回:
        dict 包含平均评估指标
    """
    all_metrics = []
    for i, (pred, gt) in enumerate(zip(pred_depths, gt_depths)):
        mask = valid_masks[i] if valid_masks else None
        m = compute_depth_metrics(pred, gt, mask, **kwargs)
        all_metrics.append(m)

    if not all_metrics:
        return {
            "AbsRel": float("nan"),
            "SqRel": float("nan"),
            "RMSE": float("nan"),
            "RMSE_log": float("nan"),
            "d1": float("nan"),
            "d2": float("nan"),
            "d3": float("nan"),
            "num_valid_points": float("nan"),
        }

    # 对所有帧取平均（忽略 NaN）
    keys = all_metrics[0].keys()
    avg_metrics = {}
    for k in keys:
        vals = [m[k] for m in all_metrics if not np.isnan(m[k])]
        avg_metrics[k] = float(np.mean(vals)) if vals else float("nan")

    return avg_metrics


def print_metrics_table(metrics: dict, title: str = "评估结果"):
    """美观地打印评估指标表格。"""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

    # 相机位姿指标
    pose_keys = ["Rot_Error_Mean", "Rot_Error_Median", "Trans_Error_Mean",
                 "Trans_Error_Median", "AUC@5", "AUC@15", "AUC@45"]
    pose_available = [k for k in pose_keys if k in metrics]

    if pose_available:
        print("\n📷 相机位姿指标:")
        print(f"  {'指标':<25} {'数值':>12}")
        print(f"  {'-'*40}")
        for k in pose_available:
            unit = "°" if "Rot" in k else ("m" if "Trans" in k else "%")
            print(f"  {k:<25} {metrics[k]:>10.4f} {unit}")

    # 深度估计指标
    depth_keys = ["AbsRel", "SqRel", "RMSE", "RMSE_log", "d1", "d2", "d3"]
    depth_available = [k for k in depth_keys if k in metrics]

    if depth_available:
        print("\n🗺️  深度估计指标（尺度对齐）:")
        print(f"  {'指标':<25} {'数值':>12}")
        print(f"  {'-'*40}")
        for k in depth_available:
            unit = "%" if k.startswith("d") else ""
            fmt = ".2f" if k.startswith("d") else ".4f"
            print(f"  {k:<25} {metrics[k]:>10{fmt}} {unit}")

    raw_depth_keys = ["Raw_AbsRel", "Raw_SqRel", "Raw_RMSE", "Raw_RMSE_log", "Raw_d1", "Raw_d2", "Raw_d3"]
    raw_depth_available = [k for k in raw_depth_keys if k in metrics]

    if raw_depth_available:
        print("\n🗺️  深度估计指标（未尺度对齐）:")
        print(f"  {'指标':<25} {'数值':>12}")
        print(f"  {'-'*40}")
        for k in raw_depth_available:
            unit = "%" if k.startswith("Raw_d") else ""
            fmt = ".2f" if k.startswith("Raw_d") else ".4f"
            print(f"  {k:<25} {metrics[k]:>10{fmt}} {unit}")

    if "Depth_Align_Scale" in metrics:
        print(f"\n  Depth_Align_Scale: {metrics['Depth_Align_Scale']:.4f}")

    print(f"{'='*60}\n")
