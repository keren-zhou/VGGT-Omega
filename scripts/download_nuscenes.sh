#!/bin/bash
# =============================================================================
# nuScenes 数据集下载脚本
# 官网：https://www.nuscenes.org/nuscenes
#
# 前提条件：
# 1. 在 https://www.nuscenes.org/sign-up 注册账号（免费）
# 2. 同意数据使用条款
# 3. 获取下载链接（登录后在 Download 页面）
#
# 数据集说明：
# - v1.0-mini: 约 4GB，10个场景，适合快速实验  ← 我们使用这个
# - v1.0-trainval: 约 300GB，完整训练集
# - v1.0-test: 约 36GB，测试集
# =============================================================================

set -e

# --- 配置区（根据你的服务器环境修改）---
DATA_DIR="/data/nuscenes"          # 数据存放目录（按需修改）
NUSCENES_VERSION="v1.0-mini"

echo "============================================="
echo " nuScenes 数据集下载说明"
echo "============================================="
echo ""
echo "nuScenes 数据集需要在官网注册后才能下载。"
echo "请按照以下步骤操作："
echo ""
echo "步骤 1: 注册账号"
echo "  https://www.nuscenes.org/sign-up"
echo ""
echo "步骤 2: 下载 mini 数据集"
echo "  登录后访问: https://www.nuscenes.org/nuscenes"
echo "  点击 'Download' -> 选择 'v1.0-mini'"
echo ""
echo "  或使用以下命令（需要你的 nuScenes cookie/token）："
echo ""

# --- 方法一：wget 直链下载（需要登录后获取实际下载链接）---
echo "  [方法一] wget 直链（登录后在官网 Download 页面获取真实链接）:"
echo "  wget -O /tmp/v1.0-mini.tgz <YOUR_DOWNLOAD_LINK_HERE>"
echo ""

# --- 方法二：使用 aws s3（nuScenes 提供 S3 路径给注册用户）---
echo "  [方法二] AWS S3 下载（注册后 nuScenes 会提供 S3 access）:"
echo "  aws s3 cp s3://nuScenes/v1.0/v1.0-mini.tgz /tmp/ --no-sign-request"
echo ""

# --- 方法三：使用 nuscenes-devkit 工具 ---
echo "  [方法三] 使用 Python 下载工具:"
echo "  pip install nuscenes-devkit"
echo ""

echo "============================================="
echo " 数据集解压和安装（下载后运行）"
echo "============================================="

# 如果已有下载好的文件，运行以下部分
TARBALL_PATH="/tmp/v1.0-mini.tgz"  # 修改为你的实际下载路径

echo ""
echo "# 创建数据目录"
echo "mkdir -p ${DATA_DIR}"
echo ""
echo "# 解压数据集"
echo "tar -xzf ${TARBALL_PATH} -C ${DATA_DIR}"
echo ""
echo "# 验证目录结构"
echo "ls ${DATA_DIR}"
echo "# 应包含: maps/ samples/ sweeps/ v1.0-mini/"

# --- 实际执行部分（如果文件已存在则自动解压）---
if [ -f "${TARBALL_PATH}" ]; then
    echo ""
    echo "检测到文件 ${TARBALL_PATH}，开始解压..."
    mkdir -p "${DATA_DIR}"
    tar -xzf "${TARBALL_PATH}" -C "${DATA_DIR}"
    echo "✓ 解压完成！"
    
    # 验证目录结构
    echo ""
    echo "验证目录结构："
    ls -la "${DATA_DIR}/"
else
    echo ""
    echo "提示: 请先下载文件到 ${TARBALL_PATH}"
    echo "      然后重新运行此脚本，将自动完成解压。"
fi

echo ""
echo "============================================="
echo " 安装 nuScenes Python SDK"
echo "============================================="
echo ""
echo "pip install nuscenes-devkit"
echo ""

# 自动安装 SDK
if command -v pip &> /dev/null; then
    echo ">> 正在安装 nuscenes-devkit..."
    pip install nuscenes-devkit
    echo "✓ nuscenes-devkit 安装完成！"
fi

echo ""
echo "============================================="
echo " 验证安装"
echo "============================================="
echo ""
echo "python -c \""
echo "from nuscenes.nuscenes import NuScenes"
echo "nusc = NuScenes(version='v1.0-mini', dataroot='${DATA_DIR}', verbose=True)"
echo "print(f'场景数量: {len(nusc.scene)}')"
echo "print(f'样本数量: {len(nusc.sample)}')"
echo "\""

echo ""
echo "============================================="
echo " 预期目录结构"
echo "============================================="
echo ""
echo "${DATA_DIR}/"
echo "├── maps/              # 地图文件"
echo "├── samples/           # 关键帧传感器数据"
echo "│   ├── CAM_BACK/      # 后置相机"
echo "│   ├── CAM_BACK_LEFT/"
echo "│   ├── CAM_BACK_RIGHT/"
echo "│   ├── CAM_FRONT/     # 前视相机（主要使用）"
echo "│   ├── CAM_FRONT_LEFT/"
echo "│   ├── CAM_FRONT_RIGHT/"
echo "│   └── LIDAR_TOP/     # 激光雷达"
echo "├── sweeps/            # 非关键帧（高频）数据"
echo "└── v1.0-mini/         # 元数据 JSON 文件"
echo "    ├── calibrated_sensor.json   # 传感器标定（内参+外参）"
echo "    ├── ego_pose.json            # 自车位姿（GPS/IMU）"
echo "    ├── sample.json              # 关键帧信息"
echo "    ├── sample_data.json         # 传感器数据记录"
echo "    ├── scene.json               # 场景信息"
echo "    └── ..."
echo ""
echo "配置完成后，使用以下路径运行脚本："
echo "  --dataroot ${DATA_DIR}"
echo "  --version v1.0-mini"
