#!/bin/bash
# =============================================================================
# VGGT-Omega 模型权重下载脚本
# 下载地址：https://huggingface.co/facebook/VGGT-Omega
#
# 前提条件：
# 1. 需先在 https://huggingface.co/facebook/VGGT-Omega 申请访问权限
# 2. 安装 huggingface_hub: pip install huggingface_hub
# 3. 登录：hf auth login
# =============================================================================

set -e

CHECKPOINT_DIR="./checkpoints"
MODEL_REPO="facebook/VGGT-Omega"
MODEL_FILE="vggt_omega_1b_512.pt"

mkdir -p "${CHECKPOINT_DIR}"

echo "============================================="
echo " VGGT-Omega 权重下载脚本"
echo "============================================="
echo "目标目录: ${CHECKPOINT_DIR}"
echo ""
echo ">> 如果还没登录，请先运行："
echo "   hf auth login"
echo ""

echo ">> 下载 ${MODEL_FILE} ..."
hf download \
    "${MODEL_REPO}" \
    "${MODEL_FILE}" \
    --local-dir "${CHECKPOINT_DIR}"

echo ""
if [ -f "${CHECKPOINT_DIR}/${MODEL_FILE}" ]; then
    FILE_SIZE=$(du -sh "${CHECKPOINT_DIR}/${MODEL_FILE}" | cut -f1)
    echo "✓ 下载完成：${CHECKPOINT_DIR}/${MODEL_FILE}  (${FILE_SIZE})"
else
    echo "✗ 文件不存在，下载可能失败！"
    exit 1
fi

echo ""
echo "============================================="
echo " 使用方法"
echo "============================================="
echo "python scripts/run_inference_nuscenes.py \\"
echo "    --checkpoint ${CHECKPOINT_DIR}/${MODEL_FILE} \\"
echo "    --dataroot /data/nuscenes \\"
echo "    --version v1.0-mini"
echo "============================================="
