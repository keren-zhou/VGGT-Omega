#!/usr/bin/env bash
set -euo pipefail

DATAROOT="${DATAROOT:-/data/nuscenes}"
BASE_CKPT="${BASE_CKPT:-checkpoints/vggt_omega_1b_512.pt}"
BEST_CKPT="${BEST_CKPT:-checkpoints/finetuned_nuscenes_heads_3ep_4gpu/best.pt}"
OUT_ROOT="${OUT_ROOT:-outputs/base_vs_best_val_vis}"
MAX_SCENES="${MAX_SCENES:-2}"
NUM_FRAMES="${NUM_FRAMES:-10}"
CAMERA="${CAMERA:-CAM_FRONT}"
DEVICE="${DEVICE:-cuda}"
BASE_LOG="$OUT_ROOT/base_inference.log"
BEST_LOG="$OUT_ROOT/best_inference.log"

mkdir -p "$OUT_ROOT"

COMMON_ARGS=(
  --dataroot "$DATAROOT"
  --version v1.0-trainval
  --split val
  --camera "$CAMERA"
  --num_frames "$NUM_FRAMES"
  --max_scenes "$MAX_SCENES"
  --device "$DEVICE"
  --diagnostic_vis
)

echo "==> Evaluating base model"
python scripts/run_inference_nuscenes.py \
  --checkpoint "$BASE_CKPT" \
  --output_dir "$OUT_ROOT/base" \
  "${COMMON_ARGS[@]}" 2>&1 | tee "$BASE_LOG"

echo "==> Evaluating best finetuned model"
python scripts/run_inference_nuscenes.py \
  --checkpoint "$BEST_CKPT" \
  --output_dir "$OUT_ROOT/best" \
  "${COMMON_ARGS[@]}" 2>&1 | tee "$BEST_LOG"

echo "==> Done"
echo "Base output: $OUT_ROOT/base"
echo "Best output: $OUT_ROOT/best"
echo "Base log: $BASE_LOG"
echo "Best log: $BEST_LOG"
echo
echo "Each scene contains:"
echo "  <scene>_depth_raw_XXX.png      raw model depth, fixed 0.5-80m color scale"
echo "  <scene>_depth_aligned_XXX.png  LiDAR median scale-aligned depth, fixed 0.5-80m color scale"
echo "  <scene>_trajectory.png         camera pose diagnostics"
