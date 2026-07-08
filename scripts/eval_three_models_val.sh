#!/usr/bin/env bash
set -euo pipefail

DATAROOT="${DATAROOT:-/data/nuscenes}"
DEVICE="${DEVICE:-cuda}"
CAMERA="${CAMERA:-CAM_FRONT}"
NUM_FRAMES="${NUM_FRAMES:-10}"

run_eval() {
  local name="$1"
  local checkpoint="$2"
  local max_scenes="$3"
  local output_dir="$4"
  shift 4

  mkdir -p "${output_dir}"
  echo "[$(date '+%F %T')] ${name}"
  echo "  checkpoint: ${checkpoint}"
  echo "  output_dir: ${output_dir}"

  python scripts/run_inference_nuscenes.py \
    --checkpoint "${checkpoint}" \
    --dataroot "${DATAROOT}" \
    --version v1.0-trainval \
    --split val \
    --camera "${CAMERA}" \
    --num_frames "${NUM_FRAMES}" \
    ${max_scenes:+--max_scenes "${max_scenes}"} \
    --output_dir "${output_dir}" \
    --eval_depth \
    --device "${DEVICE}" \
    "$@" 2>&1 | tee "${output_dir}/run.log"
}

run_eval \
  "pretrained val-5 with visualizations" \
  "checkpoints/vggt_omega_1b_512.pt" \
  "5" \
  "outputs/eval_pretrained_val_5" \
  --save_depth_vis \
  --save_trajectory

run_eval \
  "finetuned best val-5 with visualizations" \
  "checkpoints/finetuned_trainval_v2_frozen/best.pt" \
  "5" \
  "outputs/eval_finetuned_best_val_5" \
  --save_depth_vis \
  --save_trajectory

run_eval \
  "finetuned epoch-10 val-5 with visualizations" \
  "checkpoints/finetuned_trainval_v2_frozen/epoch_010.pt" \
  "5" \
  "outputs/eval_finetuned_epoch10_val_5" \
  --save_depth_vis \
  --save_trajectory

run_eval \
  "pretrained full val metrics only" \
  "checkpoints/vggt_omega_1b_512.pt" \
  "" \
  "outputs/eval_pretrained_val_full" \
  --no_save_depth_vis \
  --no_save_trajectory

run_eval \
  "finetuned best full val metrics only" \
  "checkpoints/finetuned_trainval_v2_frozen/best.pt" \
  "" \
  "outputs/eval_finetuned_best_val_full" \
  --no_save_depth_vis \
  --no_save_trajectory

run_eval \
  "finetuned epoch-10 full val metrics only" \
  "checkpoints/finetuned_trainval_v2_frozen/epoch_010.pt" \
  "" \
  "outputs/eval_finetuned_epoch10_val_full" \
  --no_save_depth_vis \
  --no_save_trajectory

echo "[$(date '+%F %T')] all evaluations finished"
