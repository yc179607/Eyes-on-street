#!/usr/bin/env bash
set -euo pipefail

MAR88_PID="${1:-}"
GPU_ID="${2:-0}"

if [[ -z "${MAR88_PID}" ]]; then
  echo "Usage: $0 <mar88_pid> [gpu_id]" >&2
  exit 1
fi

REPO_ROOT="/home/yc8786/data4t/Yang/Skyfall-fastGS5"
PYTHON_BIN="/home/yc8786/miniforge3/envs/skyfall_fastgs/bin/python"
STAGE2_DIR="${REPO_ROOT}/outputs/experiment_output/Port Authority Bus Terminal/stage2_qwen_only"
LOG_PATH="${STAGE2_DIR}/run_stage2.log"
DATASET_PATH="/data/data_4t/Yang/Skyfall-fastGS5/data/Port Authority Bus Terminal"
OUTPUT_PATH="/data/data_4t/Yang/Skyfall-fastGS5/outputs/experiment_output/Port Authority Bus Terminal/stage2_qwen_only"
CKPT_PATH="/data/data_4t/Yang/Skyfall-fastGS5/outputs/experiment_output/Port Authority Bus Terminal/stage1_base/chkpnt30000.pth"
QWEN_PATH="/data/data_4t/Yang/Skyfall-fastGS5/models/Qwen2.5-VL-3B"
SAM2_CONFIG="/home/yc8786/Documents/SeeUnsafe/segment-anything-2/sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT="/home/yc8786/Documents/SeeUnsafe/segment-anything-2/checkpoints/sam2.1_hiera_large.pt"

echo "[wait] waiting for Mar88 pid ${MAR88_PID} to exit..."
while kill -0 "${MAR88_PID}" 2>/dev/null; do
  sleep 10
done
echo "[wait] Mar88 pid ${MAR88_PID} finished. Launching Port Authority on GPU ${GPU_ID}."

cd "${REPO_ROOT}"
rm -rf "${STAGE2_DIR}"
mkdir -p "${STAGE2_DIR}"

STAMP="$(date '+%Y-%m-%d %H:%M:%S %Z')"
CMD=(
  "${PYTHON_BIN}" train.py
  -s "${DATASET_PATH}"
  -m "${OUTPUT_PATH}"
  --start_checkpoint "${CKPT_PATH}"
  --iterative_datasets_update
  --eval
  --port 6412
  --kernel_size 0.1
  --resolution 1
  --sh_degree 1
  --appearance_enabled
  --lambda_depth 0.1
  --lambda_opacity 0
  --idu_refine
  --idu_use_flow_edit
  --idu_model_type FLUX
  --idu_curriculum_mode adaptive
  --idu_adaptive_num_episodes 4
  --idu_adaptive_direction high_to_low
  --idu_adaptive_start_elevation_target 25
  --idu_adaptive_elevation_max 45
  --idu_adaptive_orbit_xy_radius_ratio 0.9
  --idu_adaptive_target_grid
  --idu_adaptive_target_scale_min 0.55
  --idu_adaptive_target_scale_max 0.75
  --idu_episode_iterations 4000
  --idu_densify_until_iter 1000
  --idu_train_ratio 0.5
  --idu_num_cams 8
  --idu_num_samples_per_view 2
  --idu_render_size 1024
  --idu_grid_size 2
  --idu_flow_edit_n_min 2
  --idu_flow_edit_n_max 5
  --road_preserve_enabled
  --road_global_freeze_full_road
  --road_prior_extract_enabled
  --road_prior_use_qwen_gdino_sam
  --road_prior_use_qwen_boxes_only
  --road_prior_qwen_model_path "${QWEN_PATH}"
  --road_prior_qwen_box_description "overpass interchange, ramps, and all connected road surfaces"
  --road_prior_manual_road_prompt "overpass . elevated road . approach road . ramp . road surface . drivable pavement ."
  --road_prior_manual_lane_prompt "lane marking . lane line . yellow road marking . white road marking . road marking . crosswalk . road arrow ."
  --no_road_preserve_lane_only
  --road_prior_sam2_config "${SAM2_CONFIG}"
  --road_prior_sam2_checkpoint "${SAM2_CKPT}"
  --road_prior_num_views 4
  --road_prior_tile_overlap_ratio 0.2
  --road_prior_multiview_min_support 1
  --road_prior_mask_dilation 4
  --road_prior_sam2_clip_to_box
  --road_prior_force_sam_masks_only
)

{
  echo
  echo "[${STAMP}] Port Authority Bus Terminal:stage2 (auto-after-Mar88)"
  printf '%q ' "${CMD[@]}"
  echo
  echo
} > "${LOG_PATH}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${CMD[@]}" >> "${LOG_PATH}" 2>&1
