#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/yc8786/miniforge3/envs/skyfall_fastgs/bin/python"
MONITOR_SCRIPT="${REPO_ROOT}/scripts/monitor_stage2_live.sh"

launch_scene() {
  local scene_id="$1"
  local gpu_id="$2"
  local port="$3"
  local output_dir="${REPO_ROOT}/outputs/experiment_train60_fastgs5/${scene_id}/stage2_adaptive_qwen_only_jax_high2low_fixedgrid_laneonly_e6000_to80000"
  local dataset_dir="/home/yc8786/data4t/Yang/Skyfall-GS_edit/data/datasets_JAX/${scene_id}"
  local start_ckpt="${REPO_ROOT}/outputs/experiment_train60_fastgs5/${scene_id}/stage1_base/chkpnt30000.pth"
  local mpl_config_dir="${output_dir}/.mplconfig"
  local xdg_cache_dir="${output_dir}/.cache"
  local tmp_dir="${output_dir}/tmp"

  mkdir -p "${output_dir}"
  mkdir -p "${mpl_config_dir}" "${xdg_cache_dir}" "${tmp_dir}"

  nohup env \
    CUDA_VISIBLE_DEVICES="${gpu_id}" \
    MPLCONFIGDIR="${mpl_config_dir}" \
    XDG_CACHE_HOME="${xdg_cache_dir}" \
    TMPDIR="${tmp_dir}" \
    "${PYTHON_BIN}" "${REPO_ROOT}/train.py" \
    -s "${dataset_dir}" \
    -m "${output_dir}" \
    --start_checkpoint "${start_ckpt}" \
    --iterative_datasets_update \
    --eval \
    --port "${port}" \
    --kernel_size 0.1 \
    --resolution 1 \
    --sh_degree 1 \
    --appearance_enabled \
    --datasets_type jax_v1 \
    --lambda_depth 0.1 \
    --lambda_opacity 0 \
    --opacity_reset_interval 10000000 \
    --idu_opacity_reset_interval 5000 \
    --idu_refine \
    --idu_use_flow_edit \
    --idu_model_type FLUX \
    --idu_curriculum_mode adaptive \
    --idu_num_samples_per_view 2 \
    --densify_grad_threshold 0.0002 \
    --idu_num_cams 6 \
    --idu_render_size 1024 \
    --idu_flow_edit_n_min 2 \
    --idu_flow_edit_n_max 5 \
    --idu_flow_edit_n_max_end 5 \
    --idu_grid_size 3 \
    --idu_grid_width 512 \
    --idu_grid_height 512 \
    --idu_force_target_z_zero \
    --idu_force_origin_target_grid \
    --idu_episode_iterations 6000 \
    --idu_iter_full_train 0 \
    --idu_opacity_cooling_iterations 500 \
    --lambda_pseudo_depth 0.5 \
    --idu_densify_until_iter 1000 \
    --idu_train_ratio 0.50 \
    --road_preserve_enabled \
    --road_global_freeze_full_road \
    --road_prior_extract_enabled \
    --road_prior_use_qwen_gdino_sam \
    --road_prior_use_qwen_boxes_only \
    --road_prior_manual_road_prompt "road . street . intersection . road junction . connected roadway . asphalt road . road surface . drivable pavement ." \
    --road_prior_manual_lane_prompt "lane marking . lane line . lane boundary . lane divider . white road marking . yellow road marking . dashed lane line . solid lane line . double yellow line . stop line . crosswalk . pedestrian crossing . road arrow . turn arrow . directional arrow . channelizing marking . zebra marking . roadway marking . traffic lane marking ." \
    --road_prior_grounding_dino_config "${REPO_ROOT}/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
    --road_prior_grounding_dino_checkpoint "${REPO_ROOT}/groundingdino_swint_ogc.pth" \
    --road_prior_sam2_config "/home/yc8786/Documents/SeeUnsafe/segment-anything-2/sam2/configs/sam2_1_hiera_l.yaml" \
    --road_prior_sam2_checkpoint "/home/yc8786/Documents/SeeUnsafe/segment-anything-2/checkpoints/sam2.1_hiera_large.pt" \
    --road_prior_qwen_model_path "${REPO_ROOT}/models/Qwen2.5-VL-3B" \
    --road_prior_qwen_box_description "full road surface and connected roadway" \
    --road_prior_num_views 4 \
    --road_prior_tile_overlap_ratio 0.2 \
    --road_prior_multiview_min_support 1 \
    --road_prior_mask_dilation 4 \
    --road_prior_sam2_clip_to_box \
    --road_prior_force_sam_masks_only \
    --test_iterations 80000 \
    --save_iterations 36000 42000 48000 54000 60000 66000 72000 78000 80000 \
    --checkpoint_iterations 36000 42000 48000 54000 60000 66000 72000 78000 80000 \
    --idu_adaptive_num_episodes 9 \
    --idu_episode_iteration_schedule 6000,6000,6000,6000,6000,6000,6000,6000,2000 \
    --idu_adaptive_direction high_to_low \
    --idu_adaptive_start_elevation_target 25 \
    --idu_adaptive_elevation_max 45 \
    --idu_adaptive_orbit_xy_radius_ratio 0.9 \
    --idu_adaptive_target_grid \
    --idu_adaptive_target_scale_min 0.55 \
    --idu_adaptive_target_scale_max 0.75 \
    > "${output_dir}/run_stage2.log" 2>&1 &

  local train_pid=$!
  echo "${train_pid}" > "${output_dir}/train.pid"

  nohup bash "${MONITOR_SCRIPT}" "${train_pid}" "${output_dir}" "${gpu_id}" 30 \
    > "${output_dir}/monitor_stdout.log" 2>&1 &

  local monitor_pid=$!
  echo "${monitor_pid}" > "${output_dir}/monitor.pid"

  printf '%s train_pid=%s monitor_pid=%s output_dir=%s\n' "${scene_id}" "${train_pid}" "${monitor_pid}" "${output_dir}"
}

launch_scene "JAX_004" "0" "6713"
launch_scene "JAX_260" "1" "6813"
