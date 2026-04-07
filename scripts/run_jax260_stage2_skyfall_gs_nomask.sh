#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/yc8786/miniforge3/envs/skyfall_fastgs/bin/python"

cd "${REPO_ROOT}"

OUTPUT_DIR="./outputs/experiment_train60_fastgs5/JAX_260/stage2_skyfall_gs_nomask_from_stage1_base"
LOG_PATH="${OUTPUT_DIR}/run_stage2.log"
MPL_CONFIG_DIR="${OUTPUT_DIR}/.mplconfig"
XDG_CACHE_DIR="${OUTPUT_DIR}/.cache"
TMP_DIR="${OUTPUT_DIR}/tmp"

mkdir -p "${OUTPUT_DIR}" "${MPL_CONFIG_DIR}" "${XDG_CACHE_DIR}" "${TMP_DIR}"

nohup env \
  CUDA_VISIBLE_DEVICES=1 \
  MPLCONFIGDIR="${MPL_CONFIG_DIR}" \
  XDG_CACHE_HOME="${XDG_CACHE_DIR}" \
  TMPDIR="${TMP_DIR}" \
  "${PYTHON_BIN}" train.py \
  -s ./data/datasets_JAX/JAX_260/ \
  -m "${OUTPUT_DIR}" \
  --start_checkpoint ./outputs/experiment_train60_fastgs5/JAX_260/stage1_base/chkpnt30000.pth \
  --iterative_datasets_update \
  --eval \
  --port 6211 \
  --kernel_size 0.1 \
  --resolution 1 \
  --sh_degree 1 \
  --appearance_enabled \
  --lambda_depth 0 \
  --lambda_opacity 0 \
  --idu_opacity_reset_interval 5000 \
  --idu_refine \
  --idu_num_samples_per_view 2 \
  --densify_grad_threshold 0.0002 \
  --idu_num_cams 6 \
  --idu_use_flow_edit \
  --idu_render_size 1024 \
  --idu_flow_edit_n_min 4 \
  --idu_flow_edit_n_max 10 \
  --idu_grid_size 3 \
  --idu_grid_width 512 \
  --idu_grid_height 512 \
  --idu_episode_iterations 10000 \
  --idu_iter_full_train 0 \
  --idu_opacity_cooling_iterations 500 \
  --lambda_pseudo_depth 0.5 \
  --idu_densify_until_iter 9000 \
  --idu_train_ratio 0.75 \
  > "${LOG_PATH}" 2>&1 &

TRAIN_PID=$!
echo "${TRAIN_PID}" > "${OUTPUT_DIR}/train.pid"

printf 'Started JAX_260 stage2 Skyfall-GS nomask run. PID=%s log=%s\n' "${TRAIN_PID}" "${LOG_PATH}"
