#!/usr/bin/env bash
set -euo pipefail

FASTGS5_ROOT="/home/yc8786/data4t/Yang/Skyfall-fastGS5"
SKYFALL_GS_ROOT="/home/yc8786/data4t/Yang/Experiment_skyfall/Skyfall-GS"

FASTGS5_PY="/home/yc8786/miniforge3/envs/skyfall_fastgs/bin/python"
SKYFALL_GS_PY="/home/yc8786/data4t/miniforge3/envs/skyfall-gs/bin/python"

timestamp() {
  date "+%Y-%m-%d %H:%M:%S %Z"
}

echo "[$(timestamp)] Starting fastgs5 train_60 batch"
cd "$FASTGS5_ROOT"
"$FASTGS5_PY" scripts/run_train60_fastgs5_dual_gpu.py

echo "[$(timestamp)] fastgs5 train_60 batch finished"
echo "[$(timestamp)] Starting Skyfall-GS train_60 batch"
cd "$SKYFALL_GS_ROOT"
"$SKYFALL_GS_PY" scripts/run_train60_dual_gpu.py

echo "[$(timestamp)] Skyfall-GS train_60 batch finished"
