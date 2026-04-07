#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "usage: $0 <pid> <output_dir> <gpu_index> [interval_sec]" >&2
  exit 1
fi

PID="$1"
OUTPUT_DIR="$2"
GPU_INDEX="$3"
INTERVAL="${4:-30}"
LOG_FILE="${OUTPUT_DIR}/run_stage2_live.log"

mkdir -p "$OUTPUT_DIR"

timestamp() {
  date '+%Y-%m-%d %H:%M:%S'
}

log_line() {
  printf '[%s] %s\n' "$(timestamp)" "$*" >>"$LOG_FILE"
}

extract_latest_json_value() {
  local pattern="$1"
  local file="$2"
  if [ ! -f "$file" ]; then
    return 0
  fi
  rg -n "\"${pattern}\"" "$file" | tail -n 1 | sed -E 's/^[0-9]+:[[:space:]]*"[^"]+": ?//; s/[",]//g'
}

log_line "monitor_start pid=${PID} gpu=${GPU_INDEX} interval_sec=${INTERVAL}"

while kill -0 "$PID" 2>/dev/null; do
  PS_LINE="$(ps -p "$PID" -o pid=,etime=,pcpu=,pmem=,rss=,state=,cmd= 2>/dev/null | sed 's/^[[:space:]]*//')"
  if [ -z "$PS_LINE" ]; then
    log_line "process_missing pid=${PID}"
    break
  fi

  GPU_LINE="$(nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sed -n "$((GPU_INDEX + 1))p" | sed 's/^[[:space:]]*//')"
  if [ -z "$GPU_LINE" ]; then
    GPU_LINE="gpu_unavailable"
  fi

  LATEST_CKPT="$(find "$OUTPUT_DIR" -maxdepth 1 -type f -name 'chkpnt*.pth' | sort | tail -n 1)"
  if [ -n "$LATEST_CKPT" ]; then
    LATEST_CKPT="$(basename "$LATEST_CKPT")"
  else
    LATEST_CKPT="none"
  fi

  CURRICULUM_JSON="${OUTPUT_DIR}/idu_curriculum/adaptive_curriculum.json"
  LATEST_EPISODE="$(extract_latest_json_value "episode_index" "$CURRICULUM_JSON")"
  LATEST_ELEVATION="$(extract_latest_json_value "elevation" "$CURRICULUM_JSON")"
  LATEST_RADIUS="$(extract_latest_json_value "radius" "$CURRICULUM_JSON")"
  LATEST_CAMERA_HEIGHT="$(extract_latest_json_value "camera_height" "$CURRICULUM_JSON")"

  log_line "process=${PS_LINE}"
  log_line "gpu=${GPU_LINE}"
  log_line "latest_checkpoint=${LATEST_CKPT}"
  if [ -f "$CURRICULUM_JSON" ]; then
    log_line "curriculum episode=${LATEST_EPISODE:-unknown} elevation=${LATEST_ELEVATION:-unknown} radius=${LATEST_RADIUS:-unknown} camera_height=${LATEST_CAMERA_HEIGHT:-unknown}"
  else
    log_line "curriculum pending"
  fi

  sleep "$INTERVAL"
done

log_line "monitor_exit pid=${PID}"
