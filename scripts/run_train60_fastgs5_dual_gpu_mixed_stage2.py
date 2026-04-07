#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/yc8786/data4t/Yang/Experiment_skyfall/data/train_60")
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiment_train60_fastgs5"

PYTHON_BIN = Path.home() / "miniforge3" / "envs" / "skyfall_fastgs" / "bin" / "python"
SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"
GROUNDING_DINO_ROOT = REPO_ROOT / "GroundingDINO"
GDINO_CONFIG = GROUNDING_DINO_ROOT / "groundingdino/config/GroundingDINO_SwinT_OGC.py"
GDINO_CKPT = REPO_ROOT / "groundingdino_swint_ogc.pth"
QWEN_MODEL = REPO_ROOT / "models" / "Qwen2.5-VL-3B"

PRINT_LOCK = threading.Lock()
SUMMARY_LOCK = threading.Lock()

MASK_MODE_AUTO = "auto"
MASK_MODE_LANE_PRIMARY = "lane_primary"
MASK_MODE_FULL_SURFACE = "full_surface"

PRIOR_MODE_DIRECT_GDINO_SAM = "direct_gdino_sam"
PRIOR_MODE_QWEN_GDINO_SAM = "qwen_gdino_sam"

BRIDGE_PROMPT_KEYWORDS = (
    "bridge",
    "bridge deck",
    "brooklyn bridge",
    "overpass",
    "elevated road",
    "viaduct",
    "flyover",
    "ramp",
)

COMMON_LANE_PROMPT = (
    "lane marking . lane line . lane boundary . lane divider . "
    "white road marking . yellow road marking . dashed lane line . solid lane line . "
    "double yellow line . stop line . crosswalk . pedestrian crossing . "
    "road arrow . turn arrow . directional arrow . channelizing marking . "
    "zebra marking . roadway marking . traffic lane marking ."
)
COMMON_QWEN_PROMPT = (
    "drivable road surface only, streets, road segments, intersections, crossroads, "
    "exclude buildings, rooftops, sidewalks, plazas, and parking lots"
)
COMMON_ROAD_PROMPT = (
    "road . street . intersection . crossroads . asphalt road . drivable pavement ."
)


@dataclass(frozen=True)
class SceneSpec:
    dataset_dir: str
    qwen_prompt: str
    manual_road_prompt: str
    manual_lane_prompt: str = COMMON_LANE_PROMPT
    stage2_elevation_max: float = 45.0
    stage2_mask_mode: str = MASK_MODE_AUTO
    stage2_prior_mode: str = PRIOR_MODE_DIRECT_GDINO_SAM


SCENES: Sequence[SceneSpec] = (
    SceneSpec(
        dataset_dir="Lafayette_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
        stage2_prior_mode=PRIOR_MODE_DIRECT_GDINO_SAM,
    ),
    # SceneSpec(
    #     dataset_dir="Unionsqurare_train",
    #     qwen_prompt=COMMON_QWEN_PROMPT,
    #     manual_road_prompt=COMMON_ROAD_PROMPT,
    #     stage2_prior_mode=PRIOR_MODE_DIRECT_GDINO_SAM,
    # ),
    # SceneSpec(
    #     dataset_dir="80Jamica_train",
    #     qwen_prompt=COMMON_QWEN_PROMPT,
    #     manual_road_prompt=COMMON_ROAD_PROMPT,
    #     stage2_prior_mode=PRIOR_MODE_DIRECT_GDINO_SAM,
    # ),
    # SceneSpec(
    #     dataset_dir="Mar28_train",
    #     qwen_prompt=COMMON_QWEN_PROMPT,
    #     manual_road_prompt=COMMON_ROAD_PROMPT,
    #     stage2_prior_mode=PRIOR_MODE_DIRECT_GDINO_SAM,
    # ),
    # SceneSpec(
    #     dataset_dir="BusTerminal_train",
    #     qwen_prompt="curved overpass interchange, ramps, and connected roadway",
    #     manual_road_prompt="curved overpass . overpass . elevated road . ramp . road surface . drivable pavement .",
    #     manual_lane_prompt=(
    #         "lane marking . lane line . white road marking . yellow road marking . "
    #         "road marking . crosswalk . road arrow ."
    #     ),
    #     stage2_mask_mode=MASK_MODE_FULL_SURFACE,
    #     stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
    # ),
    # SceneSpec(
    #     dataset_dir="Qbridge_train",
    #     qwen_prompt="Brooklyn Bridge or bridge",
    #     manual_road_prompt="Brooklyn Bridge . bridge . bridge deck . elevated road . road surface . drivable pavement .",
    #     manual_lane_prompt="lane marking . lane line . white road marking . yellow road marking . road marking .",
    #     stage2_mask_mode=MASK_MODE_FULL_SURFACE,
    #     stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
    # ),
)


def resolve_stage2_mask_mode(spec: SceneSpec) -> str:
    if spec.stage2_mask_mode in (MASK_MODE_LANE_PRIMARY, MASK_MODE_FULL_SURFACE):
        return spec.stage2_mask_mode

    prompt_text = " ".join((spec.qwen_prompt, spec.manual_road_prompt)).lower()
    if any(keyword in prompt_text for keyword in BRIDGE_PROMPT_KEYWORDS):
        return MASK_MODE_FULL_SURFACE
    return MASK_MODE_LANE_PRIMARY


def stage2_output_name(spec: SceneSpec) -> str:
    mask_mode = resolve_stage2_mask_mode(spec)
    if mask_mode == MASK_MODE_FULL_SURFACE:
        return "stage2_full_mask"
    if spec.stage2_prior_mode == PRIOR_MODE_DIRECT_GDINO_SAM:
        return "stage2_lane_primary_gdino_sam"
    return "stage2_lane_primary"


def log(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def command_to_string(cmd: Sequence[str]) -> str:
    return shlex.join([str(part) for part in cmd])


def build_env(gpu: int) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    old_pythonpath = env.get("PYTHONPATH", "")
    pythonpath_parts = [str(SAM2_ROOT), str(GROUNDING_DINO_ROOT)]
    if old_pythonpath:
        pythonpath_parts.append(old_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    return env


def run_command(cmd: Sequence[str], env: Dict[str, str], log_path: Path, label: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"\n[{stamp}] {label}\n{command_to_string(cmd)}\n\n")

    log(f"[{label}] start")
    process = subprocess.Popen(
        [str(part) for part in cmd],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    with open(log_path, "a", encoding="utf-8") as handle:
        for line in process.stdout:
            handle.write(line)

    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"{label} failed with exit code {return_code}. See {log_path}")
    log(f"[{label}] done")


def stage1_command(spec: SceneSpec, output_dir: Path, port: int) -> List[str]:
    source_dir = DATA_ROOT / spec.dataset_dir
    return [
        str(PYTHON_BIN),
        "train.py",
        "-s",
        str(source_dir),
        "-m",
        str(output_dir),
        "--iterations",
        "30000",
        "--eval",
        "--port",
        str(port),
        "--kernel_size",
        "0.1",
        "--resolution",
        "1",
        "--sh_degree",
        "1",
        "--appearance_enabled",
        "--lambda_depth",
        "0",
        "--lambda_opacity",
        "10",
        "--densify_from_iter",
        "1000",
        "--densify_until_iter",
        "21000",
        "--densification_interval",
        "100",
        "--densify_grad_threshold",
        "0.0001",
        "--lambda_pseudo_depth",
        "0.5",
        "--start_sample_pseudo",
        "1000",
        "--end_sample_pseudo",
        "21000",
        "--size_threshold",
        "20",
        "--scaling_lr",
        "0.001",
        "--rotation_lr",
        "0.001",
        "--opacity_reset_interval",
        "3000",
        "--sample_pseudo_interval",
        "10",
        "--test_iterations",
        "30000",
        "--save_iterations",
        "30000",
        "--checkpoint_iterations",
        "30000",
    ]


def stage2_command(spec: SceneSpec, stage1_ckpt: Path, output_dir: Path, port: int) -> List[str]:
    source_dir = DATA_ROOT / spec.dataset_dir
    mask_mode = resolve_stage2_mask_mode(spec)
    use_lane_primary_mask = mask_mode == MASK_MODE_LANE_PRIMARY

    cmd = [
        str(PYTHON_BIN),
        "train.py",
        "-s",
        str(source_dir),
        "-m",
        str(output_dir),
        "--start_checkpoint",
        str(stage1_ckpt),
        "--iterative_datasets_update",
        "--eval",
        "--port",
        str(port),
        "--kernel_size",
        "0.1",
        "--resolution",
        "1",
        "--sh_degree",
        "1",
        "--appearance_enabled",
        "--lambda_depth",
        "0.1",
        "--lambda_opacity",
        "0",
        "--idu_refine",
        "--idu_use_flow_edit",
        "--idu_model_type",
        "FLUX",
        "--idu_curriculum_mode",
        "adaptive",
        "--idu_adaptive_num_episodes",
        "4",
        "--idu_adaptive_direction",
        "high_to_low",
        "--idu_adaptive_start_elevation_target",
        "25",
        "--idu_adaptive_elevation_max",
        f"{spec.stage2_elevation_max:g}",
        "--idu_adaptive_orbit_xy_radius_ratio",
        "0.9",
        "--idu_adaptive_target_grid",
        "--idu_adaptive_target_scale_min",
        "0.55",
        "--idu_adaptive_target_scale_max",
        "0.75",
        "--idu_episode_iterations",
        "4000",
        "--idu_densify_until_iter",
        "1000",
        "--idu_train_ratio",
        "0.5",
        "--idu_num_cams",
        "8",
        "--idu_num_samples_per_view",
        "2",
        "--idu_render_size",
        "1024",
        "--idu_grid_size",
        "2",
        "--idu_flow_edit_n_min",
        "2",
        "--idu_flow_edit_n_max",
        "5",
        "--road_preserve_enabled",
        "--road_global_freeze_full_road",
        "--road_prior_extract_enabled",
        "--road_prior_manual_road_prompt",
        spec.manual_road_prompt,
        "--road_prior_manual_lane_prompt",
        spec.manual_lane_prompt,
        "--road_prior_grounding_dino_config",
        str(GDINO_CONFIG),
        "--road_prior_grounding_dino_checkpoint",
        str(GDINO_CKPT),
        "--road_prior_sam2_config",
        str(SAM2_CONFIG),
        "--road_prior_sam2_checkpoint",
        str(SAM2_CKPT),
        "--road_prior_num_views",
        "4",
        "--road_prior_tile_overlap_ratio",
        "0.2",
        "--road_prior_multiview_min_support",
        "1",
        "--road_prior_mask_dilation",
        "4",
        "--road_prior_sam2_clip_to_box",
        "--road_prior_force_sam_masks_only",
    ]

    if spec.stage2_prior_mode == PRIOR_MODE_DIRECT_GDINO_SAM:
        cmd.append("--road_prior_use_gdino_sam")
    elif spec.stage2_prior_mode == PRIOR_MODE_QWEN_GDINO_SAM:
        cmd.extend(
            [
                "--road_prior_use_qwen_gdino_sam",
                "--road_prior_qwen_model_path",
                str(QWEN_MODEL),
                "--road_prior_qwen_box_description",
                spec.qwen_prompt,
            ]
        )
    else:
        raise ValueError(f"Unsupported stage2_prior_mode={spec.stage2_prior_mode}")

    if not use_lane_primary_mask:
        if spec.stage2_prior_mode == PRIOR_MODE_QWEN_GDINO_SAM:
            cmd.append("--road_prior_use_qwen_boxes_only")
        cmd.append("--no_road_preserve_lane_only")

    return cmd


def run_scene(spec: SceneSpec, gpu: int, port_base: int, summary: List[Dict[str, str]], failures: List[str]) -> None:
    env = build_env(gpu)
    scene_root = OUTPUT_ROOT / spec.dataset_dir
    stage1_dir = scene_root / "stage1_base"
    stage2_mask_mode = resolve_stage2_mask_mode(spec)
    stage2_dir = scene_root / stage2_output_name(spec)
    stage1_log = stage1_dir / "run_stage1.log"
    stage2_log = stage2_dir / "run_stage2.log"
    stage1_ckpt = stage1_dir / "chkpnt30000.pth"
    stage2_ckpt = stage2_dir / "chkpnt46000.pth"

    try:
        if not stage1_ckpt.exists():
            run_command(
                stage1_command(spec, stage1_dir, port_base + 1),
                env,
                stage1_log,
                f"{spec.dataset_dir}:stage1:gpu{gpu}",
            )
        else:
            log(f"[{spec.dataset_dir}:stage1:gpu{gpu}] skip existing checkpoint {stage1_ckpt}")

        if not stage2_ckpt.exists():
            run_command(
                stage2_command(spec, stage1_ckpt, stage2_dir, port_base + 2),
                env,
                stage2_log,
                f"{spec.dataset_dir}:stage2:gpu{gpu}",
            )
        else:
            log(f"[{spec.dataset_dir}:stage2:gpu{gpu}] skip existing checkpoint {stage2_ckpt}")

        with SUMMARY_LOCK:
            summary.append(
                {
                    "dataset_dir": spec.dataset_dir,
                    "gpu": str(gpu),
                    "stage1_dir": str(stage1_dir),
                    "stage1_checkpoint": str(stage1_ckpt),
                    "stage2_dir": str(stage2_dir),
                    "stage2_checkpoint": str(stage2_ckpt),
                    "stage2_mask_mode": stage2_mask_mode,
                    "stage2_prior_mode": spec.stage2_prior_mode,
                    "prompt": spec.qwen_prompt,
                    "manual_road_prompt": spec.manual_road_prompt,
                    "manual_lane_prompt": spec.manual_lane_prompt,
                }
            )
    except Exception as exc:
        with SUMMARY_LOCK:
            failures.append(f"{spec.dataset_dir}: {exc}")
        log(f"[{spec.dataset_dir}:gpu{gpu}] failed: {exc}")


def worker(
    gpu: int,
    port_base: int,
    work_queue: "queue.Queue[SceneSpec]",
    summary: List[Dict[str, str]],
    failures: List[str],
) -> None:
    while True:
        try:
            spec = work_queue.get_nowait()
        except queue.Empty:
            return
        try:
            run_scene(spec, gpu, port_base, summary, failures)
        finally:
            work_queue.task_done()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run train_60 stage1/stage2 with mixed stage2 priors: "
            "direct GroundingDINO+SAM for road/intersection scenes, "
            "original Qwen+GroundingDINO+SAM for bridge/overpass scenes."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        choices=[spec.dataset_dir for spec in SCENES],
        help="Optional subset of dataset directories to run.",
    )
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        default=[0, 1],
        help="GPU ids to use. Default: 0 1",
    )
    args = parser.parse_args()

    selected_names = set(args.datasets) if args.datasets else None
    selected_scenes = [spec for spec in SCENES if selected_names is None or spec.dataset_dir in selected_names]
    if not selected_scenes:
        log("[scheduler] no datasets selected")
        return 0

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    work_queue: "queue.Queue[SceneSpec]" = queue.Queue()
    for spec in selected_scenes:
        work_queue.put(spec)

    summary: List[Dict[str, str]] = []
    failures: List[str] = []
    gpu_ports = {gpu: 6500 + idx * 10 for idx, gpu in enumerate(args.gpus)}

    threads = [
        threading.Thread(
            target=worker,
            args=(gpu, gpu_ports[gpu], work_queue, summary, failures),
            daemon=False,
        )
        for gpu in args.gpus
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    summary_path = OUTPUT_ROOT / "train60_fastgs5_mixed_stage2_summary.json"
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": summary,
        "failures": failures,
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"[summary] wrote {summary_path}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
