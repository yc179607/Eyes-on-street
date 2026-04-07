#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
from plyfile import PlyData


FASTGS5_REPO = Path(__file__).resolve().parents[1]
YANG_ROOT = FASTGS5_REPO.parent
DATA_ROOT = YANG_ROOT / "Experiment_skyfall" / "data"
SKYFALL_GS_REPO = YANG_ROOT / "Skyfall-GS"
MIPS_REPO = YANG_ROOT / "Experiment_skyfall" / "mip-splatting"
CORGS_REPO = YANG_ROOT / "Experiment_skyfall" / "CoR-GS"

FASTGS5_OUTPUT_ROOT = FASTGS5_REPO / "outputs" / "experiment_skyfall_three_scene"
SKYFALL_GS_OUTPUT_ROOT = SKYFALL_GS_REPO / "outputs" / "experiment_skyfall_three_scene"
MIPS_OUTPUT_ROOT = MIPS_REPO / "output" / "experiment_skyfall_three_scene"
CORGS_OUTPUT_ROOT = CORGS_REPO / "output" / "synthetic" / "experiment_skyfall_three_scene"

FASTGS5_PYTHON = Path.home() / "miniforge3" / "envs" / "skyfall_fastgs" / "bin" / "python"
SKYFALL_GS_PYTHON = Path.home() / "miniforge3" / "envs" / "skyfall-gs" / "bin" / "python"
MIPS_PYTHON = Path.home() / "miniforge3" / "envs" / "mipsplatting" / "bin" / "python"
CORGS_PYTHON = Path.home() / "miniforge3" / "envs" / "corgs" / "bin" / "python"

SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"
GROUNDING_DINO_ROOT = FASTGS5_REPO / "GroundingDINO"
QWEN_MODEL = FASTGS5_REPO / "models" / "Qwen2.5-VL-3B"

BASE_FINAL_ITER = 30_000
FASTGS5_STAGE1_FINAL_ITER = 40_000
FASTGS5_STAGE2_FINAL_ITER = 56_000
SKYFALL_GS_STAGE2_FINAL_ITER = 40_000

STAGE1_ELEVATION = 20.0
STAGE1_RADIUS_CAP = 128.0
POINT_CLOUD_DIAMETER_RATIO_CAP = 0.70
STAGE2_HISTORICAL_ORBIT_RATIO = 0.90

PRINT_LOCK = threading.Lock()
SUMMARY_LOCK = threading.Lock()

CORGS_PLY_BOOTSTRAP = """
from pathlib import Path
import sys

from scene.colmap_loader import read_points3D_binary, read_points3D_text
from scene.dataset_readers import storePly

dataset = Path(sys.argv[1])
ply_path = dataset / "sparse" / "0" / "points3D.ply"
bin_path = dataset / "sparse" / "0" / "points3D.bin"
txt_path = dataset / "sparse" / "0" / "points3D.txt"

try:
    xyz, rgb, _ = read_points3D_binary(str(bin_path))
except Exception:
    xyz, rgb, _ = read_points3D_text(str(txt_path))

storePly(str(ply_path), xyz, rgb)
print(f"Wrote {ply_path}")
""".strip()


@dataclass(frozen=True)
class SceneSpec:
    qwen_box_description: str
    manual_road_prompt: str
    manual_lane_prompt: str
    stage2_elevation_max: float


SCENE_SPECS: Dict[str, SceneSpec] = {
    "38Manhattan": SceneSpec(
        qwen_box_description="bridge or overpass",
        manual_road_prompt="bridge . overpass . elevated road . road surface . drivable pavement .",
        manual_lane_prompt="lane marking . lane line . white road marking . yellow road marking . road marking .",
        stage2_elevation_max=45.0,
    ),
    "Jamica61": SceneSpec(
        qwen_box_description="intersection, crossroads, and roads",
        manual_road_prompt="intersection . crossroads . road . street . asphalt road . road surface . drivable pavement .",
        manual_lane_prompt="lane marking . lane line . road marking . crosswalk . road arrow .",
        stage2_elevation_max=45.0,
    ),
    "Queensboro_Bridge": SceneSpec(
        qwen_box_description="bridge",
        manual_road_prompt="bridge . roadway bridge . overpass . elevated road . road surface . drivable pavement .",
        manual_lane_prompt="lane marking . lane line . white road marking . yellow road marking . road marking .",
        stage2_elevation_max=45.0,
    ),
}


@dataclass
class PipelineTask:
    method: str
    scene: str
    estimated_cost: int
    runner: Callable[[str, int], Dict[str, Any]]


def log(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"{label} not found: {path}")


def command_to_string(cmd: Sequence[str]) -> str:
    return shlex.join([str(part) for part in cmd])


def validate_dataset(scene: str) -> Path:
    dataset = DATA_ROOT / scene
    require_dir(dataset, f"Dataset {scene}")
    for rel in ("images", "sparse/0", "transforms_train.json", "transforms_test.json"):
        path = dataset / rel
        if not path.exists():
            raise FileNotFoundError(f"{scene} missing required path: {path}")
    return dataset


def query_gpu_state(gpu: int) -> Dict[str, float]:
    cmd = [
        "nvidia-smi",
        f"--query-gpu=index,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    output = subprocess.check_output(cmd, text=True)
    for line in output.strip().splitlines():
        idx_text, mem_used_text, mem_total_text, util_text = [part.strip() for part in line.split(",")]
        if int(idx_text) == gpu:
            mem_used = float(mem_used_text)
            mem_total = float(mem_total_text)
            util = float(util_text)
            return {
                "index": float(gpu),
                "memory_used_mib": mem_used,
                "memory_total_mib": mem_total,
                "memory_free_gib": max(mem_total - mem_used, 0.0) / 1024.0,
                "utilization_gpu": util,
            }
    raise RuntimeError(f"GPU {gpu} not found in nvidia-smi output")


def wait_for_gpu(
    gpu: int,
    min_free_gib: float,
    max_utilization: float,
    poll_interval_sec: int = 60,
) -> None:
    waited = 0
    while True:
        state = query_gpu_state(gpu)
        enough_free = state["memory_free_gib"] >= min_free_gib
        low_util = state["utilization_gpu"] <= max_utilization
        if enough_free and low_util:
            if waited > 0:
                log(
                    f"[GPU {gpu}] available after waiting {waited}s "
                    f"(free={state['memory_free_gib']:.1f} GiB util={state['utilization_gpu']:.0f}%)"
                )
            return
        log(
            f"[GPU {gpu}] busy, waiting "
            f"(free={state['memory_free_gib']:.1f} GiB util={state['utilization_gpu']:.0f}%)"
        )
        time.sleep(poll_interval_sec)
        waited += poll_interval_sec


def _candidate_nvrtc_dirs(python_bin: Path) -> List[Path]:
    env_root = python_bin.resolve().parents[1]
    candidates = [
        env_root / "lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib",
        env_root / "lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib",
        env_root / "lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib",
    ]
    return [path for path in candidates if path.exists()]


def build_env(
    gpu: int,
    python_bin: Path,
    pythonpath_parts: Sequence[Path] | None = None,
    add_nvrtc: bool = False,
) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    if pythonpath_parts:
        old_pythonpath = env.get("PYTHONPATH", "")
        merged = [str(path) for path in pythonpath_parts]
        if old_pythonpath:
            merged.append(old_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(merged)
    if add_nvrtc:
        nvrtc_dirs = _candidate_nvrtc_dirs(python_bin)
        if nvrtc_dirs:
            old_ld = env.get("LD_LIBRARY_PATH", "")
            merged = [str(path) for path in nvrtc_dirs]
            if old_ld:
                merged.append(old_ld)
            env["LD_LIBRARY_PATH"] = os.pathsep.join(merged)
    return env


def run_command(
    cmd: Sequence[str],
    cwd: Path,
    env: Dict[str, str],
    log_path: Path,
    label: str,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_str = command_to_string(cmd)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(f"\n[{stamp}] {label}\n{cmd_str}\n\n")
    log(f"[{label}] start")
    process = subprocess.Popen(
        [str(part) for part in cmd],
        cwd=str(cwd),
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


def _quantile_dict(values: np.ndarray) -> Dict[str, float]:
    return {
        "q10": float(np.quantile(values, 0.10)),
        "q25": float(np.quantile(values, 0.25)),
        "q35": float(np.quantile(values, 0.35)),
        "q50": float(np.quantile(values, 0.50)),
        "q70": float(np.quantile(values, 0.70)),
        "q75": float(np.quantile(values, 0.75)),
        "q90": float(np.quantile(values, 0.90)),
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def load_point_cloud_stats(output_dir: Path, iteration: int) -> Dict[str, Any]:
    ply_path = output_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    require_file(ply_path, "Point cloud")

    ply = PlyData.read(str(ply_path))
    verts = ply["vertex"]
    xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=1).astype(np.float64)
    point_count = int(xyz.shape[0])

    sample_limit = 250_000
    xyz_stats = xyz[:: max(1, int(math.ceil(point_count / sample_limit)))] if point_count > sample_limit else xyz

    bounds_q05 = np.quantile(xyz_stats, 0.05, axis=0)
    bounds_q95 = np.quantile(xyz_stats, 0.95, axis=0)
    scene_center = np.array(
        [
            0.5 * (bounds_q05[0] + bounds_q95[0]),
            0.5 * (bounds_q05[1] + bounds_q95[1]),
            np.quantile(xyz_stats[:, 2], 0.50),
        ],
        dtype=np.float64,
    )
    point_xy = xyz_stats[:, :2] - scene_center[:2]
    point_xy_radius = np.linalg.norm(point_xy, axis=1)
    scene_xy_size = bounds_q95[:2] - bounds_q05[:2]

    return {
        "checkpoint_iteration": int(iteration),
        "point_count": point_count,
        "scene_center": scene_center.tolist(),
        "point_bounds_q05": bounds_q05.tolist(),
        "point_bounds_q95": bounds_q95.tolist(),
        "scene_xy_size": scene_xy_size.tolist(),
        "scene_xy_diag": float(np.linalg.norm(scene_xy_size)),
        "scene_xy_radius": float(np.quantile(point_xy_radius, 0.90)),
        "point_xy_radius": _quantile_dict(point_xy_radius),
    }


def compute_stage1_radius_cap(base_stats: Dict[str, Any]) -> float:
    diag = float(base_stats["scene_xy_diag"])
    cos_elev = max(math.cos(math.radians(STAGE1_ELEVATION)), 1.0e-6)
    diameter_capped_radius = POINT_CLOUD_DIAMETER_RATIO_CAP * diag / cos_elev
    return max(16.0, min(STAGE1_RADIUS_CAP, diameter_capped_radius))


def compute_stage2_orbit_ratio(stage1_stats: Dict[str, Any]) -> float:
    diag = float(stage1_stats["scene_xy_diag"])
    scene_xy_radius = max(float(stage1_stats["scene_xy_radius"]), 1.0e-6)
    cap_ratio = (POINT_CLOUD_DIAMETER_RATIO_CAP * diag) / scene_xy_radius
    return max(0.1, min(STAGE2_HISTORICAL_ORBIT_RATIO, cap_ratio))


def fastgs5_dirs(scene: str) -> Dict[str, Path]:
    return {
        "base": FASTGS5_OUTPUT_ROOT / "fastgs5_stage0_base" / scene,
        "stage1": FASTGS5_OUTPUT_ROOT / "fastgs5_stage1_multiview_densify" / scene,
        "stage2": FASTGS5_OUTPUT_ROOT / "fastgs5_stage2_qwen_only_h2l45to25" / scene,
    }


def skyfall_gs_dirs(scene: str) -> Dict[str, Path]:
    return {
        "stage1": SKYFALL_GS_OUTPUT_ROOT / "skyfall_gs_stage1" / scene,
        "stage2": SKYFALL_GS_OUTPUT_ROOT / "skyfall_gs_stage2" / scene,
    }


def port_for(gpu: int, method_offset: int, scene: str, stage_offset: int = 0) -> int:
    scene_index = list(SCENE_SPECS.keys()).index(scene)
    return 6200 + gpu * 1000 + method_offset + scene_index * 10 + stage_offset


def fastgs5_base_command(scene: str, output_dir: Path, gpu: int) -> List[str]:
    dataset = validate_dataset(scene)
    return [
        str(FASTGS5_PYTHON),
        "train.py",
        "-s",
        str(dataset),
        "-m",
        str(output_dir),
        "--eval",
        "--port",
        str(port_for(gpu, 0, scene, 1)),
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
        "--densify_until_iter",
        "21000",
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
        str(BASE_FINAL_ITER),
        "--save_iterations",
        str(BASE_FINAL_ITER),
        "--checkpoint_iterations",
        str(BASE_FINAL_ITER),
    ]


def fastgs5_stage1_command(scene: str, stage0_ckpt: Path, output_dir: Path, radius_cap: float, gpu: int) -> List[str]:
    dataset = validate_dataset(scene)
    spec = SCENE_SPECS[scene]
    return [
        str(FASTGS5_PYTHON),
        "train.py",
        "-s",
        str(dataset),
        "-m",
        str(output_dir),
        "--start_checkpoint",
        str(stage0_ckpt),
        "--iterative_datasets_update",
        "--idu_curriculum_mode",
        "adaptive",
        "--idu_adaptive_num_episodes",
        "1",
        "--idu_adaptive_start_radius_cap",
        f"{radius_cap:.6f}",
        "--idu_adaptive_start_elevation_target",
        f"{STAGE1_ELEVATION:.6f}",
        "--eval",
        "--port",
        str(port_for(gpu, 0, scene, 2)),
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
        "0",
        "--idu_refine",
        "--idu_use_flow_edit",
        "--idu_num_cams",
        "6",
        "--idu_num_samples_per_view",
        "2",
        "--idu_episode_iterations",
        "10000",
        "--idu_iter_full_train",
        "0",
        "--lambda_pseudo_depth",
        "0.5",
        "--idu_densify_until_iter",
        "9000",
        "--idu_train_ratio",
        "0.75",
        "--road_preserve_enabled",
        "--road_global_freeze_full_road",
        "--road_prior_extract_enabled",
        "--road_prior_use_qwen_gdino_sam",
        "--road_prior_use_qwen_boxes_only",
        "--road_prior_qwen_model_path",
        str(QWEN_MODEL),
        "--road_prior_qwen_box_description",
        spec.qwen_box_description,
        "--road_prior_manual_road_prompt",
        spec.manual_road_prompt,
        "--road_prior_manual_lane_prompt",
        spec.manual_lane_prompt,
        "--no_road_preserve_lane_only",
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


def fastgs5_stage2_command(scene: str, stage1_ckpt: Path, output_dir: Path, orbit_ratio: float, gpu: int) -> List[str]:
    dataset = validate_dataset(scene)
    spec = SCENE_SPECS[scene]
    return [
        str(FASTGS5_PYTHON),
        "train.py",
        "-s",
        str(dataset),
        "-m",
        str(output_dir),
        "--start_checkpoint",
        str(stage1_ckpt),
        "--iterative_datasets_update",
        "--eval",
        "--port",
        str(port_for(gpu, 0, scene, 3)),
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
        f"{STAGE2_HISTORICAL_ORBIT_RATIO:.6f}",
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
        "--road_masked_edit_enabled",
        "--road_masked_edit_protect_lane_markings",
        "--road_global_freeze_full_road",
        "--road_prior_extract_enabled",
        "--road_prior_use_qwen_gdino_sam",
        "--road_prior_use_qwen_boxes_only",
        "--road_prior_qwen_model_path",
        str(QWEN_MODEL),
        "--road_prior_qwen_box_description",
        spec.qwen_box_description,
        "--road_prior_manual_road_prompt",
        spec.manual_road_prompt,
        "--road_prior_manual_lane_prompt",
        spec.manual_lane_prompt,
        "--no_road_preserve_lane_only",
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


def run_fastgs5_pipeline(scene: str, gpu: int) -> Dict[str, Any]:
    dirs = fastgs5_dirs(scene)
    base_ckpt = dirs["base"] / f"chkpnt{BASE_FINAL_ITER}.pth"
    stage1_ckpt = dirs["stage1"] / f"chkpnt{FASTGS5_STAGE1_FINAL_ITER}.pth"
    stage2_ckpt = dirs["stage2"] / f"chkpnt{FASTGS5_STAGE2_FINAL_ITER}.pth"
    env = build_env(
        gpu,
        FASTGS5_PYTHON,
        pythonpath_parts=[SAM2_ROOT, GROUNDING_DINO_ROOT],
        add_nvrtc=True,
    )
    result: Dict[str, Any] = {
        "method": "skyfall-fastgs5",
        "scene": scene,
        "gpu": gpu,
        "base_checkpoint": str(base_ckpt),
        "stage1_checkpoint": str(stage1_ckpt),
        "stage2_checkpoint": str(stage2_ckpt),
        "prompt": SCENE_SPECS[scene].qwen_box_description,
        "manual_road_prompt": SCENE_SPECS[scene].manual_road_prompt,
        "manual_lane_prompt": SCENE_SPECS[scene].manual_lane_prompt,
    }

    if not base_ckpt.exists():
        run_command(
            fastgs5_base_command(scene, dirs["base"], gpu),
            cwd=FASTGS5_REPO,
            env=env,
            log_path=dirs["base"] / "run_base.log",
            label=f"fastgs5:{scene}:base",
        )
    else:
        log(f"[fastgs5:{scene}:base] skip existing {base_ckpt}")

    base_stats = load_point_cloud_stats(dirs["base"], BASE_FINAL_ITER)
    radius_cap = compute_stage1_radius_cap(base_stats)
    result["stage1_radius_cap"] = radius_cap

    if not stage1_ckpt.exists():
        run_command(
            fastgs5_stage1_command(scene, base_ckpt, dirs["stage1"], radius_cap, gpu),
            cwd=FASTGS5_REPO,
            env=env,
            log_path=dirs["stage1"] / "run_stage1.log",
            label=f"fastgs5:{scene}:stage1",
        )
    else:
        log(f"[fastgs5:{scene}:stage1] skip existing {stage1_ckpt}")

    stage1_stats = load_point_cloud_stats(dirs["stage1"], FASTGS5_STAGE1_FINAL_ITER)
    orbit_ratio = STAGE2_HISTORICAL_ORBIT_RATIO
    result["stage2_orbit_ratio"] = orbit_ratio
    result["stage2_scene_xy_diag"] = float(stage1_stats["scene_xy_diag"])
    result["stage2_scene_xy_radius"] = float(stage1_stats["scene_xy_radius"])
    result["stage2_orbit_xy_cap"] = POINT_CLOUD_DIAMETER_RATIO_CAP * float(stage1_stats["scene_xy_diag"])

    if not stage2_ckpt.exists():
        run_command(
            fastgs5_stage2_command(scene, stage1_ckpt, dirs["stage2"], orbit_ratio, gpu),
            cwd=FASTGS5_REPO,
            env=env,
            log_path=dirs["stage2"] / "run_stage2.log",
            label=f"fastgs5:{scene}:stage2",
        )
    else:
        log(f"[fastgs5:{scene}:stage2] skip existing {stage2_ckpt}")

    return result


def skyfall_gs_stage1_command(scene: str, output_dir: Path, gpu: int) -> List[str]:
    dataset = validate_dataset(scene)
    return [
        str(SKYFALL_GS_PYTHON),
        "train.py",
        "-s",
        str(dataset),
        "-m",
        str(output_dir),
        "--eval",
        "--port",
        str(port_for(gpu, 100, scene, 1)),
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
        "--densify_until_iter",
        "21000",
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
        str(BASE_FINAL_ITER),
        "--save_iterations",
        str(BASE_FINAL_ITER),
        "--checkpoint_iterations",
        str(BASE_FINAL_ITER),
    ]


def skyfall_gs_stage2_command(scene: str, stage1_ckpt: Path, output_dir: Path, gpu: int) -> List[str]:
    dataset = validate_dataset(scene)
    return [
        str(SKYFALL_GS_PYTHON),
        "train.py",
        "-s",
        str(dataset),
        "-m",
        str(output_dir),
        "--start_checkpoint",
        str(stage1_ckpt),
        "--iterative_datasets_update",
        "--eval",
        "--port",
        str(port_for(gpu, 100, scene, 2)),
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
        "0",
        "--idu_opacity_reset_interval",
        "5000",
        "--idu_refine",
        "--idu_num_samples_per_view",
        "2",
        "--densify_grad_threshold",
        "0.0002",
        "--idu_num_cams",
        "6",
        "--idu_use_flow_edit",
        "--idu_render_size",
        "1024",
        "--idu_flow_edit_n_min",
        "4",
        "--idu_flow_edit_n_max",
        "10",
        "--idu_grid_size",
        "3",
        "--idu_grid_width",
        "512",
        "--idu_grid_height",
        "512",
        "--idu_episode_iterations",
        "10000",
        "--idu_iter_full_train",
        "0",
        "--idu_opacity_cooling_iterations",
        "500",
        "--lambda_pseudo_depth",
        "0.5",
        "--idu_densify_until_iter",
        "9000",
        "--idu_train_ratio",
        "0.75",
    ]


def run_skyfall_gs_pipeline(scene: str, gpu: int) -> Dict[str, Any]:
    dirs = skyfall_gs_dirs(scene)
    stage1_ckpt = dirs["stage1"] / f"chkpnt{BASE_FINAL_ITER}.pth"
    stage2_ckpt = dirs["stage2"] / f"chkpnt{SKYFALL_GS_STAGE2_FINAL_ITER}.pth"
    env = build_env(gpu, SKYFALL_GS_PYTHON)
    result: Dict[str, Any] = {
        "method": "skyfall-gs",
        "scene": scene,
        "gpu": gpu,
        "stage1_checkpoint": str(stage1_ckpt),
        "stage2_checkpoint": str(stage2_ckpt),
    }

    if not stage1_ckpt.exists():
        run_command(
            skyfall_gs_stage1_command(scene, dirs["stage1"], gpu),
            cwd=SKYFALL_GS_REPO,
            env=env,
            log_path=dirs["stage1"] / "run_stage1.log",
            label=f"skyfall-gs:{scene}:stage1",
        )
    else:
        log(f"[skyfall-gs:{scene}:stage1] skip existing {stage1_ckpt}")

    if not stage2_ckpt.exists():
        run_command(
            skyfall_gs_stage2_command(scene, stage1_ckpt, dirs["stage2"], gpu),
            cwd=SKYFALL_GS_REPO,
            env=env,
            log_path=dirs["stage2"] / "run_stage2.log",
            label=f"skyfall-gs:{scene}:stage2",
        )
    else:
        log(f"[skyfall-gs:{scene}:stage2] skip existing {stage2_ckpt}")

    return result


def ensure_corgs_ply(dataset: Path, gpu: int, log_path: Path) -> None:
    ply_path = dataset / "sparse" / "0" / "points3D.ply"
    if ply_path.exists():
        return
    env = build_env(gpu, CORGS_PYTHON)
    cmd = [
        str(CORGS_PYTHON),
        "-c",
        CORGS_PLY_BOOTSTRAP,
        str(dataset),
    ]
    run_command(
        cmd,
        cwd=CORGS_REPO,
        env=env,
        log_path=log_path,
        label=f"corgs-bootstrap:{dataset.name}",
    )


def run_mips_pipeline(scene: str, gpu: int) -> Dict[str, Any]:
    dataset = validate_dataset(scene)
    output_dir = MIPS_OUTPUT_ROOT / scene
    result_path = output_dir / "results.json"
    log_path = output_dir / "run_mipsplatting.log"
    env = build_env(gpu, MIPS_PYTHON)
    if not result_path.exists():
        commands = [
            [
                str(MIPS_PYTHON),
                "train.py",
                "-s",
                str(dataset),
                "-m",
                str(output_dir),
                "--eval",
                "--kernel_size",
                "0.1",
                "--port",
                str(port_for(gpu, 200, scene, 1)),
            ],
            [
                str(MIPS_PYTHON),
                "render.py",
                "-m",
                str(output_dir),
                "--skip_train",
            ],
            [
                str(MIPS_PYTHON),
                "metrics.py",
                "-m",
                str(output_dir),
            ],
        ]
        for stage_idx, cmd in enumerate(commands, start=1):
            run_command(
                cmd,
                cwd=MIPS_REPO,
                env=env,
                log_path=log_path,
                label=f"mipsplatting:{scene}:step{stage_idx}",
            )
    else:
        log(f"[mipsplatting:{scene}] skip existing {result_path}")
    return {
        "method": "mipsplatting",
        "scene": scene,
        "gpu": gpu,
        "result_path": str(result_path),
    }


def run_corgs_pipeline(scene: str, gpu: int) -> Dict[str, Any]:
    dataset = validate_dataset(scene)
    output_dir = CORGS_OUTPUT_ROOT / scene
    result_path = output_dir / "results.json"
    log_path = output_dir / "run_corgs.log"
    env = build_env(gpu, CORGS_PYTHON)
    output_dir.mkdir(parents=True, exist_ok=True)
    ensure_corgs_ply(dataset, gpu, log_path)
    if not result_path.exists():
        commands = [
            [
                str(CORGS_PYTHON),
                "train.py",
                "--source_path",
                str(dataset),
                "-m",
                str(output_dir),
                "--eval",
                "-r",
                "4",
                "--n_views",
                "24",
                "--random_background",
                "--iterations",
                "30000",
                "--position_lr_max_steps",
                "30000",
                "--densify_until_iter",
                "15000",
                "--densify_grad_threshold",
                "0.0005",
                "--gaussiansN",
                "2",
                "--coprune",
                "--coprune_threshold",
                "20",
                "--coreg",
                "--sample_pseudo_interval",
                "1",
                "--start_sample_pseudo",
                "500",
                "--end_sample_pseudo",
                "30000",
                "--port",
                str(port_for(gpu, 300, scene, 1)),
            ],
            [
                str(CORGS_PYTHON),
                "render.py",
                "--source_path",
                str(dataset),
                "-m",
                str(output_dir),
                "--skip_train",
                "--render_depth",
            ],
            [
                str(CORGS_PYTHON),
                "metrics.py",
                "-s",
                str(dataset),
                "-m",
                str(output_dir),
            ],
        ]
        for stage_idx, cmd in enumerate(commands, start=1):
            run_command(
                cmd,
                cwd=CORGS_REPO,
                env=env,
                log_path=log_path,
                label=f"corgs:{scene}:step{stage_idx}",
            )
    else:
        log(f"[corgs:{scene}] skip existing {result_path}")
    return {
        "method": "corgs",
        "scene": scene,
        "gpu": gpu,
        "result_path": str(result_path),
    }


def build_tasks(methods: Sequence[str], scenes: Sequence[str]) -> List[PipelineTask]:
    task_builders: Dict[str, tuple[int, Callable[[str, int], Dict[str, Any]]]] = {
        "fastgs5": (40, run_fastgs5_pipeline),
        "skyfall-gs": (30, run_skyfall_gs_pipeline),
        "corgs": (20, run_corgs_pipeline),
        "mipsplatting": (10, run_mips_pipeline),
    }
    tasks: List[PipelineTask] = []
    for method in methods:
        estimated_cost, runner = task_builders[method]
        for scene in scenes:
            tasks.append(PipelineTask(method=method, scene=scene, estimated_cost=estimated_cost, runner=runner))
    tasks.sort(key=lambda item: (-item.estimated_cost, list(SCENE_SPECS.keys()).index(item.scene)))
    return tasks


def write_summary(
    summary_path: Path,
    tasks: Sequence[PipelineTask],
    results: Sequence[Dict[str, Any]],
    failures: Sequence[Dict[str, Any]],
    gpus: Sequence[int],
) -> None:
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpus": list(gpus),
        "tasks": [{"method": task.method, "scene": task.scene} for task in tasks],
        "results": list(results),
        "failures": list(failures),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def worker(
    gpu: int,
    task_queue: "queue.Queue[PipelineTask]",
    summary_path: Path,
    tasks: Sequence[PipelineTask],
    results: List[Dict[str, Any]],
    failures: List[Dict[str, Any]],
    gpus: Sequence[int],
    min_free_gib: float,
    max_utilization: float,
) -> None:
    while True:
        try:
            task = task_queue.get_nowait()
        except queue.Empty:
            return

        label = f"{task.method}:{task.scene}"
        try:
            wait_for_gpu(gpu, min_free_gib=min_free_gib, max_utilization=max_utilization)
            log(f"[GPU {gpu}] assigned {label}")
            start_time = time.strftime("%Y-%m-%d %H:%M:%S")
            result = task.runner(task.scene, gpu)
            result["started_at"] = start_time
            result["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            with SUMMARY_LOCK:
                results.append(result)
                write_summary(summary_path, tasks, results, failures, gpus)
            log(f"[GPU {gpu}] finished {label}")
        except Exception as exc:  # noqa: BLE001
            failure = {
                "method": task.method,
                "scene": task.scene,
                "gpu": gpu,
                "error": str(exc),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with SUMMARY_LOCK:
                failures.append(failure)
                write_summary(summary_path, tasks, results, failures, gpus)
            log(f"[GPU {gpu}] failed {label}: {exc}")
        finally:
            task_queue.task_done()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Queue Skyfall-fastGS5, Skyfall-GS, mip-splatting, and CoR-GS on three scenes across two GPUs.")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1], help="GPU ids to use.")
    parser.add_argument("--scenes", nargs="+", default=list(SCENE_SPECS.keys()), help="Scene names under Experiment_skyfall/data.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["fastgs5", "skyfall-gs", "corgs", "mipsplatting"],
        choices=["fastgs5", "skyfall-gs", "corgs", "mipsplatting"],
        help="Methods to schedule.",
    )
    parser.add_argument("--min-free-gib", type=float, default=48.0, help="Minimum free VRAM before scheduling on a GPU.")
    parser.add_argument("--max-utilization", type=float, default=25.0, help="Maximum GPU utilization before scheduling on a GPU.")
    return parser


def main() -> int:
    require_file(FASTGS5_PYTHON, "skyfall_fastgs python")
    require_file(SKYFALL_GS_PYTHON, "skyfall-gs python")
    require_file(MIPS_PYTHON, "mipsplatting python")
    require_file(CORGS_PYTHON, "corgs python")
    require_file(QWEN_MODEL / "config.json", "Qwen model")
    require_file(SAM2_CONFIG, "SAM2 config")
    require_file(SAM2_CKPT, "SAM2 checkpoint")

    parser = build_parser()
    args = parser.parse_args()
    scenes = list(args.scenes)
    methods = list(args.methods)
    for scene in scenes:
        if scene not in SCENE_SPECS:
            raise KeyError(f"Unsupported scene: {scene}")
        validate_dataset(scene)

    tasks = build_tasks(methods, scenes)
    summary_path = FASTGS5_OUTPUT_ROOT / "experiment_skyfall_three_scene_scheduler_summary.json"
    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    write_summary(summary_path, tasks, results, failures, args.gpus)

    task_queue: "queue.Queue[PipelineTask]" = queue.Queue()
    for task in tasks:
        task_queue.put(task)

    threads = []
    for gpu in args.gpus:
        thread = threading.Thread(
            target=worker,
            args=(
                gpu,
                task_queue,
                summary_path,
                tasks,
                results,
                failures,
                args.gpus,
                args.min_free_gib,
                args.max_utilization,
            ),
            daemon=True,
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    with SUMMARY_LOCK:
        write_summary(summary_path, tasks, results, failures, args.gpus)

    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
