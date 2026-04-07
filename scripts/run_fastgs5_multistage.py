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
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from plyfile import PlyData


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
OUTPUT_ROOT = REPO_ROOT / "outputs"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SCENES = [
    "Mar88",
    "JFK",
    "LAX Terminal Loop",
    "Port Authority Bus Terminal",
    "Yankee",
]

SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"
GROUNDING_DINO_ROOT = REPO_ROOT / "GroundingDINO"
QWEN_MODEL = REPO_ROOT / "models/Qwen2.5-VL-3B"
GDINO_CONFIG = REPO_ROOT / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GDINO_CKPT = REPO_ROOT / "groundingdino_swint_ogc.pth"
DEFAULT_PYTHON_BIN = Path("/home/yc8786/miniforge3/envs/skyfall_fastgs/bin/python")

BASE_FINAL_ITER = 30_000
STAGE1_START_ITER = 30_000
STAGE1_FINAL_ITER = 40_000
STAGE2_FINAL_ITER = 56_000

STAGE1_ELEVATION = 20.0
STAGE1_RADIUS_CAP = 128.0
POINT_CLOUD_DIAMETER_RATIO_CAP = 0.70
STAGE2_HISTORICAL_ORBIT_RATIO = 0.9

PRINT_LOCK = threading.Lock()


def log(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def _candidate_nvrtc_dirs(python_bin: str) -> List[Path]:
    python_path = Path(python_bin).resolve()
    env_root = python_path.parents[1]
    candidates = [
        env_root / "lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib",
        env_root / "lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib",
        env_root / "lib/python3.12/site-packages/nvidia/cuda_nvrtc/lib",
    ]
    return [path for path in candidates if path.exists()]


def build_train_env(gpu: int, python_bin: str) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    old_pythonpath = env.get("PYTHONPATH", "")
    pythonpath_parts = [str(SAM2_ROOT), str(GROUNDING_DINO_ROOT)]
    if old_pythonpath:
        pythonpath_parts.append(old_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    nvrtc_dirs = _candidate_nvrtc_dirs(python_bin)
    if nvrtc_dirs:
        old_ld_library_path = env.get("LD_LIBRARY_PATH", "")
        ld_library_parts = [str(path) for path in nvrtc_dirs]
        if old_ld_library_path:
            ld_library_parts.append(old_ld_library_path)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(ld_library_parts)
    return env


def scene_output_dirs(scene: str) -> Dict[str, Path]:
    return {
        "base": OUTPUT_ROOT / scene,
        "stage1": OUTPUT_ROOT / f"{scene}_idu_fastgs3style_mask",
        "stage2": OUTPUT_ROOT / f"{scene}_stage2_global_h2l_45to25_roadmask_from40000",
    }


def command_to_string(cmd: Sequence[str]) -> str:
    return shlex.join([str(part) for part in cmd])


def run_command(cmd: Sequence[str], env: Dict[str, str], log_path: Path, scene: str, step: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_str = command_to_string(cmd)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    header = f"\n[{stamp}] scene={scene} step={step}\n{cmd_str}\n\n"

    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(header)

    log(f"[{scene}][{step}] start")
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
        raise RuntimeError(f"[{scene}][{step}] failed with exit code {return_code}. See {log_path}")

    log(f"[{scene}][{step}] done")


def build_base_command(scene: str, output_dir: Path, port: int, python_bin: str) -> List[str]:
    source_dir = DATA_ROOT / scene
    return [
        python_bin,
        "train.py",
        "-s",
        str(source_dir),
        "-m",
        str(output_dir),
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


def build_stage1_command(
    scene: str,
    base_ckpt: Path,
    output_dir: Path,
    port: int,
    python_bin: str,
    radius_cap: float,
) -> List[str]:
    source_dir = DATA_ROOT / scene
    return [
        python_bin,
        "train.py",
        "-s",
        str(source_dir),
        "-m",
        str(output_dir),
        "--start_checkpoint",
        str(base_ckpt),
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
        "--road_prior_extract_enabled",
        "--road_prior_use_qwen_gdino_sam",
        "--road_prior_qwen_model_path",
        str(QWEN_MODEL),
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
        "2",
    ]


def build_stage2_command(
    scene: str,
    stage1_ckpt: Path,
    output_dir: Path,
    port: int,
    python_bin: str,
    orbit_ratio: float,
    road_prior_path: Path | None,
) -> List[str]:
    source_dir = DATA_ROOT / scene
    cmd = [
        python_bin,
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
        "45",
        "--idu_adaptive_orbit_xy_radius_ratio",
        f"{orbit_ratio:.6f}",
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
        "--road_prior_use_qwen_gdino_sam",
        "--road_prior_qwen_model_path",
        str(QWEN_MODEL),
        "--road_prior_grounding_dino_config",
        str(GDINO_CONFIG),
        "--road_prior_grounding_dino_checkpoint",
        str(GDINO_CKPT),
        "--road_prior_sam2_config",
        str(SAM2_CONFIG),
        "--road_prior_sam2_checkpoint",
        str(SAM2_CKPT),
    ]
    if road_prior_path is not None and road_prior_path.exists():
        cmd.extend(["--road_prior_path", str(road_prior_path)])
    return cmd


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
    if point_count > sample_limit:
        step = max(1, int(math.ceil(point_count / sample_limit)))
        xyz_stats = xyz[::step]
    else:
        xyz_stats = xyz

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


def expected_checkpoint(output_dir: Path, iteration: int) -> Path:
    return output_dir / f"chkpnt{iteration}.pth"


def run_scene_pipeline(scene: str, gpu: int, python_bin: str) -> Dict[str, Any]:
    dirs = scene_output_dirs(scene)
    base_output = dirs["base"]
    stage1_output = dirs["stage1"]
    stage2_output = dirs["stage2"]

    base_ckpt = expected_checkpoint(base_output, BASE_FINAL_ITER)
    stage1_ckpt = expected_checkpoint(stage1_output, STAGE1_FINAL_ITER)
    stage2_ckpt = expected_checkpoint(stage2_output, STAGE2_FINAL_ITER)

    base_port = 6200 + gpu * 100 + 1
    stage1_port = 6200 + gpu * 100 + 2
    stage2_port = 6200 + gpu * 100 + 3

    result: Dict[str, Any] = {
        "scene": scene,
        "gpu": gpu,
        "base_checkpoint": str(base_ckpt),
        "stage1_checkpoint": str(stage1_ckpt),
        "stage2_checkpoint": str(stage2_ckpt),
    }

    if not base_ckpt.exists():
        base_log = base_output / "run_base.log"
        base_cmd = build_base_command(scene, base_output, base_port, python_bin)
        run_command(base_cmd, build_train_env(gpu, python_bin), base_log, scene, "base")
    else:
        log(f"[{scene}][base] skip existing checkpoint {base_ckpt}")

    base_stats = load_point_cloud_stats(base_output, BASE_FINAL_ITER)
    stage1_radius_cap = compute_stage1_radius_cap(base_stats)
    result["stage1_radius_cap"] = stage1_radius_cap

    if not stage1_ckpt.exists():
        stage1_log = stage1_output / "run_stage1.log"
        stage1_cmd = build_stage1_command(scene, base_ckpt, stage1_output, stage1_port, python_bin, stage1_radius_cap)
        run_command(stage1_cmd, build_train_env(gpu, python_bin), stage1_log, scene, "stage1")
    else:
        log(f"[{scene}][stage1] skip existing checkpoint {stage1_ckpt}")

    stage1_stats = load_point_cloud_stats(stage1_output, STAGE1_FINAL_ITER)
    stage2_orbit_ratio = compute_stage2_orbit_ratio(stage1_stats)
    result["stage2_orbit_ratio"] = stage2_orbit_ratio
    result["stage2_scene_xy_diag"] = float(stage1_stats["scene_xy_diag"])
    result["stage2_scene_xy_radius"] = float(stage1_stats["scene_xy_radius"])
    result["stage2_orbit_xy_cap"] = POINT_CLOUD_DIAMETER_RATIO_CAP * float(stage1_stats["scene_xy_diag"])

    road_prior_path = stage1_output / "road_preserve" / stage1_ckpt.stem
    if not stage2_ckpt.exists():
        stage2_log = stage2_output / "run_stage2.log"
        stage2_cmd = build_stage2_command(
            scene=scene,
            stage1_ckpt=stage1_ckpt,
            output_dir=stage2_output,
            port=stage2_port,
            python_bin=python_bin,
            orbit_ratio=stage2_orbit_ratio,
            road_prior_path=road_prior_path if road_prior_path.exists() else None,
        )
        run_command(stage2_cmd, build_train_env(gpu, python_bin), stage2_log, scene, "stage2")
    else:
        log(f"[{scene}][stage2] skip existing checkpoint {stage2_ckpt}")

    return result


def worker(gpu: int, scene_queue: "queue.Queue[str]", python_bin: str, results: List[Dict[str, Any]], failures: List[str]) -> None:
    while True:
        try:
            scene = scene_queue.get_nowait()
        except queue.Empty:
            return

        try:
            log(f"[GPU {gpu}] assigned scene {scene}")
            result = run_scene_pipeline(scene, gpu, python_bin)
            results.append(result)
            log(f"[GPU {gpu}] finished scene {scene}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{scene}: {exc}")
            log(f"[GPU {gpu}] failed scene {scene}: {exc}")
        finally:
            scene_queue.task_done()


def run_pipeline(args: argparse.Namespace) -> int:
    require_file(QWEN_MODEL / "config.json", "Qwen model")
    require_file(GDINO_CONFIG, "GroundingDINO config")
    require_file(GDINO_CKPT, "GroundingDINO checkpoint")
    require_file(SAM2_CONFIG, "SAM2 config")
    require_file(SAM2_CKPT, "SAM2 checkpoint")

    scene_queue: "queue.Queue[str]" = queue.Queue()
    for scene in args.scenes:
        scene_queue.put(scene)

    results: List[Dict[str, Any]] = []
    failures: List[str] = []
    threads = []
    for gpu in args.gpus:
        thread = threading.Thread(target=worker, args=(gpu, scene_queue, args.python, results, failures), daemon=True)
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    summary_path = OUTPUT_ROOT / "fastgs5_multistage_summary.json"
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scenes": args.scenes,
        "gpus": args.gpus,
        "results": sorted(results, key=lambda item: item["scene"]),
        "failures": failures,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"[summary] wrote {summary_path}")

    if failures:
        for failure in failures:
            log(f"[failure] {failure}")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Skyfall-fastGS5 base -> stage1 -> stage2 on multiple scenes.")
    parser.add_argument("--python", default=str(DEFAULT_PYTHON_BIN), help="Python executable to use for subprocesses.")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1], help="GPU ids to use.")
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES, help="Scene names under ./data.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
