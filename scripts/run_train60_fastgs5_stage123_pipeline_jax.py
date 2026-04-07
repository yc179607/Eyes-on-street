#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import queue
import shlex
import socket
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

# Example:
# python scripts/run_train60_fastgs5_stage123_pipeline_jax.py --datasets JAX_260 --gpus 0
# python scripts/run_train60_fastgs5_stage123_pipeline_jax.py --datasets JAX_260 --gpus 0 --stage2-curriculum-mode adaptive --stage2-final-iter 80000
#
# Curriculum comparison notes:
# - Skyfall-GS original JAX fixed curriculum uses a global IDU orbit with:
#     elevation_list=[85, 75, 65, 55, 45]
#     radius_list=[300, 275, 275, 250, 250]
# - This JAX pipeline keeps a custom fixed variant:
#     elevation_list=[75, 65, 55, 45, 25]
#     radius_list=[300, 275, 275, 250, 200]
# - Fixed and adaptive stage2 both use the same orbit camera formula in train.py:
#     eye = target + [r*cos(theta)*cos(phi), r*sin(theta)*cos(phi), r*sin(phi)]
#   The difference is that fixed uses a predefined target grid + predefined
#   radius/elevation lists, while adaptive derives scene_center, target grid,
#   radius, and elevation from the checkpoint scene statistics each episode.
# - Stage3 road_follow mode "mask_local_focus_orbit" is a local ROI orbit:
#     camera_abs_z = z_mean + episode_height_offset
#     orbit_radius = local_mask_radius_q75 + local_orbit_margin

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiment_train60_fastgs5"
JAX_DATA_ROOT_CANDIDATES = (
    REPO_ROOT / "data" / "datasets_JAX",
    Path("/home/yc8786/data4t/Yang/Skyfall-GS_edit/data/datasets_JAX"),
)

PYTHON_BIN = Path.home() / "miniforge3" / "envs" / "skyfall_fastgs" / "bin" / "python"
SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"
GROUNDING_DINO_ROOT = REPO_ROOT / "GroundingDINO"
GDINO_CONFIG = GROUNDING_DINO_ROOT / "groundingdino/config/GroundingDINO_SwinT_OGC.py"
GDINO_CKPT = REPO_ROOT / "groundingdino_swint_ogc.pth"
QWEN_MODEL = REPO_ROOT / "models" / "Qwen2.5-VL-3B"

STAGE1_FINAL_ITER = 30_000
STAGE2_DEFAULT_FINAL_ITER = 80_000
STAGE2_ADAPTIVE_DEFAULT_EPISODE_ITERATIONS = 6_000
STAGE2_FIXED_DATASETS_TYPE = "jax_v1_stage2_custom"
STAGE2_FIXED_OUTPUT_LEAF = "stage2_qwen_only_jax_e75to25_r300to200"
STAGE2_ADAPTIVE_OUTPUT_PREFIX = "stage2_adaptive_qwen_only_jax_high2low_fixedgrid_laneonly"
STAGE3_BASE_OUTPUT_LEAF = "stage3_local_focus_orbit_context_nomask"
STAGE3_LOG_NAME = "run_stage3_local_focus_context_nomask.log"

SKYFALL_GS_ORIGINAL_FIXED = {
    "datasets_type": "jax_v1",
    "elevation_list": [85, 75, 65, 55, 45],
    "radius_list": [300, 275, 275, 250, 250],
}
CURRENT_JAX_CUSTOM_FIXED = {
    "datasets_type": STAGE2_FIXED_DATASETS_TYPE,
    "elevation_list": [75, 65, 55, 45, 25],
    "radius_list": [300, 275, 275, 250, 200],
}
ADAPTIVE_STAGE2_REFERENCE = {
    "description": (
        "Checkpoint-driven adaptive curriculum. Scene center, target grid width/height, "
        "radius, and elevation are generated from checkpoint scene statistics each episode."
    ),
    "direction": "high_to_low",
    "start_elevation_target": 25,
    "elevation_max": 45,
    "orbit_xy_radius_ratio": 0.9,
    "target_grid_scale": [0.55, 0.75],
    "base_episode_iterations": STAGE2_ADAPTIVE_DEFAULT_EPISODE_ITERATIONS,
}

COMMON_LANE_PROMPT = (
    "lane marking . lane line . lane boundary . lane divider . "
    "white road marking . yellow road marking . dashed lane line . solid lane line . "
    "double yellow line . stop line . crosswalk . pedestrian crossing . "
    "road arrow . turn arrow . directional arrow . channelizing marking . "
    "zebra marking . roadway marking . traffic lane marking ."
)
FULL_ROAD_QWEN_PROMPT = "full road surface and connected roadway"
FULL_ROAD_PROMPT = (
    "road . street . intersection . road junction . connected roadway . "
    "asphalt road . road surface . drivable pavement ."
)

PRINT_LOCK = threading.Lock()
SUMMARY_LOCK = threading.Lock()


@dataclass(frozen=True)
class Stage3Config:
    output_leaf_base: str = STAGE3_BASE_OUTPUT_LEAF
    idu_train_ratio: float = 0.0
    road_local_train_ratio: float = 0.12
    road_local_fov_deg: float = 58.0
    road_masked_edit_enabled: bool = False
    road_masked_edit_protect_lane_markings: bool = False
    road_follow_mode: str = "mask_local_focus_orbit"
    road_local_num_cams_per_anchor: int = 5
    road_follow_num_focus_centers: int = 4
    road_follow_lookahead: float = 22.0
    road_follow_tilt_deg: float = 9.0
    road_follow_arc_span_deg: float = 50.0
    road_follow_cluster_radius_scale: float = 0.58
    road_follow_cluster_radius_min: float = 14.0
    road_follow_cluster_radius_max: float = 24.0
    road_follow_cluster_height_low: float = 30.0
    road_follow_cluster_height_high_min: float = 40.0
    road_follow_cluster_height_high_max: float = 42.0
    road_follow_num_waypoints: int = 20
    road_follow_mask_height_offset: float = 20.0
    road_follow_outer_safe_margin: float = 8.0
    road_follow_min_clearance: float = 6.0
    road_follow_los_clearance: float = 3.0
    road_follow_height_offsets: str = "45,35,28"
    road_follow_local_orbit_margin: float = 18.0
    road_follow_episode_heights: str = "45,35,28"

    def num_episodes(self) -> int:
        return max(len([item for item in self.road_follow_episode_heights.split(",") if item.strip()]), 2)


DEFAULT_STAGE3_CONFIG = Stage3Config()


@dataclass(frozen=True)
class Stage2Config:
    curriculum_mode: str
    final_iteration: int
    output_leaf: str
    datasets_type: str
    reference: str
    episode_iteration_schedule: tuple[int, ...]
    checkpoint_iterations: tuple[int, ...]
    idu_episode_iterations: int
    idu_densify_until_iter: int
    idu_train_ratio: float
    idu_num_cams: int
    idu_num_samples_per_view: int
    idu_grid_size: int
    idu_grid_width: int
    idu_grid_height: int
    idu_opacity_cooling_iterations: int
    idu_adaptive_direction: str = ""
    idu_adaptive_start_elevation_target: float = -1.0
    idu_adaptive_elevation_max: float = -1.0
    idu_adaptive_orbit_xy_radius_ratio: float = -1.0
    idu_adaptive_target_grid: bool = False
    idu_adaptive_target_scale_min: float = 0.55
    idu_adaptive_target_scale_max: float = 1.0

    def episode_iteration_schedule_str(self) -> str:
        return ",".join(str(value) for value in self.episode_iteration_schedule)

    def checkpoint_iterations_args(self) -> list[str]:
        return [str(value) for value in self.checkpoint_iterations]


@dataclass(frozen=True)
class SceneSpec:
    dataset_dir: str
    qwen_prompt: str = FULL_ROAD_QWEN_PROMPT
    manual_road_prompt: str = FULL_ROAD_PROMPT
    manual_lane_prompt: str = COMMON_LANE_PROMPT
    datasets_type: str = "jax_v1"
    stage3: Stage3Config = DEFAULT_STAGE3_CONFIG


SCENES: Sequence[SceneSpec] = (
    SceneSpec(dataset_dir="JAX_004"),
    SceneSpec(dataset_dir="JAX_068"),
    SceneSpec(dataset_dir="JAX_214"),
    SceneSpec(dataset_dir="JAX_260"),
)

SCENE_INDEX = {spec.dataset_dir: spec for spec in SCENES}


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


def require_existing(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def ensure_stage1_assets() -> None:
    require_existing(PYTHON_BIN, "Python binary")


def ensure_stage2_assets() -> None:
    require_existing(PYTHON_BIN, "Python binary")
    require_existing(GDINO_CONFIG, "GroundingDINO config")
    require_existing(GDINO_CKPT, "GroundingDINO checkpoint")
    require_existing(SAM2_CONFIG, "SAM2 config")
    require_existing(SAM2_CKPT, "SAM2 checkpoint")
    require_existing(QWEN_MODEL, "Qwen model")


def resolve_source_dir(spec: SceneSpec, data_root: Path | None) -> Path:
    tried: List[str] = []

    if data_root is not None and data_root.is_dir() and data_root.name == spec.dataset_dir:
        return data_root

    roots: Sequence[Path]
    if data_root is not None:
        roots = (data_root,)
    else:
        roots = JAX_DATA_ROOT_CANDIDATES

    for root in roots:
        candidate = root / spec.dataset_dir
        tried.append(str(candidate))
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        f"Dataset '{spec.dataset_dir}' was not found. Tried: {', '.join(tried)}"
    )


def expected_checkpoint(output_dir: Path, iteration: int) -> Path:
    return output_dir / f"chkpnt{iteration}.pth"


def choose_available_port(preferred_port: int, host: str = "127.0.0.1") -> int:
    def _try_bind(port: int) -> int | None:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind((host, port))
            return int(sock.getsockname()[1])
        except PermissionError:
            return -1
        except OSError as exc:
            if getattr(exc, "errno", None) == 1:
                return -1
            return None
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    chosen = _try_bind(int(preferred_port))
    if chosen == -1:
        log(f"[port] probe not permitted in current environment, using preferred port {preferred_port}")
        return int(preferred_port)
    if chosen is not None:
        return chosen

    fallback = _try_bind(0)
    if fallback == -1:
        log(f"[port] probe not permitted in current environment, using preferred port {preferred_port}")
        return int(preferred_port)
    if fallback is None:
        raise RuntimeError(f"Unable to allocate a free TCP port on {host}")

    log(f"[port] preferred port {preferred_port} is busy, falling back to free port {fallback}")
    return fallback


def compute_checkpoint_iterations(start_iter: int, episode_iteration_schedule: Sequence[int]) -> tuple[int, ...]:
    checkpoints: List[int] = []
    current_iter = int(start_iter)
    for episode_iterations in episode_iteration_schedule:
        current_iter += int(episode_iterations)
        checkpoints.append(current_iter)
    return tuple(checkpoints)


def build_adaptive_stage2_schedule(
    start_iter: int,
    final_iter: int,
    base_episode_iterations: int = STAGE2_ADAPTIVE_DEFAULT_EPISODE_ITERATIONS,
) -> tuple[int, ...]:
    if base_episode_iterations <= 0:
        raise ValueError(f"adaptive base episode iterations must be > 0, got {base_episode_iterations}")
    if final_iter <= start_iter:
        raise ValueError(f"stage2 final iteration must be > {start_iter}, got {final_iter}")

    delta = final_iter - start_iter
    full_episodes, remainder = divmod(delta, base_episode_iterations)
    schedule = [base_episode_iterations] * full_episodes
    if remainder:
        schedule.append(remainder)
    if not schedule:
        raise ValueError(f"Unable to build a non-empty adaptive stage2 schedule for final_iter={final_iter}")
    return tuple(schedule)


def build_stage2_config(
    curriculum_mode: str,
    final_iteration: int,
    adaptive_episode_iterations: int = STAGE2_ADAPTIVE_DEFAULT_EPISODE_ITERATIONS,
) -> Stage2Config:
    mode = str(curriculum_mode).strip().lower()
    if mode == "fixed":
        schedule = (10_000, 10_000, 10_000, 10_000, 10_000)
        expected_final = STAGE1_FINAL_ITER + sum(schedule)
        if final_iteration != expected_final:
            raise ValueError(
                f"Fixed JAX stage2 is tied to the custom 5 x 10k curriculum ending at {expected_final}, "
                f"got --stage2-final-iter {final_iteration}. Use adaptive for other endpoints."
            )
        return Stage2Config(
            curriculum_mode="fixed",
            final_iteration=final_iteration,
            output_leaf=STAGE2_FIXED_OUTPUT_LEAF,
            datasets_type=STAGE2_FIXED_DATASETS_TYPE,
            reference="custom jax fixed curriculum",
            episode_iteration_schedule=schedule,
            checkpoint_iterations=compute_checkpoint_iterations(STAGE1_FINAL_ITER, schedule),
            idu_episode_iterations=10_000,
            idu_densify_until_iter=9000,
            idu_train_ratio=0.75,
            idu_num_cams=6,
            idu_num_samples_per_view=2,
            idu_grid_size=3,
            idu_grid_width=512,
            idu_grid_height=512,
            idu_opacity_cooling_iterations=500,
        )

    if mode != "adaptive":
        raise ValueError(f"Unsupported stage2 curriculum mode: {curriculum_mode}")

    schedule = build_adaptive_stage2_schedule(
        STAGE1_FINAL_ITER,
        final_iteration,
        base_episode_iterations=adaptive_episode_iterations,
    )
    return Stage2Config(
        curriculum_mode="adaptive",
        final_iteration=final_iteration,
        output_leaf=f"{STAGE2_ADAPTIVE_OUTPUT_PREFIX}_e{adaptive_episode_iterations}_to{final_iteration}",
        datasets_type="jax_v1",
        reference=f"checkpoint-driven adaptive curriculum ({adaptive_episode_iterations} it/episode)",
        episode_iteration_schedule=schedule,
        checkpoint_iterations=compute_checkpoint_iterations(STAGE1_FINAL_ITER, schedule),
        idu_episode_iterations=adaptive_episode_iterations,
        idu_densify_until_iter=1000,
        idu_train_ratio=0.5,
        idu_num_cams=6,
        idu_num_samples_per_view=2,
        idu_grid_size=3,
        idu_grid_width=512,
        idu_grid_height=512,
        idu_opacity_cooling_iterations=500,
        idu_adaptive_direction="high_to_low",
        idu_adaptive_start_elevation_target=25.0,
        idu_adaptive_elevation_max=45.0,
        idu_adaptive_orbit_xy_radius_ratio=0.9,
        idu_adaptive_target_grid=True,
        idu_adaptive_target_scale_min=0.55,
        idu_adaptive_target_scale_max=0.75,
    )


def resolve_stage3_start_iter(stage2_config: Stage2Config, requested_start_iter: int | None) -> int:
    if requested_start_iter is None:
        return int(stage2_config.final_iteration)

    stage3_start_iter = int(requested_start_iter)
    if stage3_start_iter not in stage2_config.checkpoint_iterations:
        raise ValueError(
            f"stage3 start iteration {stage3_start_iter} is not available for the selected stage2 schedule. "
            f"Available checkpoints: {list(stage2_config.checkpoint_iterations)}"
        )
    return stage3_start_iter


def compute_stage3_final_iteration(stage3_start_iter: int, stage3_config: Stage3Config) -> int:
    return int(stage3_start_iter) + stage3_config.num_episodes() * 4_000


def compute_stage3_output_leaf(stage2_config: Stage2Config, stage3_config: Stage3Config, stage3_start_iter: int) -> str:
    return f"{stage3_config.output_leaf_base}_from_{stage2_config.output_leaf}_chkpnt{stage3_start_iter}"


def build_curriculum_comparison() -> Dict[str, object]:
    return {
        "skyfall_gs_original_fixed_jax": SKYFALL_GS_ORIGINAL_FIXED,
        "current_jax_custom_fixed": CURRENT_JAX_CUSTOM_FIXED,
        "adaptive_stage2": ADAPTIVE_STAGE2_REFERENCE,
        "camera_placement_difference": {
            "fixed_and_adaptive_stage2": (
                "Both use the same global IDU orbit formula in train.py/camera_utils.py: "
                "eye = target + [r*cos(theta)*cos(phi), r*sin(theta)*cos(phi), r*sin(phi)]."
            ),
            "fixed_stage2": "Target is a predefined grid; radius/elevation are predefined lists.",
            "adaptive_stage2": (
                "Target grid is centered on scene_center and resized from checkpoint statistics; "
                "radius/elevation are derived per episode from checkpoint scene stats."
            ),
            "stage3_mask_local_focus_orbit": (
                "Local road ROI orbit: camera_abs_z = z_mean + episode_height_offset and "
                "orbit_radius = local_mask_radius_q75 + local_orbit_margin."
            ),
        },
    }


def find_latest_road_prior_dir(stage_dir: Path, max_iteration: int | None = None) -> Path | None:
    road_root = stage_dir / "road_preserve"
    if not road_root.is_dir():
        return None

    latest: tuple[int, Path] | None = None
    for child in road_root.iterdir():
        if not child.is_dir():
            continue
        if not child.name.startswith("chkpnt"):
            continue
        try:
            iteration = int(child.name.replace("chkpnt", "", 1))
        except ValueError:
            continue
        if max_iteration is not None and iteration > int(max_iteration):
            continue
        if not (child / "road_prior.npz").exists():
            continue
        if not (child / "road_prior.json").exists():
            continue
        if latest is None or iteration > latest[0]:
            latest = (iteration, child)
    return latest[1] if latest is not None else None


def run_command(
    cmd: Sequence[str],
    env: Dict[str, str],
    log_path: Path,
    label: str,
    dry_run: bool,
) -> None:
    if dry_run:
        log(f"[{label}] dry-run")
        log(command_to_string(cmd))
        return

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


def stage1_command(spec: SceneSpec, source_dir: Path, output_dir: Path, port: int) -> List[str]:
    return [
        str(PYTHON_BIN),
        "train.py",
        "-s",
        str(source_dir),
        "-m",
        str(output_dir),
        "--iterations",
        str(STAGE1_FINAL_ITER),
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
        "--datasets_type",
        spec.datasets_type,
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
        str(STAGE1_FINAL_ITER),
        "--save_iterations",
        str(STAGE1_FINAL_ITER),
        "--checkpoint_iterations",
        str(STAGE1_FINAL_ITER),
    ]


def stage2_command(
    spec: SceneSpec,
    source_dir: Path,
    stage1_ckpt: Path,
    output_dir: Path,
    port: int,
    stage2_config: Stage2Config,
) -> List[str]:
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
        "--datasets_type",
        stage2_config.datasets_type,
        "--lambda_depth",
        "0.1",
        "--lambda_opacity",
        "0",
        "--opacity_reset_interval",
        "10000000",
        "--idu_opacity_reset_interval",
        "5000",
        "--idu_refine",
        "--idu_use_flow_edit",
        "--idu_model_type",
        "FLUX",
        "--idu_curriculum_mode",
        stage2_config.curriculum_mode,
        "--idu_num_samples_per_view",
        str(stage2_config.idu_num_samples_per_view),
        "--densify_grad_threshold",
        "0.0002",
        "--idu_num_cams",
        str(stage2_config.idu_num_cams),
        "--idu_render_size",
        "1024",
        "--idu_flow_edit_n_min",
        "4" if stage2_config.curriculum_mode == "fixed" else "2",
        "--idu_flow_edit_n_max",
        "10" if stage2_config.curriculum_mode == "fixed" else "5",
        "--idu_flow_edit_n_max_end",
        "10" if stage2_config.curriculum_mode == "fixed" else "5",
        "--idu_grid_size",
        str(stage2_config.idu_grid_size),
        "--idu_grid_width",
        str(stage2_config.idu_grid_width),
        "--idu_grid_height",
        str(stage2_config.idu_grid_height),
        "--idu_force_target_z_zero",
        "--idu_force_origin_target_grid",
        "--idu_episode_iterations",
        str(stage2_config.idu_episode_iterations),
        "--idu_iter_full_train",
        "0",
        "--idu_opacity_cooling_iterations",
        str(stage2_config.idu_opacity_cooling_iterations),
        "--lambda_pseudo_depth",
        "0.5",
        "--idu_densify_until_iter",
        str(stage2_config.idu_densify_until_iter),
        "--idu_train_ratio",
        f"{stage2_config.idu_train_ratio:.2f}",
        "--road_preserve_enabled",
        "--road_global_freeze_full_road",
        "--road_prior_extract_enabled",
        "--road_prior_use_qwen_gdino_sam",
        "--road_prior_use_qwen_boxes_only",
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
        "--road_prior_qwen_model_path",
        str(QWEN_MODEL),
        "--road_prior_qwen_box_description",
        spec.qwen_prompt,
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
        "--test_iterations",
        str(stage2_config.final_iteration),
        "--save_iterations",
        *stage2_config.checkpoint_iterations_args(),
        "--checkpoint_iterations",
        *stage2_config.checkpoint_iterations_args(),
    ]

    if stage2_config.curriculum_mode == "adaptive":
        cmd.extend(
            [
                "--idu_adaptive_num_episodes",
                str(len(stage2_config.episode_iteration_schedule)),
                "--idu_episode_iteration_schedule",
                stage2_config.episode_iteration_schedule_str(),
                "--idu_adaptive_direction",
                stage2_config.idu_adaptive_direction,
                "--idu_adaptive_start_elevation_target",
                f"{stage2_config.idu_adaptive_start_elevation_target:g}",
                "--idu_adaptive_elevation_max",
                f"{stage2_config.idu_adaptive_elevation_max:g}",
                "--idu_adaptive_orbit_xy_radius_ratio",
                f"{stage2_config.idu_adaptive_orbit_xy_radius_ratio:g}",
            ]
        )
        if stage2_config.idu_adaptive_target_grid:
            cmd.extend(
                [
                    "--idu_adaptive_target_grid",
                    "--idu_adaptive_target_scale_min",
                    f"{stage2_config.idu_adaptive_target_scale_min:g}",
                    "--idu_adaptive_target_scale_max",
                    f"{stage2_config.idu_adaptive_target_scale_max:g}",
                ]
            )

    return cmd


def stage3_command(
    spec: SceneSpec,
    source_dir: Path,
    stage3_start_ckpt: Path,
    output_dir: Path,
    port: int,
    road_prior_dir: Path | None,
    stage3_final_iter: int,
) -> List[str]:
    stage3 = spec.stage3
    cmd = [
        str(PYTHON_BIN),
        "train.py",
        "-s",
        str(source_dir),
        "-m",
        str(output_dir),
        "--start_checkpoint",
        str(stage3_start_ckpt),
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
        "--datasets_type",
        spec.datasets_type,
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
        str(stage3.num_episodes()),
        "--idu_episode_iterations",
        "4000",
        "--idu_densify_until_iter",
        "1000",
        "--idu_train_ratio",
        f"{stage3.idu_train_ratio:.2f}",
        "--road_local_refine_enabled",
        "--road_local_train_enabled",
        "--road_local_train_ratio",
        f"{stage3.road_local_train_ratio:.2f}",
        "--road_local_use_flow_edit",
        "--road_local_use_moge",
        "--road_local_fov_deg",
        f"{stage3.road_local_fov_deg:.1f}",
        "--road_local_num_cams_per_anchor",
        str(stage3.road_local_num_cams_per_anchor),
        "--road_follow_cameras_enabled",
        "--road_follow_mode",
        stage3.road_follow_mode,
        "--road_follow_num_focus_centers",
        str(stage3.road_follow_num_focus_centers),
        "--road_follow_lookahead",
        f"{stage3.road_follow_lookahead:.1f}",
        "--road_follow_tilt_deg",
        f"{stage3.road_follow_tilt_deg:.1f}",
        "--road_follow_arc_span_deg",
        f"{stage3.road_follow_arc_span_deg:.1f}",
        "--road_follow_cluster_radius_scale",
        f"{stage3.road_follow_cluster_radius_scale:.2f}",
        "--road_follow_cluster_radius_min",
        f"{stage3.road_follow_cluster_radius_min:.1f}",
        "--road_follow_cluster_radius_max",
        f"{stage3.road_follow_cluster_radius_max:.1f}",
        "--road_follow_cluster_height_low",
        f"{stage3.road_follow_cluster_height_low:.1f}",
        "--road_follow_cluster_height_high_min",
        f"{stage3.road_follow_cluster_height_high_min:.1f}",
        "--road_follow_cluster_height_high_max",
        f"{stage3.road_follow_cluster_height_high_max:.1f}",
        "--road_follow_num_waypoints",
        str(stage3.road_follow_num_waypoints),
        "--road_follow_mask_height_offset",
        f"{stage3.road_follow_mask_height_offset:.1f}",
        "--road_follow_outer_safe_margin",
        f"{stage3.road_follow_outer_safe_margin:.1f}",
        "--road_follow_min_clearance",
        f"{stage3.road_follow_min_clearance:.1f}",
        "--road_follow_los_clearance",
        f"{stage3.road_follow_los_clearance:.1f}",
        "--road_follow_height_offsets",
        stage3.road_follow_height_offsets,
        "--road_follow_local_orbit_margin",
        f"{stage3.road_follow_local_orbit_margin:.1f}",
        "--road_follow_episode_heights",
        stage3.road_follow_episode_heights,
        "--idu_flow_edit_n_min",
        "2",
        "--idu_flow_edit_n_max",
        "5",
        "--test_iterations",
        str(stage3_final_iter),
        "--save_iterations",
        str(stage3_final_iter),
        "--checkpoint_iterations",
        str(stage3_final_iter),
    ]

    if stage3.road_masked_edit_enabled:
        cmd.append("--road_masked_edit_enabled")
        if stage3.road_masked_edit_protect_lane_markings:
            cmd.append("--road_masked_edit_protect_lane_markings")

    if road_prior_dir is not None:
        cmd.extend(["--road_prior_path", str(road_prior_dir)])
        return cmd

    cmd.extend(
        [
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
            "--road_prior_use_qwen_gdino_sam",
            "--road_prior_use_qwen_boxes_only",
            "--no_road_preserve_lane_only",
            "--road_prior_qwen_model_path",
            str(QWEN_MODEL),
            "--road_prior_qwen_box_description",
            spec.qwen_prompt,
        ]
    )
    return cmd


def run_scene(
    spec: SceneSpec,
    gpu: int,
    port_base: int,
    data_root: Path | None,
    dry_run: bool,
    force_stage3: bool,
    stage2_config: Stage2Config,
    requested_stage3_start_iter: int | None,
    summary: List[Dict[str, object]],
    failures: List[str],
) -> None:
    env = build_env(gpu)
    scene_root = OUTPUT_ROOT / spec.dataset_dir
    stage1_dir = scene_root / "stage1_base"
    stage1_log = stage1_dir / "run_stage1.log"
    stage1_ckpt = expected_checkpoint(stage1_dir, STAGE1_FINAL_ITER)

    stage2_dir = scene_root / stage2_config.output_leaf
    stage2_log = stage2_dir / "run_stage2.log"
    stage2_ckpt = expected_checkpoint(stage2_dir, stage2_config.final_iteration)
    stage3_start_iter = resolve_stage3_start_iter(stage2_config, requested_stage3_start_iter)
    stage3_start_ckpt = expected_checkpoint(stage2_dir, stage3_start_iter)

    stage3_output_leaf = compute_stage3_output_leaf(stage2_config, spec.stage3, stage3_start_iter)
    stage3_dir = scene_root / stage3_output_leaf
    stage3_log = stage3_dir / STAGE3_LOG_NAME
    stage3_final_iter = compute_stage3_final_iteration(stage3_start_iter, spec.stage3)
    stage3_ckpt = expected_checkpoint(stage3_dir, stage3_final_iter)

    try:
        source_dir = resolve_source_dir(spec, data_root)
        stage1_port = choose_available_port(port_base + 1)
        stage2_port = choose_available_port(port_base + 2)
        stage3_port = choose_available_port(port_base + 3)

        stage1_cmd = stage1_command(spec, source_dir, stage1_dir, stage1_port)
        stage2_cmd = stage2_command(spec, source_dir, stage1_ckpt, stage2_dir, stage2_port, stage2_config)

        scene_record: Dict[str, object] = {
            "dataset_dir": spec.dataset_dir,
            "source_dir": str(source_dir),
            "datasets_type": spec.datasets_type,
            "gpu": gpu,
            "ports": {
                "stage1": stage1_port,
                "stage2": stage2_port,
                "stage3": stage3_port,
            },
            "stage1_dir": str(stage1_dir),
            "stage1_checkpoint": str(stage1_ckpt),
            "stage2_dir": str(stage2_dir),
            "stage2_checkpoint": str(stage2_ckpt),
            "stage2_output_name": stage2_config.output_leaf,
            "stage2_curriculum_mode": stage2_config.curriculum_mode,
            "stage2_reference": stage2_config.reference,
            "stage2_datasets_type": stage2_config.datasets_type,
            "stage2_final_iter": int(stage2_config.final_iteration),
            "stage2_episode_iteration_schedule": list(stage2_config.episode_iteration_schedule),
            "stage2_available_checkpoints": list(stage2_config.checkpoint_iterations),
            "stage3_dir": str(stage3_dir),
            "stage3_output_name": stage3_output_leaf,
            "stage3_start_iter": int(stage3_start_iter),
            "stage3_start_checkpoint": str(stage3_start_ckpt),
            "stage3_checkpoint": str(stage3_ckpt),
            "stage3_final_iteration": int(stage3_final_iter),
            "stage3_mode": spec.stage3.output_leaf_base,
            "prompt": spec.qwen_prompt,
            "manual_road_prompt": spec.manual_road_prompt,
            "manual_lane_prompt": spec.manual_lane_prompt,
            "stage3_config": asdict(spec.stage3),
            "commands": {
                "stage1": command_to_string(stage1_cmd),
                "stage2": command_to_string(stage2_cmd),
            },
        }

        if not stage1_ckpt.exists():
            if not dry_run:
                ensure_stage1_assets()
            run_command(stage1_cmd, env, stage1_log, f"{spec.dataset_dir}:stage1:gpu{gpu}", dry_run)
        else:
            log(f"[{spec.dataset_dir}:stage1:gpu{gpu}] skip existing checkpoint {stage1_ckpt}")

        if not stage2_ckpt.exists():
            if not dry_run:
                ensure_stage2_assets()
            run_command(stage2_cmd, env, stage2_log, f"{spec.dataset_dir}:stage2:gpu{gpu}", dry_run)
        else:
            log(f"[{spec.dataset_dir}:stage2:gpu{gpu}] skip existing checkpoint {stage2_ckpt}")

        if not dry_run and not stage3_start_ckpt.exists():
            raise FileNotFoundError(
                f"Requested stage3 start checkpoint does not exist: {stage3_start_ckpt}. "
                f"Available stage2 checkpoints are expected at {list(stage2_config.checkpoint_iterations)}."
            )

        road_prior_dir = find_latest_road_prior_dir(stage2_dir, max_iteration=stage3_start_iter)
        stage3_prior_strategy = "reuse_stage2_prior" if road_prior_dir is not None else "extract_from_stage3_start_checkpoint"
        stage3_cmd = stage3_command(
            spec,
            source_dir,
            stage3_start_ckpt,
            stage3_dir,
            stage3_port,
            road_prior_dir,
            stage3_final_iter,
        )

        scene_record["stage3_prior_strategy"] = stage3_prior_strategy
        scene_record["stage3_road_prior_path"] = str(road_prior_dir) if road_prior_dir is not None else ""
        scene_record["commands"]["stage3"] = command_to_string(stage3_cmd)

        if not stage3_ckpt.exists() or force_stage3:
            if not dry_run and road_prior_dir is None:
                ensure_stage2_assets()
            run_command(stage3_cmd, env, stage3_log, f"{spec.dataset_dir}:stage3:gpu{gpu}", dry_run)
        else:
            log(f"[{spec.dataset_dir}:stage3:gpu{gpu}] skip existing checkpoint {stage3_ckpt}")

        with SUMMARY_LOCK:
            summary.append(scene_record)
    except Exception as exc:
        with SUMMARY_LOCK:
            failures.append(f"{spec.dataset_dir}: {exc}")
        log(f"[{spec.dataset_dir}:gpu{gpu}] failed: {exc}")


def worker(
    gpu: int,
    port_base: int,
    work_queue: "queue.Queue[SceneSpec]",
    data_root: Path | None,
    dry_run: bool,
    force_stage3: bool,
    stage2_config: Stage2Config,
    requested_stage3_start_iter: int | None,
    summary: List[Dict[str, object]],
    failures: List[str],
) -> None:
    while True:
        try:
            spec = work_queue.get_nowait()
        except queue.Empty:
            return
        try:
            run_scene(
                spec,
                gpu,
                port_base,
                data_root,
                dry_run,
                force_stage3,
                stage2_config,
                requested_stage3_start_iter,
                summary,
                failures,
            )
        finally:
            work_queue.task_done()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Skyfall-fastGS5 JAX pipeline from stage1 -> stage2 -> stage3. "
            "Stage2 supports both the custom fixed JAX curriculum and the older adaptive curriculum."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        choices=sorted(SCENE_INDEX.keys()),
        help="Optional subset of JAX dataset directories to run.",
    )
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        default=[0, 1],
        help="GPU ids to use. Example: --gpus 0 or --gpus 0 1",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional dataset root. Can be a parent directory containing dataset folders, or a direct dataset path.",
    )
    parser.add_argument(
        "--stage2-curriculum-mode",
        choices=["fixed", "adaptive"],
        default="fixed",
        help="Stage2 curriculum mode. Default keeps the current custom fixed JAX pipeline.",
    )
    parser.add_argument(
        "--stage2-final-iter",
        type=int,
        default=STAGE2_DEFAULT_FINAL_ITER,
        help="Final stage2 checkpoint iteration. Adaptive supports larger endpoints such as 70000/80000.",
    )
    parser.add_argument(
        "--stage2-adaptive-episode-iterations",
        type=int,
        default=STAGE2_ADAPTIVE_DEFAULT_EPISODE_ITERATIONS,
        help="Adaptive stage2 episode length. Checkpoints are saved at the end of each adaptive episode.",
    )
    parser.add_argument(
        "--stage3-start-iter",
        type=int,
        default=None,
        help="Optional stage3 start checkpoint iteration within stage2. Defaults to the stage2 final iteration.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only print the commands that would run.",
    )
    parser.add_argument(
        "--force-stage3",
        action="store_true",
        help="Run stage3 even if its final checkpoint already exists.",
    )
    args = parser.parse_args()

    stage2_config = build_stage2_config(
        args.stage2_curriculum_mode,
        int(args.stage2_final_iter),
        int(args.stage2_adaptive_episode_iterations),
    )
    resolved_stage3_start_iter = resolve_stage3_start_iter(stage2_config, args.stage3_start_iter)

    selected_names = set(args.datasets) if args.datasets else None
    selected_scenes = [spec for spec in SCENES if selected_names is None or spec.dataset_dir in selected_names]
    if not selected_scenes:
        log("[scheduler] no datasets selected")
        return 0

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    work_queue: "queue.Queue[SceneSpec]" = queue.Queue()
    for spec in selected_scenes:
        work_queue.put(spec)

    summary: List[Dict[str, object]] = []
    failures: List[str] = []
    threads: List[threading.Thread] = []

    for worker_idx, gpu in enumerate(args.gpus):
        port_base = 6700 + gpu * 100
        thread = threading.Thread(
            target=worker,
            args=(
                gpu,
                port_base,
                work_queue,
                args.data_root,
                args.dry_run,
                args.force_stage3,
                stage2_config,
                args.stage3_start_iter,
                summary,
                failures,
            ),
            daemon=False,
            name=f"gpu-worker-{gpu}",
        )
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    summary_path = OUTPUT_ROOT / "train60_fastgs5_stage123_pipeline_jax_summary.json"
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "jax_data_root_candidates": [str(path) for path in JAX_DATA_ROOT_CANDIDATES],
        "data_root_override": str(args.data_root) if args.data_root is not None else "",
        "output_root": str(OUTPUT_ROOT),
        "gpus": args.gpus,
        "stage2_curriculum_mode": stage2_config.curriculum_mode,
        "stage2_output_leaf": stage2_config.output_leaf,
        "stage2_final_iter": int(stage2_config.final_iteration),
        "stage2_adaptive_episode_iterations": int(stage2_config.idu_episode_iterations)
        if stage2_config.curriculum_mode == "adaptive"
        else 0,
        "stage2_reference": stage2_config.reference,
        "stage2_datasets_type": stage2_config.datasets_type,
        "stage2_episode_iteration_schedule": list(stage2_config.episode_iteration_schedule),
        "stage2_available_checkpoints": list(stage2_config.checkpoint_iterations),
        "stage3_output_leaf_base": STAGE3_BASE_OUTPUT_LEAF,
        "stage3_start_iter": int(resolved_stage3_start_iter),
        "curriculum_comparison": build_curriculum_comparison(),
        "dry_run": args.dry_run,
        "force_stage3": args.force_stage3,
        "results": summary,
        "failures": failures,
    }
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"[summary] wrote {summary_path}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
