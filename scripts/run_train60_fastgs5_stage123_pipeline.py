#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shlex
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Sequence
# python scripts/run_train60_fastgs5_stage123_pipeline.py --datasets Johnpi_train Astoria_train Marks_train Mar31_train --gpus 0

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiment_train60_fastgs5"
TRAIN60_DATA_ROOT = Path("/home/yc8786/data4t/Yang/Experiment_skyfall/data/train_60")
NYC_DATA_ROOT_CANDIDATES = (
    REPO_ROOT / "data" / "datasets_NYC",
    Path("/home/yc8786/data4t/Yang/Skyfall-GS4_label/data/datasets_NYC"),
    Path("/home/yc8786/data4t/Yang/Skyfall-GS3/data/datasets_NYC"),
    Path("/home/yc8786/data4t/Yang/Skyfall-GS2/data/datasets_NYC"),
    Path("/home/yc8786/data4t/Yang/Skyfall-GS_origin/data/datasets_NYC"),
)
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
FLUX_LOCAL_DIR_CANDIDATES = (
    Path.home() / "models" / "FLUX.1-dev",
    Path.home() / "models" / "FLUX.1-dev-diffusers",
    Path.home() / "models" / "black-forest-labs" / "FLUX.1-dev",
    REPO_ROOT / "models" / "FLUX.1-dev",
    REPO_ROOT / "models" / "FLUX.1-dev-diffusers",
    REPO_ROOT / "models" / "black-forest-labs" / "FLUX.1-dev",
)

STAGE1_FINAL_ITER = 30_000
STAGE2_FINAL_ITER = 46_000
STAGE3_OUTPUT_LEAF = "stage3_local_focus_orbit_context_nomask"
STAGE3_LOG_NAME = "run_stage3_local_focus_context_nomask.log"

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
FULL_ROAD_QWEN_PROMPT = "full road surface and connected roadway"
COMMON_ROAD_PROMPT = (
    "road . street . intersection . crossroads . asphalt road . drivable pavement ."
)
FULL_ROAD_PROMPT = (
    "road . street . intersection . road junction . connected roadway . "
    "asphalt road . road surface . drivable pavement ."
)
BUS_TERMINAL_QWEN_PROMPT = "curved overpass interchange, ramps, and connected roadway"
BUS_TERMINAL_ROAD_PROMPT = (
    "curved overpass . overpass . elevated road . ramp . road surface . drivable pavement ."
)
BUS_TERMINAL_LANE_PROMPT = (
    "lane marking . lane line . white road marking . yellow road marking . "
    "road marking . crosswalk . road arrow ."
)
QBRIDGE_QWEN_PROMPT = "Brooklyn Bridge or bridge"
QBRIDGE_ROAD_PROMPT = (
    "Brooklyn Bridge . bridge . bridge deck . elevated road . road surface . drivable pavement ."
)
QBRIDGE_LANE_PROMPT = "lane marking . lane line . white road marking . yellow road marking . road marking ."

PRINT_LOCK = threading.Lock()
SUMMARY_LOCK = threading.Lock()


@dataclass(frozen=True)
class Stage3Config:
    output_leaf: str = STAGE3_OUTPUT_LEAF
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
    road_follow_height_offsets: str = "55,45,38"
    road_follow_local_orbit_margin: float = 18.0
    road_follow_episode_heights: str = "55,45,38"

    @property
    def final_iteration(self) -> int:
        n_eps = len([item for item in self.road_follow_episode_heights.split(",") if item.strip()])
        return STAGE2_FINAL_ITER + max(n_eps, 2) * 4_000


DEFAULT_STAGE3_CONFIG = Stage3Config()
QBRIDGE_STAGE3_CONFIG = replace(
    DEFAULT_STAGE3_CONFIG,
    road_follow_height_offsets="55,45,38",
    road_follow_episode_heights="55,45,38",
)


@dataclass(frozen=True)
class SceneSpec:
    dataset_dir: str
    qwen_prompt: str
    manual_road_prompt: str
    manual_lane_prompt: str = COMMON_LANE_PROMPT
    datasets_type: str = "jax_v1"
    stage2_elevation_max: float = 45.0
    stage2_mask_mode: str = MASK_MODE_AUTO
    stage2_prior_mode: str = PRIOR_MODE_DIRECT_GDINO_SAM
    stage3: Stage3Config = DEFAULT_STAGE3_CONFIG


SCENES: Sequence[SceneSpec] = (
    SceneSpec(
        dataset_dir="43nyc_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Stagg_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="416E_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
 
    SceneSpec(
        dataset_dir="Johnpi_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Astoria_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Marks_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Mar31_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Bedford_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="1951Ave_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Vanic_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="qb29_train",
            qwen_prompt=QBRIDGE_QWEN_PROMPT,
        manual_road_prompt=QBRIDGE_ROAD_PROMPT,
        manual_lane_prompt=QBRIDGE_LANE_PROMPT,
        stage2_mask_mode=MASK_MODE_FULL_SURFACE,
        stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
        stage3=QBRIDGE_STAGE3_CONFIG,
    ),
    SceneSpec(
        dataset_dir="Adam_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="nyc29_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Broadway_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="NYC_004",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
        datasets_type="nyc_v1",
    ),
    SceneSpec(
        dataset_dir="NYC_010",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
        datasets_type="nyc_v1",
    ),
    SceneSpec(
        dataset_dir="NYC_219",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
        datasets_type="nyc_v1",
    ),
    SceneSpec(
        dataset_dir="NYC_336",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
        datasets_type="nyc_v1",
    ),
    SceneSpec(
        dataset_dir="72henry_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="80Jamica_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="BusTerminal_train",
        qwen_prompt=BUS_TERMINAL_QWEN_PROMPT,
        manual_road_prompt=BUS_TERMINAL_ROAD_PROMPT,
        manual_lane_prompt=BUS_TERMINAL_LANE_PROMPT,
        stage2_mask_mode=MASK_MODE_FULL_SURFACE,
        stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
        stage3=DEFAULT_STAGE3_CONFIG,
    ),
    SceneSpec(
        dataset_dir="Lafayette_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Mar26_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Mar28_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="Qbridge_train",
        qwen_prompt=QBRIDGE_QWEN_PROMPT,
        manual_road_prompt=QBRIDGE_ROAD_PROMPT,
        manual_lane_prompt=QBRIDGE_LANE_PROMPT,
        stage2_mask_mode=MASK_MODE_FULL_SURFACE,
        stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
        stage3=QBRIDGE_STAGE3_CONFIG,
    ),
    SceneSpec(
        dataset_dir="Unionsqurare_train",
        qwen_prompt=COMMON_QWEN_PROMPT,
        manual_road_prompt=COMMON_ROAD_PROMPT,
    ),
    SceneSpec(
        dataset_dir="JAX_004",
        qwen_prompt=FULL_ROAD_QWEN_PROMPT,
        manual_road_prompt=FULL_ROAD_PROMPT,
        datasets_type="jax_v1",
        stage2_mask_mode=MASK_MODE_FULL_SURFACE,
        stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
    ),
    SceneSpec(
        dataset_dir="JAX_068",
        qwen_prompt=FULL_ROAD_QWEN_PROMPT,
        manual_road_prompt=FULL_ROAD_PROMPT,
        datasets_type="jax_v1",
        stage2_mask_mode=MASK_MODE_FULL_SURFACE,
        stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
    ),
    SceneSpec(
        dataset_dir="JAX_214",
        qwen_prompt=FULL_ROAD_QWEN_PROMPT,
        manual_road_prompt=FULL_ROAD_PROMPT,
        datasets_type="jax_v1",
        stage2_mask_mode=MASK_MODE_FULL_SURFACE,
        stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
    ),
    SceneSpec(
        dataset_dir="JAX_260",
        qwen_prompt=FULL_ROAD_QWEN_PROMPT,
        manual_road_prompt=FULL_ROAD_PROMPT,
        datasets_type="jax_v1",
        stage2_mask_mode=MASK_MODE_FULL_SURFACE,
        stage2_prior_mode=PRIOR_MODE_QWEN_GDINO_SAM,
    ),
)

_scene_names = [spec.dataset_dir for spec in SCENES]
_duplicate_scene_names = sorted({name for name in _scene_names if _scene_names.count(name) > 1})
if _duplicate_scene_names:
    raise ValueError(f"Duplicate dataset_dir entries in SCENES: {', '.join(_duplicate_scene_names)}")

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


def validate_flux_local_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"FLUX local directory not found: {resolved}")
    if not (resolved / "model_index.json").is_file():
        raise FileNotFoundError(
            "FLUX local directory must be a Diffusers pipeline folder containing "
            f"model_index.json: {resolved}"
        )
    return resolved


def resolve_flux_local_dir(path: Path | None) -> Path | None:
    if path is not None:
        return validate_flux_local_dir(path)

    for candidate in FLUX_LOCAL_DIR_CANDIDATES:
        resolved = candidate.expanduser().resolve()
        if resolved.is_dir() and (resolved / "model_index.json").is_file():
            return resolved

    return None


def require_existing(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def ensure_stage1_assets() -> None:
    require_existing(PYTHON_BIN, "Python binary")


def ensure_stage2_assets(spec: SceneSpec) -> None:
    require_existing(PYTHON_BIN, "Python binary")
    require_existing(GDINO_CONFIG, "GroundingDINO config")
    require_existing(GDINO_CKPT, "GroundingDINO checkpoint")
    require_existing(SAM2_CONFIG, "SAM2 config")
    require_existing(SAM2_CKPT, "SAM2 checkpoint")
    if spec.stage2_prior_mode == PRIOR_MODE_QWEN_GDINO_SAM:
        require_existing(QWEN_MODEL, "Qwen model")


def candidate_source_roots(spec: SceneSpec, data_root: Path | None) -> List[Path]:
    if data_root is not None:
        return [data_root]

    roots: List[Path] = []
    if spec.dataset_dir.endswith("_train"):
        roots.append(TRAIN60_DATA_ROOT)
    if spec.dataset_dir.startswith("NYC_"):
        roots.extend(NYC_DATA_ROOT_CANDIDATES)
    if spec.dataset_dir.startswith("JAX_"):
        roots.extend(JAX_DATA_ROOT_CANDIDATES)
    if not roots:
        roots.append(TRAIN60_DATA_ROOT)
        roots.extend(NYC_DATA_ROOT_CANDIDATES)
        roots.extend(JAX_DATA_ROOT_CANDIDATES)

    deduped: List[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        deduped.append(root)
    return deduped


def resolve_source_dir(spec: SceneSpec, data_root: Path | None) -> Path:
    tried: List[str] = []

    if data_root is not None and data_root.is_dir() and data_root.name == spec.dataset_dir:
        return data_root

    for root in candidate_source_roots(spec, data_root):
        candidate = root / spec.dataset_dir
        tried.append(str(candidate))
        if candidate.is_dir():
            return candidate

    raise FileNotFoundError(
        f"Dataset '{spec.dataset_dir}' was not found. Tried: {', '.join(tried)}"
    )


def expected_checkpoint(output_dir: Path, iteration: int) -> Path:
    return output_dir / f"chkpnt{iteration}.pth"


def resolve_stage2_mask_mode(spec: SceneSpec) -> str:
    if spec.stage2_mask_mode in (MASK_MODE_LANE_PRIMARY, MASK_MODE_FULL_SURFACE):
        return spec.stage2_mask_mode

    prompt_text = " ".join((spec.qwen_prompt, spec.manual_road_prompt)).lower()
    if any(keyword in prompt_text for keyword in BRIDGE_PROMPT_KEYWORDS):
        return MASK_MODE_FULL_SURFACE
    return MASK_MODE_LANE_PRIMARY


def stage2_output_candidates(spec: SceneSpec) -> Sequence[str]:
    mask_mode = resolve_stage2_mask_mode(spec)
    if spec.stage2_prior_mode == PRIOR_MODE_DIRECT_GDINO_SAM:
        if mask_mode == MASK_MODE_FULL_SURFACE:
            return ("stage2_full_mask_gdino_sam",)
        return ("stage2_lane_primary_gdino_sam",)

    if mask_mode == MASK_MODE_FULL_SURFACE:
        return ("stage2_qwen_only", "stage2_full_mask")
    return ("stage2_lane_primary",)


def resolve_stage2_dir(scene_root: Path, spec: SceneSpec) -> tuple[Path, str, bool]:
    for output_name in stage2_output_candidates(spec):
        candidate_dir = scene_root / output_name
        if expected_checkpoint(candidate_dir, STAGE2_FINAL_ITER).exists():
            return candidate_dir, output_name, True
    primary = stage2_output_candidates(spec)[0]
    return scene_root / primary, primary, False


def find_latest_road_prior_dir(stage_dir: Path) -> Path | None:
    road_root = stage_dir / "road_preserve"
    if not road_root.is_dir():
        return None

    latest: tuple[int, Path] | None = None
    for child in road_root.iterdir():
        if not child.is_dir():
            continue
        match = re.fullmatch(r"chkpnt(\d+)", child.name)
        if match is None:
            continue
        if not (child / "road_prior.npz").exists():
            continue
        if not (child / "road_prior.json").exists():
            continue
        iteration = int(match.group(1))
        if latest is None or iteration > latest[0]:
            latest = (iteration, child)
    return latest[1] if latest is not None else None


def should_reuse_stage2_road_prior(spec: SceneSpec, road_prior_dir: Path | None) -> bool:
    if road_prior_dir is None:
        return False
    return resolve_stage2_mask_mode(spec) == MASK_MODE_FULL_SURFACE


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


def stage2_command(spec: SceneSpec, source_dir: Path, stage1_ckpt: Path, output_dir: Path, port: int) -> List[str]:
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
        "6",
        "--idu_num_samples_per_view",
        "2",
        "--idu_render_size",
        "1024",
        "--idu_grid_size",
        "3",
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


def stage3_command(
    spec: SceneSpec,
    source_dir: Path,
    stage2_ckpt: Path,
    output_dir: Path,
    port: int,
    road_prior_dir: Path | None,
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
        str(stage2_ckpt),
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
        str(max(len([item for item in stage3.road_follow_episode_heights.split(",") if item.strip()]), 2)),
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
            "--no_road_preserve_lane_only",
        ]
    )

    if spec.stage2_prior_mode == PRIOR_MODE_DIRECT_GDINO_SAM:
        cmd.append("--road_prior_use_gdino_sam")
    elif spec.stage2_prior_mode == PRIOR_MODE_QWEN_GDINO_SAM:
        cmd.extend(
            [
                "--road_prior_use_qwen_gdino_sam",
                "--road_prior_use_qwen_boxes_only",
                "--road_prior_qwen_model_path",
                str(QWEN_MODEL),
                "--road_prior_qwen_box_description",
                spec.qwen_prompt,
            ]
        )
    else:
        raise ValueError(f"Unsupported stage2_prior_mode={spec.stage2_prior_mode}")

    return cmd


def run_scene(
    spec: SceneSpec,
    gpu: int,
    port_base: int,
    data_root: Path | None,
    flux_local_dir: Path | None,
    dry_run: bool,
    force_stage3: bool,
    summary: List[Dict[str, object]],
    failures: List[str],
) -> None:
    env = build_env(gpu)
    if flux_local_dir is not None:
        env["SKYFALL_FLUX_LOCAL_DIR"] = str(flux_local_dir)
        env["SKYFALL_FLUX_REQUIRE_LOCAL"] = "1"
    scene_root = OUTPUT_ROOT / spec.dataset_dir
    stage1_dir = scene_root / "stage1_base"
    stage1_log = stage1_dir / "run_stage1.log"
    stage1_ckpt = expected_checkpoint(stage1_dir, STAGE1_FINAL_ITER)

    stage2_dir, stage2_output_name, stage2_preexisting = resolve_stage2_dir(scene_root, spec)
    stage2_log = stage2_dir / "run_stage2.log"
    stage2_ckpt = expected_checkpoint(stage2_dir, STAGE2_FINAL_ITER)
    stage2_mask_mode = resolve_stage2_mask_mode(spec)

    stage3_dir = scene_root / spec.stage3.output_leaf
    stage3_log = stage3_dir / STAGE3_LOG_NAME
    stage3_ckpt = expected_checkpoint(stage3_dir, spec.stage3.final_iteration)

    try:
        source_dir = resolve_source_dir(spec, data_root)
        stage1_cmd = stage1_command(spec, source_dir, stage1_dir, port_base + 1)
        stage2_cmd = stage2_command(spec, source_dir, stage1_ckpt, stage2_dir, port_base + 2)

        scene_record: Dict[str, object] = {
            "dataset_dir": spec.dataset_dir,
            "source_dir": str(source_dir),
            "datasets_type": spec.datasets_type,
            "gpu": gpu,
            "stage1_dir": str(stage1_dir),
            "stage1_checkpoint": str(stage1_ckpt),
            "stage2_dir": str(stage2_dir),
            "stage2_checkpoint": str(stage2_ckpt),
            "stage2_output_name": stage2_output_name,
            "stage2_preexisting_checkpoint": stage2_preexisting,
            "stage2_mask_mode": stage2_mask_mode,
            "stage2_prior_mode": spec.stage2_prior_mode,
            "stage3_dir": str(stage3_dir),
            "stage3_checkpoint": str(stage3_ckpt),
            "stage3_mode": spec.stage3.output_leaf,
            "prompt": spec.qwen_prompt,
            "manual_road_prompt": spec.manual_road_prompt,
            "manual_lane_prompt": spec.manual_lane_prompt,
            "stage3_config": asdict(spec.stage3),
            "flux_local_dir": str(flux_local_dir) if flux_local_dir is not None else "",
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
                ensure_stage2_assets(spec)
            run_command(stage2_cmd, env, stage2_log, f"{spec.dataset_dir}:stage2:gpu{gpu}", dry_run)
        else:
            log(f"[{spec.dataset_dir}:stage2:gpu{gpu}] skip existing checkpoint {stage2_ckpt}")

        stage3_existing_prior = find_latest_road_prior_dir(stage2_dir)
        stage3_reused_prior = stage3_existing_prior if should_reuse_stage2_road_prior(spec, stage3_existing_prior) else None
        stage3_prior_strategy = (
            "reuse_stage2_prior" if stage3_reused_prior is not None else "extract_from_stage2_checkpoint"
        )
        stage3_cmd = stage3_command(spec, source_dir, stage2_ckpt, stage3_dir, port_base + 3, stage3_reused_prior)

        scene_record["stage3_prior_strategy"] = stage3_prior_strategy
        scene_record["stage3_road_prior_path"] = str(stage3_reused_prior) if stage3_reused_prior is not None else ""
        scene_record["commands"]["stage3"] = command_to_string(stage3_cmd)

        if not stage3_ckpt.exists() or force_stage3:
            if not dry_run and stage3_reused_prior is None:
                ensure_stage2_assets(spec)
            run_command(
                stage3_cmd,
                env,
                stage3_log,
                f"{spec.dataset_dir}:stage3:gpu{gpu}",
                dry_run,
            )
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
    flux_local_dir: Path | None,
    dry_run: bool,
    force_stage3: bool,
    summary: List[Dict[str, object]],
    failures: List[str],
) -> None:
    while True:
        try:
            spec = work_queue.get_nowait()
        except queue.Empty:
            return
        try:
            run_scene(spec, gpu, port_base, data_root, flux_local_dir, dry_run, force_stage3, summary, failures)
        finally:
            work_queue.task_done()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Skyfall-fastGS5 pipeline from stage1 -> stage2 -> stage3 "
            f"using only the {STAGE3_OUTPUT_LEAF} stage3 mode."
        ),
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        choices=sorted(SCENE_INDEX.keys()),
        help="Optional subset of dataset directories to run.",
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
        "--flux-local-dir",
        type=Path,
        default=None,
        help=(
            "Optional local Diffusers FLUX pipeline directory. "
            "If set, stage2/stage3 will require this local model and will not fall back to Hugging Face."
        ),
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

    selected_names = set(args.datasets) if args.datasets else None
    selected_scenes = [spec for spec in SCENES if selected_names is None or spec.dataset_dir in selected_names]
    if not selected_scenes:
        log("[scheduler] no datasets selected")
        return 0

    flux_local_dir = resolve_flux_local_dir(args.flux_local_dir)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if flux_local_dir is not None:
        log(f"[flux] using local FLUX directory: {flux_local_dir}")
    else:
        log("[flux] no local FLUX directory auto-detected; Hugging Face fallback remains enabled unless explicitly overridden")

    work_queue: "queue.Queue[SceneSpec]" = queue.Queue()
    for spec in selected_scenes:
        work_queue.put(spec)

    summary: List[Dict[str, object]] = []
    failures: List[str] = []
    threads: List[threading.Thread] = []

    for worker_idx, gpu in enumerate(args.gpus):
        port_base = 6500 + worker_idx * 100
        thread = threading.Thread(
            target=worker,
            args=(gpu, port_base, work_queue, args.data_root, flux_local_dir, args.dry_run, args.force_stage3, summary, failures),
            daemon=False,
            name=f"gpu-worker-{gpu}",
        )
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    summary_path = OUTPUT_ROOT / "train60_fastgs5_stage123_pipeline_summary.json"
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train60_data_root": str(TRAIN60_DATA_ROOT),
        "nyc_data_root_candidates": [str(path) for path in NYC_DATA_ROOT_CANDIDATES],
        "jax_data_root_candidates": [str(path) for path in JAX_DATA_ROOT_CANDIDATES],
        "data_root_override": str(args.data_root) if args.data_root is not None else "",
        "flux_local_dir": str(flux_local_dir) if flux_local_dir is not None else "",
        "output_root": str(OUTPUT_ROOT),
        "gpus": args.gpus,
        "stage3_mode": STAGE3_OUTPUT_LEAF,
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
