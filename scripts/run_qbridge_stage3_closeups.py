#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/home/yc8786/data4t/Yang/Experiment_skyfall/data/train_60")
SCENE_NAME = "Qbridge_train"
SCENE_ROOT = REPO_ROOT / "outputs" / "experiment_train60_fastgs5" / SCENE_NAME
STAGE2_DIR = SCENE_ROOT / "stage2_qwen_only"
STAGE2_CKPT = STAGE2_DIR / "chkpnt46000.pth"
STAGE2_ROAD_PRIOR = STAGE2_DIR / "road_preserve" / "chkpnt42000"

PYTHON_BIN = Path.home() / "miniforge3" / "envs" / "skyfall_fastgs" / "bin" / "python"
SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"
QWEN_MODEL = REPO_ROOT / "models" / "Qwen2.5-VL-3B"

QWEN_PROMPT = "Brooklyn Bridge or bridge"
MANUAL_ROAD_PROMPT = "Brooklyn Bridge . bridge . bridge deck . elevated road . road surface . drivable pavement ."
MANUAL_LANE_PROMPT = "lane marking . lane line . white road marking . yellow road marking . road marking ."


@dataclass(frozen=True)
class Stage3Preset:
    name: str
    output_leaf: str
    port: int
    idu_train_ratio: float
    road_local_train_ratio: float
    road_local_fov_deg: float
    road_masked_edit_enabled: bool
    road_masked_edit_protect_lane_markings: bool
    road_follow_mode: str
    road_local_num_cams_per_anchor: int
    road_follow_num_focus_centers: int
    road_follow_lookahead: float
    road_follow_tilt_deg: float
    road_follow_arc_span_deg: float
    road_follow_cluster_radius_scale: float
    road_follow_cluster_radius_min: float
    road_follow_cluster_radius_max: float
    road_follow_cluster_height_low: float
    road_follow_cluster_height_high_min: float
    road_follow_cluster_height_high_max: float
    # Used by mask_outer_multi_focus mode
    road_follow_num_waypoints: int = 20
    road_follow_mask_height_offset: float = 20.0
    # Used by mask_outer_safe_orbit mode
    road_follow_outer_safe_margin: float = 8.0
    road_follow_min_clearance: float = 6.0
    road_follow_los_clearance: float = 3.0
    road_follow_height_offsets: str = "35,30,25"
    # Used by mask_local_focus_orbit mode
    road_follow_local_orbit_margin: float = 10.0
    road_follow_episode_heights: str = "45,40,35"

    @property
    def final_iteration(self) -> int:
        n_eps = len([v for v in self.road_follow_episode_heights.split(",") if v.strip()]) if self.road_follow_episode_heights else 2
        return 46_000 + max(n_eps, 2) * 4_000


PRESETS: Dict[str, Stage3Preset] = {
    "very_close": Stage3Preset(
        name="very_close",
        output_leaf="stage3_very_close_mask_cluster_orbit_editmask",
        port=6713,
        idu_train_ratio=0.0,
        road_local_train_ratio=0.40,
        road_local_fov_deg=40.0,
        road_masked_edit_enabled=True,
        road_masked_edit_protect_lane_markings=True,
        road_follow_mode="mask_cluster_orbit",
        road_local_num_cams_per_anchor=3,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=20.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=68.0,
        road_follow_cluster_radius_scale=0.75,
        road_follow_cluster_radius_min=20.0,
        road_follow_cluster_radius_max=30.0,
        road_follow_cluster_height_low=20.0,
        road_follow_cluster_height_high_min=30.0,
        road_follow_cluster_height_high_max=32.0,
    ),
    "medium_close": Stage3Preset(
        name="medium_close",
        output_leaf="stage3_medium_close_mask_cluster_orbit_editmask",
        port=6712,
        idu_train_ratio=0.0,
        road_local_train_ratio=0.35,
        road_local_fov_deg=50,
        road_masked_edit_enabled=True,
        road_masked_edit_protect_lane_markings=True,
        road_follow_mode="mask_cluster_orbit",
        road_local_num_cams_per_anchor=5,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=22.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=50,
        road_follow_cluster_radius_scale=0.58,
        road_follow_cluster_radius_min=14.0,
        road_follow_cluster_radius_max=24.0,
        road_follow_cluster_height_low=50.0,
        road_follow_cluster_height_high_min=60.0,
        road_follow_cluster_height_high_max=65.0,
    ),
    "outer_multi_focus": Stage3Preset(
        name="outer_multi_focus",
        output_leaf="stage3_outer_multi_focus_editmask2",
        port=6711,
        idu_train_ratio=0.0,
        road_local_train_ratio=0.35,
        road_local_fov_deg=50.0,
        road_masked_edit_enabled=True,
        road_masked_edit_protect_lane_markings=True,
        road_follow_mode="mask_outer_multi_focus",
        road_local_num_cams_per_anchor=5,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=22.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=50.0,
        road_follow_cluster_radius_scale=0.58,
        road_follow_cluster_radius_min=14.0,
        road_follow_cluster_radius_max=24.0,
        road_follow_cluster_height_low=30.0,
        road_follow_cluster_height_high_min=40.0,
        road_follow_cluster_height_high_max=42.0,
        road_follow_num_waypoints=20,
        road_follow_mask_height_offset=40.0,
    ),
    "outer_safe_orbit": Stage3Preset(
        name="outer_safe_orbit",
        output_leaf="stage3_outer_safe_orbit_editmask",
        port=6710,
        idu_train_ratio=0.0,
        road_local_train_ratio=0.35,
        road_local_fov_deg=50.0,
        road_masked_edit_enabled=True,
        road_masked_edit_protect_lane_markings=True,
        road_follow_mode="mask_outer_safe_orbit",
        road_local_num_cams_per_anchor=5,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=22.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=50.0,
        road_follow_cluster_radius_scale=0.58,
        road_follow_cluster_radius_min=14.0,
        road_follow_cluster_radius_max=24.0,
        road_follow_cluster_height_low=30.0,
        road_follow_cluster_height_high_min=40.0,
        road_follow_cluster_height_high_max=42.0,
        road_follow_num_waypoints=20,
        road_follow_mask_height_offset=20.0,
        road_follow_outer_safe_margin=8.0,
        road_follow_min_clearance=6.0,
        road_follow_los_clearance=3.0,
        road_follow_height_offsets="35,30,25",
    ),
    "local_focus_orbit": Stage3Preset(
        name="local_focus_orbit",
        output_leaf="stage3_local_focus_orbit_editmask",
        port=6709,
        idu_train_ratio=0.0,
        road_local_train_ratio=0.35,
        road_local_fov_deg=50.0,
        road_masked_edit_enabled=True,
        road_masked_edit_protect_lane_markings=True,
        road_follow_mode="mask_local_focus_orbit",
        road_local_num_cams_per_anchor=5,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=22.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=50.0,
        road_follow_cluster_radius_scale=0.58,
        road_follow_cluster_radius_min=14.0,
        road_follow_cluster_radius_max=24.0,
        road_follow_cluster_height_low=30.0,
        road_follow_cluster_height_high_min=40.0,
        road_follow_cluster_height_high_max=42.0,
        road_follow_num_waypoints=20,
        road_follow_mask_height_offset=20.0,
        road_follow_outer_safe_margin=8.0,
        road_follow_min_clearance=6.0,
        road_follow_los_clearance=3.0,
        road_follow_height_offsets="55,40,25",
        road_follow_local_orbit_margin=10.0,
        road_follow_episode_heights="65,50,35",
    ),
    "local_focus_nomask_lowratio": Stage3Preset(
        name="local_focus_nomask_lowratio",
        output_leaf="stage3_local_focus_orbit_nomask_lowratio",
        port=6708,
        idu_train_ratio=0.0,
        road_local_train_ratio=0.12,
        road_local_fov_deg=50.0,
        road_masked_edit_enabled=False,
        road_masked_edit_protect_lane_markings=False,
        road_follow_mode="mask_local_focus_orbit",
        road_local_num_cams_per_anchor=5,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=22.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=50.0,
        road_follow_cluster_radius_scale=0.58,
        road_follow_cluster_radius_min=14.0,
        road_follow_cluster_radius_max=24.0,
        road_follow_cluster_height_low=30.0,
        road_follow_cluster_height_high_min=40.0,
        road_follow_cluster_height_high_max=42.0,
        road_follow_num_waypoints=20,
        road_follow_mask_height_offset=20.0,
        road_follow_outer_safe_margin=8.0,
        road_follow_min_clearance=6.0,
        road_follow_los_clearance=3.0,
        road_follow_height_offsets="55,40,25",
        road_follow_local_orbit_margin=10.0,
        road_follow_episode_heights="65,50,35",
    ),
    "local_focus_context_nomask": Stage3Preset(
        name="local_focus_context_nomask",
        output_leaf="stage3_local_focus_orbit_context_nomask",
        port=6707,
        idu_train_ratio=0.0,
        road_local_train_ratio=0.12,
        road_local_fov_deg=58.0,
        road_masked_edit_enabled=False,
        road_masked_edit_protect_lane_markings=False,
        road_follow_mode="mask_local_focus_orbit",
        road_local_num_cams_per_anchor=5,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=22.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=50.0,
        road_follow_cluster_radius_scale=0.58,
        road_follow_cluster_radius_min=14.0,
        road_follow_cluster_radius_max=24.0,
        road_follow_cluster_height_low=30.0,
        road_follow_cluster_height_high_min=40.0,
        road_follow_cluster_height_high_max=42.0,
        road_follow_num_waypoints=20,
        road_follow_mask_height_offset=20.0,
        road_follow_outer_safe_margin=8.0,
        road_follow_min_clearance=6.0,
        road_follow_los_clearance=3.0,
        road_follow_height_offsets="55,45,38",
        road_follow_local_orbit_margin=18.0,
        road_follow_episode_heights="55,45,38",
    ),
    "outer_safe_nomask_lowratio": Stage3Preset(
        name="outer_safe_nomask_lowratio",
        output_leaf="stage3_outer_safe_orbit_nomask_lowratio",
        port=6706,
        idu_train_ratio=0.0,
        road_local_train_ratio=0.12,
        road_local_fov_deg=58.0,
        road_masked_edit_enabled=False,
        road_masked_edit_protect_lane_markings=False,
        road_follow_mode="mask_outer_safe_orbit",
        road_local_num_cams_per_anchor=5,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=24.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=60.0,
        road_follow_cluster_radius_scale=0.58,
        road_follow_cluster_radius_min=14.0,
        road_follow_cluster_radius_max=24.0,
        road_follow_cluster_height_low=30.0,
        road_follow_cluster_height_high_min=40.0,
        road_follow_cluster_height_high_max=42.0,
        road_follow_num_waypoints=20,
        road_follow_mask_height_offset=20.0,
        road_follow_outer_safe_margin=8.0,
        road_follow_min_clearance=6.0,
        road_follow_los_clearance=3.0,
        road_follow_height_offsets="45,35,28",
        road_follow_local_orbit_margin=10.0,
        road_follow_episode_heights="45,35,28",
    ),
    "outer_safe_hybrid_nomask": Stage3Preset(
        name="outer_safe_hybrid_nomask",
        output_leaf="stage3_outer_safe_orbit_hybrid_nomask",
        port=6705,
        idu_train_ratio=0.20,
        road_local_train_ratio=0.10,
        road_local_fov_deg=58.0,
        road_masked_edit_enabled=False,
        road_masked_edit_protect_lane_markings=False,
        road_follow_mode="mask_outer_safe_orbit",
        road_local_num_cams_per_anchor=5,
        road_follow_num_focus_centers=4,
        road_follow_lookahead=24.0,
        road_follow_tilt_deg=9.0,
        road_follow_arc_span_deg=60.0,
        road_follow_cluster_radius_scale=0.58,
        road_follow_cluster_radius_min=14.0,
        road_follow_cluster_radius_max=24.0,
        road_follow_cluster_height_low=30.0,
        road_follow_cluster_height_high_min=40.0,
        road_follow_cluster_height_high_max=42.0,
        road_follow_num_waypoints=20,
        road_follow_mask_height_offset=20.0,
        road_follow_outer_safe_margin=8.0,
        road_follow_min_clearance=6.0,
        road_follow_los_clearance=3.0,
        road_follow_height_offsets="45,35,28",
        road_follow_local_orbit_margin=10.0,
        road_follow_episode_heights="45,35,28",
    ),
}


PRESET_ALIASES: Dict[str, str] = {
    preset.output_leaf: name for name, preset in PRESETS.items()
}


def log(message: str) -> None:
    print(message, flush=True)


def command_to_string(cmd: Sequence[str]) -> str:
    return shlex.join([str(part) for part in cmd])


def build_env(gpu: int) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def require_existing(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def resolve_preset_name(name: str) -> str:
    if name in PRESETS:
        return name
    if name in PRESET_ALIASES:
        return PRESET_ALIASES[name]
    valid = sorted(list(PRESETS.keys()) + list(PRESET_ALIASES.keys()))
    raise KeyError(f"Unknown preset '{name}'. Valid presets: {', '.join(valid)}")


def stage3_command(preset: Stage3Preset, output_dir: Path) -> List[str]:
    source_dir = DATA_ROOT / SCENE_NAME
    cmd = [
        str(PYTHON_BIN),
        "train.py",
        "-s",
        str(source_dir),
        "-m",
        str(output_dir),
        "--start_checkpoint",
        str(STAGE2_CKPT),
        "--iterative_datasets_update",
        "--eval",
        "--port",
        str(preset.port),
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
        str(max(len([v for v in preset.road_follow_episode_heights.split(",") if v.strip()]), 2)),
        "--idu_episode_iterations",
        "4000",
        "--idu_densify_until_iter",
        "1000",
        "--idu_train_ratio",
        f"{preset.idu_train_ratio:.2f}",
        "--road_local_refine_enabled",
        "--road_local_train_enabled",
        "--road_local_train_ratio",
        f"{preset.road_local_train_ratio:.2f}",
        "--road_local_use_flow_edit",
        "--road_local_use_moge",
        "--road_local_fov_deg",
        f"{preset.road_local_fov_deg:.1f}",
        "--road_local_num_cams_per_anchor",
        str(preset.road_local_num_cams_per_anchor),
        "--road_follow_cameras_enabled",
        "--road_follow_mode",
        preset.road_follow_mode,
        "--road_follow_num_focus_centers",
        str(preset.road_follow_num_focus_centers),
        "--road_follow_lookahead",
        f"{preset.road_follow_lookahead:.1f}",
        "--road_follow_tilt_deg",
        f"{preset.road_follow_tilt_deg:.1f}",
        "--road_follow_arc_span_deg",
        f"{preset.road_follow_arc_span_deg:.1f}",
        "--road_follow_cluster_radius_scale",
        f"{preset.road_follow_cluster_radius_scale:.2f}",
        "--road_follow_cluster_radius_min",
        f"{preset.road_follow_cluster_radius_min:.1f}",
        "--road_follow_cluster_radius_max",
        f"{preset.road_follow_cluster_radius_max:.1f}",
        "--road_follow_cluster_height_low",
        f"{preset.road_follow_cluster_height_low:.1f}",
        "--road_follow_cluster_height_high_min",
        f"{preset.road_follow_cluster_height_high_min:.1f}",
        "--road_follow_cluster_height_high_max",
        f"{preset.road_follow_cluster_height_high_max:.1f}",
        "--road_follow_num_waypoints",
        str(preset.road_follow_num_waypoints),
        "--road_follow_mask_height_offset",
        f"{preset.road_follow_mask_height_offset:.1f}",
        "--road_follow_outer_safe_margin",
        f"{preset.road_follow_outer_safe_margin:.1f}",
        "--road_follow_min_clearance",
        f"{preset.road_follow_min_clearance:.1f}",
        "--road_follow_los_clearance",
        f"{preset.road_follow_los_clearance:.1f}",
        "--road_follow_height_offsets",
        preset.road_follow_height_offsets,
        "--road_follow_local_orbit_margin",
        f"{preset.road_follow_local_orbit_margin:.1f}",
        "--road_follow_episode_heights",
        preset.road_follow_episode_heights,
        "--road_prior_path",
        str(STAGE2_ROAD_PRIOR),
        "--road_prior_use_qwen_gdino_sam",
        "--road_prior_use_qwen_boxes_only",
        "--road_prior_qwen_model_path",
        str(QWEN_MODEL),
        "--road_prior_qwen_box_description",
        QWEN_PROMPT,
        "--road_prior_manual_road_prompt",
        MANUAL_ROAD_PROMPT,
        "--road_prior_manual_lane_prompt",
        MANUAL_LANE_PROMPT,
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
        "--idu_flow_edit_n_min",
        "2",
        "--idu_flow_edit_n_max",
        "5",
    ]
    if preset.road_masked_edit_enabled:
        cmd.extend(["--road_masked_edit_enabled"])
        if preset.road_masked_edit_protect_lane_markings:
            cmd.extend(["--road_masked_edit_protect_lane_markings"])
    return cmd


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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Qbridge_train stage3 close-up refinement presets sequentially.",
    )
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["local_focus_context_nomask"],
        help="Preset list to run in order.",
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU id to use.")
    parser.add_argument("--dry_run", action="store_true", help="Only print commands without running.")
    parser.add_argument("--force", action="store_true", help="Run even if the final checkpoint already exists.")
    args = parser.parse_args()

    require_existing(PYTHON_BIN, "Python binary")
    require_existing(STAGE2_CKPT, "Stage2 checkpoint")
    require_existing(STAGE2_ROAD_PRIOR / "road_prior.npz", "Shared road prior npz")
    require_existing(STAGE2_ROAD_PRIOR / "road_prior.json", "Shared road prior json")

    env = build_env(args.gpu)
    run_stamp = time.strftime("%Y%m%d_%H%M%S")
    summary_records: List[Dict[str, object]] = []
    resolved_presets = [resolve_preset_name(name) for name in args.presets]

    for preset_name in resolved_presets:
        preset = PRESETS[preset_name]
        output_dir = SCENE_ROOT / preset.output_leaf
        log_path = output_dir / f"run_stage3_{preset.name}.log"
        final_ckpt = output_dir / f"chkpnt{preset.final_iteration}.pth"
        cmd = stage3_command(preset, output_dir)

        summary_records.append(
            {
                "preset": preset.name,
                "gpu": args.gpu,
                "output_dir": str(output_dir),
                "log_path": str(log_path),
                "start_checkpoint": str(STAGE2_CKPT),
                "expected_final_checkpoint": str(final_ckpt),
                "command": command_to_string(cmd),
                "preset_args": asdict(preset),
            }
        )

        if final_ckpt.exists() and not args.force:
            log(f"[{preset.name}] skip existing checkpoint {final_ckpt}")
            continue

        if args.dry_run:
            log(f"[{preset.name}] dry-run")
            log(command_to_string(cmd))
            continue

        run_command(cmd, env, log_path, f"{SCENE_NAME}:{preset.name}:gpu{args.gpu}")

    summary_path = SCENE_ROOT / f"stage3_closeup_run_{run_stamp}.json"
    summary_path.write_text(json.dumps(summary_records, indent=2), encoding="utf-8")
    log(f"[summary] wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
