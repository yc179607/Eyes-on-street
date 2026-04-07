#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiment_output"

PYTHON_BIN = Path.home() / "miniforge3" / "envs" / "skyfall_fastgs" / "bin" / "python"
SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"
GROUNDING_DINO_ROOT = REPO_ROOT / "GroundingDINO"
GDINO_CONFIG = GROUNDING_DINO_ROOT / "groundingdino/config/GroundingDINO_SwinT_OGC.py"
GDINO_CKPT = REPO_ROOT / "groundingdino_swint_ogc.pth"

PRINT_LOCK = threading.Lock()
SUMMARY_LOCK = threading.Lock()


@dataclass(frozen=True)
class SceneSpec:
    scene: str
    gpu: int
    port_base: int
    manual_road_prompt: str
    manual_lane_prompt: str
    stage2_elevation_max: float


SCENES: Sequence[SceneSpec] = (
    SceneSpec(
        scene="Mar26_train",
        gpu=0,
        port_base=6310,
        manual_road_prompt="road . street . intersection . crossroads . asphalt road . drivable pavement .",
        manual_lane_prompt="lane marking . lane line . lane boundary . lane divider . white road marking . yellow road marking . dashed lane line . solid lane line . crosswalk . pedestrian crossing . road arrow . turn arrow . directional arrow . traffic lane marking .",
        stage2_elevation_max=46.0,
    )
    
)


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


def stage1_command(scene: str, output_dir: Path, port: int) -> List[str]:
    source_dir = DATA_ROOT / scene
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
    scene = spec.scene
    source_dir = DATA_ROOT / scene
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
        "--road_prior_use_gdino_sam",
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
    return cmd


def run_scene(spec: SceneSpec, summary: List[Dict[str, str]], failures: List[str]) -> None:
    env = build_env(spec.gpu)
    scene_root = OUTPUT_ROOT / spec.scene
    stage1_dir = scene_root / "stage1_base"
    stage2_dir = scene_root / "stage2_lane_gdino_sam"
    stage1_log = stage1_dir / "run_stage1.log"
    stage2_log = stage2_dir / "run_stage2.log"
    stage1_ckpt = stage1_dir / "chkpnt30000.pth"
    stage2_ckpt = stage2_dir / "chkpnt46000.pth"

    try:
        if not stage1_ckpt.exists():
            run_command(
                stage1_command(spec.scene, stage1_dir, spec.port_base + 1),
                env,
                stage1_log,
                f"{spec.scene}:stage1",
            )
        else:
            log(f"[{spec.scene}:stage1] skip existing checkpoint {stage1_ckpt}")

        if not stage2_ckpt.exists():
            run_command(
                stage2_command(spec, stage1_ckpt, stage2_dir, spec.port_base + 2),
                env,
                stage2_log,
                f"{spec.scene}:stage2",
            )
        else:
            log(f"[{spec.scene}:stage2] skip existing checkpoint {stage2_ckpt}")

        with SUMMARY_LOCK:
            summary.append(
                {
                    "scene": spec.scene,
                    "gpu": str(spec.gpu),
                    "stage1_dir": str(stage1_dir),
                    "stage1_checkpoint": str(stage1_ckpt),
                    "stage2_dir": str(stage2_dir),
                    "stage2_checkpoint": str(stage2_ckpt),
                    "stage2_mode": "manual_prompt_gdino_sam_lane",
                    "manual_road_prompt": spec.manual_road_prompt,
                    "manual_lane_prompt": spec.manual_lane_prompt,
                }
            )
    except Exception as exc:
        with SUMMARY_LOCK:
            failures.append(f"{spec.scene}: {exc}")
        log(f"[{spec.scene}] failed: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the experiment_output stage1/stage2 pipelines for the configured scenes.",
    )
    parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary: List[Dict[str, str]] = []
    failures: List[str] = []

    threads = [threading.Thread(target=run_scene, args=(spec, summary, failures), daemon=False) for spec in SCENES]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    summary_path = OUTPUT_ROOT / "experiment_output_summary.json"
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
