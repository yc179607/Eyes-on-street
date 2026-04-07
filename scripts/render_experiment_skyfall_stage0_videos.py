#!/usr/bin/env python3
from __future__ import annotations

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
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiment_skyfall_three_scene" / "fastgs5_stage0_base"
FUSED_ROOT = REPO_ROOT / "fused" / "experiment_skyfall_three_scene" / "fastgs5_stage0_base"
CAMERA_ROOT = REPO_ROOT / "camera_path" / "experiment_skyfall_three_scene" / "fastgs5_stage0_base"
SUMMARY_PATH = REPO_ROOT / "outputs" / "experiment_skyfall_three_scene" / "stage0_render_video_summary.json"
PYTHON_BIN = Path.home() / "miniforge3" / "envs" / "skyfall_fastgs" / "bin" / "python"

PRINT_LOCK = threading.Lock()
SUMMARY_LOCK = threading.Lock()


@dataclass(frozen=True)
class SceneSpec:
    scene: str
    gpu: int
    port_hint: int


SCENES: Sequence[SceneSpec] = (
    SceneSpec(scene="38Manhattan", gpu=0, port_hint=0),
    SceneSpec(scene="Jamica61", gpu=1, port_hint=0),
    SceneSpec(scene="Queensboro_Bridge", gpu=0, port_hint=0),
)

ITERATION = 30000
CAMERA_TARGET = "0,0,0"
CAMERA_FOV = "60"
CAMERA_ELEVATION = "35"
CAMERA_RADIUS = "110"
CAMERA_NUM_FRAME = "240"
CAMERA_FPS = "24"
CAMERA_HEIGHT = "1024"
CAMERA_WIDTH = "1024"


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


def create_fused_ply_command(model_path: Path, output_ply: Path) -> List[str]:
    return [
        str(PYTHON_BIN),
        "create_fused_ply.py",
        "-m",
        str(model_path),
        "--output_ply",
        str(output_ply),
        "--iteration",
        str(ITERATION),
        "--load_from_checkpoints",
    ]


def gen_render_path_command(output_folder: Path) -> List[str]:
    return [
        str(PYTHON_BIN),
        "gen_render_path.py",
        "--fov",
        CAMERA_FOV,
        "--target",
        CAMERA_TARGET,
        "--elevation",
        CAMERA_ELEVATION,
        "--radius",
        CAMERA_RADIUS,
        "--num_frame",
        CAMERA_NUM_FRAME,
        "--fps",
        CAMERA_FPS,
        "--height",
        CAMERA_HEIGHT,
        "--width",
        CAMERA_WIDTH,
        "--output_folder",
        str(output_folder),
    ]


def render_video_command(model_path: Path, camera_path: Path) -> List[str]:
    return [
        str(PYTHON_BIN),
        "render_video.py",
        "-m",
        str(model_path),
        "--camera_path",
        str(camera_path),
        "--load_from_checkpoints",
        "--iteration",
        str(ITERATION),
        "--save_images",
    ]


def run_scene(spec: SceneSpec, results: List[Dict[str, str]], failures: List[str]) -> None:
    model_path = OUTPUT_ROOT / spec.scene
    checkpoint_path = model_path / f"chkpnt{ITERATION}.pth"
    if not checkpoint_path.exists():
        failures.append(f"{spec.scene}: missing checkpoint {checkpoint_path}")
        return

    scene_slug = spec.scene
    fused_ply = FUSED_ROOT / f"{scene_slug}_fused_iter{ITERATION}.ply"
    camera_dir = CAMERA_ROOT / scene_slug
    camera_json = camera_dir / f"r{int(CAMERA_RADIUS)}_e{int(CAMERA_ELEVATION)}_fov{int(CAMERA_FOV)}.json"
    log_path = model_path / "run_render_video_stage0.log"
    env = build_env(spec.gpu)

    try:
        if not fused_ply.exists():
            run_command(
                create_fused_ply_command(model_path, fused_ply),
                env,
                log_path,
                f"{spec.scene}:create_fused_ply",
            )
        else:
            log(f"[{spec.scene}:create_fused_ply] skip existing {fused_ply}")

        if not camera_json.exists():
            run_command(
                gen_render_path_command(camera_dir),
                env,
                log_path,
                f"{spec.scene}:gen_render_path",
            )
        else:
            log(f"[{spec.scene}:gen_render_path] skip existing {camera_json}")

        run_command(
            render_video_command(model_path, camera_json),
            env,
            log_path,
            f"{spec.scene}:render_video",
        )

        video_path = model_path / "video" / f"ours_{ITERATION}" / f"{camera_json.stem}.mp4"
        with SUMMARY_LOCK:
            results.append(
                {
                    "scene": spec.scene,
                    "gpu": str(spec.gpu),
                    "model_path": str(model_path),
                    "fused_ply": str(fused_ply),
                    "camera_path": str(camera_json),
                    "video_path": str(video_path),
                    "log_path": str(log_path),
                }
            )
    except Exception as exc:
        with SUMMARY_LOCK:
            failures.append(f"{spec.scene}: {exc}")
        log(f"[{spec.scene}] failed: {exc}")


def worker(task_list: Sequence[SceneSpec], results: List[Dict[str, str]], failures: List[str]) -> None:
    for spec in task_list:
        run_scene(spec, results, failures)


def main() -> int:
    FUSED_ROOT.mkdir(parents=True, exist_ok=True)
    CAMERA_ROOT.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, str]] = []
    failures: List[str] = []

    tasks_by_gpu: Dict[int, List[SceneSpec]] = {}
    for spec in SCENES:
        tasks_by_gpu.setdefault(spec.gpu, []).append(spec)

    threads = [
        threading.Thread(target=worker, args=(task_list, results, failures), daemon=False)
        for _, task_list in sorted(tasks_by_gpu.items())
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "iteration": ITERATION,
        "camera": {
            "target": CAMERA_TARGET,
            "fov": CAMERA_FOV,
            "elevation": CAMERA_ELEVATION,
            "radius": CAMERA_RADIUS,
            "num_frame": CAMERA_NUM_FRAME,
            "fps": CAMERA_FPS,
            "height": CAMERA_HEIGHT,
            "width": CAMERA_WIDTH,
        },
        "results": results,
        "failures": failures,
    }
    SUMMARY_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"[summary] wrote {SUMMARY_PATH}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
