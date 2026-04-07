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
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiment_train60_fastgs5"
CAMERA_ROOT = REPO_ROOT / "camera_path" / "experiment_train60_fastgs5"
SUMMARY_PATH = OUTPUT_ROOT / "render_video_summary.json"
PYTHON_BIN = Path.home() / "miniforge3" / "envs" / "skyfall_fastgs" / "bin" / "python"

PRINT_LOCK = threading.Lock()
SUMMARY_LOCK = threading.Lock()

CAMERA_TARGET = "0,0,0"
CAMERA_FOV = "60"
CAMERA_ELEVATION = "35"
CAMERA_RADIUS = "110"
CAMERA_NUM_FRAME = "240"
CAMERA_FPS = "24"
CAMERA_HEIGHT = "1024"
CAMERA_WIDTH = "1024"


@dataclass(frozen=True)
class SceneSpec:
    dataset_dir: str


@dataclass(frozen=True)
class StageSpec:
    name: str
    iteration: int


SCENES: Sequence[SceneSpec] = (
    SceneSpec(dataset_dir="72henry_train"),
    SceneSpec(dataset_dir="80Jamica_train"),
    SceneSpec(dataset_dir="BusTerminal_train"),
    SceneSpec(dataset_dir="Mar26_train"),
    SceneSpec(dataset_dir="Qbridge_train"),
)

STAGES: Sequence[StageSpec] = (
    StageSpec(name="stage1_base", iteration=30000),
    StageSpec(name="stage2_qwen_only", iteration=46000),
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


def render_video_command(model_path: Path, camera_path: Path, iteration: int, save_images: bool) -> List[str]:
    cmd = [
        str(PYTHON_BIN),
        "render_video.py",
        "-m",
        str(model_path),
        "--camera_path",
        str(camera_path),
        "--load_from_checkpoints",
        "--iteration",
        str(iteration),
    ]
    if save_images:
        cmd.append("--save_images")
    return cmd


def ensure_camera_path(scene: SceneSpec, gpu: int) -> Path:
    camera_dir = CAMERA_ROOT / scene.dataset_dir
    camera_json = camera_dir / f"r{int(CAMERA_RADIUS)}_e{int(CAMERA_ELEVATION)}_fov{int(CAMERA_FOV)}.json"
    if camera_json.exists():
        return camera_json

    log_path = camera_dir / "run_gen_render_path.log"
    run_command(
        gen_render_path_command(camera_dir),
        build_env(gpu),
        log_path,
        f"{scene.dataset_dir}:gen_render_path",
    )
    return camera_json


def render_task(
    scene: SceneSpec,
    stage: StageSpec,
    gpu: int,
    camera_json: Path,
    save_images: bool,
    skip_existing: bool,
    results: List[Dict[str, str]],
    failures: List[str],
) -> None:
    model_path = OUTPUT_ROOT / scene.dataset_dir / stage.name
    checkpoint_path = model_path / f"chkpnt{stage.iteration}.pth"
    video_path = model_path / "video" / f"ours_{stage.iteration}" / f"{camera_json.stem}.mp4"
    log_path = model_path / "run_render_video.log"

    try:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"missing checkpoint {checkpoint_path}")

        if skip_existing and video_path.exists():
            log(f"[{scene.dataset_dir}:{stage.name}:gpu{gpu}] skip existing {video_path}")
        else:
            run_command(
                render_video_command(model_path, camera_json, stage.iteration, save_images),
                build_env(gpu),
                log_path,
                f"{scene.dataset_dir}:{stage.name}:gpu{gpu}",
            )

        with SUMMARY_LOCK:
            results.append(
                {
                    "dataset_dir": scene.dataset_dir,
                    "stage": stage.name,
                    "gpu": str(gpu),
                    "iteration": str(stage.iteration),
                    "camera_path": str(camera_json),
                    "checkpoint_path": str(checkpoint_path),
                    "video_path": str(video_path),
                    "log_path": str(log_path),
                }
            )
    except Exception as exc:
        with SUMMARY_LOCK:
            failures.append(f"{scene.dataset_dir}:{stage.name}: {exc}")
        log(f"[{scene.dataset_dir}:{stage.name}:gpu{gpu}] failed: {exc}")


def worker(
    gpu: int,
    work_queue: "queue.Queue[tuple[SceneSpec, StageSpec, Path]]",
    save_images: bool,
    skip_existing: bool,
    results: List[Dict[str, str]],
    failures: List[str],
) -> None:
    while True:
        try:
            scene, stage, camera_json = work_queue.get_nowait()
        except queue.Empty:
            return
        try:
            render_task(
                scene=scene,
                stage=stage,
                gpu=gpu,
                camera_json=camera_json,
                save_images=save_images,
                skip_existing=skip_existing,
                results=results,
                failures=failures,
            )
        finally:
            work_queue.task_done()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render stage1/stage2 videos for the train60 Skyfall-fastGS5 experiments.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        choices=[spec.dataset_dir for spec in SCENES],
        help="Optional subset of dataset directories to render.",
    )
    parser.add_argument(
        "--stages",
        nargs="*",
        default=None,
        choices=[spec.name for spec in STAGES],
        help="Optional subset of stages to render.",
    )
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=int,
        default=[0, 1],
        help="GPU ids to use. Default: 0 1",
    )
    parser.add_argument(
        "--no-save-images",
        action="store_true",
        help="Do not save individual rendered frames alongside the mp4.",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-render videos even if the mp4 already exists.",
    )
    args = parser.parse_args()

    selected_names = set(args.datasets) if args.datasets else None
    selected_stage_names = set(args.stages) if args.stages else None
    selected_scenes = [spec for spec in SCENES if selected_names is None or spec.dataset_dir in selected_names]
    selected_stages = [spec for spec in STAGES if selected_stage_names is None or spec.name in selected_stage_names]
    if not selected_scenes or not selected_stages:
        log("[scheduler] no render tasks selected")
        return 0

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    CAMERA_ROOT.mkdir(parents=True, exist_ok=True)

    first_gpu = args.gpus[0]
    camera_paths: Dict[str, Path] = {}
    for scene in selected_scenes:
        camera_paths[scene.dataset_dir] = ensure_camera_path(scene, first_gpu)

    work_queue: "queue.Queue[tuple[SceneSpec, StageSpec, Path]]" = queue.Queue()
    for scene in selected_scenes:
        for stage in selected_stages:
            work_queue.put((scene, stage, camera_paths[scene.dataset_dir]))

    results: List[Dict[str, str]] = []
    failures: List[str] = []
    threads: List[threading.Thread] = []
    save_images = not args.no_save_images
    skip_existing = not args.no_skip_existing

    for gpu in args.gpus:
        thread = threading.Thread(
            target=worker,
            args=(gpu, work_queue, save_images, skip_existing, results, failures),
            daemon=False,
            name=f"gpu-worker-{gpu}",
        )
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_root": str(OUTPUT_ROOT),
        "camera_root": str(CAMERA_ROOT),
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
        "save_images": save_images,
        "skip_existing": skip_existing,
        "results": results,
        "failures": failures,
    }
    SUMMARY_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"[summary] wrote {SUMMARY_PATH}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
