#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = REPO_ROOT / "outputs" / "experiment_train60_fastgs5"
CAMERA_ROOT = REPO_ROOT / "camera_paths" / "JAX"
SUMMARY_PATH = MODEL_ROOT / "fastgs5_evaldataset_video_eval_summary.json"
PYTHON_BIN = Path.home() / "miniforge3" / "envs" / "skyfall_fastgs" / "bin" / "python"

PRINT_LOCK = threading.Lock()


@dataclass(frozen=True)
class SceneSpec:
    scene: str


@dataclass(frozen=True)
class MethodSpec:
    stage_dir: str
    iteration: int
    eval_method_name: str


SCENES: Sequence[SceneSpec] = (
    SceneSpec(scene="004"),
    SceneSpec(scene="068"),
    SceneSpec(scene="214"),
    SceneSpec(scene="260"),
)

METHODS: Sequence[MethodSpec] = (
    MethodSpec(
        stage_dir="stage3_local_focus_orbit_context_nomask",
        iteration=58000,
        eval_method_name="fastgs5_stage3",
    ),
)

DEFAULT_EVAL_METHODS: Sequence[str] = (
    "mip-splatting",
    "sat-nerf",
    "eogs",
    "corgs",
    "ours_stage1",
    "ours_stage2",
    "fastgs5_stage3",
)

DEFAULT_CAMERA_NAME = "r328_e17_fov20"
DEFAULT_ROI_PRIOR_STAGE_DIR = "stage2_qwen_only"
DEFAULT_ROI_PRIOR_ITERATION = 42000
DEFAULT_ROI_CONFIG_OUTPUT = MODEL_ROOT / "fastgs5_evaldataset_video_eval_roi_config.json"


def log(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def command_to_string(cmd: Sequence[str]) -> str:
    return shlex.join([str(part) for part in cmd])


def build_env(gpu: int, hf_offline: bool = False) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "4")
    env["PYTHONUNBUFFERED"] = "1"
    if hf_offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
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


def render_video_command(model_path: Path, camera_path: Path, iteration: int) -> List[str]:
    return [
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


def eval_command(
    data_dir: Path,
    temp_dir: Path,
    output_file: Path,
    methods: Sequence[str],
    frame_rate: int,
    resolution: int,
    batch_size: int,
    device: str,
    no_resize: bool,
    no_patchify: bool,
    roi_eval: bool,
    roi_config: Path | None,
    roi_mask_dilation: int,
    roi_min_pixels: int,
    roi_debug_dir: Path | None,
    roi_visualize_count: int,
) -> List[str]:
    cmd = [
        str(PYTHON_BIN),
        "eval.py",
        "--data_dir",
        str(data_dir),
        "--temp_dir",
        str(temp_dir),
        "--output_file",
        str(output_file),
        "--frame_rate",
        str(frame_rate),
        "--batch_size",
        str(batch_size),
        "--device",
        device,
        "--methods",
        *methods,
    ]
    if not no_resize:
        cmd.extend(["--resolution", str(resolution)])
    if no_resize:
        cmd.append("--no_resize")
    if no_patchify:
        cmd.append("--no_patchify")
    if roi_eval:
        if roi_config is None:
            raise ValueError("roi_config is required when roi_eval is enabled")
        cmd.extend(
            [
                "--roi_eval",
                "--roi_config",
                str(roi_config),
                "--roi_mask_dilation",
                str(roi_mask_dilation),
                "--roi_min_pixels",
                str(roi_min_pixels),
                "--roi_visualize_count",
                str(roi_visualize_count),
            ]
        )
        if roi_debug_dir is not None:
            cmd.extend(["--roi_debug_dir", str(roi_debug_dir)])
    return cmd


def build_roi_config(
    camera_name: str,
    roi_prior_root: Path,
    roi_prior_stage_dir: str,
    roi_prior_iteration: int,
) -> Dict[str, Dict[str, str]]:
    config: Dict[str, Dict[str, str]] = {}
    for scene in SCENES:
        scene_name = f"JAX_{scene.scene}"
        camera_path = CAMERA_ROOT / scene.scene / f"{camera_name}.json"
        roi_prior_path = (
            roi_prior_root
            / scene_name
            / roi_prior_stage_dir
            / "road_preserve"
            / f"chkpnt{roi_prior_iteration}"
            / "road_prior.npz"
        )
        if not camera_path.exists():
            raise FileNotFoundError(f"missing ROI camera path {camera_path}")
        if not roi_prior_path.exists():
            raise FileNotFoundError(f"missing ROI prior {roi_prior_path}")
        config[scene_name] = {
            "camera_path": str(camera_path),
            "roi_prior_path": str(roi_prior_path),
        }
    return config


def ensure_rendered_video(
    scene: SceneSpec,
    method: MethodSpec,
    camera_name: str,
    gpu: int,
    skip_existing_render: bool,
) -> Dict[str, str]:
    scene_name = f"JAX_{scene.scene}"
    model_path = MODEL_ROOT / scene_name / method.stage_dir
    checkpoint_path = model_path / f"chkpnt{method.iteration}.pth"
    camera_path = CAMERA_ROOT / scene.scene / f"{camera_name}.json"
    render_log = model_path / "run_fastgs5_evaldataset_video_eval.log"
    rendered_video = model_path / "video" / f"ours_{method.iteration}" / f"{camera_name}.mp4"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"missing checkpoint {checkpoint_path}")
    if not camera_path.exists():
        raise FileNotFoundError(f"missing camera path {camera_path}")

    if skip_existing_render and rendered_video.exists():
        log(f"[{scene_name}:{method.eval_method_name}] skip existing render {rendered_video}")
    else:
        run_command(
            render_video_command(model_path, camera_path, method.iteration),
            build_env(gpu),
            render_log,
            f"{scene_name}:{method.eval_method_name}:render",
        )

    if not rendered_video.exists():
        raise FileNotFoundError(f"expected rendered video at {rendered_video}")

    return {
        "scene_name": scene_name,
        "stage_dir": method.stage_dir,
        "iteration": str(method.iteration),
        "eval_method_name": method.eval_method_name,
        "camera_path": str(camera_path),
        "checkpoint_path": str(checkpoint_path),
        "rendered_video": str(rendered_video),
        "render_log": str(render_log),
    }


def copy_into_eval_dataset(
    rendered_video: Path,
    eval_data_dir: Path,
    scene_name: str,
    eval_method_name: str,
    camera_name: str,
) -> Path:
    target_dir = eval_data_dir / scene_name / eval_method_name
    target_dir.mkdir(parents=True, exist_ok=True)
    target_video = target_dir / f"{camera_name}.mp4"
    shutil.copy2(rendered_video, target_video)
    return target_video


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render FastGS5 videos on the official JAX eval camera path and run eval.py."
    )
    parser.add_argument(
        "--eval-data-dir",
        type=Path,
        default=Path.home() / "Downloads" / "data_eval_JAX",
        help="Official evaluation dataset root containing JAX_*/GT and baseline method folders.",
    )
    parser.add_argument(
        "--temp-dir",
        type=Path,
        default=REPO_ROOT / "temp_frames_JAX_fastgs5_stage3_video_eval",
        help="Temporary frame extraction directory for eval.py.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=REPO_ROOT / "metrics_results_JAX_fastgs5_stage3_video_eval.csv",
        help="CSV written by eval.py.",
    )
    parser.add_argument(
        "--camera-name",
        default=DEFAULT_CAMERA_NAME,
        help="Camera path stem under camera_paths/JAX/<scene>/.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=1,
        help="CUDA device index to use for rendering and evaluation.",
    )
    parser.add_argument("--frame-rate", type=int, default=30, help="Number of frames sampled by eval.py.")
    parser.add_argument("--resolution", type=int, default=1024, help="Resize target for eval.py.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size passed to eval.py.")
    parser.add_argument("--device", default="cuda", help="Device argument passed to eval.py.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_EVAL_METHODS),
        help="Methods to evaluate with eval.py.",
    )
    parser.add_argument("--skip-render", action="store_true", help="Skip rendering and only run eval.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip eval.py after preparing videos.")
    parser.add_argument(
        "--skip-existing-render",
        action="store_true",
        help="Reuse an existing rendered mp4 under the model output directory if present.",
    )
    parser.add_argument("--no-resize", action="store_true", help="Pass --no_resize to eval.py.")
    parser.add_argument("--no-patchify", action="store_true", help="Pass --no_patchify to eval.py.")
    parser.add_argument("--roi-eval", action="store_true", help="Enable ROI masked evaluation and BRG-Score.")
    parser.add_argument(
        "--roi-prior-root",
        type=Path,
        default=MODEL_ROOT,
        help="Root directory that contains per-scene ROI prior outputs.",
    )
    parser.add_argument(
        "--roi-prior-stage-dir",
        default=DEFAULT_ROI_PRIOR_STAGE_DIR,
        help="Stage directory under outputs/<scene>/ used to source the scene-fixed ROI prior.",
    )
    parser.add_argument(
        "--roi-prior-iteration",
        type=int,
        default=DEFAULT_ROI_PRIOR_ITERATION,
        help="Checkpoint iteration used to locate road_prior.npz under road_preserve/.",
    )
    parser.add_argument(
        "--roi-config-output",
        type=Path,
        default=DEFAULT_ROI_CONFIG_OUTPUT,
        help="JSON written by this runner and passed into eval.py for ROI evaluation.",
    )
    parser.add_argument(
        "--roi-debug-dir",
        type=Path,
        default=REPO_ROOT / "roi_debug_JAX_fastgs5_stage3_video_eval",
        help="Optional directory for saving ROI masks and overlays.",
    )
    parser.add_argument("--roi-mask-dilation", type=int, default=8, help="Pixel dilation applied to projected ROI masks.")
    parser.add_argument("--roi-min-pixels", type=int, default=2048, help="Minimum ROI pixels required to keep a frame.")
    parser.add_argument("--roi-visualize-count", type=int, default=5, help="How many ROI debug frames to save per scene/method.")
    parser.add_argument(
        "--hf-offline",
        action="store_true",
        help="Force Hugging Face/Transformers to use local cache only.",
    )
    args = parser.parse_args()

    summary: Dict[str, object] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "camera_name": args.camera_name,
        "gpu": args.gpu,
        "eval_data_dir": str(args.eval_data_dir),
        "temp_dir": str(args.temp_dir),
        "output_file": str(args.output_file),
        "render_results": [],
        "copied_videos": [],
        "roi_eval": bool(args.roi_eval),
        "failures": [],
    }

    try:
        if not args.eval_data_dir.exists():
            raise FileNotFoundError(f"missing eval data dir {args.eval_data_dir}")

        render_results: List[Dict[str, str]] = []

        if not args.skip_render:
            for scene in SCENES:
                for method in METHODS:
                    render_info = ensure_rendered_video(
                        scene=scene,
                        method=method,
                        camera_name=args.camera_name,
                        gpu=args.gpu,
                        skip_existing_render=args.skip_existing_render,
                    )
                    render_results.append(render_info)

                    target_video = copy_into_eval_dataset(
                        rendered_video=Path(render_info["rendered_video"]),
                        eval_data_dir=args.eval_data_dir,
                        scene_name=render_info["scene_name"],
                        eval_method_name=render_info["eval_method_name"],
                        camera_name=args.camera_name,
                    )
                    summary["copied_videos"].append(
                        {
                            "scene_name": render_info["scene_name"],
                            "eval_method_name": render_info["eval_method_name"],
                            "target_video": str(target_video),
                        }
                    )

        summary["render_results"] = render_results
        roi_config_path: Path | None = None
        if args.roi_eval:
            roi_config = build_roi_config(
                camera_name=args.camera_name,
                roi_prior_root=args.roi_prior_root,
                roi_prior_stage_dir=args.roi_prior_stage_dir,
                roi_prior_iteration=args.roi_prior_iteration,
            )
            args.roi_config_output.parent.mkdir(parents=True, exist_ok=True)
            args.roi_config_output.write_text(
                json.dumps({"scenes": roi_config}, indent=2),
                encoding="utf-8",
            )
            roi_config_path = args.roi_config_output
            summary["roi_config"] = str(roi_config_path)
            summary["roi_prior_root"] = str(args.roi_prior_root)
            summary["roi_prior_stage_dir"] = args.roi_prior_stage_dir
            summary["roi_prior_iteration"] = args.roi_prior_iteration
            summary["roi_debug_dir"] = str(args.roi_debug_dir)

        if not args.skip_eval:
            eval_log = MODEL_ROOT / "run_fastgs5_evaldataset_video_eval_eval.log"
            run_command(
                eval_command(
                    data_dir=args.eval_data_dir,
                    temp_dir=args.temp_dir,
                    output_file=args.output_file,
                    methods=args.methods,
                    frame_rate=args.frame_rate,
                    resolution=args.resolution,
                    batch_size=args.batch_size,
                    device=args.device,
                    no_resize=args.no_resize,
                    no_patchify=args.no_patchify,
                    roi_eval=args.roi_eval,
                    roi_config=roi_config_path,
                    roi_mask_dilation=args.roi_mask_dilation,
                    roi_min_pixels=args.roi_min_pixels,
                    roi_debug_dir=args.roi_debug_dir if args.roi_eval else None,
                    roi_visualize_count=args.roi_visualize_count,
                ),
                build_env(args.gpu, hf_offline=args.hf_offline),
                eval_log,
                "JAX:eval",
            )
            summary["eval_log"] = str(eval_log)
    except Exception as exc:
        summary["failures"].append(str(exc))
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        raise

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"[summary] wrote {SUMMARY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
