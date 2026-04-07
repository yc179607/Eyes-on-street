#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Dict, List

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
STAGE1_ROOT = REPO_ROOT / "outputs"
OUTPUT_ROOT = REPO_ROOT / "output22"

SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
GROUNDING_DINO_ROOT = REPO_ROOT / "GroundingDINO"
QWEN_MODEL = REPO_ROOT / "models/Qwen2.5-VL-3B"
GDINO_CONFIG = REPO_ROOT / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GDINO_CKPT = REPO_ROOT / "groundingdino_swint_ogc.pth"
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"
PREVIEW_ITERATION = 30_000


SCENE_CONFIGS: Dict[str, Dict[str, object]] = {
    "LAX Terminal Loop": {
        "roi_description": "full road surface and connected roadway",
        "road_prior_qwen_box_description": "full road surface and connected roadway",
        "road_prior_manual_road_prompt": "road . street . asphalt road . road surface . drivable pavement .",
        "road_prior_manual_lane_prompt": "lane marking . lane line . road marking . crosswalk . road arrow .",
        "road_prior_road_score_threshold": 0.24,
        "road_prior_lane_score_threshold": 0.23,
        "road_prior_road_max_area_ratio": 0.40,
        "road_prior_lane_max_area_ratio": 0.18,
        "road_prior_road_nms_iou": 0.35,
        "road_prior_lane_nms_iou": 0.30,
        "road_prior_road_top_k": 8,
        "road_prior_lane_top_k": 6,
    },
    "Port Authority Bus Terminal": {
        "roi_description": "overpass interchange, ramps, and all connected road surfaces",
        "road_prior_qwen_box_description": "overpass interchange, ramps, and all connected road surfaces",
        "road_prior_manual_road_prompt": "overpass . elevated road . approach road . ramp . street . asphalt road . road surface . drivable pavement .",
        "road_prior_manual_lane_prompt": "lane marking . lane line . yellow road marking . road marking . crosswalk . road arrow .",
        "road_prior_road_score_threshold": 0.22,
        "road_prior_lane_score_threshold": 0.24,
        "road_prior_road_max_area_ratio": 0.45,
        "road_prior_lane_max_area_ratio": 0.22,
        "road_prior_road_nms_iou": 0.35,
        "road_prior_lane_nms_iou": 0.30,
        "road_prior_road_top_k": 8,
        "road_prior_lane_top_k": 6,
    },
    "Yankee": {
        "roi_description": "full road surface around the crossroad or road fork",
        "road_prior_qwen_box_description": "full road surface around the crossroad or road fork",
        "road_prior_manual_road_prompt": "crossroad . road junction . road . street . asphalt road . road surface .",
        "road_prior_manual_lane_prompt": "crosswalk . lane marking . road line .",
        "road_prior_road_score_threshold": 0.24,
        "road_prior_lane_score_threshold": 0.27,
        "road_prior_road_max_area_ratio": 0.30,
        "road_prior_lane_max_area_ratio": 0.14,
        "road_prior_road_nms_iou": 0.35,
        "road_prior_lane_nms_iou": 0.30,
        "road_prior_road_top_k": 6,
        "road_prior_lane_top_k": 4,
    },
}


def ensure_python_path() -> None:
    for path in (REPO_ROOT, SAM2_ROOT, GROUNDING_DINO_ROOT):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    old_pythonpath = os.environ.get("PYTHONPATH", "")
    pythonpath_parts = [str(SAM2_ROOT), str(GROUNDING_DINO_ROOT)]
    if old_pythonpath:
        pythonpath_parts.append(old_pythonpath)
    os.environ["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def scene_output_dir(scene: str, output_root: Path) -> Path:
    return output_root / f"{scene}_stage2_mask_preview"


def preview_checkpoint(scene: str) -> Path:
    return STAGE1_ROOT / scene / f"chkpnt{PREVIEW_ITERATION}.pth"


def build_param_groups(scene: str, output_dir: Path):
    from arguments import ModelParams, OptimizationParams, PipelineParams

    parser = ArgumentParser(add_help=False)
    model_params = ModelParams(parser)
    optimization_params = OptimizationParams(parser)
    pipeline_params = PipelineParams(parser)
    args = parser.parse_args([])
    args.source_path = str((DATA_ROOT / scene).resolve())
    args.model_path = str(output_dir.resolve())
    args.images = "images"
    args.kernel_size = 0.1
    args.resolution = 1
    args.sh_degree = 1
    args.appearance_enabled = True
    dataset = model_params.extract(args)
    opt = optimization_params.extract(args)
    pipe = pipeline_params.extract(args)
    return dataset, opt, pipe


def configure_preview_options(opt, scene: str) -> Dict[str, object]:
    scene_config = dict(SCENE_CONFIGS[scene])
    opt.road_preserve_enabled = True
    opt.road_prior_extract_enabled = True
    opt.road_prior_use_qwen_gdino_sam = True
    opt.road_prior_use_qwen_boxes_only = False
    opt.road_preserve_lane_only = False
    opt.road_prior_qwen_model_path = str(QWEN_MODEL)
    opt.road_prior_sam2_config = str(SAM2_CONFIG)
    opt.road_prior_sam2_checkpoint = str(SAM2_CKPT)
    opt.road_prior_num_views = 4
    opt.road_prior_render_size = 1024
    opt.road_prior_tile_overlap_ratio = 0.20
    opt.road_prior_multiview_min_support = 1
    opt.road_prior_mask_dilation = 4
    opt.road_prior_grounding_dino_box_threshold = 0.22
    opt.road_prior_grounding_dino_text_threshold = 0.20
    opt.road_prior_sam2_clip_to_box = False
    opt.road_prior_force_sam_masks_only = False
    for key, value in scene_config.items():
        if key == "roi_description":
            continue
        setattr(opt, key, value)
    return scene_config


def run_scene(scene: str, output_root: Path) -> Dict[str, object]:
    if scene not in SCENE_CONFIGS:
        raise KeyError(f"Unsupported scene for preview config: {scene}")

    scene_source = DATA_ROOT / scene
    scene_stage1_ckpt = preview_checkpoint(scene)
    require_file(scene_source, "Scene source")
    require_file(scene_stage1_ckpt, "Preview checkpoint")
    require_file(QWEN_MODEL / "config.json", "Qwen model")
    require_file(SAM2_CONFIG, "SAM2 config")
    require_file(SAM2_CKPT, "SAM2 checkpoint")

    output_dir = scene_output_dir(scene, output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset, opt, pipe = build_param_groups(scene, output_dir)
    scene_config = configure_preview_options(opt, scene)

    from utils.road_preserve import ensure_road_prior

    print(
        f"[preview] scene={scene} gpu={os.environ.get('CUDA_VISIBLE_DEVICES', 'all')} "
        f"roi={scene_config['roi_description']}",
        flush=True,
    )
    prior = ensure_road_prior(dataset, str(scene_stage1_ckpt), pipe, opt)
    if prior is None:
        raise RuntimeError(f"Road prior generation returned None for {scene}")

    prior_dir = Path(prior.prior_dir)
    overview_dir = prior_dir / "overview"
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scene": scene,
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "preview_checkpoint": str(scene_stage1_ckpt),
        "output_dir": str(output_dir),
        "road_prior_dir": str(prior_dir),
        "overview_dir": str(overview_dir),
        "roi_description": scene_config["roi_description"],
        "multimodal_mode": "qwen_prompt_gdino_sam2",
        "scene_filters": scene_config,
        "road_prior_points": int(prior.road_xyz.shape[0]),
        "lane_prior_points": int(prior.lane_xyz.shape[0]),
        "stats": prior.stats,
        "topdown_views": prior.topdown_views,
    }
    summary_path = output_dir / "mask_preview_summary.json"
    summary_path.write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    print(f"[preview] wrote {summary_path}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate preview-only stage-2 road masks for selected scenes.")
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=list(SCENE_CONFIGS.keys()),
        help="Scene names to process. Supported: LAX Terminal Loop, Port Authority Bus Terminal, Yankee",
    )
    parser.add_argument("--output-root", default=str(OUTPUT_ROOT), help="Directory to store preview outputs.")
    return parser


def main() -> int:
    ensure_python_path()
    parser = build_parser()
    args = parser.parse_args()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    all_summaries: List[Dict[str, object]] = []
    for scene in args.scenes:
        all_summaries.append(run_scene(scene, output_root))

    bundle_path = output_root / "mask_preview_bundle.json"
    bundle = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        "scenes": args.scenes,
        "summaries": all_summaries,
    }
    bundle_path.write_text(json.dumps(to_jsonable(bundle), indent=2), encoding="utf-8")
    print(f"[preview] wrote {bundle_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
