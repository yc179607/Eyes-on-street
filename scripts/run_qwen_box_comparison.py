#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "output22"
QWEN_MODEL = REPO_ROOT / "models/Qwen2.5-VL-3B"
GDINO_CONFIG = REPO_ROOT / "GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GDINO_CKPT = REPO_ROOT / "groundingdino_swint_ogc.pth"
SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
GROUNDING_DINO_ROOT = REPO_ROOT / "GroundingDINO"


SCENE_CONFIGS: Dict[str, Dict[str, str]] = {
    "LAX Terminal Loop": {
        "target_description": "road",
        "qwen_box_description": "the main road region in the scene",
        "qwen_prompt_description": "the main road region in the scene",
    },
    "Port Authority Bus Terminal": {
        "target_description": "yellowish curved overpass road or curved elevated bridge road",
        "qwen_box_description": "the yellowish curved overpass road or curved elevated bridge road",
        "qwen_prompt_description": "the yellowish curved overpass road or curved elevated bridge road",
    },
    "Yankee": {
        "target_description": "crossroad or road fork",
        "qwen_box_description": "the crossroad or road fork in the scene",
        "qwen_prompt_description": "the crossroad or road fork in the scene",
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


def _extract_json_array_or_dict(text: str):
    if not text:
        return None
    clean = text.replace("```json", "").replace("```", "").strip()
    candidates: List[str] = [clean]
    candidates.extend(re.findall(r"\[[\s\S]*\]", clean))
    candidates.extend(re.findall(r"\{[\s\S]*\}", clean))
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return None


def _normalize_qwen_boxes(payload, width: int, height: int) -> List[dict]:
    if isinstance(payload, dict):
        if isinstance(payload.get("boxes"), list):
            items = payload["boxes"]
        elif isinstance(payload.get("bboxes"), list):
            items = payload["bboxes"]
        elif isinstance(payload.get("bbox"), list):
            items = [payload]
        else:
            items = []
    elif isinstance(payload, list):
        items = payload
    else:
        items = []

    boxes: List[dict] = []
    for item in items:
        if isinstance(item, dict):
            bbox = item.get("bbox") or item.get("box") or item.get("bbox_2d")
            label = str(item.get("label", "qwen")).strip() or "qwen"
        elif isinstance(item, (list, tuple)):
            bbox = item
            label = "qwen"
        else:
            continue
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1_norm = max(0.0, min(float(bbox[0]), 1000.0))
        y1_norm = max(0.0, min(float(bbox[1]), 1000.0))
        x2_norm = max(x1_norm + 1e-3, min(float(bbox[2]), 1000.0))
        y2_norm = max(y1_norm + 1e-3, min(float(bbox[3]), 1000.0))
        x1 = max(0, min(int(x1_norm / 1000.0 * width), width - 1))
        y1 = max(0, min(int(y1_norm / 1000.0 * height), height - 1))
        x2 = max(x1 + 1, min(int(x2_norm / 1000.0 * width), width))
        y2 = max(y1 + 1, min(int(y2_norm / 1000.0 * height), height))
        boxes.append({
            "box": [float(x1), float(y1), float(x2), float(y2)],
            "label": label,
        })
    return boxes


def _run_qwen_box_query(model, processor, image_rgb: np.ndarray, target_description: str) -> Dict[str, object]:
    prompt = (
        "You are localizing a target in a top-down city-scale scene image. "
        f"Find tight bounding boxes for {target_description}. "
        "Return strict JSON only with this schema: "
        "{\"boxes\": [{\"bbox\": [x1, y1, x2, y2], \"label\": \"...\"}]}. "
        "Coordinates must be normalized to 0-1000. "
        "Return at most 3 boxes and prefer the most relevant region. "
        "Do not describe anything outside the target."
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": Image.fromarray(image_rgb)},
            {"type": "text", "text": prompt},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    generated_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    payload = _extract_json_array_or_dict(output_text)
    height, width = image_rgb.shape[:2]
    detections = _normalize_qwen_boxes(payload, width, height)
    for det in detections:
        det["color"] = (64, 220, 96)
    return {
        "raw_output": output_text,
        "payload": payload,
        "detections": detections,
    }


def _run_qwen_prompt_query(model, processor, image_rgb: np.ndarray, target_description: str) -> Dict[str, object]:
    prompt = (
        "You are writing a short GroundingDINO prompt for a top-down city-scale scene image. "
        f"Write the best concise detection prompt for {target_description}. "
        "Return strict JSON only with keys prompt and reason. "
        "The prompt should be a short noun phrase or dot-separated short phrases."
    )
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": Image.fromarray(image_rgb)},
            {"type": "text", "text": prompt},
        ],
    }]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    generated_ids = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    payload = _extract_json_array_or_dict(output_text) or {}
    prompt_text = str(payload.get("prompt", "")).strip()
    if not prompt_text:
        prompt_text = target_description
    return {
        "raw_output": output_text,
        "payload": payload,
        "prompt": prompt_text,
    }


def _find_rgb_views(scene: str) -> List[Path]:
    overview_dir = OUTPUT_ROOT / f"{scene}_stage2_mask_preview" / "road_preserve" / "chkpnt30000" / "overview"
    require_file(overview_dir, "Overview directory")
    return sorted(overview_dir.glob("topdown_*_rgb.png"))


def run_scene(scene: str, max_views: int, model, processor) -> Dict[str, object]:
    if scene not in SCENE_CONFIGS:
        raise KeyError(f"Unsupported scene: {scene}")

    require_file(GDINO_CONFIG, "GroundingDINO config")
    require_file(GDINO_CKPT, "GroundingDINO checkpoint")

    from utils.road_preserve import _draw_boxes, _filter_grounding_dino_detections, _gdino_predict

    scene_config = SCENE_CONFIGS[scene]
    overview_dir = OUTPUT_ROOT / f"{scene}_stage2_mask_preview" / "road_preserve" / "chkpnt30000" / "overview"
    out_dir = overview_dir / "qwen_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    from types import SimpleNamespace
    gdino_opt = SimpleNamespace(
        road_prior_grounding_dino_config=str(GDINO_CONFIG),
        road_prior_grounding_dino_checkpoint=str(GDINO_CKPT),
        road_prior_grounding_dino_box_threshold=0.20,
        road_prior_grounding_dino_text_threshold=0.20,
        road_prior_road_score_threshold=0.22,
        road_prior_road_max_area_ratio=0.30 if scene == "LAX Terminal Loop" else 0.24,
        road_prior_road_center_window=[0.50, 0.14, 0.99, 0.99] if scene == "Port Authority Bus Terminal" else None,
        road_prior_road_window_min_overlap_ratio=0.20 if scene == "Port Authority Bus Terminal" else 0.0,
        road_prior_road_nms_iou=0.35,
        road_prior_road_top_k=4,
    )

    summaries: List[dict] = []
    for idx, rgb_path in enumerate(_find_rgb_views(scene)):
        if max_views > 0 and idx >= max_views:
            break
        image_rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        stem = rgb_path.stem.replace("_rgb", "")

        qwen_only = _run_qwen_box_query(model, processor, image_rgb, scene_config["qwen_box_description"])
        qwen_only_overlay = _draw_boxes(image_rgb, qwen_only["detections"])
        Image.fromarray(qwen_only_overlay).save(out_dir / f"{stem}_qwen_only_boxes.png")

        qwen_prompt = _run_qwen_prompt_query(model, processor, image_rgb, scene_config["qwen_prompt_description"])
        gdino_raw = _gdino_predict(image_rgb, qwen_prompt["prompt"], gdino_opt)
        gdino_kept = _filter_grounding_dino_detections(gdino_raw, image_rgb.shape, gdino_opt, "road")
        for det in gdino_kept:
            det["color"] = (255, 96, 64)
        gdino_overlay = _draw_boxes(image_rgb, gdino_kept)
        Image.fromarray(gdino_overlay).save(out_dir / f"{stem}_qwen_prompt_gdino_boxes.png")

        summary = {
            "view": stem,
            "rgb_path": str(rgb_path),
            "qwen_only_raw_output": qwen_only["raw_output"],
            "qwen_only_detections": qwen_only["detections"],
            "qwen_prompt_raw_output": qwen_prompt["raw_output"],
            "qwen_prompt": qwen_prompt["prompt"],
            "qwen_prompt_gdino_raw": gdino_raw,
            "qwen_prompt_gdino_detections": gdino_kept,
            "qwen_only_overlay": str(out_dir / f"{stem}_qwen_only_boxes.png"),
            "qwen_prompt_gdino_overlay": str(out_dir / f"{stem}_qwen_prompt_gdino_boxes.png"),
        }
        summaries.append(summary)

    summary_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scene": scene,
        "target_description": scene_config["target_description"],
        "views": summaries,
    }
    (out_dir / "comparison_summary.json").write_text(json.dumps(to_jsonable(summary_payload), indent=2), encoding="utf-8")
    print(f"[compare] wrote {out_dir / 'comparison_summary.json'}", flush=True)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare Qwen-only boxes against Qwen-prompt-plus-GDINO boxes.")
    parser.add_argument("--scenes", nargs="+", default=list(SCENE_CONFIGS.keys()))
    parser.add_argument("--max-views", type=int, default=1, help="Number of topdown views per scene to process. 0 means all views.")
    return parser


def main() -> int:
    ensure_python_path()
    parser = build_parser()
    args = parser.parse_args()
    require_file(QWEN_MODEL / "config.json", "Qwen model")
    from utils.stage2_qwen import load_qwen_model

    model, processor, error = load_qwen_model(str(QWEN_MODEL))
    if model is None or processor is None:
        raise RuntimeError(f"Failed to load Qwen model: {error}")

    scene_summaries = [run_scene(scene, args.max_views, model, processor) for scene in args.scenes]
    bundle = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scenes": args.scenes,
        "max_views": args.max_views,
        "summaries": scene_summaries,
    }
    bundle_path = OUTPUT_ROOT / "qwen_box_comparison_bundle.json"
    bundle_path.write_text(json.dumps(to_jsonable(bundle), indent=2), encoding="utf-8")
    print(f"[compare] wrote {bundle_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
