#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "output22"
QWEN_MODEL = REPO_ROOT / "models/Qwen2.5-VL-3B"
SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
GROUNDING_DINO_ROOT = REPO_ROOT / "GroundingDINO"
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"


SCENE_CONFIGS: Dict[str, Dict[str, str]] = {
    "LAX Terminal Loop": {
        "target_description": "road",
        "qwen_box_description": "the main road region in the scene",
    },
    "Port Authority Bus Terminal": {
        "target_description": "yellowish curved overpass road or curved elevated bridge road",
        "qwen_box_description": "the yellowish curved overpass road or curved elevated bridge road",
    },
    "Yankee": {
        "target_description": "crossroad or road fork",
        "qwen_box_description": "the crossroad or road fork in the scene",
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


def _find_rgb_views(scene: str) -> List[Path]:
    overview_dir = OUTPUT_ROOT / f"{scene}_stage2_mask_preview" / "road_preserve" / "chkpnt30000" / "overview"
    require_file(overview_dir, "Overview directory")
    return sorted(overview_dir.glob("topdown_*_rgb.png"))


def run_scene(scene: str, max_views: int, model, processor) -> Dict[str, object]:
    if scene not in SCENE_CONFIGS:
        raise KeyError(f"Unsupported scene: {scene}")

    require_file(QWEN_MODEL / "config.json", "Qwen model")
    require_file(SAM2_CONFIG, "SAM2 config")
    require_file(SAM2_CKPT, "SAM2 checkpoint")

    from types import SimpleNamespace
    from utils.road_preserve import _draw_boxes, _overlay_mask, _sam2_predict_mask

    scene_config = SCENE_CONFIGS[scene]
    overview_dir = OUTPUT_ROOT / f"{scene}_stage2_mask_preview" / "road_preserve" / "chkpnt30000" / "overview"
    out_dir = overview_dir / "qwen_only_sam2"
    out_dir.mkdir(parents=True, exist_ok=True)

    sam2_opt = SimpleNamespace(
        road_prior_sam2_config=str(SAM2_CONFIG),
        road_prior_sam2_checkpoint=str(SAM2_CKPT),
        road_prior_sam2_clip_to_box=True,
    )

    summaries: List[dict] = []
    for idx, rgb_path in enumerate(_find_rgb_views(scene)):
        if max_views > 0 and idx >= max_views:
            break
        image_rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        stem = rgb_path.stem.replace("_rgb", "")

        qwen_only = _run_qwen_box_query(model, processor, image_rgb, scene_config["qwen_box_description"])
        qwen_overlay = _draw_boxes(image_rgb, qwen_only["detections"])
        qwen_overlay_path = out_dir / f"{stem}_qwen_only_boxes.png"
        Image.fromarray(qwen_overlay).save(qwen_overlay_path)

        sam2_mask = _sam2_predict_mask(image_rgb, [det["box"] for det in qwen_only["detections"]], sam2_opt)
        sam2_overlay = _overlay_mask(image_rgb, sam2_mask, (255, 64, 64), 0.40)
        sam2_mask_path = out_dir / f"{stem}_qwen_only_sam2_mask.png"
        sam2_overlay_path = out_dir / f"{stem}_qwen_only_sam2_overlay.png"
        Image.fromarray((sam2_mask.astype(np.uint8) * 255)).save(sam2_mask_path)
        Image.fromarray(sam2_overlay).save(sam2_overlay_path)

        summary = {
            "view": stem,
            "rgb_path": str(rgb_path),
            "qwen_only_raw_output": qwen_only["raw_output"],
            "qwen_only_detections": qwen_only["detections"],
            "sam2_clip_to_box": True,
            "sam2_mask_area_ratio": float(sam2_mask.mean()) if sam2_mask.size else 0.0,
            "qwen_only_overlay": str(qwen_overlay_path),
            "qwen_only_sam2_mask": str(sam2_mask_path),
            "qwen_only_sam2_overlay": str(sam2_overlay_path),
        }
        summaries.append(summary)

    summary_payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scene": scene,
        "target_description": scene_config["target_description"],
        "views": summaries,
    }
    summary_path = out_dir / "qwen_only_sam2_summary.json"
    summary_path.write_text(json.dumps(to_jsonable(summary_payload), indent=2), encoding="utf-8")
    print(f"[qwen-only-sam2] wrote {summary_path}", flush=True)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Qwen-only bbox to SAM2 preview on existing top-down views.")
    parser.add_argument("--scenes", nargs="+", default=["Port Authority Bus Terminal"])
    parser.add_argument("--max-views", type=int, default=0, help="Number of views per scene to process. 0 means all views.")
    return parser


def main() -> int:
    ensure_python_path()
    parser = build_parser()
    args = parser.parse_args()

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
    bundle_path = OUTPUT_ROOT / "qwen_only_sam2_bundle.json"
    bundle_path.write_text(json.dumps(to_jsonable(bundle), indent=2), encoding="utf-8")
    print(f"[qwen-only-sam2] wrote {bundle_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
