#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Sequence

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OVERVIEW_DIR = (
    REPO_ROOT
    / "outputs"
    / "experiment_train60_fastgs5"
    / "Mar26_train"
    / "stage2_lane_primary"
    / "road_preserve"
    / "chkpnt30000"
    / "overview"
)
QWEN_MODEL = REPO_ROOT / "models" / "Qwen2.5-VL-3B"
SAM2_ROOT = Path("/home/yc8786/Documents/SeeUnsafe/segment-anything-2")
SAM2_CONFIG = SAM2_ROOT / "sam2/configs/sam2_1_hiera_l.yaml"
SAM2_CKPT = SAM2_ROOT / "checkpoints/sam2.1_hiera_large.pt"
GROUNDING_DINO_ROOT = REPO_ROOT / "GroundingDINO"
DEFAULT_ROAD_PROMPT = "road . street . intersection . crossroads . asphalt road . drivable pavement ."

ARROW_KEYWORDS = (
    "arrow",
    "only",
    "turn",
    "directional",
    "channelizing",
    "lane use",
    "lane-use",
)


@dataclass(frozen=True)
class PromptVariant:
    name: str
    road_prompt: str
    lane_prompt: str
    note: str


PROMPT_VARIANTS: Sequence[PromptVariant] = (
    PromptVariant(
        name="baseline_common",
        road_prompt=DEFAULT_ROAD_PROMPT,
        lane_prompt=(
            "lane marking . lane line . lane boundary . lane divider . "
            "white road marking . yellow road marking . dashed lane line . solid lane line . "
            "double yellow line . stop line . crosswalk . pedestrian crossing . "
            "road arrow . turn arrow . directional arrow . channelizing marking . "
            "zebra marking . roadway marking . traffic lane marking ."
        ),
        note="Current baseline from stage2_lane_primary.",
    ),
    PromptVariant(
        name="markings_arrow_focus",
        road_prompt=DEFAULT_ROAD_PROMPT,
        lane_prompt=(
            "lane marking . road marking . pavement marking . traffic lane marking . "
            "road arrow . traffic arrow . lane arrow . turn arrow . directional arrow . "
            "left turn arrow . right turn arrow . straight arrow . "
            "straight only arrow . left only arrow . right only arrow . "
            "painted traffic symbol . lane use marking ."
        ),
        note="Bias toward painted arrows and lane-use symbols.",
    ),
    PromptVariant(
        name="lane_use_symbols",
        road_prompt=DEFAULT_ROAD_PROMPT,
        lane_prompt=(
            "lane use marking . lane direction marking . lane assignment arrow . "
            "turn bay arrow . left turn only marking . right turn only marking . "
            "straight only marking . only marking . painted roadway symbol . "
            "road arrow . directional arrow . lane marking ."
        ),
        note="Aggressively targets ONLY markings and directional guidance.",
    ),
    PromptVariant(
        name="intersection_markings",
        road_prompt=DEFAULT_ROAD_PROMPT,
        lane_prompt=(
            "intersection lane marking . stop line . stop bar . crosswalk . zebra crossing . "
            "pedestrian crossing . left turn arrow . right turn arrow . straight arrow . "
            "turn arrow . channelizing marking . lane divider . lane boundary ."
        ),
        note="Adds intersection-specific paint cues and stop bars.",
    ),
    PromptVariant(
        name="painted_guidance",
        road_prompt=DEFAULT_ROAD_PROMPT,
        lane_prompt=(
            "painted lane line . painted road marking . white stripe . yellow stripe . "
            "dashed white line . dashed yellow line . solid white line . solid yellow line . "
            "double yellow line . road arrow . lane arrow . stop line ."
        ),
        note="Shorter caption centered on paint appearance.",
    ),
    PromptVariant(
        name="concise_arrow_markings",
        road_prompt=DEFAULT_ROAD_PROMPT,
        lane_prompt=(
            "lane marking . road marking . arrow marking . "
            "left arrow . right arrow . straight arrow . only marking ."
        ),
        note="Compact prompt to test whether GroundingDINO prefers shorter text.",
    ),
    PromptVariant(
        name="broad_surface_markings",
        road_prompt=DEFAULT_ROAD_PROMPT,
        lane_prompt=(
            "traffic lane marking . roadway marking . pavement marking . lane boundary . lane divider . "
            "stop line . stop bar . crosswalk . road arrow . turn arrow . "
            "left turn arrow . right turn arrow . straight only arrow . "
            "lane use marking . channelizing marking . painted word marking ."
        ),
        note="Broad but still road-marking-specific prompt.",
    ),
)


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


def load_bool_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def iter_view_stems(overview_dir: Path) -> List[str]:
    stems = []
    for rgb_path in sorted(overview_dir.glob("topdown_*_rgb.png")):
        stems.append(rgb_path.stem.replace("_rgb", ""))
    return stems


def road_mask_path_for_view(overview_dir: Path, stem: str) -> Path:
    preferred = overview_dir / f"{stem}_final_road_mask.png"
    if preferred.exists():
        return preferred
    fallback = overview_dir / f"{stem}_road_mask.png"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Missing road mask for {stem} in {overview_dir}")


def compute_binary_metrics(pred: np.ndarray, cue: np.ndarray) -> Dict[str, float]:
    pred = pred.astype(bool)
    cue = cue.astype(bool)
    tp = int(np.logical_and(pred, cue).sum())
    pred_pixels = int(pred.sum())
    cue_pixels = int(cue.sum())
    precision = float(tp / pred_pixels) if pred_pixels > 0 else 0.0
    recall = float(tp / cue_pixels) if cue_pixels > 0 else 0.0
    if precision + recall > 0:
        f1 = float(2.0 * precision * recall / (precision + recall))
    else:
        f1 = 0.0
    return {
        "pred_pixels": pred_pixels,
        "cue_pixels": cue_pixels,
        "true_positive_pixels": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def mean_metric(items: Iterable[Dict[str, float]], key: str) -> float:
    values = [float(item.get(key, 0.0)) for item in items]
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def arrow_label_ratio(view_summaries: Sequence[Dict[str, object]]) -> float:
    if not view_summaries:
        return 0.0
    hits = 0
    for view in view_summaries:
        labels = [str(label).lower() for label in view.get("lane_labels", [])]
        if any(any(keyword in label for keyword in ARROW_KEYWORDS) for label in labels):
            hits += 1
    return float(hits / len(view_summaries))


def build_opt(variant: PromptVariant) -> SimpleNamespace:
    return SimpleNamespace(
        road_prior_use_qwen_gdino_sam=True,
        road_prior_use_qwen_boxes_only=False,
        road_prior_qwen_model_path=str(QWEN_MODEL),
        road_prior_manual_road_prompt=variant.road_prompt,
        road_prior_manual_lane_prompt=variant.lane_prompt,
        road_prior_grounding_dino_box_threshold=0.22,
        road_prior_grounding_dino_text_threshold=0.20,
        road_prior_sam2_config=str(SAM2_CONFIG),
        road_prior_sam2_checkpoint=str(SAM2_CKPT),
        road_prior_sam2_clip_to_box=True,
        road_prior_force_sam_masks_only=True,
        road_prior_mask_dilation=4,
        road_preserve_lane_only=True,
    )


def variant_score(aggregate: Dict[str, float]) -> float:
    mean_marking_recall = float(aggregate.get("mean_marking_recall", 0.0))
    mean_marking_f1 = float(aggregate.get("mean_marking_f1", 0.0))
    mean_lane_recall = float(aggregate.get("mean_lane_recall", 0.0))
    mean_lane_f1 = float(aggregate.get("mean_lane_f1", 0.0))
    arrow_ratio = float(aggregate.get("arrow_label_view_ratio", 0.0))
    mean_area_ratio = float(aggregate.get("mean_lane_area_ratio", 0.0))
    oversize_penalty = max(0.0, mean_area_ratio - 0.12) * 1.25
    return (
        0.34 * mean_marking_recall
        + 0.24 * mean_marking_f1
        + 0.18 * mean_lane_recall
        + 0.14 * mean_lane_f1
        + 0.10 * arrow_ratio
        - oversize_penalty
    )


def save_pseudo_masks_once(
    overview_dir: Path,
    out_root: Path,
    stems: Sequence[str],
    estimate_lane_mask,
    estimate_road_marking_mask,
    _overlay_mask,
) -> None:
    pseudo_dir = out_root / "_pseudo_cues"
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        rgb_path = overview_dir / f"{stem}_rgb.png"
        road_mask_path = road_mask_path_for_view(overview_dir, stem)
        image_rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        support_road_mask = load_bool_mask(road_mask_path)
        lane_cue = estimate_lane_mask(image_rgb, support_road_mask, dilation_px=2)
        marking_cue = estimate_road_marking_mask(image_rgb, support_road_mask, dilation_px=2)
        save_mask(pseudo_dir / f"{stem}_lane_cue.png", lane_cue)
        save_mask(pseudo_dir / f"{stem}_marking_cue.png", marking_cue)
        Image.fromarray(_overlay_mask(image_rgb, lane_cue, (64, 255, 255), 0.35)).save(
            pseudo_dir / f"{stem}_lane_cue_overlay.png"
        )
        Image.fromarray(_overlay_mask(image_rgb, marking_cue, (255, 128, 0), 0.35)).save(
            pseudo_dir / f"{stem}_marking_cue_overlay.png"
        )


def run_variant(
    variant: PromptVariant,
    overview_dir: Path,
    out_root: Path,
    stems: Sequence[str],
    estimate_lane_mask,
    estimate_road_marking_mask,
    _run_multimodal_road_segmentation,
) -> Dict[str, object]:
    opt = build_opt(variant)
    variant_dir = out_root / variant.name
    variant_dir.mkdir(parents=True, exist_ok=True)

    view_summaries: List[Dict[str, object]] = []
    for stem in stems:
        rgb_path = overview_dir / f"{stem}_rgb.png"
        road_mask_path = road_mask_path_for_view(overview_dir, stem)

        image_rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        support_road_mask = load_bool_mask(road_mask_path)
        lane_cue = estimate_lane_mask(image_rgb, support_road_mask, dilation_px=2)
        marking_cue = estimate_road_marking_mask(image_rgb, support_road_mask, dilation_px=2)

        result = _run_multimodal_road_segmentation(
            image_rgb,
            support_road_mask,
            opt,
            stem,
            str(variant_dir),
        )
        lane_mask = result["lane_mask"]
        lane_metrics = compute_binary_metrics(lane_mask, lane_cue)
        marking_metrics = compute_binary_metrics(lane_mask, marking_cue)
        lane_labels = [
            str(det.get("label", ""))
            for det in result.get("grounding_dino", {}).get("lane_detections", [])
        ]

        view_summaries.append(
            {
                "view": stem,
                "lane_area_ratio": float(lane_mask.mean()) if lane_mask.size else 0.0,
                "lane_labels": lane_labels,
                "num_lane_detections": len(lane_labels),
                "lane_metrics_vs_lane_cue": lane_metrics,
                "lane_metrics_vs_marking_cue": marking_metrics,
                "multimodal_debug_path": str(variant_dir / f"{stem}_multimodal_debug.json"),
                "final_lane_mask_path": str(variant_dir / f"{stem}_final_lane_mask.png"),
                "final_lane_overlay_path": str(variant_dir / f"{stem}_final_lane_overlay.png"),
                "gdino_boxes_path": str(variant_dir / f"{stem}_gdino_boxes.png"),
            }
        )

    aggregate = {
        "mean_lane_area_ratio": mean_metric(view_summaries, "lane_area_ratio"),
        "mean_lane_precision": mean_metric(
            [view["lane_metrics_vs_lane_cue"] for view in view_summaries], "precision"
        ),
        "mean_lane_recall": mean_metric(
            [view["lane_metrics_vs_lane_cue"] for view in view_summaries], "recall"
        ),
        "mean_lane_f1": mean_metric(
            [view["lane_metrics_vs_lane_cue"] for view in view_summaries], "f1"
        ),
        "mean_marking_precision": mean_metric(
            [view["lane_metrics_vs_marking_cue"] for view in view_summaries], "precision"
        ),
        "mean_marking_recall": mean_metric(
            [view["lane_metrics_vs_marking_cue"] for view in view_summaries], "recall"
        ),
        "mean_marking_f1": mean_metric(
            [view["lane_metrics_vs_marking_cue"] for view in view_summaries], "f1"
        ),
        "arrow_label_view_ratio": arrow_label_ratio(view_summaries),
    }
    aggregate["score"] = variant_score(aggregate)

    payload = {
        "variant": variant.name,
        "road_prompt": variant.road_prompt,
        "lane_prompt": variant.lane_prompt,
        "note": variant.note,
        "aggregate": aggregate,
        "views": view_summaries,
    }
    summary_path = variant_dir / "summary.json"
    summary_path.write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sweep lane prompts on existing Mar26_train top-down views without re-running training."
    )
    parser.add_argument(
        "--overview-dir",
        type=Path,
        default=DEFAULT_OVERVIEW_DIR,
        help="Directory containing topdown_*_rgb.png and supporting road masks.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Where to save sweep outputs. Default: <overview-dir>/lane_prompt_sweep",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        choices=[variant.name for variant in PROMPT_VARIANTS],
        help="Optional subset of prompt variants to run.",
    )
    parser.add_argument(
        "--skip-pseudo-cues",
        action="store_true",
        help="Do not save heuristic lane/marking cue overlays.",
    )
    return parser


def main() -> int:
    ensure_python_path()
    parser = build_parser()
    args = parser.parse_args()

    overview_dir = Path(args.overview_dir).resolve()
    if not overview_dir.exists():
        raise FileNotFoundError(f"Overview directory not found: {overview_dir}")

    out_root = Path(args.output_root).resolve() if args.output_root else overview_dir / "lane_prompt_sweep"
    out_root.mkdir(parents=True, exist_ok=True)

    missing = [path for path in (QWEN_MODEL / "config.json", SAM2_CONFIG, SAM2_CKPT) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required assets:\n" + "\n".join(str(path) for path in missing))

    from utils.road_preserve import (
        _overlay_mask,
        _run_multimodal_road_segmentation,
        estimate_lane_mask,
        estimate_road_marking_mask,
    )

    stems = iter_view_stems(overview_dir)
    if not stems:
        raise RuntimeError(f"No topdown RGB views found in {overview_dir}")

    if not args.skip_pseudo_cues:
        save_pseudo_masks_once(
            overview_dir,
            out_root,
            stems,
            estimate_lane_mask,
            estimate_road_marking_mask,
            _overlay_mask,
        )

    selected = {variant.name for variant in PROMPT_VARIANTS}
    if args.variants:
        selected = set(args.variants)
    variants = [variant for variant in PROMPT_VARIANTS if variant.name in selected]

    print(f"[lane-sweep] overview_dir={overview_dir}", flush=True)
    print(f"[lane-sweep] output_root={out_root}", flush=True)
    print(f"[lane-sweep] views={len(stems)} variants={len(variants)}", flush=True)

    ranking: List[Dict[str, object]] = []
    for index, variant in enumerate(variants, start=1):
        print(f"[lane-sweep] ({index}/{len(variants)}) {variant.name}", flush=True)
        payload = run_variant(
            variant,
            overview_dir,
            out_root,
            stems,
            estimate_lane_mask,
            estimate_road_marking_mask,
            _run_multimodal_road_segmentation,
        )
        ranking.append(payload)

    ranking.sort(key=lambda item: float(item["aggregate"]["score"]), reverse=True)
    bundle = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "overview_dir": str(overview_dir),
        "output_root": str(out_root),
        "ranking": ranking,
        "best_variant": ranking[0]["variant"] if ranking else None,
    }
    bundle_path = out_root / "ranking.json"
    bundle_path.write_text(json.dumps(to_jsonable(bundle), indent=2), encoding="utf-8")

    lines = [
        f"Lane prompt sweep for {overview_dir}",
        "",
        f"Best variant: {bundle['best_variant']}",
        "",
    ]
    for item in ranking:
        aggregate = item["aggregate"]
        lines.append(
            (
                f"- {item['variant']}: score={aggregate['score']:.4f}, "
                f"marking_recall={aggregate['mean_marking_recall']:.4f}, "
                f"marking_f1={aggregate['mean_marking_f1']:.4f}, "
                f"lane_recall={aggregate['mean_lane_recall']:.4f}, "
                f"arrow_views={aggregate['arrow_label_view_ratio']:.4f}, "
                f"mean_area={aggregate['mean_lane_area_ratio']:.4f}"
            )
        )
    (out_root / "ranking.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[lane-sweep] wrote {bundle_path}", flush=True)
    print(f"[lane-sweep] best_variant={bundle['best_variant']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
