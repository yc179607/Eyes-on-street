import gc
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.ops import box_convert

from gaussian_renderer import render
from scene import GaussianModel, Scene
from scene.dataset_readers import CameraInfo
from utils.camera_utils import look_at_to_c2w
from utils.sh_utils import SH2RGB


_GDINO_CACHE: Dict[Tuple[str, str, str], Dict[str, object]] = {}
_SAM2_CACHE: Dict[Tuple[str, str, str], object] = {}
_QWEN_CACHE: Dict[Tuple[str, str], Tuple[object, object, Optional[str]]] = {}


@dataclass
class RoadPrior:
    prior_dir: str
    metadata_path: str
    npz_path: str
    checkpoint_path: str
    road_point_ids: np.ndarray
    road_xyz: np.ndarray
    road_scales: np.ndarray
    road_colors: np.ndarray
    lane_point_ids: np.ndarray
    lane_xyz: np.ndarray
    lane_support_counts: np.ndarray
    scene_center: np.ndarray
    road_center: np.ndarray
    anchors: np.ndarray
    anchor_scores: np.ndarray
    stats: Dict[str, float]
    topdown_views: List[dict]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _ensure_stream_isatty() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None or hasattr(stream, "isatty"):
            continue
        setattr(stream, "isatty", lambda: False)


def _find_first_existing(paths: Sequence[str]) -> str:
    for path in paths:
        if path and os.path.exists(path):
            return path
    return ""


def _camera_dims(camera) -> Tuple[int, int]:
    width = getattr(camera, "image_width", None)
    height = getattr(camera, "image_height", None)
    if width is None:
        width = getattr(camera, "width")
    if height is None:
        height = getattr(camera, "height")
    return int(width), int(height)


def _camera_fov(camera) -> Tuple[float, float]:
    fovx = getattr(camera, "FoVx", None)
    fovy = getattr(camera, "FoVy", None)
    if fovx is None:
        fovx = getattr(camera, "FovX")
    if fovy is None:
        fovy = getattr(camera, "FovY")
    return float(fovx), float(fovy)


def _camera_cxcy(camera) -> Tuple[float, float]:
    return float(getattr(camera, "cx", 0.0)), float(getattr(camera, "cy", 0.0))


def _focal_from_fov(fov: float, size: int) -> float:
    return float(size) / (2.0 * math.tan(float(fov) / 2.0))


def _ensure_uint8_rgb(image_like) -> np.ndarray:
    if isinstance(image_like, Image.Image):
        return np.asarray(image_like.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image_like)
    if arr.dtype != np.uint8:
        if arr.dtype.kind in {"f", "c"}:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    return arr


def _save_rgb_array(path: str, array: np.ndarray) -> None:
    Image.fromarray(_ensure_uint8_rgb(array)).save(path)


def _save_tensor_rgb(path: str, tensor: torch.Tensor) -> None:
    arr = tensor.detach().clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0)
    _save_rgb_array(path, arr)


def _save_mask(path: str, mask: np.ndarray) -> None:
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def _make_bool_mask(mask: np.ndarray, dilation_px: int = 0) -> np.ndarray:
    mask_t = torch.from_numpy(mask.astype(np.float32))[None, None]
    if dilation_px > 0:
        kernel = max(1, int(dilation_px) * 2 + 1)
        mask_t = F.max_pool2d(mask_t, kernel_size=kernel, stride=1, padding=kernel // 2)
    return (mask_t[0, 0] > 0).cpu().numpy()


def _overlay_mask(image: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float = 0.4) -> np.ndarray:
    image = _ensure_uint8_rgb(image).copy().astype(np.float32)
    overlay = image.copy()
    overlay[mask.astype(bool)] = np.asarray(color, dtype=np.float32)
    blended = image * (1.0 - alpha) + overlay * alpha
    blended[~mask.astype(bool)] = image[~mask.astype(bool)]
    return blended.clip(0.0, 255.0).astype(np.uint8)


def _draw_boxes(image: np.ndarray, detections: Sequence[dict]) -> np.ndarray:
    pil = Image.fromarray(_ensure_uint8_rgb(image))
    draw = ImageDraw.Draw(pil)
    for det in detections:
        x1, y1, x2, y2 = [float(v) for v in det["box"]]
        color = tuple(det.get("color", (255, 0, 0)))
        label = det.get("label", "obj")
        score = det.get("score")
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        text = f"{label}"
        if score is not None:
            text += f" {score:.2f}"
        draw.text((x1 + 3, max(0.0, y1 - 14)), text, fill=color)
    return np.asarray(pil)


def _gaussian_rgb(gaussians: GaussianModel) -> torch.Tensor:
    return SH2RGB(gaussians._features_dc.squeeze(1)).clamp(0.0, 1.0)


def _select_road_points(gaussians: GaussianModel, opt) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    xyz = gaussians.get_xyz.detach()
    scales = gaussians.get_scaling_with_3D_filter.detach().mean(dim=1)
    opacity = gaussians.get_opacity_with_3D_filter.detach().squeeze(-1)
    colors = _gaussian_rgb(gaussians).detach()

    xyz_np = xyz.cpu().numpy()
    scales_np = scales.cpu().numpy()
    opacity_np = opacity.cpu().numpy()
    colors_np = colors.cpu().numpy()

    z = xyz_np[:, 2]
    z_thresh = float(np.quantile(z, float(getattr(opt, "road_prior_height_quantile", 0.38))))
    brightness = colors_np.mean(axis=1)
    saturation = colors_np.max(axis=1) - colors_np.min(axis=1)

    opacity_min = float(getattr(opt, "road_prior_opacity_min", 0.15))
    sat_max = float(getattr(opt, "road_prior_color_saturation_max", 0.22))
    bright_min = float(getattr(opt, "road_prior_brightness_min", 0.08))
    bright_max = float(getattr(opt, "road_prior_brightness_max", 0.78))

    road_mask = (
        (opacity_np >= opacity_min)
        & (z <= z_thresh)
        & (saturation <= sat_max)
        & (brightness >= bright_min)
        & (brightness <= bright_max)
    )

    min_points = int(getattr(opt, "road_prior_min_points", 4096))
    if int(road_mask.sum()) < min_points:
        road_mask = (
            (opacity_np >= opacity_min)
            & (z <= float(np.quantile(z, min(0.55, getattr(opt, "road_prior_height_quantile", 0.38) + 0.15))))
        )
    if int(road_mask.sum()) < min_points:
        road_mask = z <= float(np.quantile(z, 0.55))

    selected_ids = np.nonzero(road_mask)[0].astype(np.int64)
    selected_xyz = xyz_np[road_mask]
    selected_scales = scales_np[road_mask]
    selected_colors = colors_np[road_mask]

    stats = {
        "num_selected_points": int(selected_xyz.shape[0]),
        "z_threshold": z_thresh,
        "scene_z_min": float(z.min()),
        "scene_z_max": float(z.max()),
        "scene_xy_radius": float(np.linalg.norm(xyz_np[:, :2] - xyz_np[:, :2].mean(axis=0, keepdims=True), axis=1).max()),
    }
    return selected_ids, selected_xyz, selected_scales, selected_colors, stats


def _select_anchor_cells(road_xyz: np.ndarray, num_anchors: int) -> Tuple[np.ndarray, np.ndarray]:
    if road_xyz.size == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    xy = road_xyz[:, :2]
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span = np.maximum(xy_max - xy_min, 1e-4)
    grid_size = max(4, int(math.ceil(math.sqrt(max(1, num_anchors * 3)))))
    cell_size = span / grid_size
    cell_size = np.maximum(cell_size, 1e-4)

    ij = np.floor((xy - xy_min) / cell_size).astype(np.int32)
    ij = np.clip(ij, 0, grid_size - 1)

    buckets: Dict[Tuple[int, int], List[int]] = {}
    for idx, key in enumerate(map(tuple, ij)):
        buckets.setdefault(key, []).append(idx)

    ranked = sorted(buckets.items(), key=lambda item: len(item[1]), reverse=True)
    anchors = []
    scores = []
    for _, indices in ranked[:num_anchors]:
        pts = road_xyz[np.asarray(indices)]
        anchors.append(pts.mean(axis=0))
        scores.append(float(len(indices)))

    return np.asarray(anchors, dtype=np.float32), np.asarray(scores, dtype=np.float32)


def _estimate_anchor_density(points_xy: np.ndarray, anchors_xy: np.ndarray, radius: float) -> np.ndarray:
    if points_xy.size == 0 or anchors_xy.size == 0:
        return np.zeros((anchors_xy.shape[0],), dtype=np.float32)

    radius = max(float(radius), 1e-3)
    density = np.zeros((anchors_xy.shape[0],), dtype=np.float32)
    for idx, anchor_xy in enumerate(anchors_xy.astype(np.float32)):
        dists = np.linalg.norm(points_xy.astype(np.float32) - anchor_xy[None, :], axis=1)
        density[idx] = float(np.count_nonzero(dists <= radius))
    return density


def _fit_drive_line(points_xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points_xyz, dtype=np.float32)
    if pts.shape[0] == 0:
        return np.zeros((3,), dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32)

    center_xy = pts[:, :2].mean(axis=0).astype(np.float32)
    if pts.shape[0] < 2:
        tangent = np.array([1.0, 0.0], dtype=np.float32)
    else:
        centered = pts[:, :2] - center_xy[None, :]
        cov = centered.T @ centered / max(centered.shape[0] - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        tangent = eigvecs[:, int(np.argmax(eigvals))].astype(np.float32)
        tangent /= max(np.linalg.norm(tangent), 1e-6)
    if tangent[0] < 0 or (abs(float(tangent[0])) < 1e-6 and tangent[1] < 0):
        tangent = -tangent

    center = np.array([float(center_xy[0]), float(center_xy[1]), float(np.median(pts[:, 2]))], dtype=np.float32)
    return center, tangent


def _fit_ransac_drive_line(
    points_xyz: np.ndarray,
    line_length: float,
    num_trials: int = 160,
) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(points_xyz, dtype=np.float32)
    if pts.shape[0] < 8:
        return _fit_drive_line(pts)

    xy = pts[:, :2].astype(np.float32)
    xy_extent = float(np.linalg.norm(np.ptp(xy, axis=0)))
    distance_threshold = float(np.clip(max(2.0, 0.03 * float(line_length)), 2.0, 5.0))
    if xy_extent > 1e-3:
        distance_threshold = float(np.clip(max(distance_threshold, 0.04 * xy_extent), 2.0, 5.5))
    min_pair_dist = float(np.clip(0.20 * float(line_length), 6.0, 24.0))
    rng = np.random.default_rng(0)

    best_mask = None
    best_tangent = None
    best_score = (-1.0, -1.0, -1.0)
    min_inliers = max(12, min(pts.shape[0], pts.shape[0] // 5))

    for _ in range(max(32, int(num_trials))):
        sample_ids = rng.choice(pts.shape[0], size=2, replace=False)
        p0 = xy[int(sample_ids[0])]
        p1 = xy[int(sample_ids[1])]
        diff = p1 - p0
        seg_len = float(np.linalg.norm(diff))
        if seg_len < min_pair_dist:
            continue

        tangent = diff / max(seg_len, 1e-6)
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
        rel = xy - p0[None, :]
        across = np.abs(rel @ normal)
        inlier_mask = across <= distance_threshold
        inlier_count = int(inlier_mask.sum())
        if inlier_count < min_inliers:
            continue

        along = rel[inlier_mask] @ tangent
        if along.size < 2:
            continue
        span = float(np.quantile(along, 0.95) - np.quantile(along, 0.05))
        compactness = float(np.median(across[inlier_mask])) if inlier_count > 0 else distance_threshold
        score = (
            float(inlier_count),
            span,
            -compactness,
        )
        if score > best_score:
            best_score = score
            best_mask = inlier_mask
            best_tangent = tangent.astype(np.float32)

    if best_mask is None or best_tangent is None:
        return _fit_drive_line(pts)

    inlier_pts = pts[best_mask]
    center, tangent = _fit_drive_line(inlier_pts)
    if float(np.dot(tangent, best_tangent)) < 0.0:
        tangent = -tangent
    return center.astype(np.float32), tangent.astype(np.float32)


def _snap_tangent_to_cardinal(tangent_xy: np.ndarray) -> np.ndarray:
    tangent = np.asarray(tangent_xy, dtype=np.float32).reshape(2)
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm < 1e-6:
        return np.array([1.0, 0.0], dtype=np.float32)

    tangent = tangent / tangent_norm
    if abs(float(tangent[0])) >= abs(float(tangent[1])):
        snapped = np.array([1.0 if tangent[0] >= 0 else -1.0, 0.0], dtype=np.float32)
    else:
        snapped = np.array([0.0, 1.0 if tangent[1] >= 0 else -1.0], dtype=np.float32)
    return snapped


def _axis_label_to_vector(axis_label: str) -> Optional[np.ndarray]:
    label = str(axis_label).strip().lower()
    mapping = {
        "east_west": np.array([1.0, 0.0], dtype=np.float32),
        "north_south": np.array([0.0, 1.0], dtype=np.float32),
        "northeast_southwest": np.array([1.0, 1.0], dtype=np.float32) / math.sqrt(2.0),
        "northwest_southeast": np.array([1.0, -1.0], dtype=np.float32) / math.sqrt(2.0),
    }
    return mapping.get(label)


def _choose_drive_line_tangent(
    raw_tangent: np.ndarray,
    qwen_axis_label: str = "",
) -> np.ndarray:
    tangent = np.asarray(raw_tangent, dtype=np.float32).reshape(2)
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm < 1e-6:
        tangent = np.array([1.0, 0.0], dtype=np.float32)
    else:
        tangent = tangent / tangent_norm

    preferred = _axis_label_to_vector(qwen_axis_label)
    if preferred is None:
        return tangent.astype(np.float32)
    preferred = preferred.astype(np.float32)
    preferred /= max(float(np.linalg.norm(preferred)), 1e-6)
    if float(np.dot(preferred, tangent)) < 0.0:
        preferred = -preferred
    return preferred.astype(np.float32)


def _estimate_modal_coordinate(values: np.ndarray, min_band: float = 1.0, max_band: float = 4.0) -> Tuple[float, float]:
    vals = np.asarray(values, dtype=np.float32).reshape(-1)
    if vals.size == 0:
        return 0.0, float(min_band)
    if vals.size < 8:
        center = float(np.median(vals))
        band = float(np.clip(np.std(vals) + 0.75, min_band, max_band))
        return center, band

    q05, q95 = np.quantile(vals, [0.05, 0.95]).astype(np.float32)
    span = max(float(q95 - q05), 1e-3)
    bin_width = float(np.clip(max(0.75, 0.20 * span), 0.75, 2.5))
    num_bins = max(4, min(32, int(math.ceil(span / bin_width)) + 1))
    hist, edges = np.histogram(vals, bins=num_bins, range=(float(q05), float(q95)))
    best = int(np.argmax(hist))
    left = float(edges[best])
    right = float(edges[min(best + 1, len(edges) - 1)])
    in_bin = (vals >= left) & (vals <= right if best == len(hist) - 1 else vals < right)
    center = float(np.median(vals[in_bin])) if int(in_bin.sum()) >= 4 else float(np.median(vals))
    mad = float(np.median(np.abs(vals - center)))
    band = float(np.clip(max(2.5 * mad, bin_width), min_band, max_band))
    return center, band


def _build_axis_aligned_drive_corridor(
    surface_xyz: np.ndarray,
    seed_waypoints: np.ndarray,
    line_length: float,
    qwen_axis_label: str = "",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    surface = np.asarray(surface_xyz, dtype=np.float32)
    seeds = np.asarray(seed_waypoints, dtype=np.float32)
    base_points = seeds if seeds.shape[0] >= 2 else surface
    ransac_source = base_points if base_points.shape[0] >= 8 else surface
    line_center, raw_tangent = _fit_ransac_drive_line(ransac_source, line_length=line_length)
    line_tangent = _choose_drive_line_tangent(raw_tangent, qwen_axis_label=qwen_axis_label)
    normal_xy = np.array([-line_tangent[1], line_tangent[0]], dtype=np.float32)

    if surface.shape[0] == 0:
        return line_center.astype(np.float32), line_tangent.astype(np.float32), surface, np.zeros((0,), dtype=np.float32)

    surface_xy = surface[:, :2].astype(np.float32)
    surface_rel = surface_xy - line_center[:2][None, :]
    surface_along = surface_rel @ line_tangent
    surface_across = surface_rel @ normal_xy

    seed_center_along = 0.0
    if seeds.shape[0] > 0:
        seed_rel = seeds[:, :2].astype(np.float32) - line_center[:2][None, :]
        seed_along = seed_rel @ line_tangent
        seed_center_along = float(np.median(seed_along))

    focus_half_len = max(0.60 * float(line_length), 18.0)
    focus_mask = np.abs(surface_along - seed_center_along) <= focus_half_len
    focus_across = surface_across[focus_mask] if int(focus_mask.sum()) >= 24 else surface_across
    across_center, corridor_half_width = _estimate_modal_coordinate(focus_across, min_band=1.0, max_band=4.0)

    line_center = line_center.astype(np.float32).copy()
    line_center[:2] = line_center[:2] + line_tangent * seed_center_along + normal_xy * across_center

    surface_rel = surface_xy - line_center[:2][None, :]
    surface_along = surface_rel @ line_tangent
    surface_across = surface_rel @ normal_xy

    corridor_mask = np.abs(surface_across) <= corridor_half_width
    long_mask = np.abs(surface_along) <= max(0.60 * float(line_length), 20.0)
    if int((corridor_mask & long_mask).sum()) >= 32:
        corridor_mask = corridor_mask & long_mask
    elif int(corridor_mask.sum()) < 24:
        corridor_mask = np.abs(surface_across) <= max(corridor_half_width * 1.5, 2.5)

    corridor_surface_xyz = surface[corridor_mask]
    corridor_positions = surface_along[corridor_mask]
    if corridor_surface_xyz.shape[0] < 24:
        corridor_surface_xyz = surface
        corridor_positions = surface_along

    return (
        line_center.astype(np.float32),
        line_tangent.astype(np.float32),
        corridor_surface_xyz.astype(np.float32),
        corridor_positions.astype(np.float32),
    )


def _sample_drive_line_positions(
    corridor_positions: np.ndarray,
    num_seed_waypoints: int,
    line_length: float,
    spacing_m: float,
) -> np.ndarray:
    positions = np.asarray(corridor_positions, dtype=np.float32).reshape(-1)
    if positions.size == 0:
        return np.zeros((0,), dtype=np.float32)

    if positions.size >= 8:
        lo, hi = np.quantile(positions, [0.10, 0.90]).astype(np.float32)
    else:
        lo = np.min(positions)
        hi = np.max(positions)
    lo = float(max(lo, -0.5 * float(line_length)))
    hi = float(min(hi, 0.5 * float(line_length)))
    if hi <= lo + 1.0:
        lo = float(max(float(np.min(positions)), -0.5 * float(line_length)))
        hi = float(min(float(np.max(positions)), 0.5 * float(line_length)))
    if hi <= lo + 1e-3:
        return np.asarray([0.5 * (lo + hi)], dtype=np.float32)

    spacing = max(2.5, float(spacing_m))
    num_samples = max(8, min(int(max(num_seed_waypoints, 1)), max(10, int(math.ceil((hi - lo) / spacing)) + 1)))
    return np.linspace(lo, hi, num=num_samples, dtype=np.float32)


def _project_waypoints_to_drive_line(
    waypoints: np.ndarray,
    line_center: np.ndarray,
    line_tangent: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(waypoints, dtype=np.float32)
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    center_xy = line_center[:2].astype(np.float32)
    tangent_xy = line_tangent.astype(np.float32)
    rel = pts[:, :2] - center_xy[None, :]
    proj = rel @ tangent_xy
    order = np.argsort(proj)
    proj = proj[order].astype(np.float32)
    projected_xy = center_xy[None, :] + proj[:, None] * tangent_xy[None, :]
    projected = np.concatenate([projected_xy, pts[order, 2:3]], axis=1)
    return projected.astype(np.float32), proj


def _build_camera_info(
    eye: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
    fov_deg: float,
    uid: int,
    image_name: str,
) -> CameraInfo:
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward_norm = np.linalg.norm(forward)
    if forward_norm < 1e-8:
        forward = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        forward = forward / forward_norm

    # Pure top-down views are parallel to the world Z axis, so a Z-up vector
    # makes the camera basis singular. Fall back to a horizontal up vector.
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(forward, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    c2w = look_at_to_c2w(eye, target, up)
    w2c = np.linalg.inv(c2w)
    rotation = np.transpose(w2c[:3, :3])
    translation = w2c[:3, 3]
    fov_r = np.deg2rad(float(fov_deg))
    blank = Image.new("RGB", (width, height), (0, 0, 0))
    return CameraInfo(
        uid=uid,
        R=rotation,
        T=translation,
        FovY=fov_r,
        FovX=fov_r,
        cx=0.0,
        cy=0.0,
        image=blank,
        image_path=None,
        image_name=image_name,
        depth=None,
        mask=None,
        width=width,
        height=height,
    )


def _topdown_camera_infos(road_xyz: np.ndarray, opt) -> List[CameraInfo]:
    width = int(getattr(opt, "road_prior_render_size", 1024))
    height = width
    fov_deg = float(getattr(opt, "road_prior_topdown_fov_deg", 55.0))
    num_views = max(1, int(getattr(opt, "road_prior_num_views", 4)))

    road_center = road_xyz.mean(axis=0)
    xy = road_xyz[:, :2]
    span = np.maximum(xy.max(axis=0) - xy.min(axis=0), 1e-3)
    overlap = float(np.clip(getattr(opt, "road_prior_tile_overlap_ratio", 0.20), 0.0, 0.45))
    eye_center_ratio = float(np.clip(getattr(opt, "road_prior_topdown_eye_center_ratio", 1.0), 0.0, 1.0))

    tile_half_extent = float(max(span.max() * (0.25 + 0.25 * overlap), 4.0))
    height_offset = tile_half_extent / math.tan(math.radians(fov_deg) / 2.0)
    height_offset *= float(getattr(opt, "road_prior_topdown_height_scale", 1.15))

    if num_views <= 1:
        offsets = [(0.0, 0.0)]
    else:
        dx = 0.25 * (1.0 - overlap) * span[0]
        dy = 0.25 * (1.0 - overlap) * span[1]
        offsets = [
            (-dx, -dy),
            (dx, -dy),
            (-dx, dy),
            (dx, dy),
        ]
        if num_views > 4:
            offsets.append((0.0, 0.0))

    cam_infos = []
    for idx, (dx, dy) in enumerate(offsets[:num_views]):
        target = road_center.copy()
        target[0] += dx
        target[1] += dy
        eye = road_center.copy()
        eye[0] += dx * eye_center_ratio
        eye[1] += dy * eye_center_ratio
        eye[2] += height_offset
        cam_infos.append(
            _build_camera_info(
                eye=eye,
                target=target,
                width=width,
                height=height,
                fov_deg=fov_deg,
                uid=100_000 + idx,
                image_name=f"road_topdown_tile_{idx:02d}.png",
            )
        )
    return cam_infos


def _project_points(xyz: np.ndarray, camera) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = _camera_dims(camera)
    fovx, fovy = _camera_fov(camera)
    focal_x = _focal_from_fov(fovx, width)
    focal_y = _focal_from_fov(fovy, height)
    cx, cy = _camera_cxcy(camera)
    cx_pix = cx / 2.0 * width + width / 2.0
    cy_pix = cy / 2.0 * height + height / 2.0

    rot = np.asarray(camera.R, dtype=np.float64).reshape(3, 3)
    trans = np.asarray(camera.T, dtype=np.float64).reshape(3)
    xyz_cam = xyz @ rot + trans[None, :]
    z = xyz_cam[:, 2]
    valid = z > 0.2
    if not np.any(valid):
        return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    xyz_valid = xyz_cam[valid]
    z = xyz_valid[:, 2]
    x = xyz_valid[:, 0] / z * focal_x + cx_pix
    y = xyz_valid[:, 1] / z * focal_y + cy_pix
    keep = (x >= 0.0) & (x < width) & (y >= 0.0) & (y < height)
    return x[keep].astype(np.int32), y[keep].astype(np.int32), z[keep].astype(np.float32)


def _project_point_indices(xyz: np.ndarray, camera) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    width, height = _camera_dims(camera)
    fovx, fovy = _camera_fov(camera)
    focal_x = _focal_from_fov(fovx, width)
    focal_y = _focal_from_fov(fovy, height)
    cx, cy = _camera_cxcy(camera)
    cx_pix = cx / 2.0 * width + width / 2.0
    cy_pix = cy / 2.0 * height + height / 2.0

    rot = np.asarray(camera.R, dtype=np.float64).reshape(3, 3)
    trans = np.asarray(camera.T, dtype=np.float64).reshape(3)
    xyz_cam = xyz @ rot + trans[None, :]
    z = xyz_cam[:, 2]
    valid = z > 0.2
    if not np.any(valid):
        return (
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )

    valid_indices = np.nonzero(valid)[0]
    xyz_valid = xyz_cam[valid]
    z = xyz_valid[:, 2]
    x = xyz_valid[:, 0] / z * focal_x + cx_pix
    y = xyz_valid[:, 1] / z * focal_y + cy_pix
    keep = (x >= 0.0) & (x < width) & (y >= 0.0) & (y < height)
    return valid_indices[keep].astype(np.int32), x[keep].astype(np.int32), y[keep].astype(np.int32)


def _points_inside_mask(xyz: np.ndarray, camera, mask: np.ndarray) -> np.ndarray:
    point_mask = np.zeros((xyz.shape[0],), dtype=bool)
    if xyz.size == 0 or mask.size == 0:
        return point_mask
    point_indices, xs, ys = _project_point_indices(xyz, camera)
    if point_indices.size == 0:
        return point_mask
    point_mask[point_indices] = mask[ys, xs].astype(bool)
    return point_mask


def _project_xyz_mask(xyz: np.ndarray, camera, dilation_px: int = 8, max_points: int = 25000) -> np.ndarray:
    width, height = _camera_dims(camera)
    if xyz.size == 0:
        return np.zeros((height, width), dtype=bool)

    pts = xyz
    if pts.shape[0] > max_points:
        step = max(1, int(math.ceil(pts.shape[0] / max_points)))
        pts = pts[::step]

    xs, ys, _ = _project_points(pts, camera)
    mask = np.zeros((height, width), dtype=np.float32)
    if xs.size > 0:
        mask[ys, xs] = 1.0
    return _make_bool_mask(mask > 0, dilation_px=dilation_px)


def project_road_mask(prior: RoadPrior, camera, dilation_px: int = 8, max_points: int = 25000) -> np.ndarray:
    return _project_xyz_mask(prior.road_xyz, camera, dilation_px=dilation_px, max_points=max_points)


def project_lane_mask(prior: RoadPrior, camera, dilation_px: int = 2, max_points: int = 25000) -> np.ndarray:
    return _project_xyz_mask(prior.lane_xyz, camera, dilation_px=dilation_px, max_points=max_points)


def estimate_lane_mask(image_like, road_mask: np.ndarray, dilation_px: int = 2) -> np.ndarray:
    image = _ensure_uint8_rgb(image_like).astype(np.float32) / 255.0
    gray = image.mean(axis=2)
    saturation = image.max(axis=2) - image.min(axis=2)

    white_mask = (gray > 0.68) & (saturation < 0.18)
    yellow_mask = (
        (image[..., 0] > 0.55)
        & (image[..., 1] > 0.50)
        & (image[..., 2] < 0.45)
        & (np.abs(image[..., 0] - image[..., 1]) < 0.22)
    )

    grad_x = np.zeros_like(gray)
    grad_y = np.zeros_like(gray)
    grad_x[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    grad_y[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    edge_mask = np.maximum(grad_x, grad_y) > 0.18

    lane_mask = road_mask & ((white_mask | yellow_mask) & edge_mask)
    if not np.any(lane_mask):
        lane_mask = road_mask & (white_mask | yellow_mask)
    return _make_bool_mask(lane_mask, dilation_px=dilation_px)


def estimate_road_marking_mask(image_like, road_mask: np.ndarray, dilation_px: int = 2) -> np.ndarray:
    if not np.any(road_mask):
        return np.zeros_like(road_mask, dtype=bool)

    image = _ensure_uint8_rgb(image_like).astype(np.float32) / 255.0
    gray = image.mean(axis=2)
    saturation = image.max(axis=2) - image.min(axis=2)

    white_mask = (gray > 0.60) & (saturation < 0.24)
    yellow_mask = (
        (image[..., 0] > 0.52)
        & (image[..., 1] > 0.46)
        & (image[..., 2] < 0.48)
        & (np.abs(image[..., 0] - image[..., 1]) < 0.26)
    )

    grad_x = np.zeros_like(gray)
    grad_y = np.zeros_like(gray)
    grad_x[:, 1:] = np.abs(gray[:, 1:] - gray[:, :-1])
    grad_y[1:, :] = np.abs(gray[1:, :] - gray[:-1, :])
    edge_mask = np.maximum(grad_x, grad_y) > 0.10

    lane_like_mask = estimate_lane_mask(image_like, road_mask, dilation_px=0)
    marking_mask = road_mask & ((white_mask | yellow_mask) & (edge_mask | (gray > 0.74)))
    marking_mask |= lane_like_mask

    road_pixels = int(road_mask.sum())
    if road_pixels > 0 and (marking_mask.sum() / float(road_pixels)) > 0.35:
        marking_mask = lane_like_mask

    return _make_bool_mask(marking_mask, dilation_px=dilation_px)


def composite_images_with_mask(base_image, edited_image, preserve_mask: np.ndarray) -> Image.Image:
    base = _ensure_uint8_rgb(base_image)
    edited = _ensure_uint8_rgb(edited_image)
    mask = preserve_mask.astype(bool)
    out = edited.copy()
    out[mask] = base[mask]
    return Image.fromarray(out)


def composite_edits_with_mask(base_image, edited_image, edit_mask: np.ndarray) -> Image.Image:
    base = _ensure_uint8_rgb(base_image)
    edited = _ensure_uint8_rgb(edited_image)
    mask = edit_mask.astype(bool)
    out = base.copy()
    out[mask] = edited[mask]
    return Image.fromarray(out)


def _draw_plan_view(
    road_xyz: np.ndarray,
    anchors: np.ndarray,
    selected_cameras: Sequence[CameraInfo],
    out_path: str,
) -> None:
    canvas_size = 1024
    image = Image.new("RGB", (canvas_size, canvas_size), (18, 20, 24))
    draw = ImageDraw.Draw(image)

    if road_xyz.size == 0:
        image.save(out_path)
        return

    xy = road_xyz[:, :2]
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span = np.maximum(xy_max - xy_min, 1e-4)

    def to_canvas(pt_xy: np.ndarray) -> Tuple[float, float]:
        norm = (pt_xy - xy_min) / span
        x = 32.0 + norm[0] * (canvas_size - 64.0)
        y = canvas_size - (32.0 + norm[1] * (canvas_size - 64.0))
        return x, y

    sample_step = max(1, int(math.ceil(len(xy) / 6000)))
    for pt in xy[::sample_step]:
        x, y = to_canvas(pt)
        draw.point((x, y), fill=(110, 118, 126))

    for idx, anchor in enumerate(anchors):
        x, y = to_canvas(anchor[:2])
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 176, 0), outline=(255, 220, 120))
        draw.text((x + 8, y - 12), str(idx), fill=(255, 220, 120))

    for cam in selected_cameras:
        rot = np.asarray(cam.R, dtype=np.float64).reshape(3, 3)
        trans = np.asarray(cam.T, dtype=np.float64).reshape(3)
        cam_center = -rot.T @ trans
        x, y = to_canvas(cam_center[:2])
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(64, 180, 255))

    image.save(out_path)


def _make_surface_filter_view_image(
    road_xyz: np.ndarray,
    surface_xyz: np.ndarray,
    anchors: np.ndarray,
    tangents: Optional[Sequence[np.ndarray]] = None,
    selected_cameras: Optional[Sequence[CameraInfo]] = None,
) -> Image.Image:
    canvas_size = 1024
    image = Image.new("RGB", (canvas_size, canvas_size), (18, 20, 24))
    draw = ImageDraw.Draw(image)

    if road_xyz.size == 0:
        return image

    xy = road_xyz[:, :2]
    xy_min = xy.min(axis=0)
    xy_max = xy.max(axis=0)
    span = np.maximum(xy_max - xy_min, 1e-4)
    tangent_len = 0.05 * float(max(span[0], span[1]))

    def to_canvas(pt_xy: np.ndarray) -> Tuple[float, float]:
        norm = (pt_xy - xy_min) / span
        x = 32.0 + norm[0] * (canvas_size - 64.0)
        y = canvas_size - (32.0 + norm[1] * (canvas_size - 64.0))
        return x, y

    all_step = max(1, int(math.ceil(len(xy) / 8000)))
    for pt in xy[::all_step]:
        x, y = to_canvas(pt)
        draw.point((x, y), fill=(80, 88, 96))

    if surface_xyz.size > 0:
        surf_xy = surface_xyz[:, :2]
        surf_step = max(1, int(math.ceil(len(surf_xy) / 6000)))
        for pt in surf_xy[::surf_step]:
            x, y = to_canvas(pt)
            draw.point((x, y), fill=(255, 96, 96))

    for idx, anchor in enumerate(anchors):
        x, y = to_canvas(anchor[:2])
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 176, 0), outline=(255, 220, 120))
        draw.text((x + 8, y - 12), str(idx), fill=(255, 220, 120))
        if tangents is not None and idx < len(tangents):
            tangent = np.asarray(tangents[idx], dtype=np.float32)
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm > 1e-6:
                tangent = tangent / tangent_norm
                start = anchor[:2] - tangent * tangent_len * 0.5
                end = anchor[:2] + tangent * tangent_len * 0.5
                x0, y0 = to_canvas(start)
                x1, y1 = to_canvas(end)
                draw.line((x0, y0, x1, y1), fill=(88, 224, 140), width=4)

    for cam in selected_cameras or []:
        rot = np.asarray(cam.R, dtype=np.float64).reshape(3, 3)
        trans = np.asarray(cam.T, dtype=np.float64).reshape(3)
        cam_center = -rot.T @ trans
        x, y = to_canvas(cam_center[:2])
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(64, 180, 255))

    return image


def _draw_surface_filter_view(
    road_xyz: np.ndarray,
    surface_xyz: np.ndarray,
    anchors: np.ndarray,
    out_path: str,
    tangents: Optional[Sequence[np.ndarray]] = None,
    selected_cameras: Optional[Sequence[CameraInfo]] = None,
) -> None:
    image = _make_surface_filter_view_image(
        road_xyz=road_xyz,
        surface_xyz=surface_xyz,
        anchors=anchors,
        tangents=tangents,
        selected_cameras=selected_cameras,
    )
    image.save(out_path)

def plt_depth(depth_norm: np.ndarray) -> np.ndarray:
    colored = np.stack(
        [
            depth_norm,
            np.clip(1.0 - np.abs(depth_norm - 0.5) * 2.0, 0.0, 1.0),
            1.0 - depth_norm,
        ],
        axis=-1,
    )
    return (colored * 255.0).astype(np.uint8)


def _to_jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return value


def _extract_json_fragment(text: str) -> Optional[dict]:
    if not text:
        return None
    fence_clean = text.replace("```json", "").replace("```", "").strip()
    candidates = [fence_clean]
    matches = re.findall(r"\{.*\}", fence_clean, flags=re.DOTALL)
    candidates.extend(matches)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return None


def _extract_json_array_or_dict(text: str):
    if not text:
        return None
    fence_clean = text.replace("```json", "").replace("```", "").strip()
    candidates = [fence_clean]
    candidates.extend(re.findall(r"\[[\s\S]*\]", fence_clean))
    candidates.extend(re.findall(r"\{[\s\S]*\}", fence_clean))
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return None


def _normalize_sam2_config_name(config_name: str) -> str:
    if not config_name:
        return config_name
    normalized = str(config_name).replace("\\", "/").strip()
    if normalized.startswith("configs/"):
        return normalized
    if "configs/" in normalized:
        return normalized[normalized.index("configs/"):]
    path = Path(normalized)
    if path.exists():
        parts = path.parts
        if "configs" in parts:
            idx = parts.index("configs")
            return "/".join(parts[idx:])
    return normalized


def _box_area_ratio(box_xyxy: Sequence[float], width: int, height: int) -> float:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return float(area / max(float(width * height), 1.0))


def _box_intersection_ratio(box_xyxy: Sequence[float], window_xyxy: Sequence[float]) -> float:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    wx1, wy1, wx2, wy2 = [float(v) for v in window_xyxy]
    inter_w = max(0.0, min(x2, wx2) - max(x1, wx1))
    inter_h = max(0.0, min(y2, wy2) - max(y1, wy1))
    inter_area = inter_w * inter_h
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 1e-6:
        return 0.0
    return float(inter_area / area)


def _box_iou(box_a_xyxy: Sequence[float], box_b_xyxy: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a_xyxy]
    bx1, by1, bx2, by2 = [float(v) for v in box_b_xyxy]
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter_area
    if denom <= 1e-6:
        return 0.0
    return float(inter_area / denom)


def _nms_detections(detections: Sequence[dict], iou_threshold: float) -> List[dict]:
    if len(detections) <= 1:
        return [dict(det) for det in detections]

    order = sorted(
        range(len(detections)),
        key=lambda idx: float(detections[idx].get("score", 0.0)),
        reverse=True,
    )
    kept_indices: List[int] = []
    while order:
        current = order.pop(0)
        kept_indices.append(current)
        order = [
            idx
            for idx in order
            if _box_iou(detections[current]["box"], detections[idx]["box"]) <= iou_threshold
        ]
    return [dict(detections[idx]) for idx in kept_indices]


def _filter_grounding_dino_detections(
    detections: Sequence[dict],
    image_shape: Sequence[int],
    opt,
    kind: str,
) -> List[dict]:
    height = int(image_shape[0])
    width = int(image_shape[1])
    default_score = float(getattr(opt, "road_prior_grounding_dino_box_threshold", 0.22))
    score_threshold = float(getattr(opt, f"road_prior_{kind}_score_threshold", default_score))
    max_area_ratio = float(
        np.clip(
            getattr(opt, f"road_prior_{kind}_max_area_ratio", getattr(opt, "road_prior_grounding_dino_max_area_ratio", 1.0)),
            0.0,
            1.0,
        )
    )
    min_area_ratio = float(
        np.clip(
            getattr(opt, f"road_prior_{kind}_min_area_ratio", getattr(opt, "road_prior_grounding_dino_min_area_ratio", 0.0)),
            0.0,
            1.0,
        )
    )
    center_window = getattr(opt, f"road_prior_{kind}_center_window", None)
    window_min_overlap_ratio = float(
        np.clip(
            getattr(
                opt,
                f"road_prior_{kind}_window_min_overlap_ratio",
                getattr(opt, "road_prior_grounding_dino_window_min_overlap_ratio", 0.0),
            ),
            0.0,
            1.0,
        )
    )
    top_k = int(getattr(opt, f"road_prior_{kind}_top_k", getattr(opt, "road_prior_grounding_dino_top_k", 0)))
    nms_iou = float(
        np.clip(
            getattr(opt, f"road_prior_{kind}_nms_iou", getattr(opt, "road_prior_grounding_dino_nms_iou", 0.0)),
            0.0,
            1.0,
        )
    )

    window_xyxy = None
    if center_window is not None and len(center_window) == 4:
        window_xyxy = [
            float(center_window[0]) * width,
            float(center_window[1]) * height,
            float(center_window[2]) * width,
            float(center_window[3]) * height,
        ]

    filtered: List[dict] = []
    for det in detections:
        score = float(det.get("score", 0.0))
        if score < score_threshold:
            continue
        area_ratio = _box_area_ratio(det["box"], width, height)
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        keep = True
        if window_xyxy is not None:
            x1, y1, x2, y2 = [float(v) for v in det["box"]]
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            in_window = window_xyxy[0] <= cx <= window_xyxy[2] and window_xyxy[1] <= cy <= window_xyxy[3]
            overlap_ratio = _box_intersection_ratio(det["box"], window_xyxy)
            keep = in_window or overlap_ratio >= window_min_overlap_ratio
        if not keep:
            continue
        det_copy = dict(det)
        det_copy["area_ratio"] = float(area_ratio)
        filtered.append(det_copy)

    filtered.sort(key=lambda det: float(det.get("score", 0.0)), reverse=True)
    if nms_iou > 0.0:
        filtered = _nms_detections(filtered, nms_iou)
        filtered.sort(key=lambda det: float(det.get("score", 0.0)), reverse=True)
    if top_k > 0:
        filtered = filtered[:top_k]
    return filtered


def _autodiscover_qwen_model_path(opt) -> str:
    candidates = [
        getattr(opt, "road_prior_qwen_model_path", ""),
        str(_repo_root() / "models" / "Qwen2.5-VL-3B"),
        str(_repo_root().parent / "Skyfall-fastGS2" / "models" / "Qwen2.5-VL-3B"),
    ]
    return _find_first_existing(candidates)


def _use_multimodal_road_prior(opt) -> bool:
    return bool(
        getattr(opt, "road_prior_use_qwen_gdino_sam", False)
        or getattr(opt, "road_prior_use_gdino_sam", False)
    )


def _use_qwen_guidance_for_road_prior(opt) -> bool:
    return bool(getattr(opt, "road_prior_use_qwen_gdino_sam", False))


def _autodiscover_groundingdino_assets(opt) -> Tuple[str, str]:
    repo_root = _repo_root()
    config_candidates = [
        getattr(opt, "road_prior_grounding_dino_config", ""),
        str(repo_root / "GroundingDINO" / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py"),
    ]
    ckpt_candidates = [
        getattr(opt, "road_prior_grounding_dino_checkpoint", ""),
        str(repo_root / "groundingdino_swint_ogc.pth"),
        str(repo_root / "GroundingDINO" / "weights" / "groundingdino_swint_ogc.pth"),
    ]
    return _find_first_existing(config_candidates), _find_first_existing(ckpt_candidates)


def _autodiscover_sam2_assets(opt) -> Tuple[str, str]:
    config_arg = getattr(opt, "road_prior_sam2_config", "")
    ckpt_arg = getattr(opt, "road_prior_sam2_checkpoint", "")
    if config_arg and ckpt_arg and os.path.exists(ckpt_arg):
        return _normalize_sam2_config_name(config_arg), ckpt_arg

    repo_candidates = [
        ("configs/sam2_1_hiera_l.yaml", "/home/yc8786/Documents/SeeUnsafe/segment-anything-2/checkpoints/sam2.1_hiera_large.pt"),
        ("configs/sam2/sam2_hiera_l.yaml", "/home/yc8786/Documents/SeeUnsafe/segment-anything-2/checkpoints/sam2_hiera_large.pt"),
        ("configs/sam2/sam2_hiera_b+.yaml", "/home/yc8786/Documents/SeeUnsafe/segment-anything-2/checkpoints/sam2_hiera_base_plus.pt"),
        ("configs/sam2/sam2_hiera_s.yaml", "/home/yc8786/Documents/SeeUnsafe/segment-anything-2/checkpoints/sam2_hiera_small.pt"),
        ("configs/sam2/sam2_hiera_t.yaml", "/home/yc8786/Documents/SeeUnsafe/segment-anything-2/checkpoints/sam2_hiera_tiny.pt"),
        ("configs/sam2_1_hiera_l.yaml", "/home/yc8786/Documents/SeeUnsafe/segment-anything-2/checkpoints/sam2.1_hiera_base_plus.pt"),
    ]

    if ckpt_arg and os.path.exists(ckpt_arg):
        ckpt_name = os.path.basename(ckpt_arg)
        if "large" in ckpt_name:
            return _normalize_sam2_config_name(config_arg or "configs/sam2_1_hiera_l.yaml"), ckpt_arg
        if "base_plus" in ckpt_name or "base-plus" in ckpt_name:
            return _normalize_sam2_config_name(config_arg or "configs/sam2/sam2_hiera_b+.yaml"), ckpt_arg
        if "small" in ckpt_name:
            return _normalize_sam2_config_name(config_arg or "configs/sam2/sam2_hiera_s.yaml"), ckpt_arg
        if "tiny" in ckpt_name:
            return _normalize_sam2_config_name(config_arg or "configs/sam2/sam2_hiera_t.yaml"), ckpt_arg

    for config_name, ckpt_path in repo_candidates:
        if os.path.exists(ckpt_path):
            return _normalize_sam2_config_name(config_arg or config_name), ckpt_path
    return _normalize_sam2_config_name(config_arg), ckpt_arg


def _load_qwen_assets(opt) -> Tuple[Optional[object], Optional[object], Optional[str]]:
    model_path = _autodiscover_qwen_model_path(opt)
    device = _default_device()
    cache_key = (model_path, device)
    if cache_key in _QWEN_CACHE:
        return _QWEN_CACHE[cache_key]
    if not model_path:
        result = (None, None, "Qwen model path not found")
        _QWEN_CACHE[cache_key] = result
        return result
    try:
        from utils.stage2_qwen import load_qwen_model
    except Exception as exc:
        result = (None, None, f"Failed to import Qwen helper: {exc}")
        _QWEN_CACHE[cache_key] = result
        return result
    model, processor, error = load_qwen_model(model_path)
    result = (model, processor, error)
    _QWEN_CACHE[cache_key] = result
    return result


def _run_qwen_grounding_hints(image_rgb: np.ndarray, opt) -> Dict[str, object]:
    default = {
        "present": ["road", "lane marking"],
        "road_prompt": "road . street . asphalt road .",
        "lane_prompt": "lane marking . lane line . road marking . crosswalk . road arrow .",
        "raw_output": "",
        "error": None,
        "used_qwen": False,
    }
    model, processor, error = _load_qwen_assets(opt)
    if model is None or processor is None:
        default["error"] = error or "Qwen unavailable"
        return default
    prompt = (
        "You are helping extract roads from a top-down scene render. "
        "Decide which of these are visible: road, lane marking, crosswalk, road arrow, sidewalk. "
        "Return strict JSON with keys present, road_prompt, lane_prompt. "
        "Use short GroundingDINO-friendly prompts separated by periods."
    )
    try:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": Image.fromarray(_ensure_uint8_rgb(image_rgb))},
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
        payload = _extract_json_fragment(output_text) or {}
        default["present"] = payload.get("present", default["present"])
        default["road_prompt"] = payload.get("road_prompt", default["road_prompt"])
        default["lane_prompt"] = payload.get("lane_prompt", default["lane_prompt"])
        default["raw_output"] = output_text
        default["used_qwen"] = True
        return default
    except Exception as exc:
        default["error"] = str(exc)
        return default


def _default_qwen_box_description(opt) -> str:
    explicit = str(getattr(opt, "road_prior_qwen_box_description", "")).strip()
    if explicit:
        return explicit
    manual_prompt = str(getattr(opt, "road_prior_manual_road_prompt", "")).strip()
    if manual_prompt:
        return re.sub(r"\s*\.\s*", ", ", manual_prompt).strip(" ,.")
    return "the road region in the scene"


def _normalize_qwen_box_detections(payload, width: int, height: int) -> List[dict]:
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

    detections: List[dict] = []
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
        detections.append(
            {
                "box": [float(x1), float(y1), float(x2), float(y2)],
                "label": label,
                "score": 1.0,
            }
        )
    return detections


def _run_qwen_box_grounding(image_rgb: np.ndarray, opt) -> Dict[str, object]:
    default = {
        "target_description": _default_qwen_box_description(opt),
        "raw_output": "",
        "payload": None,
        "road_detections_raw": [],
        "road_detections": [],
        "filter_fallback_used": False,
        "error": None,
        "used_qwen": False,
    }
    model, processor, error = _load_qwen_assets(opt)
    if model is None or processor is None:
        default["error"] = error or "Qwen unavailable"
        return default

    prompt = (
        "You are localizing a target in a top-down city-scale scene image. "
        f"Find tight bounding boxes for {default['target_description']}. "
        "Return strict JSON only with this schema: "
        "{\"boxes\": [{\"bbox\": [x1, y1, x2, y2], \"label\": \"...\"}]}. "
        "Coordinates must be normalized to 0-1000. "
        "Return at most 3 boxes and prefer the most relevant region. "
        "Do not describe anything outside the target."
    )
    try:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": Image.fromarray(_ensure_uint8_rgb(image_rgb))},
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
        raw_detections = _normalize_qwen_box_detections(payload, image_rgb.shape[1], image_rgb.shape[0])
        road_detections = _filter_grounding_dino_detections(raw_detections, image_rgb.shape, opt, "road")
        if not road_detections and raw_detections:
            road_detections = [dict(det) for det in raw_detections]
            default["filter_fallback_used"] = True
        for det in road_detections:
            det["color"] = (64, 220, 96)
            det.pop("score", None)
        default["raw_output"] = output_text
        default["payload"] = payload
        default["road_detections_raw"] = raw_detections
        default["road_detections"] = road_detections
        default["used_qwen"] = True
        return default
    except Exception as exc:
        default["error"] = str(exc)
        return default


def _run_qwen_drive_direction_hint(image_rgb: np.ndarray, opt) -> Dict[str, object]:
    valid_axes = {
        "east_west",
        "north_south",
        "northeast_southwest",
        "northwest_southeast",
    }
    default = {
        "primary_axis": "unknown",
        "secondary_axis": "unknown",
        "confidence": 0.0,
        "reason": "",
        "raw_output": "",
        "error": None,
        "used_qwen": False,
    }
    model, processor, error = _load_qwen_assets(opt)
    if model is None or processor is None:
        default["error"] = error or "Qwen unavailable"
        return default

    prompt = (
        "You are looking at a top-down road point-cloud plan for a city intersection. "
        "Dark gray points are all road candidates. Red points are the height-filtered flat road surface used for camera placement. "
        "Pick the dominant drivable corridor through the central intersection. "
        "Return strict JSON with keys primary_axis, secondary_axis, confidence, reason. "
        "primary_axis and secondary_axis must each be one of: east_west, north_south, northeast_southwest, northwest_southeast. "
        "Use east_west for left-right, north_south for top-bottom, northeast_southwest for lower-left to upper-right, "
        "northwest_southeast for upper-left to lower-right. Confidence must be a number between 0 and 1."
    )
    try:
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": Image.fromarray(_ensure_uint8_rgb(image_rgb))},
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
        payload = _extract_json_fragment(output_text) or {}
        primary_axis = str(payload.get("primary_axis", "")).strip().lower()
        secondary_axis = str(payload.get("secondary_axis", "")).strip().lower()
        if primary_axis in valid_axes:
            default["primary_axis"] = primary_axis
        if secondary_axis in valid_axes:
            default["secondary_axis"] = secondary_axis
        try:
            default["confidence"] = float(np.clip(float(payload.get("confidence", 0.0)), 0.0, 1.0))
        except Exception:
            default["confidence"] = 0.0
        default["reason"] = str(payload.get("reason", "")).strip()
        default["raw_output"] = output_text
        default["used_qwen"] = True
        return default
    except Exception as exc:
        default["error"] = str(exc)
        return default


def _patch_transformers_for_groundingdino() -> None:
    try:
        from transformers import BertModel
        from transformers.tokenization_utils_base import BatchEncoding
    except Exception:
        return

    if not hasattr(BertModel, "get_head_mask"):
        def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked: bool = False):
            if head_mask is None:
                return [None] * num_hidden_layers
            if head_mask.dim() == 1:
                head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
            elif head_mask.dim() == 2:
                head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.to(dtype=self.dtype)
            if is_attention_chunked:
                head_mask = head_mask.unsqueeze(-1)
            return head_mask

        BertModel.get_head_mask = _get_head_mask

    if not getattr(BatchEncoding.to, "_road_preserve_patched", False):
        def _batch_encoding_to(self, device=None, **kwargs):
            if device is None:
                return self
            for key, value in self.data.items():
                if hasattr(value, "to"):
                    self.data[key] = value.to(device=device, **kwargs)
            return self

        _batch_encoding_to._road_preserve_patched = True
        BatchEncoding.to = _batch_encoding_to


def _load_groundingdino_bundle(opt) -> Dict[str, object]:
    config_path, checkpoint_path = _autodiscover_groundingdino_assets(opt)
    device = _default_device()
    cache_key = (config_path, checkpoint_path, device)
    if cache_key in _GDINO_CACHE:
        return _GDINO_CACHE[cache_key]
    if not config_path or not checkpoint_path:
        raise FileNotFoundError("GroundingDINO config/checkpoint not found")

    _patch_transformers_for_groundingdino()
    _ensure_stream_isatty()

    gdino_root = str(_repo_root() / "GroundingDINO")
    if gdino_root not in sys.path:
        sys.path.insert(0, gdino_root)

    import groundingdino.datasets.transforms as T
    from groundingdino.models import build_model
    from groundingdino.util.misc import clean_state_dict
    from groundingdino.util.slconfig import SLConfig
    from groundingdino.util.utils import get_phrases_from_posmap

    args = SLConfig.fromfile(config_path)
    args.device = device
    model = build_model(args)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(clean_state_dict(state_dict), strict=False)
    model = model.to(device)
    model.eval()

    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    bundle = {
        "model": model,
        "transform": transform,
        "get_phrases_from_posmap": get_phrases_from_posmap,
    }
    _GDINO_CACHE[cache_key] = bundle
    return bundle


def _gdino_predict(image_rgb: np.ndarray, caption: str, opt) -> List[dict]:
    bundle = _load_groundingdino_bundle(opt)
    model = bundle["model"]
    transform = bundle["transform"]
    get_phrases_from_posmap = bundle["get_phrases_from_posmap"]
    device = _default_device()

    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption += "."

    pil = Image.fromarray(_ensure_uint8_rgb(image_rgb))
    image_tensor, _ = transform(pil, None)
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        outputs = model(image_tensor[None], captions=[caption])

    prediction_logits = outputs["pred_logits"].cpu().sigmoid()[0]
    prediction_boxes = outputs["pred_boxes"].cpu()[0]
    box_threshold = float(getattr(opt, "road_prior_grounding_dino_box_threshold", 0.22))
    text_threshold = float(getattr(opt, "road_prior_grounding_dino_text_threshold", 0.20))

    keep = prediction_logits.max(dim=1)[0] > box_threshold
    logits = prediction_logits[keep]
    boxes = prediction_boxes[keep]

    tokenizer = model.tokenizer
    tokenized = tokenizer(caption)
    height, width = image_rgb.shape[:2]
    detections: List[dict] = []
    if boxes.numel() == 0:
        return detections
    xyxy = box_convert(boxes=boxes * torch.tensor([width, height, width, height]), in_fmt="cxcywh", out_fmt="xyxy").numpy()
    scores = logits.max(dim=1)[0].numpy()
    phrases = [
        get_phrases_from_posmap(logit > text_threshold, tokenized, tokenizer).replace('.', '').strip()
        for logit in logits
    ]
    for box, score, phrase in zip(xyxy, scores, phrases):
        x1, y1, x2, y2 = box.tolist()
        detections.append(
            {
                "box": [max(0.0, x1), max(0.0, y1), min(width - 1.0, x2), min(height - 1.0, y2)],
                "score": float(score),
                "label": phrase or caption,
            }
        )
    return detections


def _load_sam2_predictor(opt):
    config_name, checkpoint_path = _autodiscover_sam2_assets(opt)
    device = _default_device()
    cache_key = (config_name, checkpoint_path, device)
    if cache_key in _SAM2_CACHE:
        return _SAM2_CACHE[cache_key]
    if not config_name or not checkpoint_path or not os.path.exists(checkpoint_path):
        raise FileNotFoundError("SAM2 config/checkpoint not found")

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(build_sam2(config_name, ckpt_path=checkpoint_path, device=device, mode="eval"))
    _SAM2_CACHE[cache_key] = predictor
    return predictor


def _sam2_predict_mask(image_rgb: np.ndarray, boxes_xyxy: Sequence[Sequence[float]], opt) -> np.ndarray:
    if not boxes_xyxy:
        return np.zeros(image_rgb.shape[:2], dtype=bool)
    predictor = _load_sam2_predictor(opt)
    predictor.set_image(_ensure_uint8_rgb(image_rgb))
    height, width = image_rgb.shape[:2]
    clip_to_box = bool(getattr(opt, "road_prior_sam2_clip_to_box", False))
    masks = []
    for box in boxes_xyxy:
        box_arr = np.asarray(box, dtype=np.float32)[None, :]
        mask_pred, _, _ = predictor.predict(point_coords=None, point_labels=None, box=box_arr, multimask_output=False)
        mask = mask_pred[0].astype(bool)
        if clip_to_box:
            x1, y1, x2, y2 = [float(v) for v in box]
            ix1 = max(0, min(width, int(math.floor(x1))))
            iy1 = max(0, min(height, int(math.floor(y1))))
            ix2 = max(0, min(width, int(math.ceil(x2))))
            iy2 = max(0, min(height, int(math.ceil(y2))))
            clipped = np.zeros((height, width), dtype=bool)
            clipped[iy1:iy2, ix1:ix2] = True
            mask &= clipped
        masks.append(mask)
    if not masks:
        return np.zeros(image_rgb.shape[:2], dtype=bool)
    merged = np.logical_or.reduce([mask.astype(bool) for mask in masks])
    predictor.reset_predictor()
    return merged


def _run_multimodal_road_segmentation(
    image_rgb: np.ndarray,
    heuristic_road_mask: np.ndarray,
    opt,
    view_name: str,
    debug_dir: str,
) -> Dict[str, object]:
    os.makedirs(debug_dir, exist_ok=True)
    use_qwen_guidance = _use_qwen_guidance_for_road_prior(opt)
    use_qwen_boxes_only = use_qwen_guidance and bool(getattr(opt, "road_prior_use_qwen_boxes_only", False))
    if use_qwen_boxes_only:
        pipeline_mode = "qwen_boxes_sam2"
    elif use_qwen_guidance:
        pipeline_mode = "qwen_prompt_gdino_sam2"
    else:
        pipeline_mode = "manual_prompt_gdino_sam2"
    result: Dict[str, object] = {
        "view_name": view_name,
        "pipeline_mode": pipeline_mode,
        "used_qwen": False,
        "used_grounding_dino": False,
        "used_sam2": False,
        "qwen": {},
        "qwen_boxes": {},
        "grounding_dino": {},
        "errors": [],
    }
    road_detections: List[dict] = []
    lane_detections: List[dict] = []
    if use_qwen_boxes_only:
        qwen_box_info = _run_qwen_box_grounding(image_rgb, opt)
        result["qwen_boxes"] = qwen_box_info
        result["used_qwen"] = bool(qwen_box_info.get("used_qwen", False))
        if qwen_box_info.get("error"):
            result["errors"].append(f"qwen_boxes: {qwen_box_info['error']}")
        road_detections = qwen_box_info.get("road_detections", [])
        qwen_overlay = _draw_boxes(image_rgb, road_detections)
        _save_rgb_array(os.path.join(debug_dir, f"{view_name}_qwen_boxes.png"), qwen_overlay)
    else:
        qwen_info = {}
        if use_qwen_guidance:
            qwen_info = _run_qwen_grounding_hints(image_rgb, opt)
            result["qwen"] = qwen_info
            result["used_qwen"] = bool(qwen_info.get("used_qwen", False))
            if qwen_info.get("error"):
                result["errors"].append(f"qwen: {qwen_info['error']}")
        road_prompt = str(
            getattr(opt, "road_prior_manual_road_prompt", "")
            or qwen_info.get("road_prompt")
            or "road . street . asphalt road ."
        ).strip()
        lane_prompt = str(
            getattr(opt, "road_prior_manual_lane_prompt", "")
            or qwen_info.get("lane_prompt")
            or "lane marking . lane line . road marking . crosswalk . road arrow ."
        ).strip()

        try:
            raw_road_detections = _gdino_predict(image_rgb, road_prompt, opt)
            raw_lane_detections = _gdino_predict(image_rgb, lane_prompt, opt)
            road_detections = _filter_grounding_dino_detections(raw_road_detections, image_rgb.shape, opt, "road")
            for det in road_detections:
                det["color"] = (255, 64, 64)
            lane_detections = _filter_grounding_dino_detections(raw_lane_detections, image_rgb.shape, opt, "lane")
            for det in lane_detections:
                det["color"] = (255, 210, 0)
            result["used_grounding_dino"] = True
            result["grounding_dino"] = {
                "road_prompt": road_prompt,
                "lane_prompt": lane_prompt,
                "road_detections_raw": raw_road_detections,
                "lane_detections_raw": raw_lane_detections,
                "road_detections": road_detections,
                "lane_detections": lane_detections,
            }
        except Exception as exc:
            result["errors"].append(f"grounding_dino: {exc}")

        gdino_overlay = _draw_boxes(image_rgb, road_detections + lane_detections)
        _save_rgb_array(os.path.join(debug_dir, f"{view_name}_gdino_boxes.png"), gdino_overlay)

    sam_road_mask = np.zeros(image_rgb.shape[:2], dtype=bool)
    sam_lane_mask = np.zeros(image_rgb.shape[:2], dtype=bool)
    try:
        sam_road_mask = _sam2_predict_mask(image_rgb, [det["box"] for det in road_detections], opt)
        sam_lane_mask = _sam2_predict_mask(image_rgb, [det["box"] for det in lane_detections], opt)
        result["used_sam2"] = True
    except Exception as exc:
        result["errors"].append(f"sam2: {exc}")

    force_sam_masks_only = bool(getattr(opt, "road_prior_force_sam_masks_only", False))

    if force_sam_masks_only:
        if sam_road_mask.any():
            road_mask = sam_road_mask & _make_bool_mask(
                heuristic_road_mask,
                dilation_px=int(getattr(opt, "road_prior_mask_dilation", 6)) + 2,
            )
            if not road_mask.any():
                road_mask = sam_road_mask.copy()
            road_mask = _make_bool_mask(road_mask, dilation_px=0)
        else:
            road_mask = np.zeros_like(sam_road_mask, dtype=bool)
    elif sam_road_mask.any():
        road_mask = sam_road_mask & _make_bool_mask(heuristic_road_mask, dilation_px=int(getattr(opt, "road_prior_mask_dilation", 6)) + 4)
        if road_mask.mean() < 0.01:
            road_mask = sam_road_mask
        road_mask = _make_bool_mask(road_mask, dilation_px=2)
    else:
        road_mask = heuristic_road_mask.copy()

    if force_sam_masks_only:
        lane_mask = sam_lane_mask.copy()
        if road_mask.any():
            lane_mask = lane_mask & _make_bool_mask(road_mask, dilation_px=2)
        if use_qwen_boxes_only and not lane_mask.any() and road_mask.any():
            lane_mask = estimate_lane_mask(image_rgb, road_mask, dilation_px=2)
        lane_mask = _make_bool_mask(lane_mask, dilation_px=0) if lane_mask.any() else np.zeros_like(sam_lane_mask, dtype=bool)
    elif sam_lane_mask.any():
        lane_mask = sam_lane_mask & _make_bool_mask(road_mask, dilation_px=4)
        lane_mask = _make_bool_mask(lane_mask, dilation_px=1)
    else:
        lane_mask = estimate_lane_mask(image_rgb, road_mask, dilation_px=2)

    result["road_mask"] = road_mask
    result["lane_mask"] = lane_mask
    _save_mask(os.path.join(debug_dir, f"{view_name}_sam_road_mask.png"), sam_road_mask)
    _save_mask(os.path.join(debug_dir, f"{view_name}_sam_lane_mask.png"), sam_lane_mask)
    _save_mask(os.path.join(debug_dir, f"{view_name}_final_road_mask.png"), road_mask)
    _save_mask(os.path.join(debug_dir, f"{view_name}_final_lane_mask.png"), lane_mask)
    _save_rgb_array(os.path.join(debug_dir, f"{view_name}_sam_road_overlay.png"), _overlay_mask(image_rgb, sam_road_mask, (255, 64, 64), 0.40))
    _save_rgb_array(os.path.join(debug_dir, f"{view_name}_sam_lane_overlay.png"), _overlay_mask(image_rgb, sam_lane_mask, (255, 210, 0), 0.40))
    _save_rgb_array(os.path.join(debug_dir, f"{view_name}_final_road_overlay.png"), _overlay_mask(image_rgb, road_mask, (255, 64, 64), 0.40))
    _save_rgb_array(os.path.join(debug_dir, f"{view_name}_final_lane_overlay.png"), _overlay_mask(image_rgb, lane_mask, (255, 210, 0), 0.40))
    with open(os.path.join(debug_dir, f"{view_name}_multimodal_debug.json"), "w") as handle:
        serializable = dict(result)
        serializable.pop("road_mask", None)
        serializable.pop("lane_mask", None)
        json.dump(_to_jsonable(serializable), handle, indent=2)
    return result


def load_road_prior(prior_dir_or_npz: str) -> RoadPrior:
    prior_path = Path(prior_dir_or_npz)
    if prior_path.is_file():
        npz_path = prior_path
        prior_dir = str(prior_path.parent)
    else:
        prior_dir = str(prior_path)
        npz_path = prior_path / "road_prior.npz"
    metadata_path = os.path.join(prior_dir, "road_prior.json")

    arrays = np.load(npz_path, allow_pickle=False)
    with open(metadata_path, "r") as handle:
        meta = json.load(handle)

    road_xyz = arrays["road_xyz"]
    road_point_ids = arrays["road_point_ids"] if "road_point_ids" in arrays.files else np.arange(road_xyz.shape[0], dtype=np.int64)
    lane_point_ids = arrays["lane_point_ids"] if "lane_point_ids" in arrays.files else road_point_ids.copy()
    lane_xyz = arrays["lane_xyz"] if "lane_xyz" in arrays.files else road_xyz.copy()
    lane_support_counts = arrays["lane_support_counts"] if "lane_support_counts" in arrays.files else np.ones((lane_point_ids.shape[0],), dtype=np.int32)

    return RoadPrior(
        prior_dir=prior_dir,
        metadata_path=metadata_path,
        npz_path=str(npz_path),
        checkpoint_path=meta["checkpoint_path"],
        road_point_ids=road_point_ids,
        road_xyz=road_xyz,
        road_scales=arrays["road_scales"],
        road_colors=arrays["road_colors"],
        lane_point_ids=lane_point_ids,
        lane_xyz=lane_xyz,
        lane_support_counts=lane_support_counts,
        scene_center=arrays["scene_center"],
        road_center=arrays["road_center"],
        anchors=arrays["anchors"],
        anchor_scores=arrays["anchor_scores"],
        stats=meta["stats"],
        topdown_views=meta["topdown_views"],
    )


def _save_road_prior(prior: RoadPrior) -> None:
    os.makedirs(prior.prior_dir, exist_ok=True)
    np.savez_compressed(
        prior.npz_path,
        road_point_ids=prior.road_point_ids.astype(np.int64),
        road_xyz=prior.road_xyz.astype(np.float32),
        road_scales=prior.road_scales.astype(np.float32),
        road_colors=prior.road_colors.astype(np.float32),
        lane_point_ids=prior.lane_point_ids.astype(np.int64),
        lane_xyz=prior.lane_xyz.astype(np.float32),
        lane_support_counts=prior.lane_support_counts.astype(np.int32),
        scene_center=prior.scene_center.astype(np.float32),
        road_center=prior.road_center.astype(np.float32),
        anchors=prior.anchors.astype(np.float32),
        anchor_scores=prior.anchor_scores.astype(np.float32),
    )
    with open(prior.metadata_path, "w") as handle:
        json.dump(
            _to_jsonable({
                "checkpoint_path": prior.checkpoint_path,
                "stats": prior.stats,
                "topdown_views": prior.topdown_views,
            }),
            handle,
            indent=2,
        )


@torch.no_grad()
def ensure_road_prior(dataset, checkpoint_path: str, pipe, opt) -> Optional[RoadPrior]:
    if not (getattr(opt, "road_preserve_enabled", False) or getattr(opt, "road_local_refine_enabled", False)):
        return None

    configured_path = getattr(opt, "road_prior_path", "")
    if configured_path:
        prior_dir = configured_path
    else:
        prior_dir = os.path.join(dataset.model_path, "road_preserve", Path(checkpoint_path).stem)

    road_npz = os.path.join(prior_dir, "road_prior.npz")
    road_json = os.path.join(prior_dir, "road_prior.json")
    if os.path.exists(road_npz) and os.path.exists(road_json) and not getattr(opt, "road_prior_extract_enabled", False):
        print(f"[RoadPreserve] Reusing road prior from {prior_dir}")
        return load_road_prior(prior_dir)

    print(f"[RoadPreserve] Extracting road prior from checkpoint {checkpoint_path}")
    gaussians = GaussianModel(
        dataset.sh_degree,
        dataset.appearance_enabled,
        dataset.appearance_n_fourier_freqs,
        dataset.appearance_embedding_dim,
    )
    model_params, first_iter = torch.load(checkpoint_path, weights_only=False)
    gaussians.load_from_checkpoints(model_params)
    base_dir = os.path.dirname(checkpoint_path)
    scene = Scene(dataset, gaussians, load_iteration=first_iter, shuffle=False, ply_path=base_dir)

    road_point_ids, road_xyz, road_scales, road_colors, stats = _select_road_points(gaussians, opt)
    scene_xyz = gaussians.get_xyz.detach().cpu().numpy()
    if road_xyz.size == 0:
        fallback_step = max(1, int(math.ceil(scene_xyz.shape[0] / max(4096, min(scene_xyz.shape[0], 20000)))))
        road_point_ids = np.arange(scene_xyz.shape[0], dtype=np.int64)[::fallback_step]
        road_xyz = scene_xyz[::fallback_step]
        road_scales = gaussians.get_scaling_with_3D_filter.detach().mean(dim=1).cpu().numpy()[::fallback_step]
        road_colors = _gaussian_rgb(gaussians).detach().cpu().numpy()[::fallback_step]
        stats["num_selected_points"] = int(road_xyz.shape[0])
    original_road_point_ids = road_point_ids.copy()
    original_road_xyz = road_xyz.copy()
    original_road_scales = road_scales.copy()
    original_road_colors = road_colors.copy()
    anchors, anchor_scores = _select_anchor_cells(road_xyz, int(getattr(opt, "road_local_num_anchors", 4)))

    scene_center = scene_xyz.mean(axis=0).astype(np.float32)
    road_center = road_xyz.mean(axis=0).astype(np.float32) if road_xyz.size else scene_center.copy()

    prior = RoadPrior(
        prior_dir=prior_dir,
        metadata_path=road_json,
        npz_path=road_npz,
        checkpoint_path=checkpoint_path,
        road_point_ids=road_point_ids.astype(np.int64),
        road_xyz=road_xyz.astype(np.float32),
        road_scales=road_scales.astype(np.float32),
        road_colors=road_colors.astype(np.float32),
        lane_point_ids=np.zeros((0,), dtype=np.int64),
        lane_xyz=np.zeros((0, 3), dtype=np.float32),
        lane_support_counts=np.zeros((0,), dtype=np.int32),
        scene_center=scene_center,
        road_center=road_center,
        anchors=anchors.astype(np.float32),
        anchor_scores=anchor_scores.astype(np.float32),
        stats=stats,
        topdown_views=[],
    )

    os.makedirs(prior_dir, exist_ok=True)
    overview_dir = os.path.join(prior_dir, "overview")
    os.makedirs(overview_dir, exist_ok=True)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    topdown_views_meta = []
    multimodal_support = np.zeros((prior.road_xyz.shape[0],), dtype=np.int32)

    from utils.camera_utils import cameraList_from_camInfos

    for view_idx, cam_info in enumerate(_topdown_camera_infos(road_xyz, opt)):
        cam = cameraList_from_camInfos([cam_info], 1, dataset, is_testing=True)[0]
        render_pkg = render(cam, gaussians, pipe, background, kernel_size=dataset.kernel_size, testing=True)
        view_name = f"topdown_{view_idx:02d}"
        rgb_path = os.path.join(overview_dir, f"{view_name}_rgb.png")
        depth_path = os.path.join(overview_dir, f"{view_name}_depth.png")

        _save_tensor_rgb(rgb_path, render_pkg["render"])
        image_rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
        depth_vis = render_pkg["render_depth"].detach().cpu().numpy()[0]
        valid_depth = depth_vis[depth_vis > 0]
        if valid_depth.size > 0:
            lo = np.quantile(valid_depth, 0.02)
            hi = np.quantile(valid_depth, 0.98)
            depth_norm = np.clip((depth_vis - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        else:
            depth_norm = np.zeros_like(depth_vis)
        _save_rgb_array(depth_path, plt_depth(depth_norm))

        heuristic_road_mask = project_road_mask(prior, cam, dilation_px=int(getattr(opt, "road_prior_mask_dilation", 6)))
        lane_mask = estimate_lane_mask(image_rgb, heuristic_road_mask, dilation_px=2)
        road_mask = heuristic_road_mask
        multimodal_debug = None
        if _use_multimodal_road_prior(opt):
            multimodal_debug = _run_multimodal_road_segmentation(image_rgb, heuristic_road_mask, opt, view_name, overview_dir)
            road_mask = multimodal_debug["road_mask"]
            lane_mask = multimodal_debug["lane_mask"]
            support_mask = lane_mask if getattr(opt, "road_preserve_lane_only", True) else road_mask
            multimodal_support += _points_inside_mask(prior.road_xyz, cam, support_mask).astype(np.int32)
        _save_mask(os.path.join(overview_dir, f"{view_name}_road_mask.png"), road_mask)
        _save_mask(os.path.join(overview_dir, f"{view_name}_lane_mask.png"), lane_mask)
        _save_rgb_array(os.path.join(overview_dir, f"{view_name}_road_overlay.png"), _overlay_mask(image_rgb, road_mask, (255, 64, 64), 0.35))
        _save_rgb_array(os.path.join(overview_dir, f"{view_name}_lane_overlay.png"), _overlay_mask(image_rgb, lane_mask, (255, 210, 0), 0.35))

        topdown_views_meta.append(
            {
                "image_name": cam_info.image_name,
                "rgb_path": os.path.relpath(rgb_path, prior_dir),
                "depth_path": os.path.relpath(depth_path, prior_dir),
                "road_mask_path": os.path.relpath(os.path.join(overview_dir, f"{view_name}_road_mask.png"), prior_dir),
                "lane_mask_path": os.path.relpath(os.path.join(overview_dir, f"{view_name}_lane_mask.png"), prior_dir),
                "road_overlay_path": os.path.relpath(os.path.join(overview_dir, f"{view_name}_road_overlay.png"), prior_dir),
                "lane_overlay_path": os.path.relpath(os.path.join(overview_dir, f"{view_name}_lane_overlay.png"), prior_dir),
                "eye": cam.camera_center.detach().cpu().numpy().tolist(),
                "target": road_center.tolist(),
                "width": int(cam.image_width),
                "height": int(cam.image_height),
                "fovx_deg": float(np.rad2deg(cam.FoVx)),
                "multimodal_debug": multimodal_debug,
            }
        )

    if _use_multimodal_road_prior(opt):
        support_threshold = max(1, int(getattr(opt, "road_prior_multiview_min_support", 2)))
        support_threshold = min(support_threshold, max(1, len(topdown_views_meta)))
        supported_points = multimodal_support >= support_threshold
        supported_count = int(supported_points.sum())
        min_supported_points = max(256, min(2048, max(1, original_road_xyz.shape[0] // 50)))
        prior.lane_point_ids = original_road_point_ids[supported_points].astype(np.int64)
        prior.lane_xyz = original_road_xyz[supported_points].astype(np.float32)
        prior.lane_support_counts = multimodal_support[supported_points].astype(np.int32)
        stats["multimodal_supported_points"] = supported_count
        stats["multimodal_support_min_points"] = int(min_supported_points)
        stats["multimodal_support_threshold_views"] = int(support_threshold)
        stats["multimodal_support_max_views"] = int(multimodal_support.max()) if multimodal_support.size > 0 else 0
        stats["multimodal_support_mode"] = "lane" if getattr(opt, "road_preserve_lane_only", True) else "road"
        stats["lane_prior_points"] = int(prior.lane_xyz.shape[0])
        if supported_count >= min_supported_points:
            prior.road_point_ids = original_road_point_ids[supported_points].astype(np.int64)
            prior.road_xyz = original_road_xyz[supported_points].astype(np.float32)
            prior.road_scales = original_road_scales[supported_points].astype(np.float32)
            prior.road_colors = original_road_colors[supported_points].astype(np.float32)
            prior.road_center = prior.road_xyz.mean(axis=0).astype(np.float32)
            prior.anchors, prior.anchor_scores = _select_anchor_cells(
                prior.road_xyz, int(getattr(opt, "road_local_num_anchors", 4))
            )
            stats["num_selected_points"] = int(prior.road_xyz.shape[0])
            stats["multimodal_filter_applied"] = True
        else:
            stats["multimodal_filter_applied"] = False
            stats["multimodal_filter_reason"] = (
                f"supported_points={supported_count} below threshold={min_supported_points} at support_threshold={support_threshold}"
            )

    prior.topdown_views = topdown_views_meta
    prior.stats = stats
    _save_road_prior(prior)
    _draw_plan_view(
        road_xyz=prior.road_xyz,
        anchors=prior.anchors,
        selected_cameras=[],
        out_path=os.path.join(prior_dir, "road_points_plan.png"),
    )

    del scene
    del gaussians
    torch.cuda.empty_cache()
    gc.collect()
    print(
        f"[RoadPreserve] Saved road prior: points={prior.road_xyz.shape[0]} "
        f"anchors={prior.anchors.shape[0]} dir={prior_dir}"
    )
    return prior


def _estimate_surface_z_band(z_vals: np.ndarray, prefer_low: bool = True, max_band: float = 0.9) -> Tuple[float, float]:
    z = np.asarray(z_vals, dtype=np.float32).reshape(-1)
    if z.size == 0:
        return 0.0, 0.25
    if z.size < 8:
        return float(np.median(z)), float(np.clip(np.std(z) + 0.10, 0.10, max_band))

    q05, q25, q75, q95 = np.quantile(z, [0.05, 0.25, 0.75, 0.95]).astype(np.float32)
    iqr = max(float(q75 - q25), 1e-3)
    z_min = float(q05)
    z_max = float(q95)
    if z_max <= z_min + 1e-4:
        return float(np.median(z)), float(np.clip(0.5 * iqr + 0.12, 0.10, max_band))

    bin_width = float(np.clip(max(0.10, 0.45 * iqr), 0.10, 0.50))
    num_bins = max(4, min(24, int(math.ceil((z_max - z_min) / bin_width)) + 1))
    hist, edges = np.histogram(z, bins=num_bins, range=(z_min, z_max))
    centers = 0.5 * (edges[:-1] + edges[1:])
    scores = hist.astype(np.float32)
    if prefer_low and centers.size > 0:
        norm = (centers - z_min) / max(z_max - z_min, 1e-3)
        scores *= (1.15 - 0.35 * norm)
    best = int(np.argmax(scores))
    in_bin = (z >= edges[best]) & (z <= edges[best + 1] if best == len(edges) - 2 else z < edges[best + 1])
    if int(in_bin.sum()) >= max(6, z.size // 24):
        surface_z = float(np.median(z[in_bin]))
    else:
        surface_z = float(np.quantile(z, 0.25 if prefer_low else 0.5))
    mad = float(np.median(np.abs(z - surface_z)))
    z_band = float(np.clip(max(2.0 * mad, 0.55 * bin_width), 0.10, max_band))
    return surface_z, z_band


def _refine_planar_surface_points(points_xyz: np.ndarray, max_residual: float = 0.35) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=np.float32)
    if pts.shape[0] < 8:
        return pts

    xy = pts[:, :2]
    z = pts[:, 2]
    design = np.concatenate([xy, np.ones((xy.shape[0], 1), dtype=np.float32)], axis=1)
    try:
        coeff, _, _, _ = np.linalg.lstsq(design, z, rcond=None)
    except np.linalg.LinAlgError:
        return pts

    z_fit = design @ coeff
    residual = np.abs(z - z_fit)
    residual_mad = float(np.median(residual))
    residual_band = float(np.clip(max(2.5 * residual_mad, 0.05), 0.05, max_residual))
    keep = residual <= residual_band
    if int(keep.sum()) >= max(8, pts.shape[0] // 3):
        return pts[keep]
    return pts


def _filter_flat_road_surface_points(source_xyz: np.ndarray, anchor: Optional[np.ndarray] = None, k: int = 192) -> np.ndarray:
    if source_xyz.shape[0] < 8:
        return source_xyz.astype(np.float32)

    pts = source_xyz.astype(np.float32)
    sample = pts
    if anchor is not None:
        deltas = pts[:, :2] - anchor[:2].astype(np.float32)
        dists = np.linalg.norm(deltas, axis=1)
        order = np.argsort(dists)
        sample = pts[order[: min(k, pts.shape[0])]]

    surface_z, z_band = _estimate_surface_z_band(
        sample[:, 2],
        prefer_low=True,
        max_band=(0.55 if anchor is not None else 0.95),
    )
    keep = np.abs(sample[:, 2] - surface_z) <= z_band
    surface_xyz = sample[keep]
    if surface_xyz.shape[0] < max(12, sample.shape[0] // 5):
        return sample

    surface_xyz = _refine_planar_surface_points(
        surface_xyz,
        max_residual=(0.22 if anchor is not None else 0.35),
    )
    if surface_xyz.shape[0] >= max(12, sample.shape[0] // 6):
        return surface_xyz.astype(np.float32)
    return sample

def _extract_road_follow_waypoints(prior: RoadPrior, opt) -> np.ndarray:
    source_xyz = prior.lane_xyz if prior.lane_xyz.shape[0] >= 256 else prior.road_xyz
    if source_xyz.shape[0] < 2:
        return np.zeros((0, 3), dtype=np.float32)

    surface_xyz = _filter_flat_road_surface_points(source_xyz)
    num_waypoints = max(1, int(getattr(opt, 'road_follow_num_waypoints', 12)))
    anchors, anchor_scores = _select_anchor_cells(surface_xyz, num_waypoints)
    if anchors.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)

    order = np.argsort(-anchor_scores) if anchor_scores.size > 0 else np.arange(anchors.shape[0])
    anchors = anchors[order]
    return anchors.astype(np.float32)


def _estimate_local_road_tangent(source_xyz: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    local_surface_xyz = _filter_flat_road_surface_points(source_xyz, anchor)
    if local_surface_xyz.shape[0] < 2:
        return np.array([1.0, 0.0], dtype=np.float32)

    xy = local_surface_xyz[:, :2].astype(np.float32)
    centered = xy - xy.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(centered.shape[0] - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    tangent = eigvecs[:, int(np.argmax(eigvals))].astype(np.float32)
    tangent /= max(np.linalg.norm(tangent), 1e-6)
    if tangent[0] < 0:
        tangent = -tangent
    return tangent


def _initialize_focus_center_xy(surface_xyz: np.ndarray, num_centers: int) -> np.ndarray:
    pts = np.asarray(surface_xyz, dtype=np.float32)
    if pts.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)

    candidate_count = max(int(num_centers) * 6, int(num_centers))
    anchors, anchor_scores = _select_anchor_cells(pts, candidate_count)
    if anchors.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)

    anchor_xy = anchors[:, :2].astype(np.float32)
    xy_extent = float(np.linalg.norm(np.ptp(pts[:, :2].astype(np.float32), axis=0)))
    separation_scale = max(xy_extent, 1.0)
    score_scale = max(float(anchor_scores.max()), 1.0)

    remaining = list(np.argsort(-anchor_scores).astype(np.int64))
    selected: List[int] = []
    while remaining and len(selected) < max(1, int(num_centers)):
        if not selected:
            selected.append(int(remaining.pop(0)))
            continue

        best_rank = None
        best_score = -1.0
        for rank, candidate_idx in enumerate(remaining):
            cand_xy = anchor_xy[int(candidate_idx)]
            min_dist = min(
                float(np.linalg.norm(cand_xy - anchor_xy[int(chosen_idx)]))
                for chosen_idx in selected
            )
            score = (min_dist / separation_scale) + 0.30 * (float(anchor_scores[int(candidate_idx)]) / score_scale)
            if score > best_score:
                best_score = score
                best_rank = rank

        if best_rank is None:
            break
        selected.append(int(remaining.pop(int(best_rank))))

    if not selected:
        return np.zeros((0, 2), dtype=np.float32)
    return anchor_xy[np.asarray(selected, dtype=np.int64)].astype(np.float32)


def _extract_mask_cluster_focus_centers(surface_xyz: np.ndarray, opt) -> List[Dict[str, object]]:
    pts = np.asarray(surface_xyz, dtype=np.float32)
    if pts.shape[0] < 32:
        return []

    requested_centers = int(np.clip(int(getattr(opt, "road_follow_num_focus_centers", 4)), 3, 4))
    centers_xy = _initialize_focus_center_xy(pts, requested_centers)
    if centers_xy.shape[0] == 0:
        return []

    xy = pts[:, :2].astype(np.float32)
    for _ in range(6):
        dists = np.linalg.norm(xy[:, None, :] - centers_xy[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        updated_centers: List[np.ndarray] = []
        for center_idx in range(centers_xy.shape[0]):
            cluster_xy = xy[labels == center_idx]
            if cluster_xy.shape[0] == 0:
                updated_centers.append(centers_xy[center_idx])
            else:
                updated_centers.append(np.median(cluster_xy, axis=0).astype(np.float32))
        centers_xy = np.asarray(updated_centers, dtype=np.float32)

    dists = np.linalg.norm(xy[:, None, :] - centers_xy[None, :, :], axis=2)
    labels = np.argmin(dists, axis=1)
    xy_extent = float(np.linalg.norm(np.ptp(xy, axis=0)))
    min_cluster_points = max(192, pts.shape[0] // 28)
    min_center_separation = max(8.0, 0.10 * xy_extent)

    clusters: List[Dict[str, object]] = []
    for center_idx in range(centers_xy.shape[0]):
        cluster_xyz = pts[labels == center_idx]
        if cluster_xyz.shape[0] < min_cluster_points:
            continue

        focus_xy = np.median(cluster_xyz[:, :2], axis=0).astype(np.float32)
        focus_center = _snap_xyz_to_local_surface(cluster_xyz, focus_xy)
        tangent = _estimate_local_road_tangent(cluster_xyz, focus_center)
        radial = np.linalg.norm(cluster_xyz[:, :2].astype(np.float32) - focus_xy[None, :], axis=1)
        xy_diag = float(np.linalg.norm(np.ptp(cluster_xyz[:, :2].astype(np.float32), axis=0)))
        clusters.append(
            {
                "focus_center": focus_center.astype(np.float32),
                "cluster_xyz": cluster_xyz.astype(np.float32),
                "tangent": tangent.astype(np.float32),
                "point_count": int(cluster_xyz.shape[0]),
                "xy_diag": float(xy_diag),
                "xy_radius_q75": float(np.quantile(radial, 0.75)) if radial.size > 0 else 0.0,
                "z_q50": float(np.median(cluster_xyz[:, 2])) if cluster_xyz.shape[0] > 0 else float(focus_center[2]),
            }
        )

    if not clusters:
        return []

    clusters.sort(key=lambda item: int(item["point_count"]), reverse=True)
    diverse_clusters: List[Dict[str, object]] = []
    for cluster in clusters:
        focus_xy = np.asarray(cluster["focus_center"], dtype=np.float32)[:2]
        if diverse_clusters:
            min_dist = min(
                float(np.linalg.norm(focus_xy - np.asarray(prev["focus_center"], dtype=np.float32)[:2]))
                for prev in diverse_clusters
            )
            if min_dist < min_center_separation and len(diverse_clusters) >= 2:
                continue
        diverse_clusters.append(cluster)
        if len(diverse_clusters) >= requested_centers:
            break

    if len(diverse_clusters) >= 3:
        return diverse_clusters
    return clusters[: min(len(clusters), requested_centers)]


def _cluster_orbit_height_levels(focus_center: np.ndarray, surface_xyz: np.ndarray, opt) -> List[float]:
    z_vals = np.asarray(surface_xyz, dtype=np.float32)[:, 2].reshape(-1)
    if z_vals.size == 0:
        return [20.0]

    z_low = float(np.quantile(z_vals, 0.10))
    z_high = float(np.quantile(z_vals, 0.90))
    rel_height = 0.5 if z_high <= z_low + 1.0e-3 else np.clip((float(focus_center[2]) - z_low) / (z_high - z_low), 0.0, 1.0)

    height_floor = max(15.0, float(getattr(opt, "road_follow_cluster_height_floor", 15.0)))
    low_height = max(height_floor, float(getattr(opt, "road_follow_cluster_height_low", 20.0)))
    high_min = max(low_height + 4.0, float(getattr(opt, "road_follow_cluster_height_high_min", 26.0)))
    high_max = max(high_min, float(getattr(opt, "road_follow_cluster_height_high_max", 28.0)))
    high_height = high_min + (high_max - high_min) * float(rel_height)
    high_height = max(low_height + 4.0, high_height)

    height_levels = [float(high_height)]
    if low_height < high_height - 1.0:
        height_levels.append(float(low_height))
    return height_levels


def _cluster_orbit_camera_abs_z_levels(
    cluster_xyz: np.ndarray,
    global_surface_xyz: np.ndarray,
    opt,
) -> Tuple[List[float], float]:
    cluster_pts = np.asarray(cluster_xyz, dtype=np.float32)
    global_pts = np.asarray(global_surface_xyz, dtype=np.float32)
    if cluster_pts.shape[0] == 0:
        base_z = 0.0
    else:
        base_z = float(np.quantile(cluster_pts[:, 2], 0.95))

    if global_pts.shape[0] == 0:
        rel_height = 0.5
    else:
        global_z_low = float(np.quantile(global_pts[:, 2], 0.10))
        global_z_high = float(np.quantile(global_pts[:, 2], 0.90))
        if global_z_high <= global_z_low + 1.0e-3:
            rel_height = 0.5
        else:
            rel_height = float(np.clip((base_z - global_z_low) / (global_z_high - global_z_low), 0.0, 1.0))

    height_floor = max(15.0, float(getattr(opt, "road_follow_cluster_height_floor", 15.0)))
    low_offset = max(height_floor, float(getattr(opt, "road_follow_cluster_height_low", 20.0)))
    high_min = max(low_offset + 4.0, float(getattr(opt, "road_follow_cluster_height_high_min", 26.0)))
    high_max = max(high_min, float(getattr(opt, "road_follow_cluster_height_high_max", 28.0)))
    high_offset = high_min + (high_max - high_min) * rel_height
    high_offset = max(low_offset + 4.0, high_offset)

    abs_z_levels = [float(base_z + high_offset)]
    low_abs_z = float(base_z + low_offset)
    if low_abs_z < abs_z_levels[0] - 1.0:
        abs_z_levels.append(low_abs_z)
    return abs_z_levels, float(base_z)


def _cluster_orbit_radius(cluster_xyz: np.ndarray, focus_center: np.ndarray, opt) -> float:
    pts = np.asarray(cluster_xyz, dtype=np.float32)
    if pts.shape[0] == 0:
        return float(getattr(opt, "road_follow_cluster_radius_min", 12.0))

    focus_xy = np.asarray(focus_center, dtype=np.float32)[:2]
    radial = np.linalg.norm(pts[:, :2].astype(np.float32) - focus_xy[None, :], axis=1)
    xy_diag = float(np.linalg.norm(np.ptp(pts[:, :2].astype(np.float32), axis=0)))
    radius_scale = max(0.10, float(getattr(opt, "road_follow_cluster_radius_scale", 0.55)))
    radius_min = max(8.0, float(getattr(opt, "road_follow_cluster_radius_min", 12.0)))
    radius_max = max(radius_min, float(getattr(opt, "road_follow_cluster_radius_max", 26.0)))

    q75_radius = float(np.quantile(radial, 0.75)) if radial.size > 0 else 0.0
    base_radius = max(radius_scale * max(q75_radius, 1.0), 0.22 * max(xy_diag, 1.0))
    return float(np.clip(base_radius, radius_min, radius_max))


def _extract_drive_line_waypoints(prior: RoadPrior, opt) -> np.ndarray:
    source_xyz = prior.lane_xyz if prior.lane_xyz.shape[0] >= 256 else prior.road_xyz
    if source_xyz.shape[0] < 2:
        return np.zeros((0, 3), dtype=np.float32)

    surface_xyz = _filter_flat_road_surface_points(source_xyz)
    num_waypoints = max(1, int(getattr(opt, 'road_follow_num_waypoints', 12)))
    candidate_count = max(num_waypoints * 8, 24)
    anchors, anchor_scores = _select_anchor_cells(surface_xyz, candidate_count)
    if anchors.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)

    surface_xy = surface_xyz[:, :2].astype(np.float32)
    scene_extent = float(np.linalg.norm(np.ptp(surface_xy, axis=0)))
    density_radius = max(6.0, 0.05 * scene_extent)
    anchor_density = _estimate_anchor_density(surface_xy, anchors[:, :2].astype(np.float32), density_radius)

    dense_seed_idx = int(np.argmax(anchor_density)) if anchor_density.size > 0 else 0
    dense_center = anchors[dense_seed_idx].astype(np.float32)
    top_k = min(max(6, num_waypoints), anchors.shape[0])
    top_dense_indices = np.argsort(-anchor_density)[:top_k]
    top_dense_xy = anchors[top_dense_indices, :2].astype(np.float32)
    top_dense_dists = np.linalg.norm(top_dense_xy - dense_center[:2][None, :], axis=1)
    dense_cluster_radius = max(
        10.0,
        density_radius * 2.0,
        float(np.quantile(top_dense_dists, 0.8)) + density_radius if top_dense_dists.size > 0 else density_radius * 2.0,
    )
    dense_cluster_mask = np.linalg.norm(anchors[:, :2].astype(np.float32) - dense_center[:2][None, :], axis=1) <= dense_cluster_radius
    if int(dense_cluster_mask.sum()) < 3:
        dense_cluster_mask = np.zeros((anchors.shape[0],), dtype=bool)
        dense_cluster_mask[top_dense_indices] = True

    scored = []
    max_anchor_density = float(anchor_density.max()) if anchor_density.size > 0 else 1.0
    max_anchor_score = float(anchor_scores.max()) if anchor_scores.size > 0 else 1.0
    candidate_indices = np.nonzero(dense_cluster_mask)[0]
    if candidate_indices.size == 0:
        candidate_indices = np.arange(anchors.shape[0], dtype=np.int64)

    for anchor_idx in candidate_indices.tolist():
        anchor = anchors[anchor_idx]
        local_surface_xyz = _filter_flat_road_surface_points(source_xyz, anchor, k=384)
        if local_surface_xyz.shape[0] < 24:
            continue

        xy = local_surface_xyz[:, :2].astype(np.float32)
        centered = xy - xy.mean(axis=0, keepdims=True)
        cov = centered.T @ centered / max(centered.shape[0] - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_idx = int(np.argmax(eigvals))
        minor_idx = 1 - major_idx
        tangent = eigvecs[:, major_idx].astype(np.float32)
        tangent /= max(np.linalg.norm(tangent), 1e-6)
        normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)

        along = centered @ tangent
        across = centered @ normal
        span = float(np.quantile(along, 0.95) - np.quantile(along, 0.05))
        width = float(np.quantile(np.abs(across), 0.80)) if across.size > 0 else 0.0
        linearity = float(eigvals[major_idx] / max(float(eigvals.sum()), 1e-6))
        support = float(min(local_surface_xyz.shape[0] / 96.0, 1.5))
        line_score = span * (0.35 + 0.65 * linearity) * support / max(0.5 + width, 0.5)
        density_norm = float(anchor_density[anchor_idx] / max(max_anchor_density, 1e-6))
        cell_density_norm = float(anchor_scores[anchor_idx] / max(max_anchor_score, 1e-6))
        dist_to_dense_center = float(np.linalg.norm(anchor[:2].astype(np.float32) - dense_center[:2]))
        cluster_bias = float(np.exp(-0.5 * (dist_to_dense_center / max(dense_cluster_radius, 1e-3)) ** 2))
        score = line_score * (0.45 + 0.55 * density_norm) * (0.35 + 0.65 * cell_density_norm) * (0.30 + 0.70 * cluster_bias)
        scored.append(
            (
                score,
                density_norm,
                cell_density_norm,
                cluster_bias,
                span,
                linearity,
                anchor.astype(np.float32),
            )
        )

    if not scored:
        fallback_anchors = anchors[candidate_indices][: min(num_waypoints, len(candidate_indices))]
        return fallback_anchors.astype(np.float32)

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4], item[5]), reverse=True)
    chosen = []
    min_sep = max(2.5, min(8.0, 0.025 * scene_extent))
    for _, density_norm, _, cluster_bias, _, _, anchor in scored:
        local_min_sep = min_sep
        if density_norm >= 0.75 or cluster_bias >= 0.70:
            local_min_sep *= 0.55
        if not chosen:
            chosen.append(anchor)
        else:
            dists = [float(np.linalg.norm(anchor[:2] - prev[:2])) for prev in chosen]
            if min(dists) >= local_min_sep:
                chosen.append(anchor)
        if len(chosen) >= num_waypoints:
            break

    if len(chosen) < num_waypoints:
        for _, _, _, _, _, _, anchor in scored:
            if len(chosen) >= num_waypoints:
                break
            if not any(np.allclose(anchor, prev) for prev in chosen):
                chosen.append(anchor)

    return np.asarray(chosen, dtype=np.float32)


def _snap_xy_to_local_surface(
    local_surface_xyz: np.ndarray,
    query_xy: np.ndarray,
    anchor_xy: Optional[np.ndarray] = None,
    tangent: Optional[np.ndarray] = None,
    direction: int = 0,
) -> np.ndarray:
    if local_surface_xyz.shape[0] == 0:
        return np.asarray(query_xy, dtype=np.float32)

    xy = local_surface_xyz[:, :2].astype(np.float32)
    candidate_mask = np.ones((xy.shape[0],), dtype=bool)
    if anchor_xy is not None and tangent is not None and direction != 0:
        proj = (xy - anchor_xy[None, :].astype(np.float32)) @ tangent.astype(np.float32)
        margin = 0.75
        if direction > 0:
            candidate_mask = proj >= -margin
        else:
            candidate_mask = proj <= margin
        if int(candidate_mask.sum()) < 8:
            candidate_mask = np.ones((xy.shape[0],), dtype=bool)

    candidate_xy = xy[candidate_mask]
    dists = np.linalg.norm(candidate_xy - np.asarray(query_xy, dtype=np.float32)[None, :], axis=1)
    return candidate_xy[int(np.argmin(dists))].astype(np.float32)


def _snap_xyz_to_local_surface(
    local_surface_xyz: np.ndarray,
    query_xy: np.ndarray,
    anchor_xy: Optional[np.ndarray] = None,
    tangent: Optional[np.ndarray] = None,
    direction: int = 0,
) -> np.ndarray:
    if local_surface_xyz.shape[0] == 0:
        return np.array([float(query_xy[0]), float(query_xy[1]), 0.0], dtype=np.float32)

    pts = local_surface_xyz.astype(np.float32)
    candidate_mask = np.ones((pts.shape[0],), dtype=bool)
    if anchor_xy is not None and tangent is not None and direction != 0:
        proj = (pts[:, :2] - anchor_xy[None, :].astype(np.float32)) @ tangent.astype(np.float32)
        margin = 0.75
        if direction > 0:
            candidate_mask = proj >= -margin
        else:
            candidate_mask = proj <= margin
        if int(candidate_mask.sum()) < 8:
            candidate_mask = np.ones((pts.shape[0],), dtype=bool)

    candidate_pts = pts[candidate_mask]
    dists = np.linalg.norm(candidate_pts[:, :2] - np.asarray(query_xy, dtype=np.float32)[None, :], axis=1)
    return candidate_pts[int(np.argmin(dists))].astype(np.float32)


def _road_follow_pitch_target_z(camera_height: float, lookahead: float, tilt_deg: float, road_surface_z: float) -> float:
    pitch_drop = float(math.tan(math.radians(max(0.0, tilt_deg)))) * max(lookahead, 1e-3)
    target_z = road_surface_z + max(0.0, camera_height - pitch_drop)
    return float(max(road_surface_z, target_z))


def _wrap_angle_rad(angle_rad: np.ndarray) -> np.ndarray:
    angle = np.asarray(angle_rad, dtype=np.float32)
    return np.arctan2(np.sin(angle), np.cos(angle)).astype(np.float32)


def _compute_mask_focus_center(selected_xyz: np.ndarray) -> np.ndarray:
    pts = np.asarray(selected_xyz, dtype=np.float32)
    if pts.shape[0] == 0:
        return np.zeros((3,), dtype=np.float32)

    center_xy = np.median(pts[:, :2], axis=0).astype(np.float32)
    center_surface = _snap_xyz_to_local_surface(pts, center_xy)
    return np.array(
        [float(center_xy[0]), float(center_xy[1]), float(center_surface[2])],
        dtype=np.float32,
    )


def _select_mask_outer_ring_waypoints(
    selected_xyz: np.ndarray,
    num_waypoints: int,
) -> Tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(selected_xyz, dtype=np.float32)
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    center_xy = np.median(pts[:, :2], axis=0).astype(np.float32)
    rel_xy = pts[:, :2] - center_xy[None, :]
    radii = np.linalg.norm(rel_xy, axis=1)
    point_angles = np.arctan2(rel_xy[:, 1], rel_xy[:, 0]).astype(np.float32)

    num_waypoints = max(4, int(num_waypoints))
    angle_centers = np.linspace(-math.pi, math.pi, num=num_waypoints, endpoint=False, dtype=np.float32)
    min_spacing = max(3.0, 0.05 * float(np.quantile(radii, 0.90))) if radii.size > 0 else 3.0

    waypoints: List[np.ndarray] = []
    radial_dirs: List[np.ndarray] = []

    for angle_center in angle_centers.tolist():
        half_width = max(math.radians(10.0), math.pi / num_waypoints * 1.30)
        delta = _wrap_angle_rad(point_angles - float(angle_center))
        candidate_ids = np.nonzero(np.abs(delta) <= half_width)[0]
        if candidate_ids.size < 12:
            expanded_width = max(math.radians(18.0), math.pi / num_waypoints * 1.80)
            candidate_ids = np.nonzero(np.abs(delta) <= expanded_width)[0]
        if candidate_ids.size == 0:
            candidate_ids = np.arange(pts.shape[0], dtype=np.int64)

        ray_dir = np.array([math.cos(float(angle_center)), math.sin(float(angle_center))], dtype=np.float32)
        ray_normal = np.array([-ray_dir[1], ray_dir[0]], dtype=np.float32)
        proj = rel_xy[candidate_ids] @ ray_dir
        ortho = np.abs(rel_xy[candidate_ids] @ ray_normal)

        if candidate_ids.size >= 8:
            outer_cutoff = float(np.quantile(proj, 0.88))
            outer_ids = candidate_ids[proj >= outer_cutoff]
            if outer_ids.size >= 4:
                candidate_ids = outer_ids
                proj = rel_xy[candidate_ids] @ ray_dir
                ortho = np.abs(rel_xy[candidate_ids] @ ray_normal)

        scores = proj - 0.35 * ortho
        order = np.argsort(scores)[::-1]
        chosen_idx = int(candidate_ids[int(order[0])])
        for rank in order.tolist():
            cand_idx = int(candidate_ids[int(rank)])
            cand_xy = pts[cand_idx, :2]
            if all(np.linalg.norm(cand_xy - prev[:2]) >= min_spacing for prev in waypoints):
                chosen_idx = cand_idx
                break

        waypoint = pts[chosen_idx].astype(np.float32)
        radial = waypoint[:2] - center_xy
        radial_norm = float(np.linalg.norm(radial))
        radial_dir = ray_dir if radial_norm < 1e-6 else (radial / radial_norm).astype(np.float32)
        waypoints.append(waypoint)
        radial_dirs.append(radial_dir)

    if not waypoints:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)
    return np.asarray(waypoints, dtype=np.float32), np.asarray(radial_dirs, dtype=np.float32)


def _build_road_follow_metadata(
    idx: int,
    view_idx: int,
    direction_name: str,
    waypoint: np.ndarray,
    tangent: np.ndarray,
    road_surface_z: float,
    local_surface_xyz: np.ndarray,
    eye: np.ndarray,
    target: np.ndarray,
    desired_eye_xy: np.ndarray,
    desired_target_xy: np.ndarray,
    camera_height: float,
    tilt_deg: float,
    lookahead: float,
    lateral_offset: float,
    path_s: float,
    coverage: float,
    centerness: float,
    mode: str,
) -> dict:
    return {
        'anchor_index': idx,
        'view_index': view_idx,
        'direction': direction_name,
        'waypoint': waypoint.tolist(),
        'road_surface_z': float(road_surface_z),
        'local_surface_points': int(local_surface_xyz.shape[0]),
        'eye': eye.tolist(),
        'target': target.tolist(),
        'desired_eye_xy': desired_eye_xy.tolist(),
        'desired_target_xy': desired_target_xy.tolist(),
        'camera_height': float(camera_height),
        'tilt_deg': float(tilt_deg),
        'lookahead_m': float(lookahead),
        'lateral_offset_m': float(lateral_offset),
        'path_s': float(path_s),
        'yaw_deg_along_road': float(math.degrees(math.atan2(float(tangent[1]), float(tangent[0])))),
        'surface_mask_coverage': coverage,
        'surface_mask_centerness': centerness,
        'mode': mode,
    }


def _append_valid_road_camera(
    cam_infos: List[CameraInfo],
    metadata: List[dict],
    save_dir: Optional[str],
    idx: int,
    view_idx: int,
    local_surface_xyz: np.ndarray,
    cam_info: CameraInfo,
    metadata_item: dict,
    mask_dilation: int,
) -> bool:
    projection_stats = _evaluate_road_camera_projection(local_surface_xyz, cam_info, mask_dilation)
    if projection_stats is None:
        return False
    surface_mask, coverage, centerness = projection_stats

    metadata_item['surface_mask_coverage'] = coverage
    metadata_item['surface_mask_centerness'] = centerness
    cam_infos.append(cam_info)
    if save_dir:
        mask_dir = os.path.join(save_dir, 'surface_masks')
        os.makedirs(mask_dir, exist_ok=True)
        _save_mask(os.path.join(mask_dir, f'anchor{idx:03d}_view{view_idx:02d}_surface_mask.png'), surface_mask)
    metadata.append(metadata_item)
    return True



def _evaluate_road_camera_projection(
    local_surface_xyz: np.ndarray,
    cam_info: CameraInfo,
    mask_dilation: int,
    min_coverage: float = 0.004,
    min_centerness: float = 0.30,
) -> Optional[Tuple[np.ndarray, float, float]]:
    surface_mask = _project_xyz_mask(local_surface_xyz, cam_info, dilation_px=mask_dilation, max_points=12000)
    coverage = float(surface_mask.mean())
    if coverage <= float(min_coverage):
        return None
    ys, xs = np.where(surface_mask)
    if ys.size == 0:
        return None
    width, height = _camera_dims(cam_info)
    centroid = np.array([xs.mean(), ys.mean()], dtype=np.float32)
    center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
    centerness = float(1.0 - np.clip(np.linalg.norm(centroid - center) / max(width, height), 0.0, 1.0))
    if centerness < float(min_centerness):
        return None
    return surface_mask, coverage, centerness


def _outer_safe_collision_check(
    eye_xy: np.ndarray,
    source_xyz: np.ndarray,
    min_clearance: float,
) -> bool:
    """Return True when the XY camera position is at least *min_clearance* metres
    away from every point in the point cloud (XY plane only)."""
    if source_xyz.shape[0] == 0:
        return True
    pts_xy = source_xyz[:, :2].astype(np.float32)
    q_xy = np.asarray(eye_xy, dtype=np.float32)
    dists = np.linalg.norm(pts_xy - q_xy[None, :], axis=1)
    return float(dists.min()) >= float(min_clearance)


def _outer_safe_los_check(
    eye: np.ndarray,
    target: np.ndarray,
    source_xyz: np.ndarray,
    los_clearance: float,
    n_samples: int = 8,
) -> bool:
    """Return True when the line-of-sight from *eye* to *target* is not heavily
    occluded by the point cloud.  We sample N intermediate points along the ray
    (excluding endpoints) and count how many fall within *los_clearance* metres
    of any point cloud point.  Up to 25 % occluded samples are tolerated."""
    if source_xyz.shape[0] == 0:
        return True
    eye3 = np.asarray(eye, dtype=np.float32)
    tgt3 = np.asarray(target, dtype=np.float32)
    pts = source_xyz.astype(np.float32)
    ts = np.linspace(0.15, 0.85, num=max(2, int(n_samples)), dtype=np.float32)
    occluded = 0
    threshold = float(los_clearance)
    for t in ts.tolist():
        sample_pt = eye3 + float(t) * (tgt3 - eye3)
        nearest = float(np.linalg.norm(pts - sample_pt[None, :], axis=1).min())
        if nearest < threshold:
            occluded += 1
    return occluded <= max(1, len(ts) // 4)


def propose_road_follow_camera_infos(prior: RoadPrior, opt, save_dir: Optional[str] = None) -> List[CameraInfo]:
    source_xyz = prior.lane_xyz if prior.lane_xyz.shape[0] >= 256 else prior.road_xyz
    global_surface_xyz = _filter_flat_road_surface_points(source_xyz)
    follow_mode = str(getattr(opt, 'road_follow_mode', 'multiview')).strip().lower()
    if follow_mode == 'drive_line':
        waypoints = _extract_drive_line_waypoints(prior, opt)
    elif follow_mode in {'mask_cluster_orbit', 'mask_outer_multi_focus', 'mask_outer_safe_orbit', 'mask_local_focus_orbit'}:
        waypoints = np.zeros((0, 3), dtype=np.float32)
    else:
        waypoints = _extract_road_follow_waypoints(prior, opt)
    if waypoints.shape[0] < 1:
        if follow_mode not in {'mask_outer_center', 'mask_cluster_orbit', 'mask_outer_multi_focus', 'mask_outer_safe_orbit', 'mask_local_focus_orbit'}:
            return []

    render_size = int(getattr(opt, 'road_local_render_size', getattr(opt, 'idu_render_size', 1024)))
    fov_deg = float(getattr(opt, 'road_local_fov_deg', getattr(opt, 'idu_fov_fallback', 60.0)))
    num_waypoints = max(1, int(getattr(opt, 'road_follow_num_waypoints', 12)))
    camera_height = float(getattr(opt, 'road_follow_camera_height', 1.75))
    tilt_deg = float(np.clip(float(getattr(opt, 'road_follow_tilt_deg', 12.0)), 0.0, 35.0))
    num_views_per_anchor = max(1, int(getattr(opt, 'road_local_num_cams_per_anchor', 3)))
    lookahead = max(2.5, float(getattr(opt, 'road_follow_lookahead', 6.0)))
    lateral_offset = float(getattr(opt, 'road_follow_lateral_offset', 0.75))
    mask_dilation = max(2, int(getattr(opt, 'road_local_mask_dilation', 10)) // 2)

    cam_infos: List[CameraInfo] = []
    metadata = []
    kept_waypoints = []
    tangents_for_debug = []
    drive_axis_debug = []
    follow_debug_stats: Dict[str, object] = {}
    drive_direction_info = {
        "primary_axis": "unknown",
        "secondary_axis": "unknown",
        "confidence": 0.0,
        "reason": "",
        "used_qwen": False,
        "error": None,
    }

    if follow_mode == 'mask_outer_center':
        if source_xyz.shape[0] < 1:
            return []
        focus_center = _compute_mask_focus_center(source_xyz)
        mask_height_ref_z = float(np.quantile(source_xyz[:, 2], 0.95))
        camera_abs_z = mask_height_ref_z + max(0.0, float(getattr(opt, 'road_follow_mask_height_offset', 20.0)))
        rel_xy = source_xyz[:, :2].astype(np.float32) - focus_center[:2][None, :].astype(np.float32)
        radial_radii = np.linalg.norm(rel_xy, axis=1)
        outer_margin = float(getattr(opt, 'road_follow_outer_margin', -1.0))
        if outer_margin <= 0.0:
            outer_margin = max(6.0, 0.08 * float(np.quantile(radial_radii, 0.90)))

        waypoints, radial_dirs = _select_mask_outer_ring_waypoints(source_xyz, num_waypoints)
        if waypoints.shape[0] < 1:
            return []

        focus_xy = focus_center[:2].astype(np.float32)
        camera_height = float(camera_abs_z - focus_center[2])
        lookahead = float(np.median(np.linalg.norm(waypoints[:, :2] - focus_xy[None, :], axis=1))) if waypoints.shape[0] > 0 else 0.0
        lateral_offset = float(outer_margin)

        for idx, (waypoint, radial_dir) in enumerate(zip(waypoints, radial_dirs)):
            eye_xy = waypoint[:2].astype(np.float32) + radial_dir.astype(np.float32) * float(outer_margin)
            radial_dist = max(float(np.linalg.norm(eye_xy - focus_xy)), 1.0e-3)
            view_tilt_deg = float(math.degrees(math.atan2(max(camera_abs_z - float(focus_center[2]), 0.0), radial_dist)))
            tangent = np.array([-radial_dir[1], radial_dir[0]], dtype=np.float32)
            local_surface_xyz = _filter_flat_road_surface_points(source_xyz, waypoint, k=min(384, source_xyz.shape[0]))
            if local_surface_xyz.shape[0] < 24:
                local_surface_xyz = source_xyz.astype(np.float32)
            road_surface_z = float(np.median(local_surface_xyz[:, 2])) if local_surface_xyz.shape[0] > 0 else float(waypoint[2])
            eye = np.array([float(eye_xy[0]), float(eye_xy[1]), float(camera_abs_z)], dtype=np.float64)
            target = focus_center.astype(np.float64)
            cam_info = _build_camera_info(
                eye=eye,
                target=target,
                width=render_size,
                height=render_size,
                fov_deg=fov_deg,
                uid=320_000 + idx,
                image_name=f'road_mask_outer_{idx:03d}.png',
            )
            meta = _build_road_follow_metadata(
                idx=idx,
                view_idx=idx,
                direction_name='center_focus',
                waypoint=waypoint,
                tangent=tangent,
                road_surface_z=road_surface_z,
                local_surface_xyz=source_xyz.astype(np.float32),
                eye=eye,
                target=target,
                desired_eye_xy=eye_xy,
                desired_target_xy=focus_xy,
                camera_height=float(camera_abs_z - road_surface_z),
                tilt_deg=view_tilt_deg,
                lookahead=radial_dist,
                lateral_offset=float(outer_margin),
                path_s=float(math.degrees(math.atan2(float(radial_dir[1]), float(radial_dir[0])))),
                coverage=0.0,
                centerness=0.0,
                mode='road_mask_outer_center',
            )
            meta["focus_center"] = focus_center.tolist()
            meta["mask_height_ref_z"] = float(mask_height_ref_z)
            meta["camera_abs_z"] = float(camera_abs_z)
            meta["outer_margin_m"] = float(outer_margin)
            accepted = _append_valid_road_camera(
                cam_infos,
                metadata,
                save_dir,
                idx,
                0,
                source_xyz.astype(np.float32),
                cam_info,
                meta,
                mask_dilation,
            )
            if accepted:
                kept_waypoints.append(np.array([waypoint[0], waypoint[1], road_surface_z], dtype=np.float32))
                tangents_for_debug.append(tangent.astype(np.float32))

        follow_debug_stats = {
            'focus_center': _to_jsonable(focus_center),
            'mask_height_ref_z': float(mask_height_ref_z),
            'camera_abs_z': float(camera_abs_z),
            'outer_margin_m': float(outer_margin),
        }
    elif follow_mode == 'mask_outer_multi_focus':
        if source_xyz.shape[0] < 1:
            return []

        # Get multiple cluster focus centers; fall back to single centroid
        focus_clusters = _extract_mask_cluster_focus_centers(global_surface_xyz, opt)
        num_fc = max(1, int(getattr(opt, 'road_follow_num_focus_centers', 4)))
        if focus_clusters:
            focus_centers_arr = np.asarray(
                [c["focus_center"] for c in focus_clusters[:num_fc]], dtype=np.float32
            )
        else:
            focus_centers_arr = _compute_mask_focus_center(source_xyz)[None, :].astype(np.float32)

        # Camera height: 95th-percentile mask Z + height offset
        mask_height_ref_z = float(np.quantile(source_xyz[:, 2], 0.95))
        height_offset = max(0.0, float(getattr(opt, 'road_follow_mask_height_offset', 20.0)))
        camera_abs_z = mask_height_ref_z + height_offset

        # Outer ring waypoints distributed around the mask perimeter
        num_waypoints_val = max(4, int(getattr(opt, 'road_follow_num_waypoints', 20)))
        waypoints, radial_dirs = _select_mask_outer_ring_waypoints(source_xyz, num_waypoints_val)
        if waypoints.shape[0] < 1:
            return []

        outer_margin = float(getattr(opt, 'road_follow_outer_margin', -1.0))
        if outer_margin <= 0.0:
            rel_xy = source_xyz[:, :2].astype(np.float32) - np.median(source_xyz[:, :2], axis=0)
            radial_radii = np.linalg.norm(rel_xy, axis=1)
            outer_margin = max(6.0, 0.08 * float(np.quantile(radial_radii, 0.90)))

        for idx, (waypoint, radial_dir) in enumerate(zip(waypoints, radial_dirs)):
            # Assign nearest focus center to each outer-ring waypoint
            dists = np.linalg.norm(focus_centers_arr[:, :2] - waypoint[:2][None, :], axis=1)
            nearest_fc_idx = int(np.argmin(dists))
            focus_center = focus_centers_arr[nearest_fc_idx]

            eye_xy = waypoint[:2].astype(np.float32) + radial_dir.astype(np.float32) * float(outer_margin)
            radial_dist = max(float(np.linalg.norm(eye_xy - focus_center[:2])), 1.0e-3)
            view_tilt_deg = float(math.degrees(math.atan2(
                max(camera_abs_z - float(focus_center[2]), 0.0), radial_dist
            )))
            tangent = np.array([-radial_dir[1], radial_dir[0]], dtype=np.float32)

            local_surface_xyz = _filter_flat_road_surface_points(source_xyz, waypoint, k=min(384, source_xyz.shape[0]))
            if local_surface_xyz.shape[0] < 24:
                local_surface_xyz = source_xyz.astype(np.float32)
            road_surface_z = float(np.median(local_surface_xyz[:, 2])) if local_surface_xyz.shape[0] > 0 else float(waypoint[2])

            eye = np.array([float(eye_xy[0]), float(eye_xy[1]), float(camera_abs_z)], dtype=np.float64)
            target = focus_center.astype(np.float64)

            cam_info = _build_camera_info(
                eye=eye,
                target=target,
                width=render_size,
                height=render_size,
                fov_deg=fov_deg,
                uid=340_000 + idx,
                image_name=f'road_mask_outer_mf_{idx:03d}.png',
            )
            meta = _build_road_follow_metadata(
                idx=idx,
                view_idx=idx,
                direction_name='outer_multi_focus',
                waypoint=waypoint,
                tangent=tangent,
                road_surface_z=road_surface_z,
                local_surface_xyz=source_xyz.astype(np.float32),
                eye=eye,
                target=target,
                desired_eye_xy=eye_xy,
                desired_target_xy=focus_center[:2].astype(np.float32),
                camera_height=float(camera_abs_z - road_surface_z),
                tilt_deg=view_tilt_deg,
                lookahead=radial_dist,
                lateral_offset=float(outer_margin),
                path_s=float(math.degrees(math.atan2(float(radial_dir[1]), float(radial_dir[0])))),
                coverage=0.0,
                centerness=0.0,
                mode='road_mask_outer_multi_focus',
            )
            meta["focus_centers"] = [fc.tolist() for fc in focus_centers_arr]
            meta["assigned_focus_center_idx"] = int(nearest_fc_idx)
            meta["mask_height_ref_z"] = float(mask_height_ref_z)
            meta["camera_abs_z"] = float(camera_abs_z)
            meta["outer_margin_m"] = float(outer_margin)

            accepted = _append_valid_road_camera(
                cam_infos,
                metadata,
                save_dir,
                idx,
                0,
                source_xyz.astype(np.float32),
                cam_info,
                meta,
                mask_dilation,
            )
            if accepted:
                kept_waypoints.append(np.array([waypoint[0], waypoint[1], road_surface_z], dtype=np.float32))
                tangents_for_debug.append(tangent.astype(np.float32))

        follow_debug_stats = {
            'focus_centers': [fc.tolist() for fc in focus_centers_arr],
            'mask_height_ref_z': float(mask_height_ref_z),
            'camera_abs_z': float(camera_abs_z),
            'outer_margin_m': float(outer_margin),
            'num_waypoints_requested': int(num_waypoints_val),
            'num_cameras_accepted': int(len(cam_infos)),
        }
    elif follow_mode == 'mask_local_focus_orbit':
        # -----------------------------------------------------------------------
        # mask_local_focus_orbit: local orbit around 3-4 ROI focus centers.
        #
        # Per-focus orbit radius = XY projected mask radius of that cluster + margin.
        # Camera absolute Z      = z_mean + road_follow_camera_height, where
        #                          road_follow_camera_height is set per episode by
        #                          _apply_road_episode_height via road_follow_episode_heights.
        # Safety                 = collision + LOS checks before accepting a pose.
        # Curriculum             : caller runs 3 episodes with heights "45,40,35";
        #                          this mode just reads the current camera_height.
        # -----------------------------------------------------------------------
        if global_surface_xyz.shape[0] < 32:
            return []

        # 1. Cluster focus centers.
        focus_clusters = _extract_mask_cluster_focus_centers(global_surface_xyz, opt)
        if not focus_clusters:
            focus_clusters = [
                {
                    "focus_center": _compute_mask_focus_center(source_xyz).astype(np.float32),
                    "cluster_xyz": global_surface_xyz.astype(np.float32),
                    "tangent": np.array([1.0, 0.0], dtype=np.float32),
                    "point_count": int(global_surface_xyz.shape[0]),
                    "xy_diag": float(np.linalg.norm(np.ptp(global_surface_xyz[:, :2].astype(np.float32), axis=0))),
                    "xy_radius_q75": 0.0,
                }
            ]

        # 2. Camera absolute Z from current episode height offset above z_mean.
        z_mean = float(np.mean(source_xyz[:, 2]))
        # camera_height is the per-episode Z offset; driven by road_follow_episode_heights.
        episode_height_offset = max(10.0, float(camera_height))
        camera_abs_z = z_mean + episode_height_offset

        # 3. Per-focus orbit: radius = q75 of cluster XY radii + local_orbit_margin.
        local_orbit_margin = max(0.0, float(getattr(opt, 'road_follow_local_orbit_margin', 10.0)))

        # 4. Safety thresholds (reuse existing params).
        min_clearance = max(2.0, float(getattr(opt, 'road_follow_min_clearance', 6.0)))
        los_clearance = max(1.0, float(getattr(opt, 'road_follow_los_clearance', 3.0)))

        # 5. Oversample the orbit and keep a diverse subset so each focus center
        # can end up with num_views_per_anchor accepted cameras.
        target_views_per_focus = max(1, int(num_views_per_anchor))
        n_azimuths = max(target_views_per_focus * 4, 16)
        azimuth_angles_rad = np.linspace(0.0, 2.0 * math.pi, num=n_azimuths, endpoint=False, dtype=np.float32)
        orbit_radius_scales = [1.0, 0.85, 1.15, 0.70, 1.30]
        min_orbit_separation_deg = 360.0 / max(float(target_views_per_focus) * 1.5, 1.0)

        local_focus_summaries = []
        camera_height_samples_lf: List[float] = []

        for cluster_idx, cluster in enumerate(focus_clusters):
            focus_center = np.asarray(cluster["focus_center"], dtype=np.float32)
            cluster_surface_xyz = np.asarray(cluster["cluster_xyz"], dtype=np.float32)

            # Per-focus projected XY radius (q75 of member-point radial distances).
            if cluster_surface_xyz.shape[0] >= 4:
                radial_dists = np.linalg.norm(
                    cluster_surface_xyz[:, :2].astype(np.float32) - focus_center[:2][None, :],
                    axis=1,
                )
                local_mask_radius = float(np.quantile(radial_dists, 0.75))
            else:
                local_mask_radius = float(cluster.get("xy_radius_q75", 8.0))
            orbit_radius = local_mask_radius + float(local_orbit_margin)
            orbit_radius = max(orbit_radius, 6.0)  # safety floor

            # Local surface Z for road_surface_z and LOS target.
            support_xy = source_xyz[:, :2].astype(np.float32)
            support_mask = np.linalg.norm(
                support_xy - focus_center[:2][None, :], axis=1
            ) <= orbit_radius * 2.0
            support_xyz = source_xyz[support_mask]
            if support_xyz.shape[0] < 32:
                support_xyz = cluster_surface_xyz
            local_surface_xyz = _filter_flat_road_surface_points(
                support_xyz, focus_center, k=min(512, max(64, support_xyz.shape[0]))
            )
            if local_surface_xyz.shape[0] < 16:
                local_surface_xyz = cluster_surface_xyz

            road_surface_z = float(np.median(local_surface_xyz[:, 2])) if local_surface_xyz.shape[0] > 0 else float(focus_center[2])
            local_camera_height = max(float(camera_abs_z - road_surface_z), 1.0)
            camera_height_samples_lf.append(local_camera_height)

            cluster_candidates: List[Dict[str, object]] = []

            for radius_scale_idx, radius_scale in enumerate(orbit_radius_scales):
                orbit_radius_candidate = max(6.0, float(orbit_radius) * float(radius_scale))
                azimuth_offset = (2.0 * math.pi / float(n_azimuths)) * (
                    float(radius_scale_idx) / max(float(len(orbit_radius_scales)), 1.0)
                )

                for local_view_idx, az_rad_raw in enumerate(azimuth_angles_rad.tolist()):
                    az_rad = float((float(az_rad_raw) + azimuth_offset) % (2.0 * math.pi))
                    orbit_dir = np.array([math.cos(az_rad), math.sin(az_rad)], dtype=np.float32)
                    eye_xy = focus_center[:2].astype(np.float32) + orbit_dir * float(orbit_radius_candidate)

                    # --- Collision check ---
                    if not _outer_safe_collision_check(eye_xy, source_xyz, min_clearance):
                        continue

                    eye = np.array(
                        [float(eye_xy[0]), float(eye_xy[1]), float(camera_abs_z)],
                        dtype=np.float64,
                    )
                    # Look directly at focus center (at road surface Z).
                    target = np.array(
                        [float(focus_center[0]), float(focus_center[1]), float(road_surface_z)],
                        dtype=np.float64,
                    )

                    # --- LOS check ---
                    if not _outer_safe_los_check(
                        eye.astype(np.float32), target.astype(np.float32), source_xyz, los_clearance
                    ):
                        continue

                    tangent = np.array([-orbit_dir[1], orbit_dir[0]], dtype=np.float32)
                    view_uid = cluster_idx * 10_000 + radius_scale_idx * 1_000 + local_view_idx
                    cam_info = _build_camera_info(
                        eye=eye,
                        target=target,
                        width=render_size,
                        height=render_size,
                        fov_deg=fov_deg,
                        uid=360_000 + view_uid,
                        image_name=(
                            f'road_local_focus_orbit_c{cluster_idx:02d}_'
                            f's{radius_scale_idx:02d}_v{local_view_idx:02d}.png'
                        ),
                    )
                    projection_stats = _evaluate_road_camera_projection(local_surface_xyz, cam_info, mask_dilation)
                    if projection_stats is None:
                        continue
                    _, coverage, centerness = projection_stats

                    meta = _build_road_follow_metadata(
                        idx=cluster_idx,
                        view_idx=view_uid,
                        direction_name='local_focus_orbit',
                        waypoint=focus_center,
                        tangent=tangent,
                        road_surface_z=road_surface_z,
                        local_surface_xyz=local_surface_xyz,
                        eye=eye,
                        target=target,
                        desired_eye_xy=eye_xy,
                        desired_target_xy=focus_center[:2].astype(np.float32),
                        camera_height=float(local_camera_height),
                        tilt_deg=tilt_deg,
                        lookahead=float(orbit_radius_candidate),
                        lateral_offset=0.0,
                        path_s=float(math.degrees(az_rad)),
                        coverage=coverage,
                        centerness=centerness,
                        mode='road_mask_local_focus_orbit',
                    )
                    meta["focus_center"] = focus_center.tolist()
                    meta["cluster_index"] = int(cluster_idx)
                    meta["local_mask_radius_m"] = float(local_mask_radius)
                    meta["orbit_radius_m"] = float(orbit_radius_candidate)
                    meta["orbit_radius_scale"] = float(radius_scale)
                    meta["z_mean"] = float(z_mean)
                    meta["episode_height_offset_m"] = float(episode_height_offset)
                    meta["camera_abs_z"] = float(camera_abs_z)
                    meta["azimuth_deg"] = float(math.degrees(az_rad))
                    meta["candidate_score"] = float(
                        0.65 * coverage + 0.35 * centerness - 0.015 * abs(float(radius_scale) - 1.0)
                    )

                    cluster_candidates.append(
                        {
                            "azimuth_deg": float(math.degrees(az_rad)),
                            "score": float(meta["candidate_score"]),
                            "view_uid": int(view_uid),
                            "cam_info": cam_info,
                            "meta": meta,
                        }
                    )

            cluster_candidates.sort(key=lambda item: float(item["score"]), reverse=True)
            selected_cluster_candidates: List[Dict[str, object]] = []
            selected_view_uids = set()

            for min_sep_deg in (min_orbit_separation_deg, min_orbit_separation_deg * 0.55, 0.0):
                for candidate in cluster_candidates:
                    candidate_view_uid = int(candidate["view_uid"])
                    if candidate_view_uid in selected_view_uids:
                        continue
                    candidate_azimuth_deg = float(candidate["azimuth_deg"])
                    if min_sep_deg > 0.0 and any(
                        abs(((candidate_azimuth_deg - float(prev["azimuth_deg"]) + 180.0) % 360.0) - 180.0) < min_sep_deg
                        for prev in selected_cluster_candidates
                    ):
                        continue
                    selected_cluster_candidates.append(candidate)
                    selected_view_uids.add(candidate_view_uid)
                    if len(selected_cluster_candidates) >= target_views_per_focus:
                        break
                if len(selected_cluster_candidates) >= target_views_per_focus:
                    break

            selected_cluster_candidates.sort(key=lambda item: float(item["azimuth_deg"]))
            cluster_has_camera = False
            cluster_camera_count = 0

            for selected_view_idx, candidate in enumerate(selected_cluster_candidates):
                accepted = _append_valid_road_camera(
                    cam_infos,
                    metadata,
                    save_dir,
                    cluster_idx,
                    selected_view_idx,
                    local_surface_xyz,
                    candidate["cam_info"],
                    candidate["meta"],
                    mask_dilation,
                )
                cluster_has_camera = cluster_has_camera or accepted
                if accepted:
                    cluster_camera_count += 1

            if cluster_has_camera:
                kept_waypoints.append(
                    np.array([focus_center[0], focus_center[1], road_surface_z], dtype=np.float32)
                )
                tangents_for_debug.append(np.array([1.0, 0.0], dtype=np.float32))

            local_focus_summaries.append(
                {
                    "cluster_index": int(cluster_idx),
                    "focus_center": focus_center.tolist(),
                    "local_mask_radius_m": float(local_mask_radius),
                    "orbit_radius_m": float(orbit_radius),
                    "z_mean": float(z_mean),
                    "episode_height_offset_m": float(episode_height_offset),
                    "camera_abs_z": float(camera_abs_z),
                    "requested_cameras": int(target_views_per_focus),
                    "candidate_cameras": int(len(cluster_candidates)),
                    "selected_cameras": int(len(selected_cluster_candidates)),
                    "accepted_cameras": int(cluster_camera_count),
                }
            )

        if not cam_infos:
            return []

        camera_height = float(np.mean(camera_height_samples_lf)) if camera_height_samples_lf else float(camera_height)
        follow_debug_stats = {
            'mode': 'mask_local_focus_orbit',
            'num_focus_centers': int(len(focus_clusters)),
            'z_mean': float(z_mean),
            'episode_height_offset_m': float(episode_height_offset),
            'camera_abs_z': float(camera_abs_z),
            'local_orbit_margin_m': float(local_orbit_margin),
            'requested_views_per_focus': int(target_views_per_focus),
            'orbit_radius_scales': [float(v) for v in orbit_radius_scales],
            'n_azimuths': int(n_azimuths),
            'min_clearance_m': float(min_clearance),
            'los_clearance_m': float(los_clearance),
            'cluster_summaries': local_focus_summaries,
        }
    elif follow_mode == 'mask_outer_safe_orbit':
        # -----------------------------------------------------------------------
        # mask_outer_safe_orbit: outer-boundary orbit with collision + LOS checks
        # and a fixed 3-level height curriculum (z_mean + 35 → +30 → +25).
        # -----------------------------------------------------------------------
        if global_surface_xyz.shape[0] < 32:
            return []

        # 1. Focus centers (k-means clusters on the mask surface).
        focus_clusters = _extract_mask_cluster_focus_centers(global_surface_xyz, opt)
        if not focus_clusters:
            focus_clusters = [
                {
                    "focus_center": _compute_mask_focus_center(source_xyz).astype(np.float32),
                    "cluster_xyz": global_surface_xyz.astype(np.float32),
                    "tangent": np.array([1.0, 0.0], dtype=np.float32),
                    "point_count": int(global_surface_xyz.shape[0]),
                    "xy_diag": float(np.linalg.norm(np.ptp(global_surface_xyz[:, :2].astype(np.float32), axis=0))),
                    "xy_radius_q75": 0.0,
                }
            ]

        # 2. Adaptive 3-level height schedule: z_mean + [35, 30, 25] (high → low).
        height_offsets_str = str(getattr(opt, 'road_follow_height_offsets', '35,30,25'))
        try:
            height_offsets = sorted(
                [float(v.strip()) for v in height_offsets_str.split(',') if v.strip()],
                reverse=True,  # curriculum: high first
            )
        except Exception:
            height_offsets = [35.0, 30.0, 25.0]
        if not height_offsets:
            height_offsets = [35.0, 30.0, 25.0]
        z_mean = float(np.mean(source_xyz[:, 2]))

        # 3. Collision / LOS thresholds.
        min_clearance = max(2.0, float(getattr(opt, 'road_follow_min_clearance', 6.0)))
        los_clearance = max(1.0, float(getattr(opt, 'road_follow_los_clearance', 3.0)))

        # 4. Extra outward push beyond the orbit radius.
        outer_safe_margin = max(0.0, float(getattr(opt, 'road_follow_outer_safe_margin', 8.0)))

        # 5. Arc of azimuth angles around each focus center (small arc).
        arc_span_deg = float(np.clip(float(getattr(opt, 'road_follow_arc_span_deg', 50.0)), 10.0, 120.0))
        arc_angles_deg = np.linspace(
            -0.5 * arc_span_deg,
            0.5 * arc_span_deg,
            num=max(1, num_views_per_anchor),
            dtype=np.float32,
        )
        if num_views_per_anchor == 1:
            arc_angles_deg = np.asarray([0.0], dtype=np.float32)

        outer_safe_summaries = []
        camera_height_samples_os: List[float] = []

        for cluster_idx, cluster in enumerate(focus_clusters):
            focus_center = np.asarray(cluster["focus_center"], dtype=np.float32)
            cluster_surface_xyz = np.asarray(cluster["cluster_xyz"], dtype=np.float32)
            tangent = np.asarray(cluster["tangent"], dtype=np.float32)
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm < 1.0e-6:
                continue
            tangent = tangent / tangent_norm
            normal_xy = np.array([-tangent[1], tangent[0]], dtype=np.float32)

            orbit_radius = _cluster_orbit_radius(cluster_surface_xyz, focus_center, opt)
            safe_radius = orbit_radius + float(outer_safe_margin)

            # Local support surface for road-z snapping.
            support_xy = source_xyz[:, :2].astype(np.float32)
            support_mask = np.linalg.norm(
                support_xy - focus_center[:2][None, :], axis=1
            ) <= max(safe_radius * 2.4, lookahead * 1.6)
            support_xyz = source_xyz[support_mask]
            if support_xyz.shape[0] < 64:
                support_xyz = cluster_surface_xyz
            local_surface_xyz = _filter_flat_road_surface_points(
                support_xyz, focus_center, k=min(512, max(64, support_xyz.shape[0]))
            )
            if local_surface_xyz.shape[0] < 32:
                local_surface_xyz = cluster_surface_xyz

            road_surface_z = float(np.median(local_surface_xyz[:, 2])) if local_surface_xyz.shape[0] > 0 else float(focus_center[2])
            target_lookahead = max(6.0, min(float(lookahead) * 0.55, float(orbit_radius) * 0.90))

            cluster_has_camera = False
            cluster_camera_count = 0

            for height_idx, h_offset in enumerate(height_offsets):
                camera_abs_z = z_mean + float(h_offset)

                for local_view_idx, arc_deg in enumerate(arc_angles_deg.tolist()):
                    arc_rad = math.radians(float(arc_deg))
                    orbit_dir = (
                        -tangent * math.cos(arc_rad) + normal_xy * math.sin(arc_rad)
                    ).astype(np.float32)
                    orbit_dir_norm = float(np.linalg.norm(orbit_dir))
                    if orbit_dir_norm < 1.0e-6:
                        continue
                    orbit_dir = orbit_dir / orbit_dir_norm

                    eye_xy = focus_center[:2].astype(np.float32) + orbit_dir * float(safe_radius)

                    # --- Collision check: camera must be clear of point cloud ---
                    if not _outer_safe_collision_check(eye_xy, source_xyz, min_clearance):
                        continue

                    local_camera_height = max(float(camera_abs_z - road_surface_z), 1.0)
                    camera_height_samples_os.append(local_camera_height)

                    desired_target_xy = (
                        focus_center[:2].astype(np.float32)
                        + tangent * float(target_lookahead)
                        + normal_xy * float(math.sin(arc_rad) * orbit_radius * 0.18)
                    )
                    target_xyz = _snap_xyz_to_local_surface(
                        local_surface_xyz,
                        desired_target_xy,
                        anchor_xy=focus_center[:2].astype(np.float32),
                        tangent=tangent,
                        direction=1,
                    )
                    eye = np.array(
                        [float(eye_xy[0]), float(eye_xy[1]), float(camera_abs_z)],
                        dtype=np.float64,
                    )
                    target = np.array(
                        [
                            float(target_xyz[0]),
                            float(target_xyz[1]),
                            float(max(float(target_xyz[2]), float(road_surface_z))),
                        ],
                        dtype=np.float64,
                    )

                    # --- LOS check: ray from camera to focus center must be clear ---
                    focus_target_3d = np.array(
                        [float(focus_center[0]), float(focus_center[1]), float(road_surface_z)],
                        dtype=np.float32,
                    )
                    if not _outer_safe_los_check(
                        eye.astype(np.float32), focus_target_3d, source_xyz, los_clearance
                    ):
                        continue

                    view_uid = cluster_idx * 1000 + height_idx * 100 + local_view_idx
                    cam_info = _build_camera_info(
                        eye=eye,
                        target=target,
                        width=render_size,
                        height=render_size,
                        fov_deg=fov_deg,
                        uid=350_000 + view_uid,
                        image_name=f'road_outer_safe_orbit_c{cluster_idx:02d}_h{height_idx:02d}_v{local_view_idx:02d}.png',
                    )
                    meta = _build_road_follow_metadata(
                        idx=cluster_idx,
                        view_idx=view_uid,
                        direction_name='outer_safe_orbit',
                        waypoint=focus_center,
                        tangent=tangent,
                        road_surface_z=road_surface_z,
                        local_surface_xyz=local_surface_xyz,
                        eye=eye,
                        target=target,
                        desired_eye_xy=eye_xy,
                        desired_target_xy=desired_target_xy,
                        camera_height=float(local_camera_height),
                        tilt_deg=tilt_deg,
                        lookahead=float(target_lookahead),
                        lateral_offset=float(math.sin(arc_rad) * safe_radius),
                        path_s=float(arc_deg),
                        coverage=0.0,
                        centerness=0.0,
                        mode='road_mask_outer_safe_orbit',
                    )
                    meta["focus_center"] = focus_center.tolist()
                    meta["cluster_index"] = int(cluster_idx)
                    meta["orbit_radius_m"] = float(orbit_radius)
                    meta["safe_radius_m"] = float(safe_radius)
                    meta["height_level_index"] = int(height_idx)
                    meta["height_offset_m"] = float(h_offset)
                    meta["z_mean"] = float(z_mean)
                    meta["camera_abs_z"] = float(camera_abs_z)
                    meta["arc_angle_deg"] = float(arc_deg)
                    meta["collision_cleared"] = True
                    meta["los_cleared"] = True

                    accepted = _append_valid_road_camera(
                        cam_infos,
                        metadata,
                        save_dir,
                        cluster_idx,
                        height_idx * 100 + local_view_idx,
                        local_surface_xyz,
                        cam_info,
                        meta,
                        mask_dilation,
                    )
                    cluster_has_camera = cluster_has_camera or accepted
                    if accepted:
                        cluster_camera_count += 1

            if cluster_has_camera:
                kept_waypoints.append(
                    np.array([focus_center[0], focus_center[1], road_surface_z], dtype=np.float32)
                )
                tangents_for_debug.append(tangent.astype(np.float32))

            outer_safe_summaries.append(
                {
                    "cluster_index": int(cluster_idx),
                    "focus_center": focus_center.tolist(),
                    "orbit_radius_m": float(orbit_radius),
                    "safe_radius_m": float(safe_radius),
                    "z_mean": float(z_mean),
                    "height_offsets": list(height_offsets),
                    "camera_abs_z_levels": [float(z_mean + h) for h in height_offsets],
                    "accepted_cameras": int(cluster_camera_count),
                }
            )

        if not cam_infos:
            return []

        camera_height = float(np.mean(camera_height_samples_os)) if camera_height_samples_os else float(camera_height)
        follow_debug_stats = {
            'mode': 'mask_outer_safe_orbit',
            'num_focus_centers': int(len(focus_clusters)),
            'z_mean': float(z_mean),
            'height_offsets': list(height_offsets),
            'arc_span_deg': float(arc_span_deg),
            'min_clearance_m': float(min_clearance),
            'los_clearance_m': float(los_clearance),
            'outer_safe_margin_m': float(outer_safe_margin),
            'cluster_summaries': outer_safe_summaries,
        }
    elif follow_mode == 'mask_cluster_orbit':
        if global_surface_xyz.shape[0] < 32:
            return []

        focus_clusters = _extract_mask_cluster_focus_centers(global_surface_xyz, opt)
        if not focus_clusters:
            return []

        arc_span_deg = float(np.clip(float(getattr(opt, 'road_follow_arc_span_deg', 72.0)), 20.0, 140.0))
        arc_angles_deg = np.linspace(
            -0.5 * arc_span_deg,
            0.5 * arc_span_deg,
            num=max(1, num_views_per_anchor),
            dtype=np.float32,
        )
        if num_views_per_anchor == 1:
            arc_angles_deg = np.asarray([0.0], dtype=np.float32)

        cluster_summaries = []
        camera_height_samples: List[float] = []
        orbit_radius_samples: List[float] = []
        for cluster_idx, cluster in enumerate(focus_clusters):
            focus_center = np.asarray(cluster["focus_center"], dtype=np.float32)
            cluster_surface_xyz = np.asarray(cluster["cluster_xyz"], dtype=np.float32)
            tangent = np.asarray(cluster["tangent"], dtype=np.float32)
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm < 1.0e-6:
                continue
            tangent = tangent / tangent_norm
            normal_xy = np.array([-tangent[1], tangent[0]], dtype=np.float32)

            orbit_radius = _cluster_orbit_radius(cluster_surface_xyz, focus_center, opt)
            local_support_radius = max(
                orbit_radius * 2.4,
                0.65 * float(cluster.get("xy_diag", orbit_radius)),
                lookahead * 1.6,
            )
            support_xy = source_xyz[:, :2].astype(np.float32)
            support_mask = np.linalg.norm(support_xy - focus_center[:2][None, :], axis=1) <= local_support_radius
            support_xyz = source_xyz[support_mask]
            if support_xyz.shape[0] < 64:
                support_xyz = cluster_surface_xyz
            local_surface_xyz = _filter_flat_road_surface_points(
                support_xyz,
                focus_center,
                k=min(512, max(64, support_xyz.shape[0])),
            )
            if local_surface_xyz.shape[0] < 32:
                local_surface_xyz = cluster_surface_xyz

            road_surface_z = float(np.median(local_surface_xyz[:, 2])) if local_surface_xyz.shape[0] > 0 else float(focus_center[2])
            camera_abs_z_levels, mask_height_ref_z = _cluster_orbit_camera_abs_z_levels(
                cluster_surface_xyz,
                global_surface_xyz,
                opt,
            )
            target_lookahead = max(6.0, min(float(lookahead) * 0.55, float(orbit_radius) * 0.90))
            cluster_has_camera = False
            cluster_camera_count = 0
            for height_idx, camera_abs_z in enumerate(camera_abs_z_levels):
                for local_view_idx, arc_deg in enumerate(arc_angles_deg.tolist()):
                    arc_rad = math.radians(float(arc_deg))
                    orbit_dir = (-tangent * math.cos(arc_rad) + normal_xy * math.sin(arc_rad)).astype(np.float32)
                    orbit_dir_norm = float(np.linalg.norm(orbit_dir))
                    if orbit_dir_norm < 1.0e-6:
                        continue
                    orbit_dir = orbit_dir / orbit_dir_norm
                    eye_xy = focus_center[:2].astype(np.float32) + orbit_dir * float(orbit_radius)
                    eye_surface_xyz = _snap_xyz_to_local_surface(local_surface_xyz, eye_xy)
                    local_camera_height = max(float(camera_abs_z - float(eye_surface_xyz[2])), 1.0)
                    camera_height_samples.append(float(local_camera_height))
                    desired_target_xy = (
                        focus_center[:2].astype(np.float32)
                        + tangent * float(target_lookahead)
                        + normal_xy * float(math.sin(arc_rad) * orbit_radius * 0.18)
                    )
                    target_xyz = _snap_xyz_to_local_surface(
                        local_surface_xyz,
                        desired_target_xy,
                        anchor_xy=focus_center[:2].astype(np.float32),
                        tangent=tangent,
                        direction=1,
                    )
                    target_z = max(float(target_xyz[2]), float(mask_height_ref_z))
                    eye = np.array(
                        [
                            float(eye_xy[0]),
                            float(eye_xy[1]),
                            float(camera_abs_z),
                        ],
                        dtype=np.float64,
                    )
                    target = np.array(
                        [
                            float(target_xyz[0]),
                            float(target_xyz[1]),
                            float(max(float(target_xyz[2]), target_z)),
                        ],
                        dtype=np.float64,
                    )
                    view_uid = cluster_idx * 1000 + height_idx * 100 + local_view_idx
                    cam_info = _build_camera_info(
                        eye=eye,
                        target=target,
                        width=render_size,
                        height=render_size,
                        fov_deg=fov_deg,
                        uid=330_000 + view_uid,
                        image_name=f'road_cluster_orbit_c{cluster_idx:02d}_h{height_idx:02d}_v{local_view_idx:02d}.png',
                    )
                    meta = _build_road_follow_metadata(
                        idx=cluster_idx,
                        view_idx=view_uid,
                        direction_name='cluster_orbit',
                        waypoint=focus_center,
                        tangent=tangent,
                        road_surface_z=road_surface_z,
                        local_surface_xyz=local_surface_xyz,
                        eye=eye,
                        target=target,
                        desired_eye_xy=eye_xy,
                        desired_target_xy=desired_target_xy,
                        camera_height=float(local_camera_height),
                        tilt_deg=tilt_deg,
                        lookahead=float(target_lookahead),
                        lateral_offset=float(math.sin(arc_rad) * orbit_radius),
                        path_s=float(arc_deg),
                        coverage=0.0,
                        centerness=0.0,
                        mode='road_mask_cluster_orbit',
                    )
                    meta["focus_center"] = focus_center.tolist()
                    meta["cluster_index"] = int(cluster_idx)
                    meta["cluster_point_count"] = int(cluster.get("point_count", local_surface_xyz.shape[0]))
                    meta["cluster_xy_diag_m"] = float(cluster.get("xy_diag", 0.0))
                    meta["cluster_xy_radius_q75_m"] = float(cluster.get("xy_radius_q75", 0.0))
                    meta["orbit_radius_m"] = float(orbit_radius)
                    meta["height_level_index"] = int(height_idx)
                    meta["camera_abs_z"] = float(camera_abs_z)
                    meta["mask_height_ref_z"] = float(mask_height_ref_z)
                    meta["camera_abs_z_levels_m"] = [float(value) for value in camera_abs_z_levels]
                    meta["arc_angle_deg"] = float(arc_deg)
                    accepted = _append_valid_road_camera(
                        cam_infos,
                        metadata,
                        save_dir,
                        cluster_idx,
                        height_idx * 100 + local_view_idx,
                        local_surface_xyz,
                        cam_info,
                        meta,
                        mask_dilation,
                    )
                    cluster_has_camera = cluster_has_camera or accepted
                    if accepted:
                        cluster_camera_count += 1
                        orbit_radius_samples.append(float(orbit_radius))

            if cluster_has_camera:
                kept_waypoints.append(np.array([focus_center[0], focus_center[1], road_surface_z], dtype=np.float32))
                tangents_for_debug.append(tangent.astype(np.float32))

            cluster_summaries.append(
                {
                    "cluster_index": int(cluster_idx),
                    "focus_center": focus_center.tolist(),
                    "point_count": int(cluster.get("point_count", 0)),
                    "xy_diag_m": float(cluster.get("xy_diag", 0.0)),
                    "xy_radius_q75_m": float(cluster.get("xy_radius_q75", 0.0)),
                    "orbit_radius_m": float(orbit_radius),
                    "mask_height_ref_z": float(mask_height_ref_z),
                    "camera_abs_z_levels_m": [float(value) for value in camera_abs_z_levels],
                    "target_lookahead_m": float(target_lookahead),
                    "accepted_cameras": int(cluster_camera_count),
                }
            )

        if not cam_infos:
            return []

        camera_height = float(np.mean(camera_height_samples)) if camera_height_samples else float(camera_height)
        lateral_offset = float(np.mean(orbit_radius_samples)) if orbit_radius_samples else 0.0
        follow_debug_stats = {
            'num_focus_centers': int(len(focus_clusters)),
            'arc_span_deg': float(arc_span_deg),
            'cluster_summaries': cluster_summaries,
        }
    elif follow_mode == 'drive_line':
        line_length = max(8.0, float(getattr(opt, 'road_follow_line_length', 36.0)))
        sample_spacing = float(getattr(opt, 'road_follow_sample_spacing', 4.5))
        forced_axis_label = str(getattr(opt, 'road_follow_force_axis', '')).strip().lower()
        surface_view_image = _make_surface_filter_view_image(
            road_xyz=source_xyz,
            surface_xyz=global_surface_xyz,
            anchors=np.zeros((0, 3), dtype=np.float32),
            tangents=None,
            selected_cameras=None,
        )
        surface_view_rgb = np.asarray(surface_view_image, dtype=np.uint8)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            surface_view_image.save(os.path.join(save_dir, 'road_surface_filter_points.png'))
        if getattr(opt, 'road_follow_use_qwen_direction', False):
            drive_direction_info = _run_qwen_drive_direction_hint(surface_view_rgb, opt)
            if save_dir:
                with open(os.path.join(save_dir, 'road_drive_direction_hint.json'), 'w') as handle:
                    json.dump(_to_jsonable(drive_direction_info), handle, indent=2)

        candidate_axis_labels: List[str] = []
        if forced_axis_label:
            candidate_axis_labels.append(forced_axis_label)
        else:
            candidate_axis_labels.append("")
            if getattr(opt, 'road_follow_use_qwen_direction', False):
                for key in ("primary_axis", "secondary_axis"):
                    axis_label = str(drive_direction_info.get(key, "")).strip().lower()
                    if axis_label and axis_label != "unknown" and axis_label not in candidate_axis_labels:
                        candidate_axis_labels.append(axis_label)

        best_candidate = None

        for candidate_rank, axis_label in enumerate(candidate_axis_labels):
            candidate_cam_infos: List[CameraInfo] = []
            candidate_metadata: List[dict] = []
            candidate_kept_waypoints: List[np.ndarray] = []
            candidate_tangents: List[np.ndarray] = []
            line_center, line_tangent, corridor_surface_xyz, corridor_positions = _build_axis_aligned_drive_corridor(
                global_surface_xyz,
                waypoints,
                line_length,
                qwen_axis_label=axis_label,
            )
            line_positions = _sample_drive_line_positions(
                corridor_positions,
                waypoints.shape[0],
                line_length,
                spacing_m=sample_spacing,
            )

            axis_debug = {
                "candidate_rank": int(candidate_rank),
                "axis_label": axis_label or "trend",
                "corridor_points": int(corridor_surface_xyz.shape[0]),
                "num_positions": int(line_positions.shape[0]),
                "accepted_cameras": 0,
                "line_tangent": _to_jsonable(line_tangent),
            }

            if line_positions.size < 1:
                drive_axis_debug.append(axis_debug)
                continue

            line_waypoints_xy = line_center[:2][None, :] + line_positions[:, None] * line_tangent[None, :]
            line_z = float(np.median(corridor_surface_xyz[:, 2])) if corridor_surface_xyz.shape[0] > 0 else float(line_center[2])
            line_waypoints = np.concatenate(
                [line_waypoints_xy, np.full((line_positions.shape[0], 1), line_z, dtype=np.float32)],
                axis=1,
            ).astype(np.float32)

            normal_xy = np.array([-line_tangent[1], line_tangent[0]], dtype=np.float32)
            corridor_along = (corridor_surface_xyz[:, :2].astype(np.float32) - line_center[:2][None, :]) @ line_tangent
            local_half_window = max(6.0, min(18.0, 0.20 * line_length))
            for idx, (waypoint, path_s) in enumerate(zip(line_waypoints, line_positions)):
                local_mask = np.abs(corridor_along - float(path_s)) <= local_half_window
                if int(local_mask.sum()) >= 24:
                    local_source_xyz = corridor_surface_xyz[local_mask]
                else:
                    nearest_order = np.argsort(np.abs(corridor_along - float(path_s)))
                    local_source_xyz = corridor_surface_xyz[nearest_order[: min(256, corridor_surface_xyz.shape[0])]]

                local_surface_xyz = _filter_flat_road_surface_points(local_source_xyz, waypoint, k=min(256, local_source_xyz.shape[0]))
                if local_surface_xyz.shape[0] < 24:
                    continue
                z_vals = local_surface_xyz[:, 2]
                z_spread = float(np.quantile(z_vals, 0.85) - np.quantile(z_vals, 0.15)) if z_vals.size > 0 else 0.0
                if z_spread > 1.25:
                    continue
                snapped_center_xyz = _snap_xyz_to_local_surface(local_surface_xyz, waypoint[:2])
                eye_xy = snapped_center_xyz[:2] + normal_xy * lateral_offset
                desired_target_xy = eye_xy + line_tangent * lookahead
                snapped_target_xyz = _snap_xyz_to_local_surface(
                    corridor_surface_xyz,
                    desired_target_xy,
                    anchor_xy=snapped_center_xyz[:2],
                    tangent=line_tangent,
                    direction=1,
                )
                target_z = _road_follow_pitch_target_z(camera_height, lookahead, tilt_deg, float(snapped_center_xyz[2]))
                eye = np.array([
                    float(eye_xy[0]),
                    float(eye_xy[1]),
                    float(snapped_center_xyz[2] + camera_height),
                ], dtype=np.float64)
                target = np.array([
                    float(snapped_target_xyz[0]),
                    float(snapped_target_xyz[1]),
                    float(max(float(snapped_target_xyz[2]), target_z)),
                ], dtype=np.float64)
                view_idx = idx
                axis_suffix = axis_label or "trend"
                cam_info = _build_camera_info(
                    eye=eye,
                    target=target,
                    width=render_size,
                    height=render_size,
                    fov_deg=fov_deg,
                    uid=300_000 + candidate_rank * 10_000 + view_idx,
                    image_name=f'road_drive_{axis_suffix or "trend"}_{idx:03d}_forward.png',
                )
                meta = _build_road_follow_metadata(
                    idx=idx,
                    view_idx=view_idx,
                    direction_name='forward',
                    waypoint=snapped_center_xyz,
                    tangent=line_tangent,
                    road_surface_z=float(snapped_center_xyz[2]),
                    local_surface_xyz=local_surface_xyz,
                    eye=eye,
                    target=target,
                    desired_eye_xy=snapped_center_xyz[:2],
                    desired_target_xy=desired_target_xy,
                    camera_height=camera_height,
                    tilt_deg=tilt_deg,
                    lookahead=lookahead,
                    lateral_offset=lateral_offset,
                    path_s=float(path_s),
                    coverage=0.0,
                    centerness=0.0,
                    mode='road_drive_line',
                )
                meta["axis_label"] = axis_suffix or "trend"
                accepted = _append_valid_road_camera(
                    candidate_cam_infos,
                    candidate_metadata,
                    save_dir,
                    idx,
                    view_idx,
                    local_surface_xyz,
                    cam_info,
                    meta,
                    mask_dilation,
                )
                if accepted:
                    candidate_kept_waypoints.append(np.array([snapped_center_xyz[0], snapped_center_xyz[1], float(snapped_center_xyz[2])], dtype=np.float32))
                    candidate_tangents.append(line_tangent.astype(np.float32))

            axis_debug["accepted_cameras"] = int(len(candidate_cam_infos))
            axis_debug["kept_waypoints"] = int(len(candidate_kept_waypoints))
            drive_axis_debug.append(axis_debug)

            candidate_result = {
                "score": (
                    int(len(candidate_cam_infos)),
                    int(len(candidate_kept_waypoints)),
                    int(corridor_surface_xyz.shape[0]),
                ),
                "axis_label": axis_label or "trend",
                "cam_infos": candidate_cam_infos,
                "metadata": candidate_metadata,
                "kept_waypoints": candidate_kept_waypoints,
                "tangents": candidate_tangents,
            }
            if best_candidate is None or candidate_result["score"] > best_candidate["score"]:
                best_candidate = candidate_result

        if best_candidate is None or len(best_candidate["cam_infos"]) == 0:
            return []

        cam_infos.extend(best_candidate["cam_infos"])
        metadata.extend(best_candidate["metadata"])
        kept_waypoints.extend(best_candidate["kept_waypoints"])
        tangents_for_debug.extend(best_candidate["tangents"])
        drive_direction_info["selected_axis"] = best_candidate["axis_label"]
    else:
        backtrack = max(0.75, 0.30 * lookahead)
        view_offsets = np.linspace(-lateral_offset, lateral_offset, num_views_per_anchor, dtype=np.float32)
        longitudinal_offsets = np.linspace(-0.15 * lookahead, 0.15 * lookahead, num_views_per_anchor, dtype=np.float32)
        if num_views_per_anchor == 1:
            view_offsets = np.asarray([0.0], dtype=np.float32)
            longitudinal_offsets = np.asarray([0.0], dtype=np.float32)

        for idx, waypoint in enumerate(waypoints):
            local_surface_xyz = _filter_flat_road_surface_points(source_xyz, waypoint)
            if local_surface_xyz.shape[0] < 16:
                continue
            z_vals = local_surface_xyz[:, 2]
            z_spread = float(np.quantile(z_vals, 0.85) - np.quantile(z_vals, 0.15)) if z_vals.size > 0 else 0.0
            if z_spread > 1.25:
                continue
            tangent = _estimate_local_road_tangent(local_surface_xyz, waypoint)
            tangent_norm = float(np.linalg.norm(tangent))
            if tangent_norm < 1e-6:
                continue
            tangent = tangent / tangent_norm
            normal_xy = np.array([-tangent[1], tangent[0]], dtype=np.float32)
            road_surface_z = float(np.median(z_vals)) if z_vals.size > 0 else float(waypoint[2])
            anchor_has_camera = False
            for local_view_idx, (lat_offset, long_offset) in enumerate(zip(view_offsets, longitudinal_offsets)):
                desired_eye_xy = (
                    waypoint[:2].astype(np.float32)
                    - tangent * (backtrack - float(long_offset))
                    + normal_xy * float(lat_offset)
                )
                desired_target_xy = (
                    waypoint[:2].astype(np.float32)
                    + tangent * (lookahead + max(0.0, float(long_offset)) * 0.5)
                    + normal_xy * float(lat_offset) * 0.15
                )
                eye_xyz = _snap_xyz_to_local_surface(
                    local_surface_xyz,
                    desired_eye_xy,
                    anchor_xy=waypoint[:2].astype(np.float32),
                    tangent=tangent,
                    direction=-1,
                )
                target_xyz = _snap_xyz_to_local_surface(
                    local_surface_xyz,
                    desired_target_xy,
                    anchor_xy=waypoint[:2].astype(np.float32),
                    tangent=tangent,
                    direction=1,
                )
                target_z = _road_follow_pitch_target_z(camera_height, lookahead, tilt_deg, road_surface_z)
                eye = np.array([
                    float(eye_xyz[0]),
                    float(eye_xyz[1]),
                    float(eye_xyz[2] + camera_height),
                ], dtype=np.float64)
                target = np.array([
                    float(target_xyz[0]),
                    float(target_xyz[1]),
                    float(max(float(target_xyz[2]), target_z)),
                ], dtype=np.float64)
                view_idx = idx * 100 + local_view_idx
                cam_info = _build_camera_info(
                    eye=eye,
                    target=target,
                    width=render_size,
                    height=render_size,
                    fov_deg=fov_deg,
                    uid=300_000 + view_idx,
                    image_name=f'road_overhead_{idx:03d}_v{local_view_idx:02d}.png',
                )
                meta = _build_road_follow_metadata(
                    idx=idx,
                    view_idx=view_idx,
                    direction_name='forward',
                    waypoint=waypoint,
                    tangent=tangent,
                    road_surface_z=road_surface_z,
                    local_surface_xyz=local_surface_xyz,
                    eye=eye,
                    target=target,
                    desired_eye_xy=desired_eye_xy,
                    desired_target_xy=desired_target_xy,
                    camera_height=camera_height,
                    tilt_deg=tilt_deg,
                    lookahead=lookahead,
                    lateral_offset=float(lat_offset),
                    path_s=float(long_offset),
                    coverage=0.0,
                    centerness=0.0,
                    mode='road_follow_surface_yaw_multiview',
                )
                accepted = _append_valid_road_camera(
                    cam_infos,
                    metadata,
                    save_dir,
                    idx,
                    local_view_idx,
                    local_surface_xyz,
                    cam_info,
                    meta,
                    mask_dilation,
                )
                anchor_has_camera = anchor_has_camera or accepted
            if anchor_has_camera:
                kept_waypoints.append(np.array([waypoint[0], waypoint[1], road_surface_z], dtype=np.float32))
                tangents_for_debug.append(tangent.astype(np.float32))

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        kept_waypoints_np = np.asarray(kept_waypoints, dtype=np.float32) if kept_waypoints else np.zeros((0, 3), dtype=np.float32)
        _draw_plan_view(
            road_xyz=prior.road_xyz,
            anchors=kept_waypoints_np,
            selected_cameras=cam_infos,
            out_path=os.path.join(save_dir, 'road_overhead_plan.png'),
        )
        _draw_plan_view(
            road_xyz=prior.road_xyz,
            anchors=kept_waypoints_np,
            selected_cameras=cam_infos,
            out_path=os.path.join(save_dir, 'road_local_plan.png'),
        )
        _draw_surface_filter_view(
            road_xyz=source_xyz,
            surface_xyz=global_surface_xyz,
            anchors=kept_waypoints_np,
            tangents=tangents_for_debug,
            selected_cameras=cam_infos,
            out_path=os.path.join(save_dir, 'road_surface_filter_plan.png'),
        )
        surface_stats = {
            'source_points': int(source_xyz.shape[0]),
            'filtered_surface_points': int(global_surface_xyz.shape[0]),
            'kept_waypoints': int(len(kept_waypoints)),
            'num_cameras': int(len(cam_infos)),
            'camera_height': float(camera_height),
            'lookahead_m': float(lookahead),
            'lateral_offset_m': float(lateral_offset),
            'mode': follow_mode,
            'drive_direction_hint': _to_jsonable(drive_direction_info),
            'drive_axis_candidates': _to_jsonable(drive_axis_debug),
        }
        surface_stats.update(_to_jsonable(follow_debug_stats))
        with open(os.path.join(save_dir, 'road_surface_filter_stats.json'), 'w') as handle:
            json.dump(surface_stats, handle, indent=2)
        with open(os.path.join(save_dir, 'road_overhead_waypoints.json'), 'w') as handle:
            json.dump(metadata, handle, indent=2)

    return cam_infos

def _candidate_camera_infos(prior: RoadPrior, opt) -> List[Tuple[CameraInfo, float, int]]:
    if prior.anchors.size == 0:
        return []

    render_size = int(getattr(opt, "road_local_render_size", getattr(opt, "idu_render_size", 1024)))
    fov_deg = float(getattr(opt, "road_local_fov_deg", getattr(opt, "idu_fov_fallback", 60.0)))
    num_per_anchor = max(1, int(getattr(opt, "road_local_num_cams_per_anchor", 3)))
    elevations = [78.0, 56.0, 38.0]
    radius_multipliers = [0.9, 1.25, 1.55]
    scene_radius = max(8.0, float(prior.stats.get("scene_xy_radius", 64.0)))

    candidates: List[Tuple[CameraInfo, float, int]] = []
    for anchor_idx, anchor in enumerate(prior.anchors[: int(getattr(opt, "road_local_num_anchors", 4))]):
        local_radius = max(scene_radius * 0.06, 8.0)
        base_azimuths = np.linspace(0.0, 360.0, num=max(num_per_anchor * 2, 6), endpoint=False)
        for cand_idx, azimuth_deg in enumerate(base_azimuths):
            elevation = elevations[cand_idx % len(elevations)]
            radius = local_radius * radius_multipliers[cand_idx % len(radius_multipliers)]
            phi = math.radians(elevation)
            theta = math.radians(float(azimuth_deg))
            eye = anchor + np.array(
                [
                    radius * math.cos(theta) * math.cos(phi),
                    radius * math.sin(theta) * math.cos(phi),
                    radius * math.sin(phi),
                ],
                dtype=np.float64,
            )
            cam_info = _build_camera_info(
                eye=eye,
                target=anchor.astype(np.float64),
                width=render_size,
                height=render_size,
                fov_deg=fov_deg,
                uid=200_000 + anchor_idx * 100 + cand_idx,
                image_name=f"road_local_a{anchor_idx:02d}_c{cand_idx:02d}.png",
            )
            candidates.append((cam_info, elevation, anchor_idx))
    return candidates


def propose_road_local_camera_infos(prior: RoadPrior, scene, opt, save_dir: Optional[str] = None) -> List[CameraInfo]:
    candidates = _candidate_camera_infos(prior, opt)
    if not candidates:
        return []

    train_centers = []
    for cam in scene.getTrainCameras():
        train_centers.append(cam.camera_center.detach().cpu().numpy())
    train_centers = np.asarray(train_centers, dtype=np.float32) if train_centers else np.zeros((0, 3), dtype=np.float32)

    selected_meta: List[Tuple[float, CameraInfo, int]] = []
    num_per_anchor = max(1, int(getattr(opt, "road_local_num_cams_per_anchor", 3)))
    dilation = int(getattr(opt, "road_local_mask_dilation", 10))
    novelty_scale = max(1.0, float(prior.stats.get("scene_xy_radius", 64.0)))

    for cam_info, elevation, anchor_idx in candidates:
        road_mask = project_road_mask(prior, cam_info, dilation_px=dilation)
        coverage = float(road_mask.mean())
        if coverage <= 0.005:
            continue

        ys, xs = np.where(road_mask)
        centroid = np.array([xs.mean(), ys.mean()], dtype=np.float32)
        width, height = _camera_dims(cam_info)
        center = np.array([width / 2.0, height / 2.0], dtype=np.float32)
        centerness = float(1.0 - np.clip(np.linalg.norm(centroid - center) / max(width, height), 0.0, 1.0))

        rot = np.asarray(cam_info.R, dtype=np.float64).reshape(3, 3)
        trans = np.asarray(cam_info.T, dtype=np.float64).reshape(3)
        cam_center = (-rot.T @ trans).astype(np.float32)
        if len(train_centers) > 0:
            min_dist = float(np.linalg.norm(train_centers - cam_center[None, :], axis=1).min())
        else:
            min_dist = novelty_scale
        novelty = float(np.clip(min_dist / novelty_scale, 0.0, 1.0))
        perspective = float(np.clip(1.0 - abs(elevation - 55.0) / 55.0, 0.0, 1.0))
        score = 0.55 * coverage + 0.20 * centerness + 0.15 * novelty + 0.10 * perspective
        selected_meta.append((score, cam_info, anchor_idx))

    final_infos: List[CameraInfo] = []
    for anchor_idx in range(min(int(getattr(opt, "road_local_num_anchors", 4)), len(prior.anchors))):
        anchor_candidates = [item for item in selected_meta if item[2] == anchor_idx]
        anchor_candidates.sort(key=lambda item: item[0], reverse=True)
        final_infos.extend([item[1] for item in anchor_candidates[:num_per_anchor]])

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        _draw_plan_view(
            road_xyz=prior.road_xyz,
            anchors=prior.anchors,
            selected_cameras=final_infos,
            out_path=os.path.join(save_dir, "road_local_plan.png"),
        )
        with open(os.path.join(save_dir, "road_local_candidates.json"), "w") as handle:
            json.dump(
                [
                    {
                        "image_name": cam.image_name,
                        "score": float(score),
                        "anchor_idx": int(anchor_idx),
                    }
                    for score, cam, anchor_idx in sorted(selected_meta, key=lambda item: item[0], reverse=True)
                ],
                handle,
                indent=2,
            )
    return final_infos
