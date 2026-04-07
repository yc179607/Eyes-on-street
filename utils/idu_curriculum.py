import json
import math
import os
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

from scene import GaussianModel, Scene


PLOT_SAMPLE_SIZE = 20000
STATS_SAMPLE_SIZE = 250000


def _as_float_list(values) -> List[float]:
    return [float(v) for v in values]


def _quantile_dict(values, quantiles=(0.10, 0.25, 0.35, 0.50, 0.70, 0.75, 0.90)) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        result = {f"q{int(q * 100):02d}": 0.0 for q in quantiles}
        result.update({"mean": 0.0, "min": 0.0, "max": 0.0})
        return result

    result = {f"q{int(q * 100):02d}": float(np.quantile(arr, q)) for q in quantiles}
    result.update(
        {
            "mean": float(arr.mean()),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    )
    return result


def _smoothstep(t: float) -> float:
    t = float(np.clip(t, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return (1.0 - t) * float(a) + t * float(b)


def _clip(value: float, low: float, high: float) -> float:
    return float(np.clip(value, low, high))


def _safe_angle_from_height(center_z: float, absolute_z: float, radius: float, fallback: float) -> float:
    radius = max(float(radius), 1.0e-6)
    ratio = (float(absolute_z) - float(center_z)) / radius
    ratio = float(np.clip(ratio, -0.999, 0.999))
    angle = math.degrees(math.asin(ratio))
    if not math.isfinite(angle):
        return float(fallback)
    return float(angle)


def _sample_points(points: np.ndarray, max_points: int) -> np.ndarray:
    if points.shape[0] <= max_points:
        return points
    rng = np.random.default_rng(0)
    indices = rng.choice(points.shape[0], size=max_points, replace=False)
    return points[indices]


def _load_scene_from_checkpoint(dataset, checkpoint_path: str):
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
    return gaussians, scene, first_iter


@torch.no_grad()
def extract_adaptive_idu_scene_stats(dataset, checkpoint_path: str) -> Dict[str, Any]:
    gaussians, scene, first_iter = _load_scene_from_checkpoint(dataset, checkpoint_path)
    xyz = gaussians.get_xyz.detach().cpu().numpy().astype(np.float64)
    xyz_for_stats = _sample_points(xyz, STATS_SAMPLE_SIZE)

    bounds_q05 = np.quantile(xyz_for_stats, 0.05, axis=0)
    bounds_q95 = np.quantile(xyz_for_stats, 0.95, axis=0)
    scene_center = np.array(
        [
            0.5 * (bounds_q05[0] + bounds_q95[0]),
            0.5 * (bounds_q05[1] + bounds_q95[1]),
            np.quantile(xyz_for_stats[:, 2], 0.50),
        ],
        dtype=np.float64,
    )

    point_xy = xyz_for_stats[:, :2] - scene_center[:2]
    point_xy_radius = np.linalg.norm(point_xy, axis=1)
    point_xy_plot = _sample_points(xyz[:, :2], PLOT_SAMPLE_SIZE)

    train_cameras = scene.getTrainCameras().copy()
    cam_centers = []
    for cam in train_cameras:
        center = cam.camera_center
        if isinstance(center, torch.Tensor):
            center = center.detach().cpu().numpy()
        cam_centers.append(np.asarray(center, dtype=np.float64).reshape(3))
    cam_centers = np.stack(cam_centers, axis=0)
    cam_xy = cam_centers[:, :2] - scene_center[:2]
    cam_xy_radius = np.linalg.norm(cam_xy, axis=1)
    cam_dist_3d = np.linalg.norm(cam_centers - scene_center[None, :], axis=1)
    cam_rel_z = cam_centers[:, 2] - scene_center[2]
    cam_elevation_deg = np.degrees(np.arctan2(np.maximum(cam_rel_z, 0.0), np.maximum(cam_xy_radius, 1.0e-6)))

    stats = {
        "checkpoint_path": checkpoint_path,
        "checkpoint_iteration": int(first_iter),
        "point_count": int(gaussians.get_xyz.shape[0]),
        "scene_center": _as_float_list(scene_center),
        "cameras_extent": float(scene.cameras_extent),
        "point_bounds_q05": _as_float_list(bounds_q05),
        "point_bounds_q95": _as_float_list(bounds_q95),
        "scene_xy_size": _as_float_list(bounds_q95[:2] - bounds_q05[:2]),
        "scene_z_size": float(bounds_q95[2] - bounds_q05[2]),
        "scene_xy_diag": float(np.linalg.norm(bounds_q95[:2] - bounds_q05[:2])),
        "scene_xy_radius": float(np.quantile(point_xy_radius, 0.90)),
        "point_xy_radius": _quantile_dict(point_xy_radius),
        "camera_stats": {
            "count": int(cam_centers.shape[0]),
            "z": _quantile_dict(cam_centers[:, 2]),
            "rel_z": _quantile_dict(cam_rel_z),
            "xy_radius": _quantile_dict(cam_xy_radius),
            "dist_3d": _quantile_dict(cam_dist_3d),
            "elevation_deg": _quantile_dict(cam_elevation_deg),
        },
        "_plot": {
            "point_xy": point_xy_plot.tolist(),
            "camera_xy": cam_centers[:, :2].tolist(),
        },
    }

    del scene
    del gaussians
    torch.cuda.empty_cache()
    return stats


def build_idu_targets(scene_center, grid_size: int, width: float, height: float, target_z: float = None):
    scene_center = np.asarray(scene_center, dtype=np.float64).reshape(3)
    target_z = float(scene_center[2] if target_z is None else target_z)
    xs = np.linspace(scene_center[0] - width / 2.0, scene_center[0] + width / 2.0, grid_size + 2)[1:-1]
    ys = np.linspace(scene_center[1] - height / 2.0, scene_center[1] + height / 2.0, grid_size + 2)[1:-1]
    xx, yy = np.meshgrid(xs, ys)
    zz = np.full_like(xx, target_z, dtype=np.float64)
    return np.stack([xx, yy, zz], axis=-1).reshape(-1, 3).tolist()


def build_adaptive_idu_episode(stats: Dict[str, Any], opt, episode_idx: int, total_episodes: int) -> Dict[str, Any]:
    progress = 0.0 if total_episodes <= 1 else episode_idx / float(total_episodes - 1)
    eased = _smoothstep(progress)
    direction = str(getattr(opt, "idu_adaptive_direction", "low_to_high")).strip().lower()
    if direction not in {"low_to_high", "high_to_low"}:
        direction = "low_to_high"
    trajectory_t = eased if direction == "low_to_high" else (1.0 - eased)

    center = np.asarray(stats["scene_center"], dtype=np.float64)
    camera_stats = stats["camera_stats"]
    camera_elev = camera_stats["elevation_deg"]
    camera_z = camera_stats["z"]
    camera_dist = camera_stats["dist_3d"]
    point_radius = stats["point_xy_radius"]
    scene_xy_radius = max(float(stats["scene_xy_radius"]), 1.0e-3)
    scene_xy_diag = max(float(stats["scene_xy_diag"]), 1.0e-3)
    scene_z_size = max(float(stats["scene_z_size"]), 1.0e-3)

    typical_elev = camera_elev["q50"]
    upper_elev = camera_elev["q75"]
    start_elev = _clip(min(typical_elev * 0.72, typical_elev - 12.0), 20.0, 55.0)

    start_radius = max(
        point_radius["q70"] * 1.05,
        scene_xy_radius * 0.65,
        camera_dist["q35"] * 0.85,
    )
    start_radius_low = max(scene_xy_radius * 0.35, 1.0e-3)
    start_radius_high = max(scene_xy_radius * 1.10, camera_dist["q50"] * 0.95, start_radius)
    start_radius_cap = float(getattr(opt, "idu_adaptive_start_radius_cap", -1.0))
    if start_radius_cap > 0:
        start_radius_high = min(start_radius_high, start_radius_cap)
    start_radius = _clip(start_radius, start_radius_low, max(start_radius_low, start_radius_high))

    height_iqr = max(camera_z["q75"] - camera_z["q25"], 1.0e-3)
    height_margin = max(0.10 * height_iqr, 1.0e-3)
    start_z_min = camera_z["q25"] + 0.25 * height_margin
    start_z_max = camera_z["q50"] - 0.75 * height_margin
    start_elev_target = float(getattr(opt, "idu_adaptive_start_elevation_target", -1.0))
    if start_elev_target > 0:
        start_elev = _clip(start_elev_target, 5.0, 85.0)
    else:
        start_elev_min = 5.0
        start_elev_max = 85.0
        if start_z_max > start_z_min:
            start_elev_min = _safe_angle_from_height(center[2], start_z_min, start_radius, start_elev)
            start_elev_max = _safe_angle_from_height(center[2], start_z_max, start_radius, start_elev)
            if start_elev_max > start_elev_min:
                start_elev = _clip(start_elev, start_elev_min, start_elev_max)

    end_radius_upper = max(scene_xy_radius * 1.8, camera_dist["q90"] * 1.2, start_radius * 1.25)
    end_radius = max(
        point_radius["q90"] * 1.25,
        scene_xy_radius * 1.15,
        camera_dist["q75"] * 1.05,
        start_radius * 1.15,
    )
    end_radius = _clip(end_radius, start_radius * 1.10, end_radius_upper)

    end_elev = _clip(max(upper_elev + 4.0, typical_elev * 1.05, start_elev + 12.0), start_elev + 8.0, 85.0)
    end_z_min = max(camera_z["q50"] + 0.5 * height_margin, camera_z["q75"])
    end_elev = max(end_elev, _safe_angle_from_height(center[2], end_z_min, end_radius, end_elev))
    end_elev = _clip(end_elev, start_elev + 8.0, 85.0)

    elevation_max = float(getattr(opt, "idu_adaptive_elevation_max", -1.0))
    if elevation_max > 0:
        start_elev = min(start_elev, elevation_max)
        end_elev = min(end_elev, elevation_max)
        if end_elev < start_elev:
            end_elev = start_elev

    radius = _lerp(start_radius, end_radius, trajectory_t)
    elevation = _lerp(start_elev, end_elev, trajectory_t)

    orbit_xy_radius_limit = None
    orbit_xy_radius_ratio = float(getattr(opt, "idu_adaptive_orbit_xy_radius_ratio", -1.0))
    if orbit_xy_radius_ratio > 0:
        orbit_xy_radius_limit = max(scene_xy_radius * orbit_xy_radius_ratio, 1.0e-3)

    orbit_xy_diameter_ratio_cap = float(getattr(opt, "idu_adaptive_orbit_xy_diameter_ratio_cap", -1.0))
    if orbit_xy_diameter_ratio_cap > 0:
        diameter_limit = max(scene_xy_diag * orbit_xy_diameter_ratio_cap, 1.0e-3)
        orbit_xy_radius_limit = (
            diameter_limit
            if orbit_xy_radius_limit is None
            else min(orbit_xy_radius_limit, diameter_limit)
        )

    if orbit_xy_radius_limit is not None:
        cos_elev = max(math.cos(math.radians(elevation)), 1.0e-3)
        radius = min(radius, orbit_xy_radius_limit / cos_elev)

    if getattr(opt, "idu_adaptive_target_grid", False):
        target_scale = _lerp(opt.idu_adaptive_target_scale_min, opt.idu_adaptive_target_scale_max, trajectory_t)
        target_grid_width = max(float(stats["scene_xy_size"][0]) * target_scale, 1.0e-3)
        target_grid_height = max(float(stats["scene_xy_size"][1]) * target_scale, 1.0e-3)
    else:
        target_grid_width = float(opt.idu_grid_width)
        target_grid_height = float(opt.idu_grid_height)

    azimuth_span_deg = 360.0
    theta_jitter_deg = 0.0
    azimuth_start_deg = 0.0
    if getattr(opt, "idu_adaptive_orbit_diversity", False):
        azimuth_span_deg = _lerp(opt.idu_adaptive_min_azimuth_span, 360.0, trajectory_t)
        theta_jitter_deg = _lerp(0.0, opt.idu_adaptive_max_theta_jitter_deg, trajectory_t)
        if azimuth_span_deg < 359.5:
            azimuth_start_deg = -0.5 * azimuth_span_deg

    orbit_xy_radius = radius * math.cos(math.radians(elevation))
    camera_height = center[2] + radius * math.sin(math.radians(elevation))

    height_offset_min = float(getattr(opt, "idu_adaptive_height_scene_z_offset_min", -1.0))
    height_offset_max = float(getattr(opt, "idu_adaptive_height_scene_z_offset_max", -1.0))
    height_override_enabled = height_offset_min >= 0.0 and height_offset_max >= 0.0
    if height_override_enabled:
        low_offset = min(height_offset_min, height_offset_max)
        high_offset = max(height_offset_min, height_offset_max)
        low_camera_height = scene_z_size + low_offset
        high_camera_height = scene_z_size + high_offset
        camera_height = _lerp(low_camera_height, high_camera_height, trajectory_t)
        orbit_xy_radius = max(float(orbit_xy_radius), 1.0e-3)
        rel_z = float(camera_height - center[2])
        radius = math.sqrt(orbit_xy_radius * orbit_xy_radius + rel_z * rel_z)
        elevation = _safe_angle_from_height(center[2], camera_height, orbit_xy_radius, elevation)

    return {
        "episode_index": int(episode_idx + 1),
        "num_episodes": int(total_episodes),
        "progress": round(float(progress), 6),
        "elevation": round(float(elevation), 4),
        "radius": round(float(radius), 4),
        "orbit_xy_radius": round(float(orbit_xy_radius), 4),
        "camera_height": round(float(camera_height), 4),
        "target_grid_width": round(float(target_grid_width), 4),
        "target_grid_height": round(float(target_grid_height), 4),
        "grid_size": int(opt.idu_grid_size),
        "scene_center": _as_float_list(center),
        "scene_xy_diag": round(float(scene_xy_diag), 4),
        "scene_z_size": round(float(scene_z_size), 4),
        "orbit_xy_radius_limit": (
            round(float(orbit_xy_radius_limit), 4) if orbit_xy_radius_limit is not None else None
        ),
        "camera_height_mode": "scene_z_size_offset" if height_override_enabled else "radius_elevation",
        "azimuth_span_deg": round(float(azimuth_span_deg), 4),
        "azimuth_start_deg": round(float(azimuth_start_deg), 4),
        "theta_jitter_deg": round(float(theta_jitter_deg), 4),
    }


def print_adaptive_idu_scene_stats(stats: Dict[str, Any]):
    camera_stats = stats["camera_stats"]
    print("===== Adaptive IDU Scene Stats =====")
    print(f"Checkpoint iteration: {stats['checkpoint_iteration']}")
    print(f"Scene center: {stats['scene_center']}")
    print(f"Point-cloud bounds q05/q95: {stats['point_bounds_q05']} -> {stats['point_bounds_q95']}")
    print(f"Scene XY size: {stats['scene_xy_size']} | XY diag: {stats['scene_xy_diag']:.4f} | XY radius(q90): {stats['scene_xy_radius']:.4f}")
    print(
        "Train camera Z stats: "
        f"q25={camera_stats['z']['q25']:.4f}, q50={camera_stats['z']['q50']:.4f}, q75={camera_stats['z']['q75']:.4f}, q90={camera_stats['z']['q90']:.4f}"
    )
    print(
        "Train camera distance stats: "
        f"q35={camera_stats['dist_3d']['q35']:.4f}, q50={camera_stats['dist_3d']['q50']:.4f}, q75={camera_stats['dist_3d']['q75']:.4f}, q90={camera_stats['dist_3d']['q90']:.4f}"
    )
    print(
        "Train camera elevation stats: "
        f"q25={camera_stats['elevation_deg']['q25']:.4f}, q50={camera_stats['elevation_deg']['q50']:.4f}, q75={camera_stats['elevation_deg']['q75']:.4f}"
    )
    print("====================================")


def print_adaptive_idu_episode(episode: Dict[str, Any]):
    print("===== Adaptive IDU Episode =====")
    print(
        f"Episode {episode['episode_index']}/{episode['num_episodes']} | "
        f"elevation={episode['elevation']:.4f} | radius={episode['radius']:.4f} | "
        f"camera_height={episode['camera_height']:.4f} | orbit_xy_radius={episode['orbit_xy_radius']:.4f}"
    )
    if episode.get("orbit_xy_radius_limit") is not None:
        print(
            f"Orbit cap: {episode['orbit_xy_radius_limit']:.4f} | "
            f"height_mode={episode.get('camera_height_mode', 'radius_elevation')}"
        )
    print(
        f"Target grid: {episode['grid_size']}x{episode['grid_size']} over "
        f"width={episode['target_grid_width']:.4f}, height={episode['target_grid_height']:.4f} centered at {episode['scene_center']}"
    )
    print(
        f"Orbit diversity: azimuth_span={episode['azimuth_span_deg']:.4f}, "
        f"azimuth_start={episode['azimuth_start_deg']:.4f}, theta_jitter={episode['theta_jitter_deg']:.4f}"
    )
    print("================================")


def _serialize_episode_records(episode_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    payload = {"episodes": []}
    for record in episode_records:
        stats = {k: v for k, v in record["scene_stats"].items() if k != "_plot"}
        payload["episodes"].append(
            {
                "checkpoint_in": record.get("checkpoint_in"),
                "checkpoint_out": record.get("checkpoint_out"),
                "scene_stats": stats,
                "episode": record["episode"],
            }
        )
    return payload


def _save_adaptive_plot(output_path: str, latest_stats: Dict[str, Any], episode_records: List[Dict[str, Any]]):
    plot_payload = latest_stats.get("_plot", {})
    point_xy = np.asarray(plot_payload.get("point_xy", []), dtype=np.float64)
    camera_xy = np.asarray(plot_payload.get("camera_xy", []), dtype=np.float64)
    center = np.asarray(latest_stats["scene_center"], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8, 8))
    if point_xy.size > 0:
        ax.scatter(point_xy[:, 0], point_xy[:, 1], s=1, c='tab:gray', alpha=0.12, label='Gaussian XY sample')
    if camera_xy.size > 0:
        ax.scatter(camera_xy[:, 0], camera_xy[:, 1], s=18, c='tab:blue', alpha=0.8, label='Train cameras')

    colors = plt.cm.viridis(np.linspace(0.15, 0.95, len(episode_records))) if episode_records else []
    for idx, record in enumerate(episode_records):
        episode = record["episode"]
        color = colors[idx]
        targets = np.asarray(
            build_idu_targets(
                episode["scene_center"],
                episode["grid_size"],
                episode["target_grid_width"],
                episode["target_grid_height"],
                target_z=episode["scene_center"][2],
            ),
            dtype=np.float64,
        )
        if targets.size > 0:
            ax.scatter(targets[:, 0], targets[:, 1], s=28, color=color, alpha=0.85)
        circle = plt.Circle(
            (episode["scene_center"][0], episode["scene_center"][1]),
            episode["orbit_xy_radius"],
            fill=False,
            linestyle='--',
            linewidth=1.6,
            color=color,
            alpha=0.95,
        )
        ax.add_patch(circle)
        ax.text(
            episode["scene_center"][0] + episode["orbit_xy_radius"],
            episode["scene_center"][1],
            f"E{episode['episode_index']}",
            color=color,
            fontsize=9,
            va='bottom',
        )

    ax.scatter([center[0]], [center[1]], marker='x', c='black', s=90, label='Scene center')
    ax.set_title('Adaptive IDU Curriculum (Top View)')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, alpha=0.25)
    ax.legend(loc='best')
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_adaptive_idu_debug_bundle(output_dir: str, episode_records: List[Dict[str, Any]]):
    if not episode_records:
        return

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, 'adaptive_curriculum.json')
    plot_path = os.path.join(output_dir, 'adaptive_curriculum_topdown.png')

    payload = _serialize_episode_records(episode_records)
    with open(json_path, 'w') as f:
        json.dump(payload, f, indent=2)

    latest_stats = episode_records[-1]['scene_stats']
    _save_adaptive_plot(plot_path, latest_stats, episode_records)
