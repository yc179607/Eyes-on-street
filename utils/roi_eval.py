from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from utils.graphics_utils import focal2fov
from utils.road_preserve import _overlay_mask, _project_xyz_mask


@dataclass(frozen=True)
class SceneROIConfig:
    scene_name: str
    camera_path: Path
    roi_prior_path: Path


@dataclass(frozen=True)
class EvalCameraInfo:
    uid: int
    R: np.ndarray
    T: np.ndarray
    FovY: float
    FovX: float
    cx: float
    cy: float
    width: int
    height: int


def _three_js_perspective_camera_focal_length(fov_deg: float, image_height: int) -> float:
    pp_h = image_height / 2.0
    return float(pp_h / np.tan(np.deg2rad(float(fov_deg)) / 2.0))


def load_scene_roi_configs(config_path: str | Path) -> Dict[str, SceneROIConfig]:
    config_path = Path(config_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    entries = raw.get("scenes", raw)
    if not isinstance(entries, Mapping):
        raise ValueError(f"ROI config must be a dict keyed by scene name, got {type(entries)!r}")

    configs: Dict[str, SceneROIConfig] = {}
    for scene_name, entry in entries.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"ROI config entry for {scene_name} must be a dict")
        camera_path = Path(str(entry["camera_path"]))
        roi_prior_path = Path(str(entry["roi_prior_path"]))
        configs[str(scene_name)] = SceneROIConfig(
            scene_name=str(scene_name),
            camera_path=camera_path,
            roi_prior_path=roi_prior_path,
        )
    return configs


def _resolve_prior_npz_path(prior_path: str | Path) -> Path:
    prior_path = Path(prior_path)
    if prior_path.is_dir():
        for candidate in (prior_path / "roi_prior.npz", prior_path / "road_prior.npz"):
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"missing roi_prior.npz or road_prior.npz under {prior_path}")
    if not prior_path.exists():
        raise FileNotFoundError(f"missing ROI prior {prior_path}")
    return prior_path


def _stack_unique_by_id(ids: np.ndarray, xyz: np.ndarray) -> Dict[int, np.ndarray]:
    result: Dict[int, np.ndarray] = {}
    for point_id, point_xyz in zip(ids.tolist(), xyz):
        result[int(point_id)] = np.asarray(point_xyz, dtype=np.float32)
    return result


def load_roi_xyz(prior_path: str | Path) -> np.ndarray:
    npz_path = _resolve_prior_npz_path(prior_path)
    with np.load(npz_path) as data:
        if "roi_xyz" in data:
            roi_xyz = np.asarray(data["roi_xyz"], dtype=np.float32)
            if roi_xyz.ndim != 2 or roi_xyz.shape[1] != 3:
                raise ValueError(f"roi_xyz must have shape [N, 3], got {roi_xyz.shape}")
            return roi_xyz

        road_xyz = np.asarray(data["road_xyz"], dtype=np.float32) if "road_xyz" in data else np.zeros((0, 3), dtype=np.float32)
        lane_xyz = np.asarray(data["lane_xyz"], dtype=np.float32) if "lane_xyz" in data else np.zeros((0, 3), dtype=np.float32)

        if road_xyz.size == 0 and lane_xyz.size == 0:
            raise ValueError(f"ROI prior {npz_path} does not contain roi_xyz or road/lane xyz arrays")

        road_ids = np.asarray(data["road_point_ids"], dtype=np.int64) if "road_point_ids" in data else None
        lane_ids = np.asarray(data["lane_point_ids"], dtype=np.int64) if "lane_point_ids" in data else None

        if road_ids is not None and road_ids.shape[0] == road_xyz.shape[0]:
            union = _stack_unique_by_id(road_ids, road_xyz)
            if lane_ids is not None and lane_ids.shape[0] == lane_xyz.shape[0]:
                for point_id, point_xyz in _stack_unique_by_id(lane_ids, lane_xyz).items():
                    union.setdefault(point_id, point_xyz)
            elif lane_xyz.size > 0:
                next_id = max(union.keys(), default=-1) + 1
                for offset, point_xyz in enumerate(lane_xyz):
                    union[next_id + offset] = np.asarray(point_xyz, dtype=np.float32)
            return np.stack(list(union.values()), axis=0).astype(np.float32)

        arrays = [arr for arr in (road_xyz, lane_xyz) if arr.size > 0]
        roi_xyz = np.concatenate(arrays, axis=0).astype(np.float32)
        return np.unique(roi_xyz, axis=0)


def load_camera_path(camera_path: str | Path | Mapping[str, object]) -> Mapping[str, object]:
    if isinstance(camera_path, Mapping):
        return camera_path
    return json.loads(Path(camera_path).read_text(encoding="utf-8"))


def get_camera_infos_from_path(camera_path: str | Path | Mapping[str, object]) -> List[EvalCameraInfo]:
    camera_path = load_camera_path(camera_path)
    image_height = int(camera_path["render_height"])
    image_width = int(camera_path["render_width"])

    cam_infos: List[EvalCameraInfo] = []
    for idx, camera in enumerate(camera_path["camera_path"]):
        c2w = np.asarray(camera["camera_to_world"], dtype=np.float64).reshape((4, 4)).copy()
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        focal_length = _three_js_perspective_camera_focal_length(float(camera["fov"]), image_height)

        cam_infos.append(
            EvalCameraInfo(
                uid=idx,
                R=np.transpose(w2c[:3, :3]),
                T=w2c[:3, 3],
                FovY=float(focal2fov(focal_length, image_height)),
                FovX=float(focal2fov(focal_length, image_width)),
                cx=float(camera.get("cx", 0.0)),
                cy=float(camera.get("cy", 0.0)),
                width=image_width,
                height=image_height,
            )
        )
    return cam_infos


def sample_camera_infos(camera_path: str | Path | Mapping[str, object], num_frames: int) -> Tuple[np.ndarray, List[EvalCameraInfo]]:
    cam_infos = get_camera_infos_from_path(camera_path)
    if not cam_infos:
        return np.zeros((0,), dtype=np.int32), []

    indices = np.linspace(0, len(cam_infos) - 1, num_frames, endpoint=False, dtype=int)
    sampled = [cam_infos[int(idx)] for idx in indices.tolist()]
    return indices.astype(np.int32), sampled


def project_sampled_roi_masks(
    camera_path: str | Path | Mapping[str, object],
    roi_xyz: np.ndarray,
    num_frames: int,
    dilation_px: int = 8,
    max_points: int = 25000,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    indices, sampled_cameras = sample_camera_infos(camera_path, num_frames)
    masks = [
        _project_xyz_mask(roi_xyz, camera, dilation_px=dilation_px, max_points=max_points)
        for camera in sampled_cameras
    ]
    return indices, masks


def overlay_roi_mask(image: np.ndarray, mask: np.ndarray, color: Sequence[int] = (255, 64, 64), alpha: float = 0.4) -> np.ndarray:
    return _overlay_mask(image, mask, tuple(int(v) for v in color), alpha=float(alpha))
