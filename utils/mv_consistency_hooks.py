from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch

from utils.mv_consistency import compute_gaussian_score_skyfall, sampling_cameras_skyfall


def select_mv_consistency_cameras(
    scene: Any,
    opt: Any,
    include_idu: bool = False,
    extra_cameras: Optional[Sequence[Any]] = None,
) -> List[Any]:
    """Collect candidate cameras for multi-view consistency scoring.
    统一收集用于 consistency 统计的相机集合，可选择是否包含 IDU 相机和额外相机"""
    cameras = list(scene.getTrainCameras())
    if include_idu and hasattr(scene, "getTrainIDUCameras"):
        cameras.extend(list(scene.getTrainIDUCameras()))
    if extra_cameras:
        cameras.extend(list(extra_cameras))
    return cameras


def run_mv_consistency_densify(
    scene: Any,
    gaussians: Any,
    pipe: Any,
    bg: torch.Tensor,
    dataset: Any,
    opt: Any,
    radii: torch.Tensor,
    max_screen_size: Optional[int],
    extra_cameras: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Execute one FastGS-style mv-consistency densify step via a hook wrapper."""
    candidate_cameras = select_mv_consistency_cameras(
        scene,
        opt,
        include_idu=getattr(opt, "mv_consistency_use_idu_cameras", False),
        extra_cameras=extra_cameras if getattr(opt, "mv_consistency_use_extra_cameras", False) else None,
    )
    sampled_cameras = sampling_cameras_skyfall(
        candidate_cameras,
        getattr(opt, "mv_consistency_num_cams", 10),
    )
    importance_score, pruning_score, debug_info = compute_gaussian_score_skyfall(
        sampled_cameras,
        gaussians,
        pipe,
        bg,
        dataset,
        opt,
    )

    if not hasattr(gaussians, "densify_and_prune_mv_consistency"):
        raise RuntimeError(
            "GaussianModel is missing `densify_and_prune_mv_consistency`. "
            "Add the model-side method before enabling mv consistency densify."
        )

    gaussians.densify_and_prune_mv_consistency(
        max_grad=opt.densify_grad_threshold,
        min_opacity=0.005,
        extent=scene.cameras_extent,
        max_screen_size=max_screen_size,
        importance_score=importance_score,
        pruning_score=pruning_score,
        importance_thresh=getattr(opt, "mv_consistency_importance_thresh", 5),
        prune_budget_ratio=getattr(opt, "mv_consistency_prune_budget_ratio", 0.5),
    )

    return {
        "importance_score": importance_score,
        "pruning_score": pruning_score,
        "sampled_cameras": [getattr(cam, "image_name", "unknown") for cam in sampled_cameras],
        "debug_info": debug_info,
    }


def run_mv_consistency_final_prune(
    scene: Any,
    gaussians: Any,
    pipe: Any,
    bg: torch.Tensor,
    dataset: Any,
    opt: Any,
    extra_cameras: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Execute one optional mv-consistency final prune pass."""
    candidate_cameras = select_mv_consistency_cameras(
        scene,
        opt,
        include_idu=getattr(opt, "mv_consistency_use_idu_cameras", False),
        extra_cameras=extra_cameras if getattr(opt, "mv_consistency_use_extra_cameras", False) else None,
    )
    sampled_cameras = sampling_cameras_skyfall(
        candidate_cameras,
        getattr(opt, "mv_consistency_num_cams", 10),
    )
    _, pruning_score, debug_info = compute_gaussian_score_skyfall(
        sampled_cameras,
        gaussians,
        pipe,
        bg,
        dataset,
        opt,
    )

    if not hasattr(gaussians, "final_prune_mv_consistency"):
        raise RuntimeError(
            "GaussianModel is missing `final_prune_mv_consistency`. "
            "Add the model-side method before enabling mv consistency final prune."
        )

    gaussians.final_prune_mv_consistency(
        min_opacity=0.1,
        pruning_score=pruning_score,
        score_thresh=getattr(opt, "mv_consistency_final_prune_score_thresh", 0.9),
    )

    return {
        "pruning_score": pruning_score,
        "sampled_cameras": [getattr(cam, "image_name", "unknown") for cam in sampled_cameras],
        "debug_info": debug_info,
    }


__all__ = [
    "select_mv_consistency_cameras",
    "run_mv_consistency_densify",
    "run_mv_consistency_final_prune",
]
