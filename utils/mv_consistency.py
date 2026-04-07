from __future__ import annotations

import inspect
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from fused_ssim import fused_ssim

from gaussian_renderer import render
from utils.loss_utils import l1_loss


def sampling_cameras_skyfall(cameras: Sequence[Any], num_cams: int) -> List[Any]:
    """Return a random camera subset without mutating the input sequence."""
    if not cameras:
        return []
    sample_count = min(max(int(num_cams), 1), len(cameras))
    if sample_count == len(cameras):
        return list(cameras)
    return random.sample(list(cameras), sample_count)


def masked_render_and_gt(viewpoint_cam: Any, render_image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Apply Skyfall-style supervision mask to render/GT if available.
    把 Skyfall-GS 的 original_mask 施加到 render 和 GT 上，保证 consistency 统计遵循 Skyfall 现有监督方式"""
    gt_image = viewpoint_cam.original_image.cuda()
    mask = getattr(viewpoint_cam, "original_mask", None)
    if mask is None:
        return render_image, gt_image, None
    mask = mask.cuda()
    return mask * render_image, mask * gt_image, mask


def build_metric_map(
    render_image: torch.Tensor,
    gt_image: torch.Tensor,
    loss_thresh: float,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build a flattened binary metric map from normalized per-pixel L1 error."""
    per_pixel_l1 = torch.mean(torch.abs(render_image - gt_image), dim=0).detach()

    if mask is not None:
        valid_mask = mask.squeeze(0).bool()
    else:
        valid_mask = torch.ones_like(per_pixel_l1, dtype=torch.bool)

    metric_map = torch.zeros_like(per_pixel_l1, dtype=torch.int)
    valid_values = per_pixel_l1[valid_mask]
    if valid_values.numel() == 0:
        return metric_map.reshape(-1)

    value_min = valid_values.min()
    value_max = valid_values.max()
    denom = value_max - value_min
    if torch.abs(denom) < 1e-12:
        normalized = torch.zeros_like(per_pixel_l1)
    else:
        normalized = (per_pixel_l1 - value_min) / denom

    metric_map[valid_mask] = (normalized[valid_mask] > loss_thresh).int()
    return metric_map.reshape(-1)


def compute_photometric_loss_skyfall(
    render_image: torch.Tensor,
    gt_image: torch.Tensor,
    lambda_dssim: float,
) -> torch.Tensor:
    """Match Skyfall/FastGS style photometric loss for scoring only.
    用 L1 + DSSIM 计算一张视角图的 photometric loss，作为 pruning_score 的加权项"""
    l1_value = l1_loss(render_image, gt_image)
    ssim_value = fused_ssim(render_image.unsqueeze(0), gt_image.unsqueeze(0))
    return (1.0 - lambda_dssim) * l1_value + lambda_dssim * (1.0 - ssim_value)


def normalize_pruning_score(score_tensor: torch.Tensor) -> torch.Tensor:
    """Normalize per-Gaussian score to [0, 1]."""
    score_tensor = score_tensor.float()
    score_min = score_tensor.min()
    score_max = score_tensor.max()
    denom = score_max - score_min
    if torch.abs(denom) < 1e-12:
        return torch.zeros_like(score_tensor)
    return (score_tensor - score_min) / denom


def _renderer_supports_mv_consistency(render_fn: Any) -> bool:
    parameters = inspect.signature(render_fn).parameters
    return "metric_map" in parameters and "get_flag" in parameters


def _render_skyfall(
    render_fn: Any,
    viewpoint_cam: Any,
    gaussians: Any,
    pipe: Any,
    bg: torch.Tensor,
    dataset: Any,
    metric_map: Optional[torch.Tensor] = None,
    get_flag: Optional[bool] = None,
) -> Dict[str, torch.Tensor]:
    kwargs: Dict[str, Any] = {
        "kernel_size": dataset.kernel_size,
    }
    if metric_map is not None:
        kwargs["metric_map"] = metric_map
    if get_flag is not None:
        kwargs["get_flag"] = get_flag
    return render_fn(viewpoint_cam, gaussians, pipe, bg, **kwargs)


def compute_gaussian_score_skyfall(
    camlist: Sequence[Any],
    gaussians: Any,
    pipe: Any,
    bg: torch.Tensor,
    dataset: Any,
    opt: Any,
    render_fn: Any = render,
    camera_weights: Optional[Sequence[float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    Skyfall-compatible wrapper for FastGS-style multi-view consistency scoring.

    This function intentionally assumes the Skyfall renderer has already been
    extended to accept `metric_map` and `get_flag`, and to return
    `accum_metric_counts`. Until that renderer-side hook exists, calling this
    function will raise a clear error.
    """
    if not camlist:
        raise ValueError("camlist is empty")

    if not _renderer_supports_mv_consistency(render_fn):
        raise RuntimeError(
            "Skyfall renderer does not yet expose `metric_map` / `get_flag`. "
            "Please wire the renderer-side hook before enabling mv consistency."
        )

    full_metric_counts: Optional[torch.Tensor] = None
    full_metric_score: Optional[torch.Tensor] = None
    debug_rows: List[Dict[str, Any]] = []

    if camera_weights is None:
        camera_weights = [1.0] * len(camlist)

    for viewpoint_cam, cam_weight in zip(camlist, camera_weights):
        render_pkg = _render_skyfall(render_fn, viewpoint_cam, gaussians, pipe, bg, dataset)
        render_image = render_pkg["render"]
        render_image, gt_image, mask = masked_render_and_gt(viewpoint_cam, render_image)

        photometric_loss = compute_photometric_loss_skyfall(
            render_image,
            gt_image,
            lambda_dssim=opt.lambda_dssim,
        )

        metric_map = build_metric_map(
            render_image,
            gt_image,
            loss_thresh=opt.mv_consistency_loss_thresh,
            mask=mask,
        )

        metric_render_pkg = _render_skyfall(
            render_fn,
            viewpoint_cam,
            gaussians,
            pipe,
            bg,
            dataset,
            metric_map=metric_map,
            get_flag=True,
        )

        if "accum_metric_counts" not in metric_render_pkg:
            raise RuntimeError(
                "Renderer did not return `accum_metric_counts`. "
                "Please extend Skyfall rasterizer/renderer before calling mv consistency scoring."
            )

        accum_metric_counts = metric_render_pkg["accum_metric_counts"].float()
        weighted_counts = cam_weight * accum_metric_counts
        weighted_score = cam_weight * photometric_loss * accum_metric_counts

        if full_metric_counts is None:
            full_metric_counts = weighted_counts.clone()
        else:
            full_metric_counts += weighted_counts

        if full_metric_score is None:
            full_metric_score = weighted_score.clone()
        else:
            full_metric_score += weighted_score

        debug_rows.append(
            {
                "image_name": getattr(viewpoint_cam, "image_name", "unknown"),
                "camera_weight": float(cam_weight),
                "photometric_loss": float(photometric_loss.detach().item()),
                "active_metric_pixels": int(metric_map.sum().item()),
            }
        )

    assert full_metric_counts is not None
    assert full_metric_score is not None

    importance_score = torch.div(
        full_metric_counts,
        len(camlist),
        rounding_mode="floor",
    )
    pruning_score = normalize_pruning_score(full_metric_score)

    debug_info = {
        "num_views": len(camlist),
        "rows": debug_rows,
        "importance_nonzero": int((importance_score > 0).sum().item()),
        "pruning_score_mean": float(pruning_score.mean().item()),
    }
    return importance_score, pruning_score, debug_info


__all__ = [
    "sampling_cameras_skyfall",
    "masked_render_and_gt",
    "build_metric_map",
    "compute_photometric_loss_skyfall",
    "normalize_pruning_score",
    "compute_gaussian_score_skyfall",
]
