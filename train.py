#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#


# CUDA_VISIBLE_DEVICES=0 python train.py \
#   -s /data/data_4t/Yang/Skyfall-fastGS4/data/Mar88  \
#   -m /data/data_4t/Yang/Skyfall-fastGS5/outputs/Mar88_stage3_2way \
#   --start_checkpoint ./outputs/Mar88_stage2_global_h2l_46to25_from40000/chkpnt56000.pth  \
#   --iterative_datasets_update \
#   --eval \
#   --port 6210 \
#   --kernel_size 0.1 \
#   --resolution 1 \
#   --sh_degree 1 \
#   --appearance_enabled \
#   --lambda_depth 0.1 \
#   --lambda_opacity 0 \
#   --idu_refine \
#   --idu_use_flow_edit \
#   --idu_model_type FLUX \
#   --idu_curriculum_mode adaptive \
#   --idu_adaptive_num_episodes 2 \
#   --idu_episode_iterations 4000 \
#   --idu_densify_until_iter 1000 \
#   --idu_train_ratio 0.0 \
#   --road_local_refine_enabled \
#   --road_local_train_enabled \
#   --road_local_train_ratio 1.0 \
#   --road_local_use_flow_edit \
#   --road_local_use_moge \
#   --road_masked_edit_enabled \
#   --road_follow_cameras_enabled \
#   --road_follow_mode drive_line \
#   --road_follow_num_waypoints 48 \
#   --road_follow_line_length 36 \
#   --road_follow_camera_height 20 \
#   --road_follow_tilt_deg 8 \
#   --road_local_fov_deg 50 \
#   --road_prior_use_qwen_gdino_sam \
#   --idu_flow_edit_n_min 2 \
#   --idu_flow_edit_n_max 5

# road 增加路面点云高度判断，增加纵向跟随摄像机   

# CUDA_VISIBLE_DEVICES=0 python train.py \
#   -s /data/data_4t/Yang/Skyfall-fastGS4/data/Mar88 \
#   -m ./outputs/Mar88_stage2_h2l_46to25_then_road_overhead_surfaceyaw_from56000 \
#   --start_checkpoint ./outputs/Mar88_stage2_global_h2l_46to25_from40000/chkpnt56000.pth \
#   --iterative_datasets_update \
#   --eval \
#   --port 6250 \
#   --kernel_size 0.1 \
#   --resolution 1 \
#   --sh_degree 1 \
#   --appearance_enabled \
#   --lambda_depth 0.1 \
#   --lambda_opacity 0 \
#   --idu_refine \
#   --idu_use_flow_edit \
#   --idu_model_type FLUX \
#   --idu_curriculum_mode adaptive \
#   --idu_adaptive_num_episodes 2 \
#   --idu_episode_iterations 4000 \
#   --idu_densify_until_iter 1000 \
#   --idu_train_ratio 0.0 \
#   --road_local_refine_enabled \
#   --road_local_train_enabled \
#   --road_local_train_ratio 0.5 \
#   --road_local_use_flow_edit \
#   --road_local_use_moge \
#   --road_masked_edit_enabled \
#   --road_follow_cameras_enabled \
#   --road_follow_num_waypoints 48 \
#   --road_follow_tilt_deg 10 \
#   --road_follow_episode_heights 30,20 \
#   --road_local_fov_deg 50 \
#   --road_prior_use_qwen_gdino_sam \
#   --idu_flow_edit_n_min 2 \
#   --idu_flow_edit_n_max 5

# 增加mask

# CUDA_VISIBLE_DEVICES=1 python train.py \
#   -s /data/data_4t/Yang/Skyfall-fastGS5/data/Mar26_train \
#   -m ./outputs/Mar88_stage2_global_h2l_cap46_roadmask_from40000 \
#   --start_checkpoint ./outputs/Mar88_idu_fastgs3style_mask/chkpnt40000.pth \
#   --iterative_datasets_update \
#   --eval \
#   --port 6212 \
#   --kernel_size 0.1 \
#   --resolution 1 \
#   --sh_degree 1 \
#   --appearance_enabled \
#   --lambda_depth 0.1 \
#   --lambda_opacity 0 \
#   --idu_refine \
#   --idu_use_flow_edit \
#   --idu_model_type FLUX \
#   --idu_curriculum_mode adaptive \
#   --idu_adaptive_num_episodes 4 \
#   --idu_adaptive_direction high_to_low \
#   --idu_adaptive_elevation_max 46 \
#   --idu_adaptive_orbit_xy_radius_ratio 0.9 \
#   --idu_adaptive_target_grid \
#   --idu_adaptive_target_scale_min 0.55 \
#   --idu_adaptive_target_scale_max 0.75 \
#   --idu_episode_iterations 4000 \
#   --idu_densify_until_iter 1000 \
#   --idu_train_ratio 0.5 \
#   --idu_num_cams 8 \
#   --idu_num_samples_per_view 2 \
#   --idu_render_size 1024 \
#   --idu_grid_size 2 \
#   --idu_flow_edit_n_min 2 \
#   --idu_flow_edit_n_max 5 \
#   --road_preserve_enabled \
#   --road_masked_edit_enabled \
#   --road_prior_use_qwen_gdino_sam

# CUDA_VISIBLE_DEVICES=1 python train.py \
#   -s /data/data_4t/Yang/Skyfall-fastGS4/data/Mar88 \
#   -m ./outputs/Mar88_pure_road_oblique_30to20_wider_moge01_from40000 \
#   --start_checkpoint ./outputs/Mar88_idu_fastgs3style_mask/chkpnt40000.pth \
#   --iterative_datasets_update \
#   --eval \
#   --port 6212 \
#   --kernel_size 0.1 \
#   --resolution 1 \
#   --sh_degree 1 \
#   --appearance_enabled \
#   --lambda_depth 0.1 \
#   --lambda_opacity 0 \
#   --idu_refine \
#   --idu_use_flow_edit \
#   --idu_model_type FLUX \
#   --idu_curriculum_mode adaptive \
#   --idu_adaptive_num_episodes 2 \
#   --idu_episode_iterations 4000 \
#   --idu_densify_until_iter 1000 \
#   --idu_train_ratio 0.0 \
#   --road_local_refine_enabled \
#   --road_local_train_enabled \
#   --road_local_train_ratio 0.5 \
#   --road_local_use_flow_edit \
#   --road_local_use_moge \
#   --road_masked_edit_enabled \
#   --road_follow_cameras_enabled \
#   --road_follow_num_waypoints 48 \
#   --road_follow_tilt_deg 8 \
#   --road_follow_episode_heights 30,20 \
#   --road_local_fov_deg 50 \
#   --road_prior_use_qwen_gdino_sam \
#   --idu_flow_edit_n_min 2 \
#   --idu_flow_edit_n_max 5

import os
from pathlib import Path
import numpy as np
import torch
import random
import matplotlib.pyplot as plt
from random import randint
from utils.general_utils import get_expon_lr_func
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr

try:
    import numpy.core as _numpy_core
    sys.modules.setdefault("numpy._core", _numpy_core)
except Exception:
    pass
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, IDUParams

from utils.camera_utils import gen_idu_orbit_camera, cameraList_from_camInfos
from utils.idu_curriculum import (
    build_adaptive_idu_episode,
    build_idu_targets,
    extract_adaptive_idu_scene_stats,
    print_adaptive_idu_episode,
    print_adaptive_idu_scene_stats,
    save_adaptive_idu_debug_bundle,
)
from scene.dataset_readers import CameraInfo
from utils.stage2_qwen import (
    TRANSFORMERS_AVAILABLE,
    compute_stage2_weighted_loss,
    load_qwen_model,
    run_qwen_detection_once,
    stage2_is_active,
)
from utils.road_preserve import (
    composite_edits_with_mask,
    composite_images_with_mask,
    ensure_road_prior,
    estimate_lane_mask,
    estimate_road_marking_mask,
    project_lane_mask,
    project_road_mask,
    propose_road_follow_camera_infos,
    propose_road_local_camera_infos,
)
# CUDA_VISIBLE_DEVICES=0 python train.py \
#   -s /data/data_4t/Yang/Skyfall-fastGS4/data/Mar88 \
#   -m ./outputs/Mar88_pure_road_overhead_h20_from40000 \
#   --start_checkpoint ./outputs/Mar88_idu_fastgs3style_mask/chkpnt40000.pth \
#   --iterative_datasets_update \
#   --eval \
#   --port 6210 \
#   --kernel_size 0.1 \
#   --resolution 1 \
#   --sh_degree 1 \
#   --appearance_enabled \
#   --lambda_depth 0 \
#   --lambda_opacity 0 \
#   --idu_refine \
#   --idu_use_flow_edit \
#   --idu_model_type FLUX \
#   --idu_episode_iterations 8000 \
#   --idu_densify_until_iter 2000 \
#   --idu_train_ratio 0.0 \
#   --road_local_refine_enabled \
#   --road_local_train_enabled \
#   --road_local_train_ratio 1.0 \
#   --road_local_use_flow_edit \
#   --road_masked_edit_enabled \
#   --road_follow_cameras_enabled \
#   --road_follow_num_waypoints 24 \
#   --road_follow_camera_height 20.0 \
#   --road_local_fov_deg 35 \
#   --road_prior_use_qwen_gdino_sam
# 

from PIL import Image
# MoGe / FlowEdit are imported lazily to avoid blocking non-IDU / Stage 2 runs.

# fused SSIM, for faster training

try:
    from fused_ssim import fused_ssim
except ImportError:
    def fused_ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return ssim(pred, target)

# from utils.gpu_utils import GPUManager

import math

from torchvision.transforms.functional import to_pil_image

try:
    from tensorboardX import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def pearson_corrcoef(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    preds = preds.reshape(-1).float()
    target = target.reshape(-1).float()
    if preds.numel() < 2 or target.numel() < 2:
        return torch.tensor(0.0, device=preds.device, dtype=preds.dtype)

    preds_centered = preds - preds.mean()
    target_centered = target - target.mean()
    denom = torch.sqrt(torch.sum(preds_centered ** 2) * torch.sum(target_centered ** 2)).clamp_min(1.0e-12)
    corr = torch.sum(preds_centered * target_centered) / denom
    return corr.clamp(-1.0, 1.0)

moge_standalone = None


def get_moge_standalone():
    global moge_standalone
    if moge_standalone is None:
        from submodules.MoGe.idu_depth import MoGeIDU
        os.makedirs("./depth_tmp", exist_ok=True)
        moge_standalone = MoGeIDU("./depth_tmp", "cuda:0", 60.0)
    return moge_standalone


def get_flow_edit_refine_idu_cls():
    from submodules.FlowEdit.idu_refine import FlowEditRefineIDU
    return FlowEditRefineIDU


ROAD_FOLLOW_FLOW_EDIT_SOURCE_PROMPT = (
    'A very close top-down view of an urban road with blurry asphalt, smeared lane markings, and missing pavement detail.'
)
ROAD_FOLLOW_FLOW_EDIT_TARGET_PROMPT = (
    'A very close top-down view of a realistic urban road with crisp asphalt texture, clean lane markings, subtle cracks, and natural wear.'
)


def _parse_episode_height_schedule(raw_value) -> list[float]:
    if raw_value is None:
        return []
    raw = str(raw_value).strip()
    if not raw:
        return []
    values = []
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    return values


@torch.no_grad()
def apply_road_preserve_composite(
    base_imgs,
    edited_imgs,
    cam_infos,
    road_prior,
    save_dir,
    freeze_full_road=True,
    road_mask_dilation=10,
    lane_mask_dilation=2,
    masked_edit_enabled=False,
    protect_lane_markings_in_edit_mask=False,
):
    if road_prior is None:
        return edited_imgs

    os.makedirs(save_dir, exist_ok=True)
    final_imgs = []
    for idx, (base_img, edited_img, cam_info) in enumerate(zip(base_imgs, edited_imgs, cam_infos)):
        road_mask = project_road_mask(road_prior, cam_info, dilation_px=road_mask_dilation)
        compose_mask = road_mask
        protect_mask = np.zeros_like(road_mask, dtype=bool)
        if not freeze_full_road:
            lane_prior_mask = project_lane_mask(road_prior, cam_info, dilation_px=lane_mask_dilation)
            if lane_prior_mask.any():
                compose_mask = lane_prior_mask
            else:
                compose_mask = estimate_lane_mask(base_img, road_mask, dilation_px=lane_mask_dilation)
                if not compose_mask.any():
                    compose_mask = road_mask

        if masked_edit_enabled and protect_lane_markings_in_edit_mask and road_mask.any():
            protect_mask = estimate_road_marking_mask(base_img, road_mask, dilation_px=lane_mask_dilation)
            if protect_mask.any():
                reduced_edit_mask = compose_mask & (~protect_mask)
                if reduced_edit_mask.any():
                    compose_mask = reduced_edit_mask
                else:
                    protect_mask = np.zeros_like(road_mask, dtype=bool)

        if masked_edit_enabled:
            composed = composite_edits_with_mask(base_img, edited_img, compose_mask)
            mask_suffix = 'edit_mask'
        else:
            composed = composite_images_with_mask(base_img, edited_img, compose_mask)
            mask_suffix = 'preserve_mask'
        Image.fromarray((np.clip(base_img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)).save(
            os.path.join(save_dir, f"{idx:05d}_render.png")
        )
        if isinstance(edited_img, Image.Image):
            edited_img.save(os.path.join(save_dir, f"{idx:05d}_refined.png"))
        else:
            Image.fromarray(np.asarray(edited_img).astype(np.uint8)).save(os.path.join(save_dir, f"{idx:05d}_refined.png"))
        Image.fromarray((compose_mask.astype(np.uint8) * 255)).save(os.path.join(save_dir, f"{idx:05d}_{mask_suffix}.png"))
        if masked_edit_enabled and protect_lane_markings_in_edit_mask:
            Image.fromarray((protect_mask.astype(np.uint8) * 255)).save(
                os.path.join(save_dir, f"{idx:05d}_protect_mask.png")
            )
        composed.save(os.path.join(save_dir, f"{idx:05d}_composited.png"))
        final_imgs.append(composed)
    return final_imgs


@torch.no_grad()
def generate_road_local_training_set(dataset, checkpoint_path, pipeline, road_prior, opt):
    if road_prior is None:
        return []

    gaussians = GaussianModel(dataset.sh_degree, dataset.appearance_enabled, dataset.appearance_n_fourier_freqs, dataset.appearance_embedding_dim)
    print(f"[RoadPreserve] Loading model for road-local views from checkpoint {checkpoint_path}")
    (model_params, first_iter) = torch.load(checkpoint_path, weights_only=False)
    gaussians.load_from_checkpoints(model_params)
    base_dir = os.path.dirname(checkpoint_path)
    scene = Scene(dataset, gaussians, load_iteration=first_iter, shuffle=False, ply_path=base_dir)

    debug_leaf = "road_overhead" if getattr(opt, "road_follow_cameras_enabled", False) else "road_local"
    debug_root = os.path.join(dataset.model_path, "road_preserve", Path(checkpoint_path).stem, debug_leaf)
    os.makedirs(debug_root, exist_ok=True)
    if getattr(opt, "road_follow_cameras_enabled", False):
        local_cam_infos = propose_road_follow_camera_infos(road_prior, opt, save_dir=debug_root)
        if not local_cam_infos:
            print("[RoadPreserve] No valid road-overhead cameras were proposed; falling back to anchor-based road-local cameras")
            local_cam_infos = propose_road_local_camera_infos(road_prior, scene, opt, save_dir=debug_root)
    else:
        local_cam_infos = propose_road_local_camera_infos(road_prior, scene, opt, save_dir=debug_root)
    if not local_cam_infos:
        print("[RoadPreserve] No valid road-local cameras were proposed")
        del scene
        del gaussians
        torch.cuda.empty_cache()
        return []

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size

    cam_lists = cameraList_from_camInfos(local_cam_infos, 1, dataset, is_idu=True)
    imgs = render_idu_set(cam_lists, gaussians, pipeline, background, kernel_size, False)

    render_dir = os.path.join(debug_root, "render")
    os.makedirs(render_dir, exist_ok=True)
    for idx, img in enumerate(imgs):
        Image.fromarray((img * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(os.path.join(render_dir, f"{idx:05d}.png"))

    final_imgs = [Image.fromarray((img * 255 + 0.5).clip(0, 255).astype(np.uint8)) for img in imgs]
    if getattr(opt, "road_local_use_flow_edit", False):
        refine_dir = os.path.join(debug_root, "render_refine")
        refine_pipe = get_flow_edit_refine_idu_cls()(
            save_path=refine_dir,
            device="cuda:0",
            model_type=opt.idu_model_type,
        )
        flow_edit_kwargs = {
            "n_min": opt.idu_flow_edit_n_min,
            "n_max": opt.idu_flow_edit_n_max,
            "n_max_end": opt.idu_flow_edit_n_max_end,
            "n_avg": opt.idu_flow_edit_n_avg,
        }
        source_prompt = str(getattr(opt, "road_local_flow_edit_source_prompt", "")).strip()
        target_prompt = str(getattr(opt, "road_local_flow_edit_target_prompt", "")).strip()
        if getattr(opt, "road_follow_cameras_enabled", False):
            if not source_prompt:
                source_prompt = ROAD_FOLLOW_FLOW_EDIT_SOURCE_PROMPT
            if not target_prompt:
                target_prompt = ROAD_FOLLOW_FLOW_EDIT_TARGET_PROMPT
        if source_prompt:
            flow_edit_kwargs["src_prompt"] = source_prompt
        if target_prompt:
            flow_edit_kwargs["tar_prompt"] = target_prompt
        final_imgs = refine_pipe.run(
            imgs,
            **flow_edit_kwargs,
        )
        del refine_pipe
        torch.cuda.empty_cache()

    local_freeze_full_road = bool(
        getattr(opt, "road_masked_edit_enabled", False)
        or getattr(opt, "road_local_freeze_full_road", False)
        or getattr(opt, "road_global_freeze_full_road", False)
    )
    final_imgs = apply_road_preserve_composite(
        imgs,
        final_imgs,
        local_cam_infos,
        road_prior,
        save_dir=os.path.join(debug_root, "compose"),
        freeze_full_road=local_freeze_full_road,
        road_mask_dilation=getattr(opt, "road_local_mask_dilation", 10),
        lane_mask_dilation=2,
        masked_edit_enabled=getattr(opt, "road_masked_edit_enabled", False),
        protect_lane_markings_in_edit_mask=getattr(opt, "road_masked_edit_protect_lane_markings", False),
    )

    depths = [None] * len(final_imgs)
    if getattr(opt, "road_local_use_moge", False) or getattr(opt, "road_local_train_enabled", False):
        depth_path = os.path.join(debug_root, "render_depth")
        os.makedirs(depth_path, exist_ok=True)
        from submodules.MoGe.idu_depth import MoGeIDU
        moge = MoGeIDU(depth_path, device="cuda:0", fov_x=float(getattr(opt, "road_local_fov_deg", getattr(opt, "idu_fov_fallback", 60.0))))
        depths = moge.run(final_imgs)
        del moge

    final_cam_infos = []
    for idx, cam_info in enumerate(local_cam_infos):
        final_cam_infos.append(
            CameraInfo(
                uid=cam_info.uid,
                R=cam_info.R,
                T=cam_info.T,
                FovY=cam_info.FovY,
                FovX=cam_info.FovX,
                cx=0,
                cy=0,
                image=final_imgs[idx],
                image_path=cam_info.image_path,
                image_name=cam_info.image_name,
                depth=depths[idx],
                mask=None,
                width=cam_info.width,
                height=cam_info.height,
            )
        )

    final_cam_lists = cameraList_from_camInfos(final_cam_infos, 1, dataset, is_idu=True)
    print(f"[RoadPreserve] Prepared {len(final_cam_lists)} road-local camera views")

    del scene
    del gaussians
    torch.cuda.empty_cache()
    return final_cam_lists


# CUDA_VISIBLE_DEVICES=0 python train.py \
#     -s ./data/Mar88\
#     -m ./outputs/Mar88\
#     --eval \
#     --port 6207 \
#     --kernel_size 0.1 \
#     --resolution 1 \
#     --sh_degree 1 \
#     --appearance_enabled \
#     --lambda_depth 0 \
#     --lambda_opacity 10 \
#     --densify_until_iter 21000 \
#     --densify_grad_threshold 0.0001 \
#     --lambda_pseudo_depth 0.5 \
#     --start_sample_pseudo 1000 \
#     --end_sample_pseudo 21000 \
#     --size_threshold 20 \
#     --scaling_lr 0.001 \
#     --rotation_lr 0.001 \
#     --opacity_reset_interval 3000 \
#     --sample_pseudo_interval 10

# CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0 python train.py \
#     -s ./data/Mar88 \
#     -m ./outputs/Mar88_stage2_pure \
#     --start_checkpoint ./outputs/Mar88/chkpnt30000.pth \
#     --iterations 36000 \
#     --eval \
#     --port 6207 \
#     --kernel_size 0.1 \
#     --checkpoint_iterations 36000 \
#     --resolution 1 \
#     --sh_degree 1 \
#     --appearance_enabled \
#     --lambda_depth 0 \
#     --lambda_opacity 10 \
#     --stage2_enabled \
#     --stage2_pure_mode \
#     --stage2_start_iter 30001 \
#     --stage2_end_iter 36000 \
#     --stage2_qwen_detection_iter 30001 \
#     --stage2_qwen_detection_interval 8 \
#     --stage2_region_weight 20 \
#     --stage2_qwen_model_path /home/yc8786/data4t/Yang/Skyfall-fastGS2/models/Qwen2.5-VL-3B \
#     --stage2_save_qwen_visualization \
#     --stage2_debug_interval 50




# CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0 python train.py \
#     -s ./data/Mar88 \
#     -m ./outputs/Mar88_idu \
#     --start_checkpoint ./outputs/Mar88/chkpnt30000.pth \
#     --iterative_datasets_update \
#     --idu_curriculum_mode adaptive \
#     --eval \
#     --port 6209 \
#     --kernel_size 0.1 \
#     --resolution 1 \
#     --sh_degree 1 \
#     --appearance_enabled \
#     --lambda_depth 0 \
#     --lambda_opacity 0 \
#     --idu_refine \
#     --idu_use_flow_edit \
#     --idu_num_cams 6 \
#     --idu_num_samples_per_view 2 \
#     --idu_episode_iterations 10000 \
#     --idu_iter_full_train 0 \
#     --lambda_pseudo_depth 0.5 \
#     --idu_densify_until_iter 9000 \
#     --idu_train_ratio 0.75

# CUDA_VISIBLE_DEVICES=1 python train.py \
#     -s ./data/Mar88 \
#     -m ./outputs/Mar88 \
#     --start_checkpoint ./outputs/Mar88/chkpnt30000.pth \
#     --iterative_datasets_update \
#     --eval \
#     --port 6201 \
#     --kernel_size 0.1 \
#     --resolution 1 \
#     --sh_degree 1 \
#     --appearance_enabled \
#     --lambda_depth 0 \
#     --lambda_opacity 0 \
#     --idu_opacity_reset_interval 5000 \
#     --idu_refine \
#     --idu_num_samples_per_view 2 \
#     --densify_grad_threshold 0.0002 \
#     --idu_num_cams 6 \
#     --idu_use_flow_edit \
#     --idu_render_size 1024 \
#     --idu_flow_edit_n_min 4 \
#     --idu_flow_edit_n_max 10 \
#     --idu_grid_size 3 \
#     --idu_grid_width 512 \
#     --idu_grid_height 512 \
#     --idu_episode_iterations 10000 \
#     --idu_iter_full_train 0 \
#     --idu_opacity_cooling_iterations 500 \
#     --lambda_pseudo_depth 0.5 \
#     --idu_densify_until_iter 9000 \
#     --idu_train_ratio 0.75
#     2>&1 | tee log.txt



# CUDA_VISIBLE_DEVICES=1 python train.py \
#   -s /data/data_4t/Yang/Skyfall-fastGS4/data/Mar88 \
#   -m ./outputs/Mar88_stage2_global_h2l_46to25_from40000 \
#   --start_checkpoint ./outputs/Mar88_idu_fastgs3style_mask/chkpnt40000.pth \
#   --iterative_datasets_update \
#   --eval \
#   --port 6239 \
#   --kernel_size 0.1 \
#   --resolution 1 \
#   --sh_degree 1 \
#   --appearance_enabled \
#   --lambda_depth 0.1 \
#   --lambda_opacity 0 \
#   --idu_refine \
#   --idu_use_flow_edit \
#   --idu_model_type FLUX \
#   --idu_curriculum_mode adaptive \
#   --idu_adaptive_num_episodes 4 \
#   --idu_adaptive_direction high_to_low \
#   --idu_adaptive_start_elevation_target 25 \
#   --idu_adaptive_elevation_max 46 \
#   --idu_adaptive_orbit_xy_radius_ratio 0.9 \
#   --idu_adaptive_target_grid \
#   --idu_adaptive_target_scale_min 0.55 \
#   --idu_adaptive_target_scale_max 0.75 \
#   --idu_episode_iterations 4000 \
#   --idu_densify_until_iter 1000 \
#   --idu_train_ratio 0.5 \
#   --idu_num_cams 8 \
#   --idu_num_samples_per_view 2 \
#   --idu_render_size 1024 \
#   --idu_grid_size 2 \
#   --idu_flow_edit_n_min 2 \
#   --idu_flow_edit_n_max 5


@torch.no_grad()
def create_offset_gt(image, offset):
    height, width = image.shape[1:]
    meshgrid = np.meshgrid(range(width), range(height), indexing='xy')
    id_coords = np.stack(meshgrid, axis=0).astype(np.float32)
    id_coords = torch.from_numpy(id_coords).cuda()
    
    id_coords = id_coords.permute(1, 2, 0) + offset
    id_coords[..., 0] /= (width - 1)
    id_coords[..., 1] /= (height - 1)
    id_coords = id_coords * 2 - 1
    
    image = torch.nn.functional.grid_sample(image[None], id_coords[None], align_corners=True, padding_mode="border")[0]
    return image
def sample_mv_cameras(train_cameras, num_cams=8):
    num_cams = min(num_cams, len(train_cameras))
    indices = random.sample(range(len(train_cameras)), num_cams)
    return [train_cameras[i] for i in indices]
def build_metric_map(render_image, gt_image, mask, loss_thresh):
    if mask.shape[-2:] != render_image.shape[-2:]:
        if mask.numel() == 1:
            mask = mask.expand(1, render_image.shape[-2], render_image.shape[-1])
        else:
            mask = torch.nn.functional.interpolate(
                mask.unsqueeze(0).float(),
                size=render_image.shape[-2:],
                mode="nearest",
            ).squeeze(0)

    render_masked = mask * render_image
    gt_masked = mask * gt_image

    l1_map = torch.mean(torch.abs(render_masked - gt_masked), dim=0)

    valid_mask = (mask[0] > 0).float()
    if valid_mask.sum() > 0:
        valid_vals = l1_map[valid_mask > 0]
        min_val = valid_vals.min()
        max_val = valid_vals.max()
        if (max_val - min_val) > 1e-8:
            l1_norm = (l1_map - min_val) / (max_val - min_val)
        else:
            l1_norm = torch.zeros_like(l1_map)
    else:
        l1_norm = torch.zeros_like(l1_map)

    metric_map = ((l1_norm > loss_thresh) * (valid_mask > 0)).to(torch.int32)
    return metric_map.reshape(-1).contiguous(), l1_norm, valid_mask


def _save_mv_debug_images(debug_dir, iteration, cam_idx, cam, render_image, gt_image, l1_norm, metric_map):
    os.makedirs(debug_dir, exist_ok=True)
    stem = f"iter_{iteration:06d}_cam_{cam_idx:02d}_{getattr(cam, 'image_name', 'unknown')}"

    render_rgb = render_image[:3].detach().clamp(0.0, 1.0).cpu()
    gt_rgb = gt_image[:3].detach().clamp(0.0, 1.0).cpu()
    l1_vis = l1_norm.detach().cpu()
    if l1_vis.numel() > 0:
        l1_vis = l1_vis / max(float(l1_vis.max().item()), 1e-8)
    metric_vis = metric_map.reshape(l1_norm.shape[-2], l1_norm.shape[-1]).detach().to(torch.float32).cpu()

    to_pil_image(render_rgb).save(os.path.join(debug_dir, stem + '_render.png'))
    to_pil_image(gt_rgb).save(os.path.join(debug_dir, stem + '_gt.png'))
    to_pil_image(l1_vis.unsqueeze(0)).save(os.path.join(debug_dir, stem + '_l1.png'))
    to_pil_image(metric_vis.unsqueeze(0)).save(os.path.join(debug_dir, stem + '_metric.png'))


@torch.no_grad()
def compute_metric_importance(camlist, gaussians, pipe, background, dataset, loss_thresh, iteration=None, debug_dir=None):
    full_counts = None

    print(f"[MV] start metric importance on {len(camlist)} cameras")
    for cam_idx, cam in enumerate(camlist):
        render_pkg = render(
            cam,
            gaussians,
            pipe,
            background,
            kernel_size=dataset.kernel_size,
            subpixel_offset=None,
            get_flag=False,
            metric_map=None,
        )
        render_image = render_pkg["render"]

        gt_image = cam.original_image.cuda()
        mask = cam.original_mask.cuda()

        metric_map, l1_norm, valid_mask = build_metric_map(render_image, gt_image, mask, loss_thresh)
        metric_active = int(metric_map.sum().item())
        metric_total = int(metric_map.numel())
        metric_ratio = float(metric_active / max(metric_total, 1))
        l1_mean = float(l1_norm.mean().item()) if l1_norm.numel() > 0 else 0.0
        l1_max = float(l1_norm.max().item()) if l1_norm.numel() > 0 else 0.0
        valid_ratio = float((valid_mask > 0).float().mean().item()) if valid_mask is not None else 1.0

        render_pkg_metric = render(
            cam,
            gaussians,
            pipe,
            background,
            kernel_size=dataset.kernel_size,
            subpixel_offset=None,
            get_flag=True,
            metric_map=metric_map,
        )

        counts = render_pkg_metric["accum_metric_counts"].to(torch.float32)
        count_nonzero = int((counts > 0).sum().item())
        count_max = float(counts.max().item()) if counts.numel() > 0 else 0.0
        count_mean = float(counts.mean().item()) if counts.numel() > 0 else 0.0
        topk = min(5, counts.numel())
        if topk > 0:
            top_vals, top_ids = torch.topk(counts, k=topk)
            top_vals = [round(float(v), 3) for v in top_vals.detach().cpu().tolist()]
            top_ids = top_ids.detach().cpu().tolist()
        else:
            top_vals, top_ids = [], []
        print(
            f"[MV][cam {cam_idx:02d}] uid={getattr(cam, 'uid', 'NA')} name={getattr(cam, 'image_name', 'NA')} "
            f"valid_ratio={valid_ratio:.4f} l1_mean={l1_mean:.4f} l1_max={l1_max:.4f} "
            f"metric_pixels={metric_active}/{metric_total} ({metric_ratio:.4f}) "
            f"count_nonzero={count_nonzero} count_mean={count_mean:.4f} count_max={count_max:.1f} "
            f"top_ids={top_ids} top_vals={top_vals}"
        )

        if debug_dir is not None and iteration is not None and cam_idx == 0:
            _save_mv_debug_images(debug_dir, iteration, cam_idx, cam, render_image, gt_image, l1_norm, metric_map)
            print(f"[MV][cam {cam_idx:02d}] debug dump saved to {debug_dir}")

        if full_counts is None:
            full_counts = counts.clone()
        else:
            full_counts += counts

    if full_counts is None:
        full_counts = torch.zeros(
            gaussians.get_xyz.shape[0],
            device=gaussians.get_xyz.device,
            dtype=torch.float32,
        )

    importance_score = full_counts / max(len(camlist), 1)
    positive_mask = importance_score > 0
    nonzero = int(positive_mask.sum().item())
    max_score = float(importance_score.max().item()) if importance_score.numel() > 0 else 0.0
    mean_score = float(importance_score.mean().item()) if importance_score.numel() > 0 else 0.0
    mean_pos = float(importance_score[positive_mask].mean().item()) if positive_mask.any() else 0.0
    topk = min(10, importance_score.numel())
    if topk > 0:
        top_vals, top_ids = torch.topk(importance_score, k=topk)
        top_vals = [round(float(v), 4) for v in top_vals.detach().cpu().tolist()]
        top_ids = top_ids.detach().cpu().tolist()
    else:
        top_vals, top_ids = [], []
    print(
        f"[MV][summary] score_nonzero={nonzero}/{importance_score.numel()} "
        f"score_mean={mean_score:.4f} score_mean_pos={mean_pos:.4f} score_max={max_score:.4f} "
        f"top_ids={top_ids} top_vals={top_vals}"
    )
    return importance_score

def print_xyz_stats(name, xyz: torch.Tensor):
    """
    xyz: [N, 3] torch tensor
    """
    xyz_cpu = xyz.detach().cpu()
    mins = xyz_cpu.min(dim=0).values.numpy()
    maxs = xyz_cpu.max(dim=0).values.numpy()
    center = xyz_cpu.mean(dim=0).numpy()
    size = maxs - mins

    print(f"\n=== {name} ===")
    print(f"X range: [{mins[0]:.4f}, {maxs[0]:.4f}]  (size {size[0]:.4f})")
    print(f"Y range: [{mins[1]:.4f}, {maxs[1]:.4f}]  (size {size[1]:.4f})")
    print(f"Z range: [{mins[2]:.4f}, {maxs[2]:.4f}]  (size {size[2]:.4f})")
    print(f"Center : [{center[0]:.4f}, {center[1]:.4f}, {center[2]:.4f}]")
def _to_numpy_1d(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    else:
        x = np.asarray(x)
    return x.reshape(-1)

def camera_center_from_RT(R, T):
    """
    假设 R, T 是 world-to-camera:
        x_cam = R @ x_world + T
    则相机中心 C_world = - R^T @ T
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T = _to_numpy_1d(T).astype(np.float64)[:3]
    C = -R.T @ T
    return C

def fmt_vec3(v):
    v = _to_numpy_1d(v)
    return f"[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]"

def print_all_targets(targets, title="All Targets"):
    print("\n" + "=" * 80)
    print(f"[DEBUG] {title}")
    print(f"Total targets: {len(targets)}")
    for i, tgt in enumerate(targets):
        tgt_np = _to_numpy_1d(tgt)
        print(f"  Target {i:03d}: {fmt_vec3(tgt_np)}")
    print("=" * 80 + "\n")

def print_all_cam_infos(cam_infos, title="All CameraInfos"):
    print("\n" + "=" * 80)
    print(f"[DEBUG] {title}")
    print(f"Total cameras: {len(cam_infos)}")
    for i, cam in enumerate(cam_infos):
        try:
            center = camera_center_from_RT(cam.R, cam.T)
        except Exception as e:
            center = np.array([np.nan, np.nan, np.nan], dtype=np.float64)
            print(f"  Camera {i:03d}: failed to compute center, error={e}")

        uid = getattr(cam, "uid", "N/A")
        image_name = getattr(cam, "image_name", "N/A")
        print(f"  Camera {i:03d} | uid={uid} | image_name={image_name}")
        print(f"      T (w2c)      = {fmt_vec3(cam.T)}")
        print(f"      Center(world)= {fmt_vec3(center)}")
    print("=" * 80 + "\n")
def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    mv_num_cams = 8
    mv_loss_thresh = 0.3
    mv_debug_dump = True

    if opt.use_lpips_loss:
        import lpips
        lpips_loss_fn = lpips.LPIPS(net=opt.lpips_net)
        for param in lpips_loss_fn.parameters():
            param.requires_grad = False
        lpips_loss_fn.cuda()
        print("Initialized LPIPS loss")
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(
        dataset.sh_degree,
        dataset.appearance_enabled,
        dataset.appearance_n_fourier_freqs,
        dataset.appearance_embedding_dim
    )
    scene = Scene(dataset, gaussians)
    mv_debug_dir = os.path.join(scene.model_path, 'debug_mv')
    stage2_debug_dir = os.path.join(scene.model_path, 'debug_stage2')
    gaussians.training_setup(opt, num_train_cameras=len(scene.getTrainCameras()))
    print_xyz_stats(
        "After Gaussian initialization",
        gaussians.get_xyz
    )
    if checkpoint:
        print("Restoring model from checkpoint")
        # original implementation
        (model_params, first_iter) = torch.load(checkpoint, weights_only=False)


        gaussians.restore(model_params, opt)
        # set correct xyz lr scheduler
        opt.position_lr_max_steps = opt.iterations
        if getattr(opt, "stage2_enabled", False) and getattr(opt, "stage2_pure_mode", False):
            opt.densify_until_iter = -1
            opt.densify_from_iter = opt.iterations + 1
            print("[Stage2] Pure mode enabled: densify/prune disabled after checkpoint restore")
        else:
            opt.densify_until_iter = opt.iterations
            opt.densify_from_iter = 0
        gaussians.xyz_scheduler_args = get_expon_lr_func(lr_init=opt.position_lr_init * gaussians.spatial_lr_scale,
                                                        lr_final=opt.position_lr_final * gaussians.spatial_lr_scale,
                                                        lr_delay_mult=opt.position_lr_delay_mult,
                                                        max_steps=opt.position_lr_max_steps)
        print("Restored model from checkpoint at iteration {}".format(first_iter))


    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    trainCameras = scene.getTrainCameras().copy()
    testCameras = scene.getTestCameras().copy()
    allCameras = trainCameras + testCameras

    num_train_cams = len(trainCameras)
    
    # highresolution index
    highresolution_index = []
    for index, camera in enumerate(trainCameras):
        if camera.image_width >= 800:
            highresolution_index.append(index)

    gaussians.compute_3D_filter(cameras=trainCameras) # + pseudoCameras)

    viewpoint_stack = None
    pseudo_stack = None
    stage2_region_masks = {}
    stage2_qwen_model = None
    stage2_qwen_processor = None
    stage2_qwen_ready = False
    stage2_qwen_detection_executed = False
    ema_loss_for_log = 0.0
    ema_depth_loss_for_log = 0.0
    ema_opacity_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    opacity_cooldown_iter = None
    origin_lambda_opacity = opt.lambda_opacity

    if getattr(opt, 'stage2_enabled', False):
        os.makedirs(stage2_debug_dir, exist_ok=True)
        if getattr(opt, 'stage2_pure_mode', False):
            print('[Stage2] Pure mode requested: Stage 1 densify/prune will be skipped during this run')
            if not checkpoint:
                print('[Stage2] Warning: pure mode is intended for checkpoint-based Stage 2 finetuning')
        if getattr(opt, 'stage2_qwen_model_path', ''):
            print(f"[Stage2] Loading Qwen model from {opt.stage2_qwen_model_path}")
            stage2_qwen_model, stage2_qwen_processor, stage2_qwen_error = load_qwen_model(opt.stage2_qwen_model_path)
            if stage2_qwen_model is not None:
                stage2_qwen_ready = True
                print("[Stage2] Qwen model loaded successfully")
            else:
                print(f"[Stage2] Qwen disabled: {stage2_qwen_error}")
        else:
            availability = 'available' if TRANSFORMERS_AVAILABLE else 'not installed'
            print(f"[Stage2] Qwen disabled: no model path configured (transformers {availability})")

    for iteration in range(first_iter, opt.iterations + 1):        
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        if opacity_cooldown_iter is not None:
            if opacity_cooldown_iter > 0:
                opacity_cooldown_iter -= 1
            else:
                opacity_cooldown_iter = None
                opt.lambda_opacity = origin_lambda_opacity
                print(f"Restore lambda opacity to {opt.lambda_opacity}")


        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if (
            getattr(opt, 'stage2_enabled', False)
            and stage2_qwen_ready
            and not stage2_qwen_detection_executed
            and iteration >= max(1, getattr(opt, 'stage2_qwen_detection_iter', 0) or getattr(opt, 'stage2_start_iter', 1))
        ):
            print(f"\n[Stage2] Running one-time Qwen detection at iteration {iteration}")
            stage2_region_masks, stage2_serialized_results = run_qwen_detection_once(
                scene,
                gaussians,
                pipe,
                background,
                dataset,
                opt,
                render,
                stage2_qwen_model,
                stage2_qwen_processor,
                iteration,
            )
            stage2_qwen_detection_executed = True
            detected_views = len(stage2_region_masks)
            print(f"[Stage2] Detection complete: {detected_views} training views with weighted regions")
            if tb_writer:
                tb_writer.add_scalar('stage2/detected_views', detected_views, iteration)

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        
        # Pick a random high resolution camera
        if random.random() < 0.3 and dataset.sample_more_highres:
            viewpoint_cam = trainCameras[highresolution_index[randint(0, len(highresolution_index)-1)]]
            
        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        #TODO ignore border pixels
        if dataset.ray_jitter:
            subpixel_offset = torch.rand((int(viewpoint_cam.image_height), int(viewpoint_cam.image_width), 2), dtype=torch.float32, device="cuda") - 0.5
            # subpixel_offset *= 0.0
        else:
            subpixel_offset = None

        render_pkg = render(
            viewpoint_cam, 
            gaussians, 
            pipe, 
            background, 
            kernel_size=dataset.kernel_size, 
            subpixel_offset=subpixel_offset
        )
        image, depth, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["render_depth"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        mask = viewpoint_cam.original_mask.cuda()
        gt_image = mask * viewpoint_cam.original_image.cuda()
        gt_depth = mask * viewpoint_cam.original_depth.cuda()

        image = mask * image
        depth = mask * depth
        
        # sample gt_image with subpixel offset
        if dataset.resample_gt_image:
            gt_image = create_offset_gt(gt_image, subpixel_offset)

        Ll1 = l1_loss(image, gt_image)
        stage2_masks = None
        if stage2_is_active(opt, iteration):
            stage2_masks = stage2_region_masks.get(viewpoint_cam.image_name)

        if stage2_masks:
            loss, stage2_debug = compute_stage2_weighted_loss(
                image,
                gt_image,
                region_masks=stage2_masks,
                lambda_dssim=opt.lambda_dssim,
                region_weight=opt.stage2_region_weight,
                background_weight=opt.stage2_background_weight,
                use_lpips_loss=opt.use_lpips_loss,
                lpips_loss_fn=lpips_loss_fn if opt.use_lpips_loss else None,
            )
            if tb_writer:
                tb_writer.add_scalar('stage2/region_ratio', stage2_debug['region_ratio'], iteration)
                tb_writer.add_scalar('stage2/weighted_view', 1.0, iteration)
            if opt.stage2_debug_interval > 0 and iteration % opt.stage2_debug_interval == 0:
                print(
                    f"[Stage2] Iter {iteration}: weighted view={viewpoint_cam.image_name} "
                    f"region_ratio={stage2_debug['region_ratio']:.4f}"
                )
        else:
            if opt.use_lpips_loss:
                lpips_value = lpips_loss_fn(image.unsqueeze(0)*2.0-1.0,  gt_image.unsqueeze(0)*2.0-1.0).mean()
                loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * lpips_value
            else:
                ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
                loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
            if tb_writer and stage2_is_active(opt, iteration):
                tb_writer.add_scalar('stage2/weighted_view', 0.0, iteration)

        depth_loss = 0.0
        if opt.lambda_depth > 0:
            gt_depth = gt_depth.reshape(-1, 1)
            depth = depth.reshape(-1, 1)
            nan_inf_mask = torch.isnan(depth) | torch.isinf(depth) | torch.isnan(gt_depth) | torch.isinf(gt_depth)
            depth[nan_inf_mask] = 0.0
            gt_depth[nan_inf_mask] = 0.0
            depth_loss += depth_loss_func(gt_depth, depth)

            loss += opt.lambda_depth * depth_loss
        
        opacity_loss = 0.0
        if opt.lambda_opacity > 0:
            # Get each gaussians' opacity and use cross entropy loss
            opacity = gaussians.get_opacity.clamp(1.0e-3, 1.0 - 1.0e-3)
            opacity_loss = torch.nn.functional.binary_cross_entropy(opacity, opacity)
            # opacity_loss = torch.mean(-opacity * torch.log(opacity + 1e-6))
            loss += opt.lambda_opacity * opacity_loss


        if opt.lambda_pseudo_depth > 0 and iteration % opt.sample_pseudo_interval == 0 and iteration > opt.start_sample_pseudo and iteration < opt.end_sample_pseudo:
            if not pseudo_stack:
                # sample elevation from 80 to 45
                elevation = (opt.end_sample_pseudo - iteration) / (opt.end_sample_pseudo - opt.start_sample_pseudo) * (80 - 45) + 45
                # For Satellite
                radius = (opt.end_sample_pseudo - iteration) / (opt.end_sample_pseudo - opt.start_sample_pseudo) * (300 - 250) + 250
                # For GES
                # radius = (opt.end_sample_pseudo - iteration) / (opt.end_sample_pseudo - opt.start_sample_pseudo) * (100 - 50) + 50
                pseudo_stack = generate_pseudo_cams(dataset, opt.num_pseudo_cams, num_train_cams, elevation, radius, target_std=opt.target_std)
            
            pseudo_cam = pseudo_stack.pop(randint(0, len(pseudo_stack) - 1))
            render_pkg = render(
                pseudo_cam, 
                gaussians, 
                pipe, 
                background, 
                kernel_size=dataset.kernel_size, 
                subpixel_offset=subpixel_offset
            )
            render_image, render_depth = render_pkg["render"], render_pkg["render_depth"]
            
            render_image_pil = to_pil_image(render_image)
            moge_depth = get_moge_standalone().run([render_image_pil], pbar=False)[0]
            gt_depth = torch.tensor(moge_depth).to(render_depth.device)

            gt_depth = gt_depth.reshape(-1, 1)
            render_depth = render_depth.reshape(-1, 1)
            depth_loss_pseudo = depth_loss_func(gt_depth, render_depth)

            if torch.isnan(depth_loss_pseudo).sum() == 0:
                loss_scale = min((iteration - opt.start_sample_pseudo) / 500., 1)
                loss += loss_scale * opt.lambda_pseudo_depth * depth_loss_pseudo
                depth_loss += depth_loss_pseudo

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if (opt.lambda_depth > 0 or opt.lambda_pseudo_depth > 0) and not isinstance(depth_loss, float):
                if math.isnan(ema_depth_loss_for_log):
                    ema_depth_loss_for_log = depth_loss.item()
                else:
                    ema_depth_loss_for_log = 0.4 * depth_loss.item() + 0.6 * ema_depth_loss_for_log
            else:
                ema_depth_loss_for_log = 0
            if opt.lambda_opacity > 0:
                ema_opacity_loss_for_log = 0.4 * opacity_loss.item() + 0.6 * ema_opacity_loss_for_log
            else:
                ema_opacity_loss_for_log = 0.6 * ema_opacity_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.{7}f}", 
                    "Depth Loss": f"{ema_depth_loss_for_log:.{7}f}",
                    "Opacity Loss": f"{ema_opacity_loss_for_log:.{7}f}",
                    "# of GS": f"{gaussians.get_xyz.shape[0]}"
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, dataset.kernel_size))

            # Densification
            stage2_pure_mode_active = getattr(opt, "stage2_enabled", False) and getattr(opt, "stage2_pure_mode", False)
            if iteration < opt.densify_until_iter and not stage2_pure_mode_active:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                importance_score = None
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    print(f"\n[{'='*40}]")
                    print(f"[DEBUG Iter {iteration}] 准备进行 metric-guided densify")

                    if hasattr(gaussians, 'xyz_gradient_accum'):
                        max_grad = torch.max(gaussians.xyz_gradient_accum).item()
                        mean_grad = torch.mean(gaussians.xyz_gradient_accum).item()
                        print(f"  -> 当前最大累积梯度: {max_grad:.6f} (阈值一般是 {opt.densify_grad_threshold})")
                        print(f"  -> 当前平均累积梯度: {mean_grad:.6f}")

                    num_pts_before = gaussians.get_xyz.shape[0]
                    print(f"[TRACKING] Iter {iteration}: 点云数量 BEFORE = {num_pts_before}")

                    size_threshold = opt.size_threshold
                    mv_camlist = sample_mv_cameras(trainCameras, num_cams=mv_num_cams)
                    importance_score = compute_metric_importance(
                        mv_camlist,
                        gaussians,
                        pipe,
                        background,
                        dataset,
                        loss_thresh=mv_loss_thresh,
                        iteration=iteration,
                        debug_dir=mv_debug_dir if mv_debug_dump else None,
                    )
                    score_nonzero = int((importance_score > 0).sum().item())
                    score_max = float(importance_score.max().item()) if importance_score.numel() > 0 else 0.0
                    score_mean = float(importance_score.mean().item()) if importance_score.numel() > 0 else 0.0
                    print(
                        f"[TRACKING] Iter {iteration}: importance_score nonzero={score_nonzero}/{importance_score.numel()} "
                        f"mean={score_mean:.4f} max={score_max:.4f}"
                    )

                    clone_added, split_added, prune_removed = gaussians.densify_and_prune_metric(
                        opt.densify_grad_threshold,
                        0.005,
                        scene.cameras_extent,
                        size_threshold,
                        importance_score=importance_score,
                    )
                    print(
                        f"[TRACKING] Iter {iteration}: clone_added={clone_added}, split_added={split_added}, prune_removed={prune_removed}"
                    )
                    gaussians.compute_3D_filter(cameras=trainCameras)

                    num_pts_after = gaussians.get_xyz.shape[0]
                    delta_pts = num_pts_after - num_pts_before
                    print(f"[TRACKING] Iter {iteration}: 点云数量 AFTER = {num_pts_after} (delta={delta_pts:+d})")
                    if hasattr(gaussians, '_point_ids') and gaussians._point_ids is not None:
                        print(
                            'point_ids shape:', gaussians._point_ids.shape,
                            'unique:', torch.unique(gaussians._point_ids).numel(),
                            'num(-1):', (gaussians._point_ids == -1).sum().item(),
                        )
                    else:
                        print('未找到 _point_ids 或为 None')
                    print(f"[{'='*40}]\n")

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    print(f"\n[🚨 大屠杀预警 🚨] Iter {iteration}: 触发 Opacity Reset (透明度重置)！")
                    print('在接下来的几百步内，极低透明度的点将被无情裁剪，点云数量大概率会发生断崖式下跌，这是正常现象！')
                    gaussians.reset_opacity()
                    opt.lambda_opacity = 0.01
                    opacity_cooldown_iter = 500
                    print(f"Turn off opacity regularization for {opacity_cooldown_iter} iterations\n")

                    if importance_score is None:
                        mv_camlist = sample_mv_cameras(trainCameras, num_cams=mv_num_cams)
                        importance_score = compute_metric_importance(
                            mv_camlist,
                            gaussians,
                            pipe,
                            background,
                            dataset,
                            loss_thresh=mv_loss_thresh,
                            iteration=iteration,
                            debug_dir=mv_debug_dir if mv_debug_dump else None,
                        )

                    size_threshold = opt.size_threshold
                    num_pts_before = gaussians.get_xyz.shape[0]
                    print(f"[TRACKING] Iter {iteration}: 点云数量 BEFORE densify/prune = {num_pts_before}")
                    clone_added, split_added, prune_removed = gaussians.densify_and_prune_metric(
                        opt.densify_grad_threshold,
                        0.005,
                        scene.cameras_extent,
                        size_threshold,
                        importance_score=importance_score,
                    )
                    print(
                        f"[TRACKING] Iter {iteration}: opacity-reset clone_added={clone_added}, split_added={split_added}, prune_removed={prune_removed}"
                    )
                    num_pts_after = gaussians.get_xyz.shape[0]
                    delta_pts = num_pts_after - num_pts_before
                    print(f"[TRACKING] Iter {iteration}: 点云数量 AFTER densify/prune = {num_pts_after} (delta={delta_pts:+d})")
                    gaussians.compute_3D_filter(cameras=trainCameras)



            if iteration % 100 == 0 and iteration > opt.densify_until_iter:
                if iteration < opt.iterations - 100:
                    # don't update in the end of training
                    gaussians.compute_3D_filter(cameras=trainCameras) # + pseudoCameras)
        
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

@torch.no_grad()
def render_idu_set(views, gaussians, pipeline, background, kernel_size, idu_random_ap=False):
    imgs = []
    for view in tqdm(views, desc="IDU Rendering progress"):
        rendering = render(view, gaussians, pipeline, background, kernel_size=kernel_size, testing=(not idu_random_ap))["render"]
        img = rendering.cpu().numpy().transpose(1, 2, 0)
        imgs.append(img)
    return imgs

@torch.no_grad()
def generate_idu_training_set(
    dataset : ModelParams,
    checkpoint_path : str,
    pipeline : PipelineParams,
    targets, elevation, radius, idu_num_cams, idu_num_samples_per_view, height=512, width=512, fov_x=60.0,
    num_steps: int=50, strength=0.1, guidance_scale=1, eta=0.5,
    use_flow_edit: bool=False, flow_edit_n_min: int=0, flow_edit_n_max: int=15, flow_edit_n_max_end: int=15, flow_edit_n_avg: int=1, model_type: str="FLUX",
    use_difix3d: bool=False, difix3d_model: str="nvidia/difix", difix3d_steps: int=1, 
    use_dreamscene: bool=False, use_sd21: bool=True,
    difix3d_guidance: float=0.0, difix3d_timesteps: list=None, difix3d_use_reference: bool=False,
    difix3d_prompt: str="remove degradation",
    refine=True, idu_no_curriculum=False, idu_random_ap=False,
    azimuth_span_deg: float=360.0, azimuth_start_deg: float=0.0, theta_jitter_deg: float=0.0,
    road_prior=None, road_preserve_enabled: bool=False, road_global_freeze_full_road: bool=False, road_global_mask_dilation: int=10,
    opt=None,
):

    gaussians = GaussianModel(dataset.sh_degree, dataset.appearance_enabled, dataset.appearance_n_fourier_freqs, dataset.appearance_embedding_dim)
    print(f"Loading model from checkpoint {checkpoint_path}")
    (model_params, first_iter) = torch.load(checkpoint_path, weights_only=False)


    gaussians.load_from_checkpoints(model_params)
    base_dir = os.path.dirname(checkpoint_path)
    print(base_dir)
    scene = Scene(dataset, gaussians, load_iteration=first_iter, shuffle=False, ply_path=base_dir)

    
    # print(gaussians._xyz.shape)
    # # print Gaussian scale statistics
    # gs_scale = gaussians.get_scaling.max(dim=1).values
    # print("Min: ", gs_scale.min().item())
    # print("Max: ", gs_scale.max().item())
    # print("Mean: ", gs_scale.mean().item())
    # print("Std: ", gs_scale.std().item())
    # print("Median: ", gs_scale.median().item())
    # print("Q99: ", gs_scale.kthvalue(int(0.99 * gs_scale.shape[0]), dim=0).values.item())
    
    bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size

    idu_cam_infos = []
    if isinstance(elevation, list) and isinstance(radius, list):
        assert len(elevation) == len(radius)
        assert idu_no_curriculum, "When using multiple elevations and radii, idu_no_curriculum must be set to True"
        for ele, rad in zip(elevation, radius):
            for target in targets:
                idu_cam_infos += gen_idu_orbit_camera(
                    target,
                    ele,
                    rad,
                    idu_num_cams,
                    idu_num_samples_per_view,
                    height,
                    width,
                    fov_x,
                    azimuth_span_deg=azimuth_span_deg,
                    azimuth_start_deg=azimuth_start_deg,
                    theta_jitter_deg=theta_jitter_deg,
                )
        num_cams = len(idu_cam_infos)
        idu_cam_infos = random.sample(idu_cam_infos, num_cams // len(elevation))
        print("Warning! Sampling a subset of cameras for each elevation/radius pair")
    else:
        for target in targets:
            idu_cam_infos += gen_idu_orbit_camera(
                target,
                elevation,
                radius,
                idu_num_cams,
                idu_num_samples_per_view,
                height,
                width,
                fov_x,
                use_new_id=(not idu_random_ap),
                num_train_cams=(len(scene.getTrainCameras()) if idu_random_ap else None),
                azimuth_span_deg=azimuth_span_deg,
                azimuth_start_deg=azimuth_start_deg,
                theta_jitter_deg=theta_jitter_deg
            )
    print(f"Generated {len(idu_cam_infos)} IDU cameras")
    print_all_cam_infos(idu_cam_infos, title=f"IDU CameraInfos | elevation={elevation}, radius={radius}")

    cam_lists = cameraList_from_camInfos(idu_cam_infos, 1, dataset, is_pseudo_cam=idu_random_ap)
    imgs = render_idu_set(cam_lists, gaussians, pipeline, background, kernel_size, idu_random_ap)

    # render folder, used to store the unprocessed images
    frames_path = os.path.join(dataset.model_path, "idu", f"e{elevation}_r{radius}", "render")
    os.makedirs(frames_path, exist_ok=True)
    for idx, img in enumerate(imgs):
        img_path = os.path.join(frames_path, '{0:05d}'.format(idx) + ".png")
        Image.fromarray((img * 255 + 0.5).clip(0, 255).astype(np.uint8)).save(img_path)
    
    # Load 
    refine_path = os.path.join(dataset.model_path, "idu", f"e{elevation}_r{radius}", "render_refine")
    refine_pipe = None
    
    final_imgs = []
    if refine:
        if use_flow_edit:
            refine_pipe = get_flow_edit_refine_idu_cls()(
                save_path = refine_path,
                device="cuda:0",
                model_type=model_type
            )
            final_imgs = refine_pipe.run(
                imgs,
                n_min=flow_edit_n_min,
                n_max=flow_edit_n_max,
                n_max_end=flow_edit_n_max_end,
                n_avg=flow_edit_n_avg
            )
        elif use_difix3d:
            refine_pipe = Difix3DRefineIDU(
                save_path=refine_path,
                device="cuda:0",
                model_name=difix3d_model,
                use_reference=difix3d_use_reference
            )
            final_imgs = refine_pipe.run(
                imgs,
                prompt=difix3d_prompt,
                num_inference_steps=difix3d_steps,
                timesteps=difix3d_timesteps,
                guidance_scale=difix3d_guidance
            )
        elif use_dreamscene:
            refine_pipe = DreamSceneRefineIDU(
                save_path=refine_path,
                device="cuda:0",
                model="sd21" if use_sd21 else "diffusionsat",
            )
            final_imgs = refine_pipe.run(
                imgs,
            )
        else:
            raise NotImplementedError("DiffusionSat refine is deprecated")
        if refine_pipe:
            del refine_pipe
        torch.cuda.empty_cache()
    else:   
        for img in imgs:
            # from torch tensor to PIL
            final_imgs.append(Image.fromarray((img * 255 + 0.5).clip(0, 255).astype(np.uint8)))

    if road_preserve_enabled and road_prior is not None and final_imgs:
        compose_dir = os.path.join(dataset.model_path, "idu", f"e{elevation}_r{radius}", "road_preserve_global")
        masked_edit_enabled = bool(getattr(opt, "road_masked_edit_enabled", False))
        global_freeze_full_road = bool(
            masked_edit_enabled or (road_global_freeze_full_road and not getattr(opt, "road_preserve_lane_only", True))
        )
        final_imgs = apply_road_preserve_composite(
            imgs,
            final_imgs,
            idu_cam_infos,
            road_prior,
            save_dir=compose_dir,
            freeze_full_road=global_freeze_full_road,
            road_mask_dilation=road_global_mask_dilation,
            lane_mask_dilation=2,
            masked_edit_enabled=masked_edit_enabled,
            protect_lane_markings_in_edit_mask=getattr(opt, "road_masked_edit_protect_lane_markings", False),
        )

    depth_path = os.path.join(dataset.model_path, "idu", f"e{elevation}_r{radius}", "render_depth")
    os.makedirs(depth_path, exist_ok=True)
    from submodules.MoGe.idu_depth import MoGeIDU
    moge = MoGeIDU(
        depth_path,
        device = "cuda:0",
        fov_x=fov_x
    )
    depths = moge.run(final_imgs)


    final_idu_cam_infos = []
    # Save to cam_infos
    for idx, cam_info in enumerate(idu_cam_infos):
        final_cam_info = CameraInfo(
            uid=cam_info.uid, R=cam_info.R, T=cam_info.T, 
            FovY=cam_info.FovY, FovX=cam_info.FovX, 
            cx=0, cy=0,
            image=final_imgs[idx], image_path=cam_info.image_path,
            image_name=cam_info.image_name, 
            depth=depths[idx], mask=None,
            width=cam_info.width, height=cam_info.height
        )
        final_idu_cam_infos.append(final_cam_info)

    final_cam_lists = cameraList_from_camInfos(final_idu_cam_infos, 1, dataset, is_idu=True, is_pseudo_cam=idu_random_ap)
        
    del moge
    del gaussians
    torch.cuda.empty_cache()

    return final_cam_lists

@torch.no_grad()
def generate_pseudo_cams(
    dataset : ModelParams,
    num_cams: int,
    num_train_cams: int,
    elevation: float=80.0,
    radius: float=300.0,
    target_std: float=64.0
):
    idu_cam_infos = []
    for _ in range(num_cams):
        mean = torch.tensor([0., 0.])
        std = torch.tensor([target_std, target_std])
        xy = torch.normal(mean, std)
        z = torch.tensor([0])
        target = torch.cat((xy, z)).tolist()
        gen_cams = gen_idu_orbit_camera(
            target,
            elevation=elevation,
            radius=radius,
            num_cams=12,
            num_samples=1,
            height=1024,
            width=1024,
            fov=60.0,
            use_new_id=False,
            num_train_cams=num_train_cams
        )
        gen_cam = random.choice(gen_cams)
        idu_cam_infos.append(gen_cam)

    print(f"Generated {len(idu_cam_infos)} pseudo cameras with e={elevation:.2f} r={radius:.2f}")

    final_idu_cam_infos = []
    # Save to cam_infos
    for idx, cam_info in enumerate(idu_cam_infos):
        final_cam_info = CameraInfo(
            uid=cam_info.uid, R=cam_info.R, T=cam_info.T, 
            FovY=cam_info.FovY, FovX=cam_info.FovX, 
            cx=0, cy=0,
            image=Image.new("1", (cam_info.width, cam_info.height), (0)), image_path=cam_info.image_path,
            image_name=cam_info.image_name, 
            depth=None, mask=None,
            width=cam_info.width, height=cam_info.height
        )
        final_idu_cam_infos.append(final_cam_info)

    final_cam_lists = cameraList_from_camInfos(final_idu_cam_infos, 1, dataset, is_pseudo_cam=True)
    

    return final_cam_lists

def training_idu_episode(
        dataset, opt, pipe, 
        checkpoint_path,
        targets, elevation, radius, fov,
        idu_num_cams, idu_num_samples_per_view,
        azimuth_span_deg=360.0, azimuth_start_deg=0.0, theta_jitter_deg=0.0
    ):
    # NOTE: generate pose -> render frame -> refined using DiffusionSat -> use MoGe to predict monocular depth
    if opt.use_lpips_loss:
        import lpips
        lpips_loss_fn = lpips.LPIPS(net=opt.lpips_net)
        for param in lpips_loss_fn.parameters():
            param.requires_grad = False
        lpips_loss_fn.cuda()
        print("Initialized LPIPS loss")
    # Generate IDU training set
    if not opt.idu_no_curriculum:
        assert isinstance(elevation, float) and isinstance(radius, float)
    else:
        assert isinstance(elevation, list) and isinstance(radius, list), "Elevation and radius should be list when no_curriculum is True"
    
    # Validate refinement method selection
    if opt.idu_use_flow_edit and opt.idu_use_difix3d:
        raise ValueError("Cannot use both FlowEdit and Difix3D simultaneously. Please choose one refinement method.")
    
    if opt.idu_refine and not opt.idu_use_flow_edit and not opt.idu_use_difix3d and not opt.idu_use_dreamscene:
        print("Warning: Refinement is enabled but no refinement method is selected. Defaulting to FlowEdit.")
        opt.idu_use_flow_edit = True

    road_prior = None
    road_local_cam_list = []
    if getattr(opt, "road_local_refine_enabled", False):
        print("[RoadPreserve] road_local_refine is enabled")
    if getattr(opt, "road_preserve_enabled", False) or getattr(opt, "road_local_refine_enabled", False):
        road_prior = ensure_road_prior(dataset, checkpoint_path, pipe, opt)
        if road_prior is None:
            print("[RoadPreserve] Warning: road prior is unavailable; preserve/local branch will be skipped")

    pure_road_local_mode = bool(
        getattr(opt, "road_follow_cameras_enabled", False)
        and getattr(opt, "road_local_refine_enabled", False)
        and getattr(opt, "road_local_train_enabled", False)
        and float(getattr(opt, "idu_train_ratio", 0.0)) <= 0.0
    )

    if pure_road_local_mode:
        print("[RoadPreserve] Pure road-overhead training mode: skipping global IDU camera generation")
        idu_cam_list = []
    else:
        idu_cam_list = generate_idu_training_set(
            dataset,
            checkpoint_path,
            pipe,
            targets, elevation, radius, idu_num_cams, idu_num_samples_per_view, height=opt.idu_render_size, width=opt.idu_render_size, fov_x=fov, # GES: fov_x = 20.0, satellite: 60.0
            num_steps=opt.idu_ddim_step, strength=opt.idu_ddim_strength,
            guidance_scale=opt.idu_ddim_guidance_scale, eta=opt.idu_ddim_eta,
            use_flow_edit=opt.idu_use_flow_edit, flow_edit_n_min=opt.idu_flow_edit_n_min, flow_edit_n_max=opt.idu_flow_edit_n_max, flow_edit_n_max_end=opt.idu_flow_edit_n_max_end, flow_edit_n_avg=opt.idu_flow_edit_n_avg,
            model_type=opt.idu_model_type,
            use_difix3d=opt.idu_use_difix3d, difix3d_model=opt.idu_difix3d_model, difix3d_steps=opt.idu_difix3d_steps,
            difix3d_guidance=opt.idu_difix3d_guidance, difix3d_timesteps=opt.idu_difix3d_timesteps, 
            difix3d_use_reference=opt.idu_difix3d_use_reference, difix3d_prompt=opt.idu_difix3d_prompt,
            use_dreamscene=opt.idu_use_dreamscene, use_sd21=opt.idu_use_sd21,
            refine=opt.idu_refine, idu_no_curriculum=opt.idu_no_curriculum, idu_random_ap=opt.idu_random_ap,
            azimuth_span_deg=azimuth_span_deg, azimuth_start_deg=azimuth_start_deg, theta_jitter_deg=theta_jitter_deg,
            road_prior=road_prior,
            road_preserve_enabled=getattr(opt, "road_preserve_enabled", False),
            road_global_freeze_full_road=getattr(opt, "road_global_freeze_full_road", False),
            road_global_mask_dilation=getattr(opt, "road_global_mask_dilation", 10),
            opt=opt,
        )

    if road_prior is not None and getattr(opt, "road_local_refine_enabled", False):
        road_local_cam_list = generate_road_local_training_set(dataset, checkpoint_path, pipe, road_prior, opt)

    # load Gaussians and scene
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(
        dataset.sh_degree,
        dataset.appearance_enabled,
        dataset.appearance_n_fourier_freqs,
        dataset.appearance_embedding_dim
    )
    scene = Scene(dataset, gaussians)
    # set synthetic camera pools
    scene.train_idu_cameras[1.0] = idu_cam_list
    if road_local_cam_list:
        scene.train_road_local_cameras[1.0] = road_local_cam_list
        print(f"[RoadPreserve] Attached {len(road_local_cam_list)} road-local cameras to the training scene")
    gaussians.training_setup(
        opt,
        num_train_cameras=len(scene.getTrainCameras()),
        from_scratch=False  
        # NOTE: set appearacne lr to zero and set the xyz lr scheduler
    )
    if checkpoint_path:
        print(f"Restoring model from checkpoint {checkpoint_path}")
        # original implementation
        (model_params, first_iter) = torch.load(checkpoint_path, weights_only=False)


        gaussians.restore(model_params, opt, iterative_datasets_update=True)
        print("Restored model from checkpoint at iteration {}".format(first_iter))
        opt.iterations = first_iter + opt.idu_episode_iterations  # TODO: make this a parameter
        idu_densify_until_iter = first_iter + opt.idu_densify_until_iter
        assert idu_densify_until_iter < opt.iterations
        print(f"Set iterations to {opt.iterations}, densify until {idu_densify_until_iter}")
    else:
        raise ValueError("Checkpoint is required for iterative datasets update")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    trainCameras = scene.getTrainCameras().copy()
    testCameras = scene.getTestCameras().copy()
    trainIDUCameras = scene.getTrainIDUCameras().copy()
    trainRoadLocalCameras = scene.getTrainRoadLocalCameras().copy()
    allCameras = trainCameras + trainIDUCameras + trainRoadLocalCameras + testCameras

    num_train_cams = len(trainCameras)
    
    # highresolution index
    highresolution_index = []
    for index, camera in enumerate(trainCameras):
        if camera.image_width >= 800:
            highresolution_index.append(index)

    gaussians.compute_3D_filter(cameras=trainCameras + trainIDUCameras + trainRoadLocalCameras)

    viewpoint_train_stack = None
    viewpoint_train_idu_stack = None
    viewpoint_train_road_local_stack = None
    pseudo_stack = None
    ema_loss_for_log = 0.0
    ema_depth_loss_for_log = 0.0
    ema_opacity_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    testing_iterations = [iter for iter in range(first_iter, opt.iterations + 2, opt.idu_testing_interval)][1:] # skip first iter
    if opt.iterations not in testing_iterations:
        testing_iterations.append(opt.iterations)
    checkpoint_iterations = [opt.iterations]


    checkpoint_path = None

    opacity_cooldown_iter = None
    origin_lambda_opacity = opt.lambda_opacity

    print(
        f"[IDU] Sampling ratios | real={max(0.0, 1.0 - float(opt.idu_train_ratio) - float(getattr(opt, 'road_local_train_ratio', 0.0))):.3f} "
        f"idu={float(opt.idu_train_ratio):.3f} road_local={float(getattr(opt, 'road_local_train_ratio', 0.0)):.3f}"
    )

    for iteration in range(first_iter, opt.iterations + 1):        
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None
        
        if opacity_cooldown_iter is not None:
            if opacity_cooldown_iter > 0:
                opacity_cooldown_iter -= 1
            else:
                opacity_cooldown_iter = None
                opt.lambda_opacity = origin_lambda_opacity
                print(f"Restore lambda opacity to {opt.lambda_opacity}")

        iter_start.record()

        gaussians.update_learning_rate(iteration - first_iter)  # NOTE: modified for IDU

        # Every 1000 its we increase the levels of SH up to a maximum degree
        # if iteration % 1000 == 0:
        #     gaussians.oneupSHdegree()

        # Pick a random Camera
        viewpoint_mode = "real"
        synthetic_phase_active = iteration + opt.idu_iter_full_train <= opt.iterations
        idu_ratio = max(0.0, float(opt.idu_train_ratio)) if trainIDUCameras and synthetic_phase_active else 0.0
        road_local_ratio = 0.0
        if trainRoadLocalCameras and synthetic_phase_active and getattr(opt, "road_local_train_enabled", False):
            road_local_ratio = max(0.0, float(getattr(opt, "road_local_train_ratio", 0.15)))
        real_ratio = max(0.0, 1.0 - idu_ratio - road_local_ratio)
        total_ratio = idu_ratio + road_local_ratio + real_ratio
        if total_ratio <= 0:
            real_ratio = 1.0
            total_ratio = 1.0
        idu_ratio /= total_ratio
        road_local_ratio /= total_ratio
        real_ratio /= total_ratio

        sample = random.random()
        if road_local_ratio > 0 and sample < road_local_ratio:
            viewpoint_mode = "road_local"
            if not viewpoint_train_road_local_stack:
                viewpoint_train_road_local_stack = scene.getTrainRoadLocalCameras().copy()
            viewpoint_cam = viewpoint_train_road_local_stack.pop(randint(0, len(viewpoint_train_road_local_stack)-1))
            lambda_depth = opt.lambda_depth if getattr(opt, "road_local_use_moge", False) else 0
        elif idu_ratio > 0 and sample < road_local_ratio + idu_ratio:
            viewpoint_mode = "idu"
            if not viewpoint_train_idu_stack:
                viewpoint_train_idu_stack = scene.getTrainIDUCameras().copy()
            viewpoint_cam = viewpoint_train_idu_stack.pop(randint(0, len(viewpoint_train_idu_stack)-1))
            lambda_depth = opt.lambda_depth
        else:
            if not viewpoint_train_stack:
                viewpoint_train_stack = scene.getTrainCameras().copy()
            viewpoint_cam = viewpoint_train_stack.pop(randint(0, len(viewpoint_train_stack)-1))
            lambda_depth = 0

        synthetic_viewpoint = viewpoint_mode != "real"

        #TODO ignore border pixels
        if dataset.ray_jitter:
            subpixel_offset = torch.rand((int(viewpoint_cam.image_height), int(viewpoint_cam.image_width), 2), dtype=torch.float32, device="cuda") - 0.5
            # subpixel_offset *= 0.0
        else:
            subpixel_offset = None

        render_pkg = render(
            viewpoint_cam, 
            gaussians, 
            pipe, 
            background, 
            kernel_size=dataset.kernel_size, 
            subpixel_offset=subpixel_offset,
            testing=(synthetic_viewpoint and not opt.idu_random_ap)
            # If running iterative datasets update, render image using mean of training embedding
        )
        image, depth, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["render_depth"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # Loss
        mask = viewpoint_cam.original_mask.cuda()
        gt_image = mask * viewpoint_cam.original_image.cuda()
        gt_depth = mask * viewpoint_cam.original_depth.cuda()

        image = mask * image
        depth = mask * depth
        
        # sample gt_image with subpixel offset
        loss = None
        if dataset.resample_gt_image:
            gt_image = create_offset_gt(gt_image, subpixel_offset)
        if viewpoint_mode != "idu" or opt.idu_refine:
            Ll1 = l1_loss(image, gt_image)
            if opt.use_lpips_loss:
                lpips_value = lpips_loss_fn(image.unsqueeze(0)*2.0-1.0,  gt_image.unsqueeze(0)*2.0-1.0).mean()
                loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * lpips_value
            else:
                ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
                loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        else:
            Ll1 = torch.tensor(0.0)


        depth_loss = 0.0
        if lambda_depth > 0:
            gt_depth = gt_depth.reshape(-1, 1)
            depth = depth.reshape(-1, 1)
            nan_inf_mask = torch.isnan(depth) | torch.isinf(depth) | torch.isnan(gt_depth) | torch.isinf(gt_depth)
            depth = depth[~nan_inf_mask]
            gt_depth = gt_depth[~nan_inf_mask]
            depth_loss += depth_loss_func(gt_depth, depth)
            if torch.isnan(depth_loss).sum() == 0:
                if loss:
                    loss += lambda_depth * depth_loss
                else:
                    loss = lambda_depth * depth_loss
            else:
                depth_loss = 0.0

            # loss += lambda_depth * depth_loss
        if opt.lambda_pseudo_depth > 0 and iteration % opt.sample_pseudo_interval == 0:
            if not pseudo_stack:
                # sample elevation from 80 to 45
                elevation = (first_iter + opt.idu_episode_iterations - iteration) / opt.idu_episode_iterations * (85 - 45) + 45
                # radius = (first_iter + opt.idu_episode_iterations - iteration) / opt.idu_episode_iterations * (300 - 250) + 250
                radius = (first_iter + opt.idu_episode_iterations - iteration) / opt.idu_episode_iterations * (150 - 75) + 75  # For GES

                pseudo_stack = generate_pseudo_cams(dataset, opt.num_pseudo_cams, num_train_cams, elevation, radius)
            
            pseudo_cam = pseudo_stack.pop(randint(0, len(pseudo_stack) - 1))
            render_pkg = render(
                pseudo_cam, 
                gaussians, 
                pipe, 
                background, 
                kernel_size=dataset.kernel_size, 
                subpixel_offset=subpixel_offset
            )
            render_image, render_depth = render_pkg["render"], render_pkg["render_depth"]
            
            render_image_pil = to_pil_image(render_image)
            moge_depth = get_moge_standalone().run([render_image_pil], pbar=False)[0]
            gt_depth = torch.tensor(moge_depth).to(render_depth.device)

            gt_depth = gt_depth.reshape(-1, 1)
            render_depth = render_depth.reshape(-1, 1)
            depth_loss_pseudo = depth_loss_func(gt_depth, render_depth)

            if torch.isnan(depth_loss_pseudo).sum() == 0:
                loss_scale = 1.0
                loss += loss_scale * opt.lambda_pseudo_depth * depth_loss_pseudo
                depth_loss += depth_loss_pseudo
        
        opacity_loss = 0.0
        if opt.lambda_opacity > 0:
            # Get each gaussians' opacity and use cross entropy loss
            opacity = gaussians.get_opacity.clamp(1.0e-3, 1.0 - 1.0e-3)
            opacity_loss = torch.nn.functional.binary_cross_entropy(opacity, opacity)
            # opacity_loss = torch.mean(-opacity * torch.log(opacity + 1e-6))
            if loss:
                loss += opt.lambda_opacity * opacity_loss
            else:
                loss = opt.lambda_opacity * opacity_loss

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if (lambda_depth > 0 or opt.lambda_pseudo_depth > 0) and not isinstance(depth_loss, float):
                if math.isnan(ema_depth_loss_for_log):
                    ema_depth_loss_for_log = depth_loss.item()
                else:
                    ema_depth_loss_for_log = 0.4 * depth_loss.item() + 0.6 * ema_depth_loss_for_log
            else:
                ema_depth_loss_for_log = 0
            if opt.lambda_opacity > 0:
                ema_opacity_loss_for_log = 0.4 * opacity_loss.item() + 0.6 * ema_opacity_loss_for_log
            else:
                ema_opacity_loss_for_log = 0.6 * ema_opacity_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.{7}f}", 
                    "Depth Loss": f"{ema_depth_loss_for_log:.{7}f}",
                    "Opacity Loss": f"{ema_opacity_loss_for_log:.{7}f}",
                    "# of GS": f"{gaussians.get_xyz.shape[0]}"
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(
                tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, dataset.kernel_size),
                iterative_datasets_update=True
            )

            # Densification
            if iteration < idu_densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    gaussians.compute_3D_filter(cameras=trainCameras + trainIDUCameras + trainRoadLocalCameras)

                if (iteration % opt.opacity_reset_interval == 0 and iteration < opt.iterations - 100) or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
                    opt.lambda_opacity = 0.0
                    opacity_cooldown_iter = opt.idu_opacity_cooling_iterations
                    print(f"Turn off opacity regularization for {opacity_cooldown_iter} iterations")

            if iteration % 100 == 0 and iteration > idu_densify_until_iter:
                if iteration < opt.iterations - 100:
                    # don't update in the end of training
                    gaussians.compute_3D_filter(cameras=trainCameras + trainIDUCameras + trainRoadLocalCameras)
        
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                checkpoint_path = scene.model_path + "/chkpnt" + str(iteration) + ".pth"
                torch.save((gaussians.capture(), iteration), checkpoint_path)
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
    import gc
    torch.cuda.empty_cache()
    gc.collect()   
    return checkpoint_path

def training_idu(dataset, opt, pipe, init_checkpoint_path):
    start_checkpoint_path = init_checkpoint_path
    opt.opacity_reset_interval = opt.idu_opacity_reset_interval
    base_episode_iterations = max(1, int(opt.idu_episode_iterations))
    base_densify_until_iter = max(0, int(opt.idu_densify_until_iter))

    def _parse_episode_iteration_schedule(raw_schedule) -> list[int]:
        if raw_schedule is None:
            return []
        if isinstance(raw_schedule, str):
            values = [item.strip() for item in raw_schedule.split(",")]
        else:
            values = [str(item).strip() for item in raw_schedule]
        schedule: list[int] = []
        for value in values:
            if not value:
                continue
            episode_iter = int(value)
            if episode_iter <= 0:
                raise ValueError(f"All idu_episode_iteration_schedule values must be positive, got {episode_iter}")
            schedule.append(episode_iter)
        return schedule

    def _apply_episode_iteration_config(episode_idx: int, episode_iterations: int) -> None:
        opt.idu_episode_iterations = max(1, int(episode_iterations))
        opt.idu_testing_interval = max(1, opt.idu_episode_iterations // 4)
        opt.idu_position_lr_max_steps = opt.idu_episode_iterations
        opt.idu_densify_until_iter = min(base_densify_until_iter, max(opt.idu_episode_iterations - 1, 0))
        print(
            f"[IDU] Episode {episode_idx + 1}: iterations={opt.idu_episode_iterations}, "
            f"testing_interval={opt.idu_testing_interval}, densify_until={opt.idu_densify_until_iter}"
        )

    opt.idu_testing_interval = max(1, base_episode_iterations // 4)
    opt.idu_position_lr_max_steps = base_episode_iterations

    idu_params = opt.idu_params.get(opt.datasets_type)
    if idu_params is not None:
        opt.idu_radius_list = idu_params.radius_list
        opt.idu_elevation_list = idu_params.elevation_list
        opt.idu_fov = idu_params.fov
    else:
        opt.idu_radius_list = []
        opt.idu_elevation_list = []
        opt.idu_fov = opt.idu_fov_fallback
        if opt.idu_curriculum_mode == "fixed":
            raise ValueError(
                f"datasets_type={opt.datasets_type} is not registered in opt.idu_params. "
                "Use --idu_curriculum_mode adaptive or add a fixed curriculum entry."
            )
        print(
            f"Warning: datasets_type={opt.datasets_type} is not registered in opt.idu_params. "
            f"Adaptive IDU will use fallback fov={opt.idu_fov}."
        )

    print("===== IDU Params =====")
    print(f"Datasets Type: {opt.datasets_type}")
    print(f"Curriculum Mode: {opt.idu_curriculum_mode}")
    print(f"Radius List: {opt.idu_radius_list}")
    print(f"Elevation List: {opt.idu_elevation_list}")
    print(f"FOV: {opt.idu_fov}")
    print("======================")

    curriculum_debug_dir = os.path.join(dataset.model_path, "idu_curriculum")
    os.makedirs(curriculum_debug_dir, exist_ok=True)
    road_episode_heights = _parse_episode_height_schedule(getattr(opt, "road_follow_episode_heights", ""))

    def _apply_road_episode_height(episode_idx: int) -> None:
        if not road_episode_heights:
            return
        schedule_idx = min(max(episode_idx, 0), len(road_episode_heights) - 1)
        opt.road_follow_camera_height = float(road_episode_heights[schedule_idx])
        print(
            f"[RoadPreserve] Episode {episode_idx + 1}: road_overhead camera_height={opt.road_follow_camera_height:.2f}m "
            f"tilt={float(getattr(opt, 'road_follow_tilt_deg', 0.0)):.2f}deg"
        )

    if opt.idu_curriculum_mode == "fixed":
        x = np.linspace(-opt.idu_grid_width / 2, opt.idu_grid_width / 2, opt.idu_grid_size + 2)
        y = np.linspace(-opt.idu_grid_height / 2, opt.idu_grid_height / 2, opt.idu_grid_size + 2)
        x = x[1:-1]
        y = y[1:-1]
        xx, yy = np.meshgrid(x, y)
        targets = np.stack([xx, yy, np.zeros_like(xx)], axis=-1).reshape(-1, 3).tolist()

        if not opt.idu_no_curriculum:
            for episode_idx, (radius, elevation) in enumerate(zip(opt.idu_radius_list, opt.idu_elevation_list)):
                _apply_road_episode_height(episode_idx)
                print(f"Training IDU episode with elevation {elevation} and radius {radius}")
                print(f"# of IDU targets: {len(targets)}")
                start_checkpoint_path = training_idu_episode(
                    dataset, opt, pipe,
                    checkpoint_path=start_checkpoint_path,
                    targets=targets, elevation=elevation, radius=radius, fov=opt.idu_fov,
                    idu_num_cams=opt.idu_num_cams,
                    idu_num_samples_per_view=opt.idu_num_samples_per_view
                )
        else:
            print("===== Disable IDU curriculum learning =====")
            assert opt.idu_episode_iterations == 10000, "IDU episode iterations should be 10000"
            assert opt.idu_densify_until_iter == 9000, "IDU episode iterations should be 9000"
            for episode_idx in range(5):
                _apply_road_episode_height(episode_idx)
                start_checkpoint_path = training_idu_episode(
                    dataset, opt, pipe,
                    checkpoint_path=start_checkpoint_path,
                    targets=targets, elevation=opt.idu_elevation_list, radius=opt.idu_radius_list, fov=opt.idu_fov,
                    idu_num_cams=opt.idu_num_cams,
                    idu_num_samples_per_view=opt.idu_num_samples_per_view
                )
        return

    if opt.idu_curriculum_mode != "adaptive":
        raise ValueError(f"Unsupported idu_curriculum_mode={opt.idu_curriculum_mode}. Use fixed or adaptive.")

    if opt.idu_no_curriculum:
        print("Warning: idu_no_curriculum is ignored when idu_curriculum_mode=adaptive")

    episode_records = []
    episode_iteration_schedule = _parse_episode_iteration_schedule(getattr(opt, "idu_episode_iteration_schedule", ""))
    if episode_iteration_schedule:
        num_episodes = len(episode_iteration_schedule)
        if int(getattr(opt, "idu_adaptive_num_episodes", num_episodes)) != num_episodes:
            print(
                f"[IDU] Overriding idu_adaptive_num_episodes={getattr(opt, 'idu_adaptive_num_episodes', num_episodes)} "
                f"with schedule length {num_episodes}"
            )
    else:
        num_episodes = max(1, int(opt.idu_adaptive_num_episodes))
        episode_iteration_schedule = [base_episode_iterations] * num_episodes

    print("===== Adaptive IDU curriculum =====")
    print(f"Adaptive episodes: {num_episodes}")
    print(f"Episode iteration schedule: {episode_iteration_schedule}")
    if getattr(opt, "idu_force_target_z_zero", False):
        print("[IDU] Forcing adaptive target z to 0.0 for all episodes")
    if getattr(opt, "idu_force_origin_target_grid", False):
        print(
            "[IDU] Forcing adaptive target grid to the fixed origin-centered layout "
            f"grid_size={int(opt.idu_grid_size)} width={float(opt.idu_grid_width):.1f} height={float(opt.idu_grid_height):.1f} z=0.0"
        )
    print("===================================")

    for episode_idx in range(num_episodes):
        episode_iterations = episode_iteration_schedule[episode_idx]
        _apply_episode_iteration_config(episode_idx, episode_iterations)
        _apply_road_episode_height(episode_idx)
        scene_stats = extract_adaptive_idu_scene_stats(dataset, start_checkpoint_path)
        episode_cfg = build_adaptive_idu_episode(scene_stats, opt, episode_idx, num_episodes)
        if getattr(opt, "idu_force_origin_target_grid", False):
            targets = build_idu_targets(
                [0.0, 0.0, 0.0],
                int(opt.idu_grid_size),
                float(opt.idu_grid_width),
                float(opt.idu_grid_height),
                target_z=0.0,
            )
        else:
            target_z = 0.0 if getattr(opt, "idu_force_target_z_zero", False) else episode_cfg["scene_center"][2]
            targets = build_idu_targets(
                episode_cfg["scene_center"],
                episode_cfg["grid_size"],
                episode_cfg["target_grid_width"],
                episode_cfg["target_grid_height"],
                target_z=target_z,
            )

        print_adaptive_idu_scene_stats(scene_stats)
        print_adaptive_idu_episode(episode_cfg)
        print_all_targets(targets, title=f"Adaptive IDU Targets | episode {episode_idx + 1}/{num_episodes}")

        record = {
            "checkpoint_in": start_checkpoint_path,
            "checkpoint_out": None,
            "episode_iterations": int(episode_iterations),
            "scene_stats": scene_stats,
            "episode": episode_cfg,
        }
        episode_records.append(record)
        save_adaptive_idu_debug_bundle(curriculum_debug_dir, episode_records)

        start_checkpoint_path = training_idu_episode(
            dataset, opt, pipe,
            checkpoint_path=start_checkpoint_path,
            targets=targets,
            elevation=episode_cfg["elevation"],
            radius=episode_cfg["radius"],
            fov=opt.idu_fov,
            idu_num_cams=opt.idu_num_cams,
            idu_num_samples_per_view=opt.idu_num_samples_per_view,
            azimuth_span_deg=episode_cfg["azimuth_span_deg"],
            azimuth_start_deg=episode_cfg["azimuth_start_deg"],
            theta_jitter_deg=episode_cfg["theta_jitter_deg"],
        )
        record["checkpoint_out"] = start_checkpoint_path
        save_adaptive_idu_debug_bundle(curriculum_debug_dir, episode_records)


def depth_loss_func(gt_depth, depth):
    # gt_depth = torch.nan_to_num(gt_depth, nan=0.0, posinf=0.0, neginf=0.0)
    # depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
    return (1 - pearson_corrcoef(gt_depth, depth)).mean()
    # return min(
    #     1 - pearson_corrcoef(gt_depth, depth),
    #     1 - pearson_corrcoef(1 / (gt_depth + 200.), depth)
    # )

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def colorize_depth_torch(depth_tensor, mask=None, normalize=True, cmap='Spectral'):
    """
    Colorize depth map using matplotlib colormap, implemented for PyTorch tensors.
    Args:
        depth_tensor: Input depth tensor [B, H, W] or [H, W]
        mask: Optional mask tensor [B, H, W] or [H, W]
        normalize: Whether to normalize the depth values
        cmap: Matplotlib colormap name
    Returns:
        Colored depth tensor [B, 3, H, W] or [3, H, W]
    """

    # Process each item in batch
    # Convert to numpy for matplotlib colormap
    depth = depth_tensor[0].detach().cpu().numpy()
    
    if mask is None:
        depth = np.where(depth > 0, depth, np.nan)
    else:
        mask_b = mask[0].detach().cpu().numpy()
        depth = np.where((depth > 0) & mask_b, depth, np.nan)
    
    # Convert to disparity (inverse depth)
    disp = 1 / depth
    
    # Normalize disparity
    if normalize:
        min_disp = np.nanquantile(disp, 0.01)
        max_disp = np.nanquantile(disp, 0.99)
        disp = (disp - min_disp) / (max_disp - min_disp)
    
    # Apply colormap
    colored = plt.get_cmap(cmap)(1.0 - disp)
    colored = np.nan_to_num(colored, 0)
    colored = (colored.clip(0, 1) * 255).astype(np.uint8)[:, :, :3]
    
    # Convert back to torch tensor and rearrange dimensions
    colored = torch.from_numpy(colored).float() / 255.0
    colored = colored.permute(2, 0, 1)  # [H, W, 3] -> [3, H, W]
    
    return colored.to(depth_tensor.device)

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, iterative_datasets_update=False):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = [{'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : scene.getTrainCameras()[::4]}]

        if iterative_datasets_update:
            validation_configs.append({'name': 'train_idu', 'cameras' : scene.getTrainIDUCameras()[::3]})
            validation_configs.append({'name': 'train_road_local', 'cameras' : scene.getTrainRoadLocalCameras()[::3]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs, testing=(config['name'] == 'test'))
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    depth = render_pkg["render_depth"]
                    gt_depth = viewpoint.original_depth.to("cuda")
                    mask = viewpoint.original_mask.cuda()
                    depth = mask * depth
                    gt_depth = mask * gt_depth
                    depth_vis = torch.nan_to_num(depth, nan=0, posinf=0, neginf=0)
                    # Colorize depth
                    colored_depth = colorize_depth_torch(
                        depth_vis,
                    )
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    colored_gt_depth = colorize_depth_torch(
                        mask * gt_depth,
                    )
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        tb_writer.add_images(
                            config['name'] + f"_view_{viewpoint.image_name}/depth_colored",
                            colored_depth[None],  # Add batch dimension
                            global_step=iteration,
                            dataformats='NCHW'
                        )
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                            tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), colored_gt_depth[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])       
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[2000, 3050, 7_000, 10000, 15000, 20000, 21000, 22000, 23000, 30_000, 60100, 61000, 62000, 65000, 67500, 70000, 70100, 71000, 72000, 75000, 77500, 80000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[2000, 3050, 7_000, 10000, 15000, 20000, 21000, 22000, 23000, 30_000, 60100, 61000, 62000, 65000, 67500, 70000, 70100, 71000, 72000, 75000, 77500, 80000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[2000, 3050, 7_000, 10000, 15000, 20000, 21000, 22000, 23000, 30_000, 60100, 61000, 62000, 65000, 67500, 70000, 70000, 70100, 71000, 72000, 75000, 77500, 80000])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--iterative_datasets_update", action="store_true")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    if not args.iterative_datasets_update:
        training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)
    else:
    # Start running iterative datasets update
        training_idu(lp.extract(args), op.extract(args), pp.extract(args), args.start_checkpoint)
    # All done
    print("\nTraining complete.")
