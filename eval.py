"""
Evaluation script for integrated models.
Calculates CLIP-FID, CMMD, PSNR, SSIM, and LPIPS between GT images and method outputs.

Usage:
python eval.py \
    --data_dir results_eval/data_eval_JAX \
    --temp_dir temp_frames_JAX \
    --methods mip-splatting sat-nerf eogs corgs ours_stage1 ours_stage2 \
    --output_file metrics_results_JAX.csv \
    --frame_rate 30 \
    --resolution 1024 \
    --batch_size 64 

python eval.py \
    --data_dir results_eval/data_eval_NYC \
    --temp_dir temp_frames_NYC \
    --methods citydreamer gaussiancity corgs ours_stage1 ours_stage2 \
    --output_file metrics_results_NYC.csv \
    --frame_rate 24 \
    --no_resize \
    --batch_size 64
"""

import os
import cv2
import numpy as np
import torch
import random
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
from pathlib import Path
import argparse
from cleanfid import fid
import shutil
import csv
import warnings
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from cmmd_pytorch.main import compute_cmmd

# Compatibility shim for imgaug on NumPy 2.x.
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
        "others": [np.bool_, np.object_, np.str_, np.bytes_],
    }
    for optional_name, group in (
        ("float128", "float"),
        ("complex256", "complex"),
    ):
        optional_dtype = getattr(np, optional_name, None)
        if optional_dtype is not None:
            np.sctypes[group].append(optional_dtype)

import pyiqa
from pyiqa.archs.ssim_arch import preprocess_rgb, ssim as compute_ssim_map

from utils.roi_eval import (
    load_roi_xyz,
    load_scene_roi_configs,
    overlay_roi_mask,
    project_sampled_roi_masks,
)

# Suppress warnings
warnings.filterwarnings("ignore")

GLOBAL_SCORE_METRICS = {
    "psnr": True,
    "ssim": True,
    "lpips": False,
    "clip_fid": False,
    "cmmd": False,
}

ROI_SCORE_METRICS = {
    "roi_psnr": True,
    "roi_ssim": True,
    "roi_lpips": False,
}

def patchify(image, patch_size, stride=None, min_patches=None):
    """Split an image into overlapping patches of the specified size.

    Args:
        image: Input image as numpy array (height, width, channels)
        patch_size: Tuple of (patch_height, patch_width) or single integer for square patches
        stride: Step size between patches (defaults to 1 for maximum overlap)
        min_patches: Tuple of (min_h_patches, min_w_patches) to ensure minimum coverage

    Returns:
        List of image patches as numpy arrays
    """
    height, width = image.shape[:2]

    # Handle case where patch_size is a single integer (square patches)
    if isinstance(patch_size, int):
        patch_height = patch_width = patch_size
    else:
        patch_height, patch_width = patch_size

    # Calculate stride based on min_patches if provided
    if min_patches is not None:
        min_h_patches, min_w_patches = min_patches

        # Calculate required stride to achieve minimum number of patches
        h_stride = max(1, (height - patch_height) // max(min_h_patches - 1, 1))
        w_stride = max(1, (width - patch_width) // max(min_w_patches - 1, 1))

        # Use the calculated stride
        stride = min(h_stride, w_stride)
    elif stride is None:
        stride = 1

    # Calculate number of patches in each dimension
    num_patches_h = max(1, (height - patch_height) // stride + 1)
    num_patches_w = max(1, (width - patch_width) // stride + 1)

    # For edge cases when the image is smaller than the requested number of patches
    if min_patches is not None:
        min_h_patches, min_w_patches = min_patches
        if num_patches_h < min_h_patches or num_patches_w < min_w_patches:
            # Recalculate strides to force the minimum number of patches
            h_gaps = max(min_h_patches - 1, 1)
            w_gaps = max(min_w_patches - 1, 1)

            h_stride = (height - patch_height) / h_gaps if h_gaps > 0 else 0
            w_stride = (width - patch_width) / w_gaps if w_gaps > 0 else 0

            # Get patch start positions
            h_positions = [int(i * h_stride) for i in range(min_h_patches)]
            w_positions = [int(i * w_stride) for i in range(min_w_patches)]

            # Extract patches at calculated positions
            patches = []
            for y_start in h_positions:
                for x_start in w_positions:
                    y_end = min(y_start + patch_height, height)
                    x_end = min(x_start + patch_width, width)

                    # Adjust start positions to ensure patch size is maintained
                    y_start = max(0, y_end - patch_height)
                    x_start = max(0, x_end - patch_width)

                    patch = image[y_start:y_end, x_start:x_end]

                    # Only add if patch is the right size
                    if patch.shape[0] == patch_height and patch.shape[1] == patch_width:
                        patches.append(patch)

            return patches

    # Initialize list to store patches
    patches = []

    # Extract each patch
    for i in range(num_patches_h):
        for j in range(num_patches_w):
            # Calculate patch coordinates
            y_start = i * stride
            y_end = y_start + patch_height
            x_start = j * stride
            x_end = x_start + patch_width

            # Make sure we don't go out of bounds
            if y_end <= height and x_end <= width:
                # Extract the patch
                patch = image[y_start:y_end, x_start:x_end]
                patches.append(patch)

    return patches

def extract_frames(video_path, output_dir, frame_rate=1, prefix="", resolution=None):
    """Extract frames from a video file"""
    os.makedirs(output_dir, exist_ok=True)

    # Open the video file
    video = cv2.VideoCapture(str(video_path))

    # Get video properties
    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"FPS: {fps}, Total Frames: {total_frames}")

    indices = np.linspace(0, total_frames - 1, frame_rate, endpoint=False, dtype=int)
    
    frame_count = 0
    for idx in indices:
        video.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = video.read()
        if ret:
            if resolution is not None:
                frame = cv2.resize(frame, (resolution, resolution))
            cv2.imwrite(os.path.join(output_dir, f"{prefix}frame_{frame_count:05d}.png"), frame)
            frame_count += 1

    # Release the video file
    video.release()

    return frame_count

def extract_uniform_frames(image_folder, num_frames=24):
    """Extract uniformly distributed frames from an image folder."""
    # Get all image files and sort them
    image_files = sorted([f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png', '.jpeg'))])
    total_frames = len(image_files)

    assert total_frames == num_frames, f"Expected {num_frames} frames, but found {total_frames} frames in {image_folder}"

    return [os.path.join(image_folder, f) for f in image_files]

def extract_frames_from_video(video_path, num_frames=24):
    """Extract uniformly distributed frames from a video."""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video path: {str(video_path)}, Total frames in video: {total_frames}")

    if total_frames <= num_frames:
        # Extract all frames
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        return frames

    # Calculate frame indices for uniform sampling
    indices = np.linspace(0, total_frames - 1, num_frames, endpoint=False, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(frame)

    cap.release()
    return frames

def process_single_image(args):
    """Process a single image and save its patches"""
    img_path, output_dir, patch_size, min_patches = args

    img_name = os.path.basename(img_path)
    frame = cv2.imread(img_path)

    if frame is None:
        return 0

    patches = patchify(frame, patch_size=patch_size, min_patches=min_patches)

    saved_count = 0
    for patch_idx, patch in enumerate(patches):
        frame_path = os.path.join(output_dir, f"{img_name}_{patch_idx:02d}.png")
        success = cv2.imwrite(frame_path, patch)
        if success:
            saved_count += 1

    return saved_count

def patchify_parallel(input_dir, output_dir, patch_size=512, min_patches=(9, 16), max_workers=None):
    """Parallelize the patchify operation for all images in a directory"""
    os.makedirs(output_dir, exist_ok=True)

    # Get all image files
    img_files = [f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    img_paths = [os.path.join(input_dir, f) for f in img_files]

    # Prepare arguments for parallel processing
    args_list = [(img_path, output_dir, patch_size, min_patches) for img_path in img_paths]

    if max_workers is None:
        max_workers = min(mp.cpu_count(), len(img_files))

    total_patches_saved = 0

    # Process images in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all jobs
        future_to_img = {executor.submit(process_single_image, args): args[0] for args in args_list}

        # Collect results with progress bar
        for future in tqdm(as_completed(future_to_img), total=len(img_files), desc=f"Patchifying {os.path.basename(input_dir)}"):
            try:
                patches_saved = future.result()
                total_patches_saved += patches_saved
            except Exception as e:
                img_path = future_to_img[future]
                print(f"Error processing {img_path}: {e}")

    print(f"Saved {total_patches_saved} patches to {output_dir}")
    return total_patches_saved

def preprocess_image_for_iqa(img_bgr, target_size=None):
    """Convert BGR image to RGB tensor for PyTorch IQA."""
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Resize if target size specified
    if target_size is not None:
        img_rgb = cv2.resize(img_rgb, (target_size[1], target_size[0]))

    # Convert to PIL Image and then to tensor
    img_pil = Image.fromarray(img_rgb)

    # Convert to tensor and normalize to [0,1]
    transform = transforms.Compose([transforms.ToTensor()])
    img_tensor = transform(img_pil).unsqueeze(0)  # Add batch dimension
    return img_tensor


def center_crop_mask(mask, target_shape):
    target_h, target_w = target_shape
    if mask.shape == (target_h, target_w):
        return mask.astype(bool)

    top = max((mask.shape[0] - target_h) // 2, 0)
    left = max((mask.shape[1] - target_w) // 2, 0)
    cropped = mask[top:top + target_h, left:left + target_w]
    if cropped.shape != (target_h, target_w):
        cropped = cv2.resize(
            mask.astype(np.uint8),
            (target_w, target_h),
            interpolation=cv2.INTER_NEAREST,
        )
    return cropped.astype(bool)


def resize_mask(mask, target_shape):
    target_h, target_w = target_shape
    if mask.shape == (target_h, target_w):
        return mask.astype(bool)
    resized = cv2.resize(mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def masked_psnr(img1_tensor, img2_tensor, roi_mask):
    roi_mask_tensor = torch.from_numpy(roi_mask.astype(bool)).to(img1_tensor.device)
    if int(roi_mask_tensor.sum().item()) == 0:
        return None

    diff = (img1_tensor - img2_tensor) ** 2
    channel_mask = roi_mask_tensor[None, None].expand_as(diff)
    mse = diff[channel_mask].mean()
    if not torch.isfinite(mse):
        return None
    if float(mse.item()) <= 1e-12:
        return 100.0
    return float((-10.0 * torch.log10(mse)).item())


def save_roi_debug_samples(debug_dir, scene_name, method_name, candidates, max_count):
    if debug_dir is None or max_count <= 0 or not candidates:
        return

    debug_dir = Path(debug_dir) / scene_name / method_name
    debug_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(0)
    sample_count = min(len(candidates), max_count)
    if len(candidates) <= sample_count:
        chosen = candidates
    else:
        chosen = [candidates[idx] for idx in sorted(rng.sample(range(len(candidates)), sample_count))]

    for frame_idx, gt_img, method_img, roi_mask in chosen:
        gt_rgb = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
        method_rgb = cv2.cvtColor(method_img, cv2.COLOR_BGR2RGB)
        gt_overlay = overlay_roi_mask(gt_rgb, roi_mask)
        method_overlay = overlay_roi_mask(method_rgb, roi_mask)
        mask_u8 = roi_mask.astype(np.uint8) * 255

        cv2.imwrite(str(debug_dir / f"frame_{frame_idx:05d}_gt.png"), gt_img)
        cv2.imwrite(str(debug_dir / f"frame_{frame_idx:05d}_render.png"), method_img)
        cv2.imwrite(str(debug_dir / f"frame_{frame_idx:05d}_mask.png"), mask_u8)
        cv2.imwrite(str(debug_dir / f"frame_{frame_idx:05d}_gt_overlay.png"), cv2.cvtColor(gt_overlay, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(debug_dir / f"frame_{frame_idx:05d}_render_overlay.png"), cv2.cvtColor(method_overlay, cv2.COLOR_RGB2BGR))

class IntegratedIQACalculator:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device

        # Initialize PyTorch IQA metrics (only the ones we need)
        self.metrics = {}

        # Reference-based metrics
        try:
            self.metrics['psnr'] = pyiqa.create_metric('psnr', device=device)
            print("✓ PSNR metric loaded")
        except Exception as e:
            print(f"✗ Failed to load PSNR: {e}")

        try:
            self.metrics['ssim'] = pyiqa.create_metric('ssim', device=device)
            print("✓ SSIM metric loaded")
        except Exception as e:
            print(f"✗ Failed to load SSIM: {e}")

        try:
            self.metrics['lpips'] = pyiqa.create_metric('lpips', device=device)
            print("✓ LPIPS metric loaded")
        except Exception as e:
            print(f"✗ Failed to load LPIPS: {e}")

        self.roi_lpips_metric = None
        try:
            self.roi_lpips_metric = pyiqa.create_metric('lpips', spatial=True, device=device)
            print("✓ Spatial LPIPS metric loaded")
        except Exception as e:
            print(f"✗ Failed to load spatial LPIPS: {e}")

        self.ssim_data_range = 255.0
        self.ssim_downsample = False
        self.ssim_test_y_channel = True
        self.ssim_color_space = "yiq"

    def get_image_pair_tensors(self, img1, img2):
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        img1_tensor = preprocess_image_for_iqa(img1).to(self.device)
        img2_tensor = preprocess_image_for_iqa(img2).to(self.device)
        return img1_tensor, img2_tensor

    def calculate_reference_metrics(self, img1, img2):
        """Calculate reference-based metrics (PSNR, SSIM, LPIPS)."""
        results = {}
        img1_tensor, img2_tensor = self.get_image_pair_tensors(img1, img2)

        # Calculate reference-based metrics
        for metric_name in ['psnr', 'ssim', 'lpips']:
            if metric_name in self.metrics:
                try:
                    with torch.no_grad():
                        score = self.metrics[metric_name](img1_tensor, img2_tensor)
                    results[metric_name] = score.item()
                except Exception as e:
                    print(f"Error calculating {metric_name}: {e}")
                    results[metric_name] = None
            else:
                results[metric_name] = None

        return results

    def calculate_roi_metrics(self, img1, img2, roi_mask):
        """Calculate ROI metrics using only mask-supported pixels."""
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        roi_mask = resize_mask(roi_mask, img1.shape[:2])
        if int(roi_mask.sum()) == 0:
            return {
                "roi_psnr": None,
                "roi_ssim": None,
                "roi_lpips": None,
            }

        img1_tensor, img2_tensor = self.get_image_pair_tensors(img1, img2)
        results = {
            "roi_psnr": masked_psnr(img1_tensor, img2_tensor, roi_mask),
            "roi_ssim": None,
            "roi_lpips": None,
        }

        try:
            ssim_img1 = preprocess_rgb(
                img1_tensor,
                self.ssim_test_y_channel,
                self.ssim_data_range,
                self.ssim_color_space,
            ).to(torch.float64)
            ssim_img2 = preprocess_rgb(
                img2_tensor,
                self.ssim_test_y_channel,
                self.ssim_data_range,
                self.ssim_color_space,
            ).to(torch.float64)
            ssim_map = compute_ssim_map(
                ssim_img1,
                ssim_img2,
                data_range=self.ssim_data_range,
                downsample=self.ssim_downsample,
                get_ssim_map=True,
            )
            valid_mask = center_crop_mask(roi_mask, ssim_map.shape[-2:])
            if int(valid_mask.sum()) > 0:
                mask_tensor = torch.from_numpy(valid_mask).to(ssim_map.device)
                results["roi_ssim"] = float(ssim_map[0, 0][mask_tensor].mean().item())
        except Exception as e:
            print(f"Error calculating ROI SSIM: {e}")

        if self.roi_lpips_metric is not None:
            try:
                lpips_map = self.roi_lpips_metric(img1_tensor, img2_tensor)
                if torch.is_tensor(lpips_map):
                    if lpips_map.ndim == 4:
                        lpips_map = lpips_map[0, 0]
                    elif lpips_map.ndim == 3:
                        lpips_map = lpips_map[0]
                    valid_mask = resize_mask(roi_mask, tuple(lpips_map.shape[-2:]))
                    if int(valid_mask.sum()) > 0:
                        mask_tensor = torch.from_numpy(valid_mask).to(lpips_map.device)
                        results["roi_lpips"] = float(lpips_map[mask_tensor].mean().item())
            except Exception as e:
                print(f"Error calculating ROI LPIPS: {e}")

        return results

def calculate_clip_fid_cmmd(gt_dir, test_dir, use_patchify=True, max_workers=None, batch_size=64):
    """Calculate CLIP-FID and CMMD with optional patchification"""

    # Patchify the images if requested
    if use_patchify:
        new_gt_dir = gt_dir + "_patchified"
        new_test_dir = test_dir + "_patchified"

        if not os.path.exists(new_gt_dir):
            print("Parallel patchifying GT images...")
            patchify_parallel(gt_dir, new_gt_dir, patch_size=512, min_patches=(9, 16), max_workers=max_workers)

        if not os.path.exists(new_test_dir):
            print("Parallel patchifying test images...")
            patchify_parallel(test_dir, new_test_dir, patch_size=512, min_patches=(9, 16), max_workers=max_workers)

        gt_dir = new_gt_dir
        test_dir = new_test_dir

    # Calculate CLIP-FID
    try:
        print("Calculating CLIP-FID...")
        clip_fid_score = fid.compute_fid(gt_dir, test_dir, mode="clean", model_name="clip_vit_b_32")
    except Exception as e:
        print(f"Error calculating CLIP-FID: {e}")
        clip_fid_score = None

    # Calculate CMMD
    try:
        print("Calculating CMMD...")
        cmmd_score = compute_cmmd(gt_dir, test_dir, batch_size=batch_size)
    except Exception as e:
        print(f"Error calculating CMMD: {e}")
        cmmd_score = None

    return clip_fid_score, cmmd_score

def evaluate_scene_method_integrated(
    gt_images,
    method_frames,
    iqa_calc,
    scene_name="",
    method_name="",
    roi_masks=None,
    roi_min_pixels=2048,
    roi_debug_dir=None,
    roi_visualize_count=0,
):
    """Evaluate IQA metrics between GT images and method frames."""
    all_metrics = {'psnr': [], 'ssim': [], 'lpips': []}
    roi_all_metrics = {'roi_psnr': [], 'roi_ssim': [], 'roi_lpips': []}

    min_frames = min(len(gt_images), len(method_frames))
    roi_valid_frames = 0
    roi_coverages = []
    roi_debug_candidates = []

    for i in tqdm(range(min_frames), desc=f"Computing IQA metrics for {method_name}"):
        # Load GT image
        if isinstance(gt_images[i], str):
            gt_img = cv2.imread(gt_images[i])
        else:
            gt_img = gt_images[i]

        method_img = method_frames[i]

        if gt_img is None or method_img is None:
            continue

        # Resize method image to match GT size if necessary
        if gt_img.shape[:2] != method_img.shape[:2]:
            method_img = cv2.resize(method_img, (gt_img.shape[1], gt_img.shape[0]))

        # Calculate reference-based metrics (GT vs Method)
        ref_metrics = iqa_calc.calculate_reference_metrics(gt_img, method_img)
        for metric_name, value in ref_metrics.items():
            if value is not None:
                all_metrics[metric_name].append(value)

        if roi_masks is not None and i < len(roi_masks):
            roi_mask = resize_mask(roi_masks[i], gt_img.shape[:2])
            min_roi_pixels = max(int(roi_min_pixels), int(0.005 * roi_mask.size))
            roi_pixels = int(roi_mask.sum())
            if roi_pixels >= min_roi_pixels:
                roi_valid_frames += 1
                roi_coverages.append(float(roi_pixels / float(roi_mask.size)))
                roi_metrics = iqa_calc.calculate_roi_metrics(gt_img, method_img, roi_mask)
                for metric_name, value in roi_metrics.items():
                    if value is not None:
                        roi_all_metrics[metric_name].append(value)
                if roi_debug_dir is not None:
                    roi_debug_candidates.append((i, gt_img.copy(), method_img.copy(), roi_mask.copy()))

    # Calculate averages and standard deviations
    results = {}
    for metric_name, values in all_metrics.items():
        if values:
            results[metric_name] = np.mean(values)
            results[f'{metric_name}_std'] = np.std(values)
        else:
            results[metric_name] = None
            results[f'{metric_name}_std'] = None

    for metric_name, values in roi_all_metrics.items():
        if values:
            results[metric_name] = np.mean(values)
            results[f'{metric_name}_std'] = np.std(values)
        else:
            results[metric_name] = None
            results[f'{metric_name}_std'] = None

    results['num_frames'] = min_frames
    results['roi_valid_frames'] = roi_valid_frames
    results['roi_coverage_mean'] = float(np.mean(roi_coverages)) if roi_coverages else None

    save_roi_debug_samples(
        roi_debug_dir,
        scene_name,
        method_name,
        roi_debug_candidates,
        roi_visualize_count,
    )

    return results


def attach_balanced_scores(results):
    scene_names = sorted({result["scene"] for result in results})
    for scene_name in scene_names:
        scene_results = [result for result in results if result["scene"] == scene_name]
        if len(scene_results) < 2:
            for result in scene_results:
                result["global_score"] = None
                result["roi_score"] = None
                result["brg_score"] = None
            continue

        for result in scene_results:
            result["_global_components"] = []
            result["_roi_components"] = []

        for metric_name, higher_better in GLOBAL_SCORE_METRICS.items():
            available = [(idx, result[metric_name]) for idx, result in enumerate(scene_results) if result.get(metric_name) is not None]
            if len(available) < 2:
                continue
            values = np.asarray([value for _, value in available], dtype=np.float64)
            if np.allclose(values, values[0]):
                normalized = np.full_like(values, 0.5, dtype=np.float64)
            else:
                normalized = (values - values.min()) / (values.max() - values.min())
                if not higher_better:
                    normalized = 1.0 - normalized
            for (idx, _), score in zip(available, normalized.tolist()):
                scene_results[idx]["_global_components"].append(float(score))

        for metric_name, higher_better in ROI_SCORE_METRICS.items():
            available = [(idx, result[metric_name]) for idx, result in enumerate(scene_results) if result.get(metric_name) is not None]
            if len(available) < 2:
                continue
            values = np.asarray([value for _, value in available], dtype=np.float64)
            if np.allclose(values, values[0]):
                normalized = np.full_like(values, 0.5, dtype=np.float64)
            else:
                normalized = (values - values.min()) / (values.max() - values.min())
                if not higher_better:
                    normalized = 1.0 - normalized
            for (idx, _), score in zip(available, normalized.tolist()):
                scene_results[idx]["_roi_components"].append(float(score))

        for result in scene_results:
            global_components = result.pop("_global_components", [])
            roi_components = result.pop("_roi_components", [])
            result["global_score"] = float(np.mean(global_components)) if global_components else None
            result["roi_score"] = float(np.mean(roi_components)) if roi_components else None

            if result["global_score"] is not None and result["roi_score"] is not None:
                global_score = float(result["global_score"])
                roi_score = float(result["roi_score"])
                result["brg_score"] = float((2.0 * global_score * roi_score) / (global_score + roi_score + 1e-8))
            else:
                result["brg_score"] = None

def main():
    parser = argparse.ArgumentParser(description="Integrated evaluation script for CLIP-FID, CMMD, PSNR, SSIM, LPIPS")
    parser.add_argument("--data_dir", type=str, default="data_eval", help="Path to the data directory")
    parser.add_argument("--output_file", type=str, default="metrics_results.csv", help="Output CSV file name")
    parser.add_argument("--temp_dir", type=str, default="temp_frames", help="Path to the temporary directory for frames")
    parser.add_argument("--frame_rate", type=int, default=24, help="Number of frames to extract")
    parser.add_argument("--resolution", type=int, default=1024, help="Resolution of the frames")
    parser.add_argument("--no_resize", action="store_true", default=False, help="Do not resize the frames")
    parser.add_argument("--no_patchify", action="store_true", default=False, help="Do not use patchify for CLIP-FID/CMMD")
    parser.add_argument("--methods", nargs='+', default=['citydreamer', 'gaussiancity', 'ours_stage1', 'ours_stage2', 'difix'], help="List of methods to evaluate")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for CMMD")
    parser.add_argument("--device", type=str, default='cuda', help="Device to use for computation (cuda/cpu)")
    parser.add_argument("--roi_eval", action="store_true", default=False, help="Enable ROI masked evaluation.")
    parser.add_argument("--roi_config", type=str, default="", help="JSON mapping scene names to ROI prior and camera path.")
    parser.add_argument("--roi_mask_dilation", type=int, default=8, help="Pixel dilation applied to projected ROI masks.")
    parser.add_argument("--roi_max_points", type=int, default=25000, help="Max ROI prior points to project per frame.")
    parser.add_argument("--roi_min_pixels", type=int, default=2048, help="Minimum ROI pixels required to keep a frame.")
    parser.add_argument("--roi_debug_dir", type=str, default="", help="Optional directory for saving ROI debug overlays.")
    parser.add_argument("--roi_visualize_count", type=int, default=5, help="How many ROI debug samples to save per scene/method.")

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    temp_dir = Path(args.temp_dir)
    roi_configs = {}
    if args.roi_eval:
        if not args.roi_config:
            raise ValueError("--roi_eval requires --roi_config")
        roi_configs = load_scene_roi_configs(args.roi_config)

    os.makedirs(temp_dir, exist_ok=True)
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(temp_dir, exist_ok=True)

    # Initialize IQA calculator
    device = args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu'
    print(f"Using device: {device}")
    iqa_calc = IntegratedIQACalculator(device=device)

    # Find all scene directories
    scene_dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    scene_dirs = sorted(scene_dirs)

    results = []
    methods = args.methods

    for scene_dir in scene_dirs:
        scene_name = scene_dir.name
        print(f"\n" + "="*50)
        print(f"Processing scene: {scene_name}")
        print("="*50)

        # Create combined directories for each method
        gt_combined_dir = temp_dir / f"{scene_name}_GT_combined"
        os.makedirs(gt_combined_dir, exist_ok=True)

        method_combined_dirs = {}
        for method in methods:
            method_combined_dir = temp_dir / f"{scene_name}_{method}_combined"
            os.makedirs(method_combined_dir, exist_ok=True)
            method_combined_dirs[method] = method_combined_dir

        # Get GT videos and extract frames into the combined directory
        print("Extracting frames from all GT videos...")
        gt_dir = scene_dir / "GT"
        total_gt_frames = 0
        gt_videos = sorted(list(gt_dir.glob("*.mp4")))
        resolution = args.resolution if not args.no_resize else None

        if len(gt_videos) == 0:
            # Copy the images from the input directory to the combined directory
            print("No GT videos found, copying images from input directory...")
            total_frames = len(list(gt_dir.glob("*.jpg")))
            frame_interval = int(total_frames / args.frame_rate)
            if frame_interval <= 0:
                frame_interval = 1
            print(f"Total frames: {total_frames}, Frame interval: {frame_interval}")
            cnt_frames = 0
            for img in sorted(list(gt_dir.glob("*.jpg")))[:-1:frame_interval]:  # exclude the last image
                shutil.copy(img, gt_combined_dir)
                cnt_frames += 1
            print(f"Copied {cnt_frames} frames from images")
            total_gt_frames = cnt_frames
        else:
            for gt_video in gt_videos:
                gt_video_name = gt_video.stem
                print(f"Processing GT video: {gt_video_name}")
                frame_prefix = f"{gt_video_name}_"
                gt_frame_count = extract_frames(gt_video, gt_combined_dir, args.frame_rate, prefix=frame_prefix, resolution=resolution)
                total_gt_frames += gt_frame_count

        print(f"Extracted a total of {total_gt_frames} frames from all GT videos")

        # Get GT images for IQA evaluation
        gt_images_for_iqa = extract_uniform_frames(str(gt_combined_dir), int(args.frame_rate))
        scene_roi_masks = None
        if args.roi_eval:
            scene_roi_config = roi_configs.get(scene_name)
            if scene_roi_config is None:
                print(f"Warning: no ROI config for {scene_name}; ROI metrics will be skipped")
            else:
                roi_xyz = load_roi_xyz(scene_roi_config.roi_prior_path)
                sampled_camera_indices, scene_roi_masks = project_sampled_roi_masks(
                    scene_roi_config.camera_path,
                    roi_xyz,
                    int(args.frame_rate),
                    dilation_px=args.roi_mask_dilation,
                    max_points=args.roi_max_points,
                )
                print(
                    f"Loaded ROI prior for {scene_name}: {scene_roi_config.roi_prior_path} "
                    f"({roi_xyz.shape[0]} points, {len(scene_roi_masks)} sampled masks, "
                    f"camera samples={sampled_camera_indices.tolist()[:5]}...)"
                )

        # Process each method
        for method in methods:
            print(f"\nProcessing method: {method}")
            method_dir = scene_dir / method
            method_videos = sorted(list(method_dir.glob("*.mp4")))
            method_combined_dir = method_combined_dirs[method]
            total_method_frames = 0

            # Extract frames from all videos of this method
            for method_video in method_videos:
                method_video_name = method_video.stem
                print(f"Processing {method} video: {method_video_name}")
                frame_prefix = f"{method_video_name}_"
                method_frame_count = extract_frames(method_video, method_combined_dir, args.frame_rate, prefix=frame_prefix, resolution=resolution)
                total_method_frames += method_frame_count

            print(f"Extracted a total of {total_method_frames} frames from all {method} videos")

            # Get method frames for IQA evaluation
            method_images_for_iqa = extract_uniform_frames(str(method_combined_dir), int(args.frame_rate))
            method_frames_for_iqa = [cv2.imread(img_path) for img_path in method_images_for_iqa]

            # Calculate IQA metrics (PSNR, SSIM, LPIPS)
            print("Calculating IQA metrics...")
            roi_debug_dir = Path(args.roi_debug_dir) if args.roi_debug_dir else None
            iqa_metrics = evaluate_scene_method_integrated(
                gt_images_for_iqa,
                method_frames_for_iqa,
                iqa_calc,
                scene_name,
                method,
                roi_masks=scene_roi_masks,
                roi_min_pixels=args.roi_min_pixels,
                roi_debug_dir=roi_debug_dir,
                roi_visualize_count=args.roi_visualize_count,
            )

            # Calculate CLIP-FID and CMMD
            print("Calculating CLIP-FID and CMMD...")
            clip_fid_score, cmmd_score = calculate_clip_fid_cmmd(
                str(gt_combined_dir), str(method_combined_dir),
                use_patchify=not args.no_patchify, batch_size=args.batch_size
            )

            # Record results
            result = {
                "scene": scene_name,
                "method": method,
                "psnr": iqa_metrics['psnr'],
                "ssim": iqa_metrics['ssim'],
                "lpips": iqa_metrics['lpips'],
                "psnr_std": iqa_metrics['psnr_std'],
                "ssim_std": iqa_metrics['ssim_std'],
                "lpips_std": iqa_metrics['lpips_std'],
                "roi_psnr": iqa_metrics['roi_psnr'],
                "roi_ssim": iqa_metrics['roi_ssim'],
                "roi_lpips": iqa_metrics['roi_lpips'],
                "roi_psnr_std": iqa_metrics['roi_psnr_std'],
                "roi_ssim_std": iqa_metrics['roi_ssim_std'],
                "roi_lpips_std": iqa_metrics['roi_lpips_std'],
                "clip_fid": clip_fid_score,
                "cmmd": cmmd_score,
                "num_frames_evaluated": iqa_metrics['num_frames'],
                "roi_valid_frames": iqa_metrics['roi_valid_frames'],
                "roi_coverage_mean": iqa_metrics['roi_coverage_mean'],
            }

            results.append(result)

            print(f"Results for {method}:")
            for metric in ['psnr', 'ssim', 'lpips', 'roi_psnr', 'roi_ssim', 'roi_lpips', 'clip_fid', 'cmmd']:
                value = result[metric]
                if value is not None:
                    print(f"  {metric.upper()}: {value:.4f}")
                else:
                    print(f"  {metric.upper()}: N/A")

        # Clean up the combined directories
        shutil.rmtree(gt_combined_dir)
        for method_dir in method_combined_dirs.values():
            shutil.rmtree(method_dir)

    # Save results to a CSV file
    if results:
        attach_balanced_scores(results)
        fieldnames = [
            "scene",
            "method",
            "psnr",
            "ssim",
            "lpips",
            "psnr_std",
            "ssim_std",
            "lpips_std",
            "roi_psnr",
            "roi_ssim",
            "roi_lpips",
            "roi_psnr_std",
            "roi_ssim_std",
            "roi_lpips_std",
            "clip_fid",
            "cmmd",
            "num_frames_evaluated",
            "roi_valid_frames",
            "roi_coverage_mean",
            "global_score",
            "roi_score",
            "brg_score",
        ]

        with open(args.output_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        print(f"\nResults saved to {args.output_file}")

        # Print summary statistics
        print("\nSummary Statistics:")
        for method in methods:
            method_results = [r for r in results if r["method"] == method]
            if method_results:
                print(f"\n{method}:")
                for metric in ['psnr', 'ssim', 'lpips', 'roi_psnr', 'roi_ssim', 'roi_lpips', 'clip_fid', 'cmmd', 'global_score', 'roi_score', 'brg_score']:
                    values = [r[metric] for r in method_results if r[metric] is not None]
                    if values:
                        avg_val = np.mean(values)
                        std_val = np.std(values)
                        print(f"  Average {metric.upper()}: {avg_val:.4f} ± {std_val:.4f}")
                    else:
                        print(f"  Average {metric.upper()}: N/A")
    else:
        print("No results to save.")

    # Clean up main temporary directory
    shutil.rmtree(temp_dir)

if __name__ == "__main__":
    main()
