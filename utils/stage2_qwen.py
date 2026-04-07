import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from utils.loss_utils import l1_loss, ssim

try:
    from fused_ssim import fused_ssim
except ImportError:
    def fused_ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return ssim(pred, target)

try:
    from transformers import AutoProcessor
    try:
        from transformers import Qwen3VLForConditionalGeneration as _Qwen3ModelCls
    except ImportError:
        _Qwen3ModelCls = None
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as _Qwen25ModelCls
    except ImportError:
        _Qwen25ModelCls = None
    _QWEN_MODEL_CLASSES = [cls for cls in (_Qwen3ModelCls, _Qwen25ModelCls) if cls is not None]
    TRANSFORMERS_AVAILABLE = AutoProcessor is not None and len(_QWEN_MODEL_CLASSES) > 0
except ImportError:
    AutoProcessor = None
    _Qwen3ModelCls = None
    _Qwen25ModelCls = None
    _QWEN_MODEL_CLASSES = []
    TRANSFORMERS_AVAILABLE = False


def stage2_is_active(opt, iteration: int) -> bool:
    return (
        getattr(opt, "stage2_enabled", False)
        and iteration >= getattr(opt, "stage2_start_iter", 0)
        and iteration <= getattr(opt, "stage2_end_iter", getattr(opt, "iterations", iteration))
    )


def load_qwen_model(model_path: str):
    if not model_path:
        return None, None, "stage2_qwen_model_path is empty"
    if not TRANSFORMERS_AVAILABLE:
        return None, None, "transformers with Qwen2.5/Qwen3-VL support is not installed"
    if not os.path.exists(model_path):
        return None, None, f"Qwen model path does not exist: {model_path}"

    preferred_classes = list(_QWEN_MODEL_CLASSES)
    config_path = os.path.join(model_path, "config.json")
    try:
        with open(config_path, "r") as handle:
            config = json.load(handle)
        model_type = config.get("model_type", "")
        if model_type == "qwen2_5_vl" and _Qwen25ModelCls is not None:
            preferred_classes = [_Qwen25ModelCls] + [cls for cls in preferred_classes if cls is not _Qwen25ModelCls]
        elif model_type == "qwen3_vl" and _Qwen3ModelCls is not None:
            preferred_classes = [_Qwen3ModelCls] + [cls for cls in preferred_classes if cls is not _Qwen3ModelCls]
    except Exception:
        pass

    errors = []
    for model_cls in preferred_classes:
        try:
            model = model_cls.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            processor = AutoProcessor.from_pretrained(model_path, use_fast=False)
            return model, processor, None
        except Exception as exc:
            errors.append(f"{model_cls.__name__}: {exc}")

    return None, None, " | ".join(errors)


def _extract_bboxes_from_text(text: str) -> List[dict]:
    json_match = re.search(r'\[\s*\{.*?\}\s*\]', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except Exception:
            pass

    try:
        clean_text = text.replace('```json', '').replace('```', '').strip()
        return json.loads(clean_text)
    except Exception:
        return []


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    if tensor.is_cuda:
        tensor = tensor.detach().cpu()
    if tensor.dim() == 3:
        np_img = tensor.numpy().transpose(1, 2, 0)
    else:
        np_img = tensor.numpy()
    np_img = (np.clip(np_img, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np_img)


def _bbox_area_ratio(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> float:
    bbox_area = max(0, x2 - x1) * max(0, y2 - y1)
    image_area = max(1, width * height)
    return float(bbox_area) / float(image_area)


def _make_local_fallback_bbox(diff: torch.Tensor, width: int, height: int, area_ratio: float) -> Optional[List[int]]:
    if diff.numel() == 0:
        return None

    max_index = int(torch.argmax(diff).item())
    center_y = max_index // width
    center_x = max_index % width

    area_ratio = min(max(float(area_ratio), 1e-4), 0.5)
    patch_w = max(16, int(width * np.sqrt(area_ratio)))
    patch_h = max(16, int(height * np.sqrt(area_ratio)))

    x1 = max(0, center_x - patch_w // 2)
    y1 = max(0, center_y - patch_h // 2)
    x2 = min(width, x1 + patch_w)
    y2 = min(height, y1 + patch_h)
    x1 = max(0, x2 - patch_w)
    y1 = max(0, y2 - patch_h)

    if x2 <= x1 or y2 <= y1:
        return None
    return [int(x1), int(y1), int(x2), int(y2)]


def _save_bbox_visualization(render: torch.Tensor, gt: torch.Tensor, pixel_bboxes: Sequence[Sequence[int]], save_dir: str, image_name: str) -> None:
    os.makedirs(save_dir, exist_ok=True)
    render_pil = _tensor_to_pil(render).convert("RGB")
    gt_pil = _tensor_to_pil(gt).convert("RGB")

    draw = ImageDraw.Draw(render_pil)
    for bbox in pixel_bboxes:
        x1, y1, x2, y2 = bbox
        draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 0), width=3)

    render_pil.save(os.path.join(save_dir, f"{image_name}_render_with_boxes.png"))
    combined = Image.new("RGB", (render_pil.width + gt_pil.width, max(render_pil.height, gt_pil.height)))
    combined.paste(render_pil, (0, 0))
    combined.paste(gt_pil, (render_pil.width, 0))
    combined.save(os.path.join(save_dir, f"{image_name}_compare.png"))


@torch.no_grad()
def find_improvement_regions_with_qwen(
    rendered_images: Sequence[torch.Tensor],
    gt_images: Sequence[torch.Tensor],
    model,
    processor,
    save_visualization: bool = False,
    save_dir: Optional[str] = None,
    image_names: Optional[Sequence[str]] = None,
    fallback_to_diff_mask: bool = True,
    max_bbox_area_ratio: float = 0.125,
    fallback_patch_area_ratio: float = 0.0625,
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []

    for img_idx, (render, gt) in enumerate(zip(rendered_images, gt_images)):
        img_name = image_names[img_idx] if image_names and img_idx < len(image_names) else f"image_{img_idx+1}"
        render_pil = _tensor_to_pil(render).convert("RGB")
        gt_pil = _tensor_to_pil(gt).convert("RGB")
        width, height = render_pil.size

        combined = Image.new("RGB", (width * 2, height))
        combined.paste(render_pil, (0, 0))
        combined.paste(gt_pil, (width, 0))

        prompt = (
            "You are comparing a 3D Gaussian Splatting rendered image (LEFT) with the ground truth photo (RIGHT). "
            "Identify areas in the rendered image that need improvement. Return up to 3 boxes as JSON: "
            "[{\"bbox\": [x1, y1, x2, y2]}, ...]. Coordinates normalized to 0-1000. "
            "Focus on blurry artifacts, missing details, and incorrect geometry. Return [] if no obvious issue."
        )

        output_text = "[]"
        bboxes = []
        try:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": combined},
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
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            bboxes = _extract_bboxes_from_text(output_text)
        except Exception as exc:
            output_text = f"[]  # Qwen inference failed: {exc}"
            bboxes = []

        pixel_bboxes: List[List[int]] = []
        mask = torch.zeros(height, width, dtype=torch.bool)

        for item in bboxes:
            if not isinstance(item, dict) or "bbox" not in item:
                continue
            bbox = item["bbox"]
            if len(bbox) != 4:
                continue
            x1 = max(0, min(int(bbox[0] / 1000 * width), width - 1))
            y1 = max(0, min(int(bbox[1] / 1000 * height), height - 1))
            x2 = max(x1 + 1, min(int(bbox[2] / 1000 * width), width))
            y2 = max(y1 + 1, min(int(bbox[3] / 1000 * height), height))
            if x2 > x1 and y2 > y1:
                if _bbox_area_ratio(x1, y1, x2, y2, width, height) <= max_bbox_area_ratio:
                    pixel_bboxes.append([x1, y1, x2, y2])
                    mask[y1:y2, x1:x2] = True

        if fallback_to_diff_mask and not mask.any():
            diff = torch.abs(render.detach().float().cpu() - gt.detach().float().cpu()).mean(dim=0)
            fallback_bbox = _make_local_fallback_bbox(diff, width, height, fallback_patch_area_ratio)
            if fallback_bbox is not None:
                x1, y1, x2, y2 = fallback_bbox
                pixel_bboxes = [fallback_bbox]
                mask[y1:y2, x1:x2] = True

        if save_visualization and save_dir:
            _save_bbox_visualization(render, gt, pixel_bboxes, save_dir, img_name)

        results.append({
            "mask": mask,
            "bboxes": pixel_bboxes,
            "raw_output": output_text,
            "num_bboxes": len(pixel_bboxes),
        })

    return results


def compute_stage2_weighted_loss(
    image: torch.Tensor,
    gt_image: torch.Tensor,
    region_masks: Optional[Sequence[torch.Tensor]],
    lambda_dssim: float,
    region_weight: float = 20.0,
    background_weight: float = 1.0,
    use_lpips_loss: bool = False,
    lpips_loss_fn=None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if not region_masks:
        ll1 = l1_loss(image, gt_image)
        if use_lpips_loss:
            if lpips_loss_fn is None:
                raise ValueError("lpips_loss_fn is required when use_lpips_loss=True")
            aux = lpips_loss_fn(image.unsqueeze(0) * 2.0 - 1.0, gt_image.unsqueeze(0) * 2.0 - 1.0).mean()
        else:
            aux = 1.0 - fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        full_loss = (1.0 - lambda_dssim) * ll1 + lambda_dssim * aux
        return full_loss, {
            "region_ratio": 0.0,
            "region_weight": float(region_weight),
            "background_weight": float(background_weight),
            "mode": 0.0,
        }

    combined_mask = torch.zeros_like(region_masks[0], dtype=torch.bool)
    for region_mask in region_masks:
        combined_mask = torch.logical_or(combined_mask, region_mask.bool())
    combined_mask = combined_mask.to(device=image.device)

    weight_map = torch.full_like(image, float(background_weight))
    weight_map[:, combined_mask] = float(region_weight)
    weighted_l1 = (torch.abs(image - gt_image) * weight_map).mean()

    if use_lpips_loss:
        if lpips_loss_fn is None:
            raise ValueError("lpips_loss_fn is required when use_lpips_loss=True")
        aux = lpips_loss_fn(image.unsqueeze(0) * 2.0 - 1.0, gt_image.unsqueeze(0) * 2.0 - 1.0).mean()
    else:
        aux = 1.0 - fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))

    total_loss = (1.0 - lambda_dssim) * weighted_l1 + lambda_dssim * aux
    return total_loss, {
        "region_ratio": float(combined_mask.float().mean().item()),
        "region_weight": float(region_weight),
        "background_weight": float(background_weight),
        "mode": 1.0,
    }


@torch.no_grad()
def run_qwen_detection_once(scene, gaussians, pipe, background, dataset, opt, render_fn, model, processor, iteration: int):
    train_cameras = scene.getTrainCameras().copy()
    if not train_cameras:
        return {}, []

    interval = max(1, int(getattr(opt, "stage2_qwen_detection_interval", 8)))
    selected_cameras = train_cameras[::interval]

    rendered_images = []
    gt_images = []
    image_names = []
    for cam in selected_cameras:
        render_pkg = render_fn(cam, gaussians, pipe, background, kernel_size=dataset.kernel_size)
        rendered_images.append(render_pkg["render"])
        gt_images.append(cam.original_image.cuda())
        image_names.append(cam.image_name)

    should_save_vis = getattr(opt, "stage2_save_qwen_visualization", False) or getattr(opt, "stage2_debug_dump", False)
    save_dir = None
    if should_save_vis:
        save_dir = os.path.join(scene.model_path, f"stage2_qwen_iter{iteration:06d}")

    analysis_results = find_improvement_regions_with_qwen(
        rendered_images,
        gt_images,
        model,
        processor,
        save_visualization=should_save_vis,
        save_dir=save_dir,
        image_names=image_names,
        fallback_to_diff_mask=getattr(opt, "stage2_fallback_to_diff_mask", True),
        max_bbox_area_ratio=getattr(opt, "stage2_qwen_max_bbox_area_ratio", 0.125),
        fallback_patch_area_ratio=getattr(opt, "stage2_fallback_patch_area_ratio", 0.0625),
    )

    region_masks: Dict[str, List[torch.Tensor]] = {}
    serializable_results: List[dict] = []
    for cam, result in zip(selected_cameras, analysis_results):
        if result["num_bboxes"] > 0 and result["mask"] is not None:
            region_masks.setdefault(cam.image_name, []).append(result["mask"])
        serializable_results.append({
            "image_name": cam.image_name,
            "num_bboxes": int(result["num_bboxes"]),
            "bboxes": result["bboxes"],
        })

    json_path = os.path.join(scene.model_path, f"stage2_qwen_detection_iter{iteration:06d}.json")
    with open(json_path, "w") as handle:
        json.dump(serializable_results, handle, indent=2)

    return region_masks, serializable_results
