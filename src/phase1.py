
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from PIL import Image
from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet

#  Ensure project root is on sys.path 
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import (
    DEMO_DATASET_DIR,
    OUTPUTS_DIR,
    ConfigError,
    load_model_registry,
    load_preset,
)
from src.geometry.depth import DepthModel
from src.geometry.segmentation import SegmentationModel
from src.memory import apply_oom_fallback, check_oom_risk, clear_vram, log_vram
from src.prompt_builder import build_prompt, get_negative_prompt as get_design_negative
from src.synthesis.diffusion import QUALITY_SUFFIX, DesignPipeline
from src.synthesis.mask import build_inpaint_mask
from src.utils import flush, resize_to_target, to_multiple_of_8

logger = logging.getLogger(__name__)

# Local models directory: prefer models/ at project root, fallback to Computer_Vision_Project
_MODELS_PRIMARY = _PROJECT_ROOT / "models"
_LOCAL_MODELS_DIR = str(
    _MODELS_PRIMARY if _MODELS_PRIMARY.exists() and any(_MODELS_PRIMARY.iterdir())
    else _MODELS_FALLBACK
)


def _find_model_dir(*candidates: str) -> str:
    """Find first existing model subfolder from candidates under _LOCAL_MODELS_DIR."""
    base = Path(_LOCAL_MODELS_DIR)
    for name in candidates:
        path = base / name
        if path.is_dir():
            return str(path)
  
    return str(base / candidates[0])

#  Super-resolution upscale 

def _upscale_to_original(generated: Image.Image, original_size: tuple) -> Image.Image:
  
    gen_w, gen_h = generated.size
    orig_w, orig_h = original_size

    # Skip if already at or above original size
    if gen_w >= orig_w and gen_h >= orig_h:
        return generated.resize(original_size, Image.Resampling.LANCZOS)

    try:
        # Shim for torchvision >= 0.20 (functional_tensor removed)
        import sys
        if "torchvision.transforms.functional_tensor" not in sys.modules:
            import torchvision.transforms.functional as _F
            sys.modules["torchvision.transforms.functional_tensor"] = _F


        # Find model weights
        model_path = None
        for name in ("RealESRGAN_x4plus.pth", "RealESRGAN_x4plus.bin"):
            candidate = Path(_LOCAL_MODELS_DIR) / name
            if candidate.exists():
                model_path = str(candidate)
                break

        if model_path is None:
            logger.info("[upscale] RealESRGAN weights not found, using LANCZOS.")
            return generated.resize(original_size, Image.Resampling.LANCZOS)

        # Determine scale: 2x is enough for 768→1344
        import math
        scale_needed = max(orig_w / gen_w, orig_h / gen_h)
        outscale = 2 if scale_needed <= 2.0 else 4

        logger.info("[upscale] RealESRGAN %dx: %dx%d → %dx%d",
                     outscale, gen_w, gen_h, orig_w, orig_h)

        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                      num_block=23, num_grow_ch=32, scale=4)
        import torch
        upsampler = RealESRGANer(
            scale=4, model_path=model_path, model=net,
            tile=256, tile_pad=10, pre_pad=0,
            half=torch.cuda.is_available(),
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )

        img_np = np.array(generated)[:, :, ::-1]  # RGB → BGR
        output, _ = upsampler.enhance(img_np, outscale=outscale)
        output_rgb = output[:, :, ::-1]  # BGR → RGB
        upscaled = Image.fromarray(output_rgb)

        # Cleanup
        del upsampler, net
        flush()

        # Final resize to exact original dimensions
        return upscaled.resize(original_size, Image.Resampling.LANCZOS)

    except Exception as e:
        logger.warning("[upscale] RealESRGAN failed (%s), using LANCZOS.", e)
        return generated.resize(original_size, Image.Resampling.LANCZOS)


#  Core single-image function 


def run_phase1_single(
    room_image: Image.Image,
    prompt: str,
    preset_name: str = "balanced",
    output_path: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
) -> Image.Image:
    """
    Run Phase 1 on a single room image.

    Args:
        room_image: input PIL Image (RGB)
        prompt: design description (no quality suffix needed)
        preset_name: one of rtx3050_safe / balanced / quality
        output_path: if set, save result PNG here
        cache_dir: if set, cache S0/D0 intermediate maps here
    Returns:
        redesigned PIL Image (RGB, same size as input)
    """
    t_start = time.time()

    #  Config 
    preset = load_preset(preset_name)
    registry = load_model_registry()
    full_prompt = f"{prompt}, {QUALITY_SUFFIX}"
    negative_prompt = preset.negative_prompt

    logger.info("=== Phase 1 START ===")
    logger.info("  Preset     : %s (%dx%d)", preset.name, preset.width, preset.height)
    logger.info("  Prompt     : %s", full_prompt)
    log_vram("phase1.init")

    #  OOM pre-check 
    if check_oom_risk():
        logger.warning("[phase1] Low VRAM detected — applying OOM fallback.")
        preset = apply_oom_fallback(preset, phase=1)

    #  Resize input to preset dimensions 
    original_size = room_image.size  # (W, H) — restore at end
    target_w, target_h = resize_to_target(room_image.size, max(preset.width, preset.height))
    target_w, target_h = to_multiple_of_8(target_w, target_h)
    resized = room_image.resize((target_w, target_h), Image.Resampling.LANCZOS)
    logger.info("  Input size : %s → %dx%d (working)", original_size, target_w, target_h)

    #  1. Segmentation 
    seg_cache = (cache_dir / "S0.png") if cache_dir else None
    seg_model = SegmentationModel(local_model_dir=_find_model_dir(
        "openmmlab--upernet-convnext-small",
    ))
    seg_model.load()
    if seg_cache:
        seg_map = seg_model.predict_and_cache(resized, seg_cache)
    else:
        seg_map = seg_model.predict(resized)
    seg_model.unload()
    flush()
    log_vram("phase1.after_seg")

    #  2. Depth 
    depth_cache = (cache_dir / "D0.png") if cache_dir else None
    depth_model = DepthModel(local_model_dir=_find_model_dir(
        "models--LiheYoung--depth-anything-large-hf",
        "LiheYoung--depth-anything-large-hf",
    ))
    depth_model.load()
    if depth_cache:
        depth_map = depth_model.predict_and_cache(resized, depth_cache)
    else:
        depth_map = depth_model.predict(resized)
    depth_model.unload()
    flush()
    log_vram("phase1.after_depth")

    #  3. Inpaint mask 
    seg_np = np.array(seg_map)
    mask_image = build_inpaint_mask(seg_np)
    mask_image = mask_image.resize((target_w, target_h), Image.Resampling.NEAREST)

    #  4. Prepare aligned inputs 
    room_ready = resized.resize((target_w, target_h), Image.Resampling.LANCZOS)
    depth_ready = depth_map.convert("RGB").resize((target_w, target_h), Image.Resampling.BICUBIC)
    seg_ready = seg_map.resize((target_w, target_h), Image.Resampling.NEAREST)

    #  5. Diffusion 
    design_pipe = DesignPipeline(local_models_dir=_LOCAL_MODELS_DIR)
    design_pipe.load(preset)
    log_vram("phase1.after_pipe_load")

    generated = design_pipe.generate(
        room_image=room_ready,
        mask_image=mask_image,
        depth_image=depth_ready,
        seg_image=seg_ready,
        prompt=full_prompt,
        negative_prompt=negative_prompt,
        params=preset.phase1,
    )
    design_pipe.unload()
    flush()

    #  6. Output at working resolution (no upscale) 
    result = generated

    elapsed = time.time() - t_start
    logger.info("=== Phase 1 DONE in %.1fs ===", elapsed)
    log_vram("phase1.done")

    #  7. Save output + metadata 
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.save(output_path)
        logger.info("[phase1] Saved → %s", output_path)

        meta_path = output_path.with_suffix(".json")
        metadata = {
            "phase": 1,
            "preset": preset.name,
            "prompt": prompt,
            "full_prompt": full_prompt,
            "input_size": list(original_size),
            "working_size": [target_w, target_h],
            "elapsed_seconds": round(elapsed, 2),
            "models": registry.as_dict(),
            "phase1_params": {
                "steps": preset.phase1.steps,
                "guidance_scale": preset.phase1.guidance_scale,
                "strength": preset.phase1.strength,
                "controlnet_depth_scale": preset.phase1.controlnet_depth_scale,
                "controlnet_seg_scale": preset.phase1.controlnet_seg_scale,
                "ip_adapter_scale": preset.phase1.ip_adapter_scale,
            },
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        logger.info("[phase1] Metadata → %s", meta_path)

    return result


#  Batch runner 


def run_phase1_batch(
    prompts_tsv: Path,
    images_dir: Path,
    output_dir: Path,
    preset_name: str = "balanced",
) -> None:
    """
    Process all rows in a prompts.tsv file.

    TSV format: image<tab>prompt
    """
    if not prompts_tsv.exists():
        raise FileNotFoundError(f"Prompts file not found: {prompts_tsv}")

    df = pd.read_csv(prompts_tsv, sep="\t")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("[batch] %d images to process (preset=%s)", len(df), preset_name)

    for _, row in df.iterrows():
        image_file = images_dir / row["image"]
        if not image_file.exists():
            logger.warning("[batch] Skipping %s: file not found", image_file)
            continue

        out_path = output_dir / row["image"]
        cache_dir = output_dir / "cache" / Path(row["image"]).stem

        logger.info("[batch] Processing: %s", row["image"])
        try:
            room_img = Image.open(image_file).convert("RGB")
            run_phase1_single(
                room_image=room_img,
                prompt=row["prompt"],
                preset_name=preset_name,
                output_path=out_path,
                cache_dir=cache_dir,
            )
        except Exception as e:
            logger.error("[batch] Failed on %s: %s", row["image"], e)
            clear_vram()

    logger.info("[batch] All done. Outputs in: %s", output_dir)


# CLI entry point

def _parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 1: Interior room redesign (SD1.5 + ControlNet + IP-Adapter)"
    )
    parser.add_argument(
        "--preset",
        default="balanced",
        choices=["rtx3050_safe", "balanced", "quality"],
        help="Runtime preset (default: balanced)",
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--input",
        type=Path,
        help="TSV file with columns: image<tab>prompt (batch mode)",
    )
    mode.add_argument(
        "--image",
        type=Path,
        help="Single image path (uses design rules if --prompt not given)",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        help="Design prompt (overrides --room-type/--style if provided)",
    )
    parser.add_argument(
        "--room-type",
        type=str,
        default="living_room",
        help="Room type from design rules (default: living_room)",
    )
    parser.add_argument(
        "--style",
        type=str,
        default="bauhaus",
        help="Design style from design rules (default: bauhaus)",
    )
    parser.add_argument(
        "--custom-details",
        type=str,
        default="",
        help="Extra details appended to the design-rules prompt",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=DEMO_DATASET_DIR,
        help="Directory containing input images (batch mode, default: demo_dataset/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR / "phase1",
        help="Output directory (default: outputs/phase1/)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching of intermediate S0/D0 maps",
    )
    return parser.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    # Fix unicode output on Windows
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = _parse_args()

    if args.image:
        # Single image mode
        if not args.image.exists():
            print(f"ERROR: Image not found: {args.image}", file=sys.stderr)
            sys.exit(1)

        # Use manual prompt if given, otherwise build from design rules
        if args.prompt:
            prompt = args.prompt
        else:
            prompt = build_prompt(
                room_type=args.room_type,
                style=args.style,
                custom_details=args.custom_details,
            )
            logger.info("[phase1] Built prompt from design rules: %s", prompt)

        out_path = args.output_dir / args.image.name
        cache_dir = None if args.no_cache else (args.output_dir / "cache" / args.image.stem)

        room_img = Image.open(args.image).convert("RGB")
        run_phase1_single(
            room_image=room_img,
            prompt=prompt,
            preset_name=args.preset,
            output_path=out_path,
            cache_dir=cache_dir,
        )
    else:
        # Batch mode
        run_phase1_batch(
            prompts_tsv=args.input,
            images_dir=args.images_dir,
            output_dir=args.output_dir,
            preset_name=args.preset,
        )


if __name__ == "__main__":
    main()
