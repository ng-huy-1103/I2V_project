"""
VRAM management strategies for RTX 3050 8GB.

This module applies memory optimizations to diffusion pipelines
and implements OOM fallback logic.

RULES:
  - Optimizations may reduce resolution, steps, or toggle features.
  - Optimizations NEVER change which model checkpoint is loaded.
"""

import logging
from typing import Any, Optional

import torch

from src.config import MemoryConfig, PresetConfig, load_oom_fallback

logger = logging.getLogger(__name__)


def get_vram_info() -> dict:
    """Return current VRAM status in GB."""
    if not torch.cuda.is_available():
        return {"available": False, "total_gb": 0, "free_gb": 0, "used_gb": 0}
    free, total = torch.cuda.mem_get_info()
    total_gb = total / (1024**3)
    free_gb = free / (1024**3)
    used_gb = total_gb - free_gb
    return {
        "available": True,
        "total_gb": round(total_gb, 2),
        "free_gb": round(free_gb, 2),
        "used_gb": round(used_gb, 2),
    }


def log_vram(label: str = "") -> dict:
    """Log current VRAM status and return the info dict."""
    info = get_vram_info()
    prefix = f"[{label}] " if label else ""
    if info["available"]:
        logger.info(
            "%sVRAM: %.2f GB used / %.2f GB total (%.2f GB free)",
            prefix,
            info["used_gb"],
            info["total_gb"],
            info["free_gb"],
        )
    else:
        logger.warning("%sCUDA not available", prefix)
    return info


def apply_memory_optimizations(pipe: Any, mem_config: MemoryConfig) -> None:
    """
    Apply VRAM optimizations to a diffusion pipeline.

    Args:
        pipe: A Diffusers pipeline object (StableDiffusionPipeline, etc.)
        mem_config: Memory configuration from the preset.
    """
    # FP16 
    if mem_config.fp16 and hasattr(pipe, "vae"):
        try:
            pipe.vae = pipe.vae.half()
            logger.info("  [memory] VAE converted to FP16")
        except Exception:
            logger.warning("  [memory] Could not convert VAE to FP16")

    # xFormers memory-efficient attention
    if mem_config.xformers:
        try:
            pipe.enable_xformers_memory_efficient_attention()
            logger.info("  [memory] xFormers memory-efficient attention enabled")
        except Exception:
            logger.warning("  [memory] xFormers not available, skipping")

    # Attention slicing (fallback if xFormers is unavailable)
    if mem_config.attention_slicing:
        try:
            pipe.enable_attention_slicing()
            logger.info("  [memory] Attention slicing enabled")
        except Exception:
            logger.warning("  [memory] Attention slicing not supported")

    # CPU offload strategies
    if mem_config.sequential_offload:
        try:
            pipe.enable_sequential_cpu_offload()
            logger.info("  [memory] Sequential CPU offload enabled")
        except Exception:
            logger.warning("  [memory] Sequential CPU offload not supported")
    elif mem_config.cpu_offload:
        try:
            pipe.enable_model_cpu_offload()
            logger.info("  [memory] Model CPU offload enabled")
        except Exception:
            logger.warning("  [memory] Model CPU offload not supported")

    # VAE tiling
    if mem_config.vae_tiling and hasattr(pipe, "enable_vae_tiling"):
        try:
            pipe.enable_vae_tiling()
            logger.info("  [memory] VAE tiling enabled")
        except Exception:
            logger.warning("  [memory] VAE tiling not supported")


def check_oom_risk() -> bool:
    """Return True if free VRAM is below the OOM threshold."""
    fallback_config = load_oom_fallback()
    threshold = fallback_config.get("vram_threshold_gb", 0.9)
    info = get_vram_info()
    if not info["available"]:
        return True
    return info["free_gb"] < threshold


def apply_oom_fallback(preset: PresetConfig, phase: int) -> PresetConfig:
    """
    Apply OOM fallback strategy by reducing runtime settings.

    NEVER changes model checkpoints. Only adjusts:
    1. Resolution (to fallback)
    2. Steps (reduce by 2, min 4)
    3. Disable ControlNet seg (keep depth)
    4. Enable sequential offload

    Returns a modified copy of the preset config.
    """
    import copy

    modified = copy.deepcopy(preset)
    fallback_config = load_oom_fallback()
    strategy = fallback_config.get("strategy", [])

    for step in strategy:
        action = step.get("action", "")
        info = get_vram_info()
        if info["available"] and info["free_gb"] >= fallback_config.get("vram_threshold_gb", 0.9):
            logger.info("  [oom-fallback] VRAM recovered (%.2f GB free), stopping fallback", info["free_gb"])
            break

        if action == "reduce_resolution":
            if modified.fallback_width > 0 and modified.fallback_height > 0:
                old = f"{modified.width}x{modified.height}"
                modified.width = modified.fallback_width
                modified.height = modified.fallback_height
                logger.warning(
                    "  [oom-fallback] Reduced resolution: %s -> %dx%d",
                    old, modified.width, modified.height,
                )

        elif action == "reduce_steps":
            params = modified.phase2 if phase == 2 else modified.phase1
            old_steps = params.steps
            params.steps = max(4, params.steps - 2)
            logger.warning(
                "  [oom-fallback] Reduced steps: %d -> %d",
                old_steps, params.steps,
            )

        elif action == "disable_controlnet_seg":
            params = modified.phase2 if phase == 2 else modified.phase1
            params.controlnet_seg_scale = 0.0
            logger.warning("  [oom-fallback] Disabled ControlNet seg (keeping depth only)")

        elif action == "enable_sequential_offload":
            modified.memory.sequential_offload = True
            modified.memory.cpu_offload = False
            logger.warning("  [oom-fallback] Switched to sequential CPU offload")

    return modified


def clear_vram() -> None:
    """Force clear CUDA cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.info("  [memory] CUDA cache cleared")
