
import gc
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from scipy.signal import fftconvolve


# Color helpers 

def to_rgb(color: str) -> Tuple[int, int, int]:
    """Convert hex color string (#RRGGBB) to RGB tuple.

    Args:
        color: hex string e.g. "#FF0000"
    Returns:
        (R, G, B) tuple with values 0–255
    """
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def map_colors(color: str) -> str:
    """Map rgba color string to semantic description (uses COLOR_MAPPING).

    Args:
        color: rgba key from COLOR_MAPPING
    Returns:
        semantic label string
    """
    from src.geometry.colors import COLOR_MAPPING
    return COLOR_MAPPING[color]


def map_colors_rgb(color: Tuple[int, int, int]) -> str:
    """Map RGB tuple to semantic description.

    Args:
        color: (R, G, B) tuple
    Returns:
        semantic label string, or "unknown" if not found
    """
    return COLOR_MAPPING_RGB.get(color, "unknown")


# Lookup tables 

def _build_rgb_lookups():
    """Build RGB lookup dicts from color mappings (lazy, called once)."""
    from src.geometry.colors import COLOR_MAPPING_
    inv = {v: to_rgb(k) for k, v in COLOR_MAPPING_.items()}
    rgb_map = {to_rgb(k): v for k, v in COLOR_MAPPING_.items()}
    return inv, rgb_map


# Populated lazily on first import to avoid circular import issues at startup
try:
    from src.geometry.colors import COLOR_MAPPING, COLOR_MAPPING_
    COLOR_NAMES = list(COLOR_MAPPING.keys())
    COLOR_RGB = [to_rgb(k) for k in COLOR_MAPPING_.keys()] + [(0, 0, 0), (255, 255, 255)]
    INVERSE_COLORS, COLOR_MAPPING_RGB = _build_rgb_lookups()
except ImportError:
    # Fallback empty dicts — will be populated when geometry.colors is available
    COLOR_NAMES = []
    COLOR_RGB = []
    INVERSE_COLORS = {}
    COLOR_MAPPING_RGB = {}


#  Image utilities 

def convolution(mask: Image.Image, size: int = 9) -> Image.Image:
    """Blur a mask using FFT convolution (for smooth inpainting edges).

    Preserves border pixels to avoid edge artifacts.

    Args:
        mask: PIL Image to blur
        size: kernel size (default 9)
    Returns:
        blurred PIL Image in mode "L"
    """
    arr = np.array(mask.convert("L"))
    kernel = np.ones((size, size)) / size ** 2
    blurred = fftconvolve(arr, kernel, "same").astype(np.uint8).copy()

    # Restore border pixels
    blurred[:size, :] = arr[:size, :]
    blurred[-size:, :] = arr[-size:, :]
    blurred[:, :size] = arr[:, :size]
    blurred[:, -size:] = arr[:, -size:]

    return Image.fromarray(blurred).convert("L")


def postprocess_image_masking(
    inpainted: Image.Image,
    original: Image.Image,
    mask: Image.Image,
) -> Image.Image:
    """Composite inpainted result onto original image using mask.

    Pixels where mask=255 come from `inpainted`, mask=0 from `original`.

    Args:
        inpainted: generated image
        original: source room image
        mask: PIL mask (L mode or RGB)
    Returns:
        composited RGB image
    """
    result = Image.composite(
        inpainted.convert("RGBA"),
        original.convert("RGBA"),
        mask.convert("L"),
    )
    return result.convert("RGB")


def resize_to_target(
    size: Tuple[int, int],
    max_size: int,
) -> Tuple[int, int]:
    """Resize (W, H) keeping aspect ratio so max(W, H) <= max_size.

    Args:
        size: (width, height) tuple
        max_size: maximum allowed dimension
    Returns:
        (new_width, new_height) tuple
    """
    w, h = size
    if max(w, h) <= max_size:
        return size
    if w > h:
        return max_size, int(max_size * h / w)
    return int(max_size * w / h), max_size


def to_multiple_of_8(w: int, h: int) -> Tuple[int, int]:
    """Round dimensions down to nearest multiple of 8 (required by SD).

    Args:
        w: width in pixels
        h: height in pixels
    Returns:
        (w_aligned, h_aligned) tuple
    """
    return (w // 8) * 8, (h // 8) * 8


# Memory utilities 

def flush() -> None:
    """Free memory: Python GC + CUDA cache clear."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
