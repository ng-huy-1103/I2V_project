

import logging
from typing import List, Optional, Set, Tuple

import numpy as np
from PIL import Image

from src.utils import map_colors_rgb

logger = logging.getLogger(__name__)

# Default structural items to keep (not inpaint)
DEFAULT_EXCLUDE_LABELS: Set[str] = {
    "windowpane;window",
    "door;double;door",
}


def exclude_items(
    colors: List[Tuple[int, int, int]],
    labels: List[str],
    exclude_set: Set[str],
) -> Tuple[List[Tuple[int, int, int]], List[str]]:

    valid_colors = []
    valid_labels = []
    for color, label in zip(colors, labels):
        if label not in exclude_set:
            valid_colors.append(color)
            valid_labels.append(label)
        else:
            logger.debug("[mask] Excluding label=%s color=%s", label, color)
    return valid_colors, valid_labels


def build_inpaint_mask(
    segmentation_map: np.ndarray,
    exclude_labels: Optional[Set[str]] = None,
) -> Image.Image:

    if exclude_labels is None:
        exclude_labels = DEFAULT_EXCLUDE_LABELS

    # Find unique colors and their semantic labels
    unique_colors = [
        tuple(c) for c in np.unique(segmentation_map.reshape(-1, 3), axis=0)
    ]
    labels = [map_colors_rgb(c) for c in unique_colors]

    # Filter: keep only colors whose labels are NOT excluded
    inpaint_colors, inpaint_labels = exclude_items(
        unique_colors, labels, exclude_labels
    )

    logger.info(
        "[mask] %d unique colors, %d to inpaint, %d excluded",
        len(unique_colors),
        len(inpaint_colors),
        len(unique_colors) - len(inpaint_colors),
    )

    # Build binary mask
    mask = np.zeros_like(segmentation_map)
    for color in inpaint_colors:
        mask[(segmentation_map == color).all(axis=2)] = 255

    return Image.fromarray(mask.astype(np.uint8)).convert("RGB")
