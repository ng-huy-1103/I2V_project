
import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation

from src.config import load_model_registry, OUTPUTS_DIR
from src.geometry.colors import ade_palette

logger = logging.getLogger(__name__)


class SegmentationModel:


    def __init__(self, local_model_dir: Optional[str] = None):
        """
        Args:
            local_model_dir: path to local model folder (e.g. "models/openmmlab--upernet-convnext-small").
                             If None, uses HuggingFace model ID from configs/models.yaml.
        """
        self._registry = load_model_registry()
        self._model_id = self._registry.segmentation

        # Prefer local dir if provided, else HuggingFace ID
        self._model_path = local_model_dir or self._model_id

        self._processor: Optional[AutoImageProcessor] = None
        self._model: Optional[UperNetForSemanticSegmentation] = None
        self._palette = np.array(ade_palette())

    # Loading 

    def load(self) -> None:
        """Load model and processor into memory (CPU)."""
        if self._model is not None:
            logger.info("[seg] Already loaded, skipping.")
            return

        logger.info("[seg] Loading processor from: %s", self._model_path)
        self._processor = AutoImageProcessor.from_pretrained(self._model_path)

        logger.info("[seg] Loading UPerNet model from: %s", self._model_path)
        self._model = UperNetForSemanticSegmentation.from_pretrained(self._model_path)
        self._model.eval()

        logger.info("[seg] Model loaded (CPU). Call predict() to run inference.")

    def unload(self) -> None:
        """Remove model from memory and clear CUDA cache."""
        self._processor = None
        self._model = None
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[seg] Model unloaded.")

    # Inference 

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Image.Image:
        """Run semantic segmentation on a PIL RGB image.

        Args:
            image: PIL Image (mode "RGB"), any size
        Returns:
            S0: PIL Image (mode "RGB") — ADE20K color-coded segmentation map,
                same spatial size as input image.
        """
        if self._model is None or self._processor is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        # Preprocess
        inputs = self._processor(image, return_tensors="pt").pixel_values

        # Inference (CPU)
        with torch.no_grad():
            outputs = self._model(inputs)

        # Post-process: get per-pixel class index, resize to input size
        seg = self._processor.post_process_semantic_segmentation(
            outputs, target_sizes=[image.size[::-1]]  # (H, W) order
        )[0]

        # Map class indices → ADE20K RGB colors
        color_map = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
        for label_idx, color in enumerate(self._palette):
            color_map[seg == label_idx] = color

        return Image.fromarray(color_map).convert("RGB")

    # Cache helpers 

    def predict_and_cache(
        self,
        image: Image.Image,
        cache_path: Path,
    ) -> Image.Image:
        """Run prediction and save S0 to disk as PNG.

        If cache_path already exists, loads from disk (skips inference).

        Args:
            image: input room image
            cache_path: Path to save/load S0 PNG
        Returns:
            S0: PIL Image (mode "RGB")
        """
        if cache_path.exists():
            logger.info("[seg] Loading cached S0 from: %s", cache_path)
            return Image.open(cache_path).convert("RGB")

        logger.info("[seg] Running segmentation inference...")
        seg_map = self.predict(image)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        seg_map.save(cache_path)
        logger.info("[seg] S0 saved to: %s", cache_path)
        return seg_map


# Standalone helper functions

def setup_segmentation_pipeline(
    model_path: Optional[str] = None,
) -> Tuple[AutoImageProcessor, UperNetForSemanticSegmentation]:
    """Load segmentation processor and model (notebook-friendly).

    Args:
        model_path: local path or HuggingFace ID. If None, reads from registry.
    Returns:
        (processor, model) tuple
    """
    registry = load_model_registry()
    path = model_path or registry.segmentation
    processor = AutoImageProcessor.from_pretrained(path)
    model = UperNetForSemanticSegmentation.from_pretrained(path)
    model.eval()
    return processor, model


@torch.inference_mode()
def generate_segmentation(
    image: Image.Image,
    processor: AutoImageProcessor,
    model: UperNetForSemanticSegmentation,
) -> Image.Image:
    """Generate ADE20K color segmentation map from a PIL image.

    Args:
        image: PIL Image (RGB)
        processor: loaded AutoImageProcessor
        model: loaded UperNetForSemanticSegmentation
    Returns:
        S0: PIL Image (RGB) — ADE20K color map
    """
    palette = np.array(ade_palette())
    inputs = processor(image, return_tensors="pt").pixel_values

    with torch.no_grad():
        outputs = model(inputs)

    seg = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[image.size[::-1]]
    )[0]

    color_map = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
    for label_idx, color in enumerate(palette):
        color_map[seg == label_idx] = color

    return Image.fromarray(color_map).convert("RGB")
