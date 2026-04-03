

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from src.config import load_model_registry

logger = logging.getLogger(__name__)

# Use GPU if available, else CPU
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32


class DepthModel:
  

    def __init__(self, local_model_dir: Optional[str] = None):
        """
        Args:
            local_model_dir: path to local model folder
                             (e.g. "models/models--LiheYoung--depth-anything-large-hf").
                             If None, uses HuggingFace model ID from configs/models.yaml.
        """
        self._registry = load_model_registry()
        self._model_id = self._registry.depth
        self._model_path = local_model_dir or self._model_id

        self._extractor: Optional[AutoImageProcessor] = None
        self._model: Optional[AutoModelForDepthEstimation] = None

    #  Loading 

    def load(self) -> None:
        """Load processor and model. Model is moved to GPU if available."""
        if self._model is not None:
            logger.info("[depth] Already loaded, skipping.")
            return

        logger.info("[depth] Loading processor from: %s", self._model_path)
        self._extractor = AutoImageProcessor.from_pretrained(
            self._model_path, torch_dtype=_DTYPE
        )

        logger.info("[depth] Loading DepthAnything model from: %s", self._model_path)
        self._model = AutoModelForDepthEstimation.from_pretrained(
            self._model_path, torch_dtype=_DTYPE
        ).to(_DEVICE)
        self._model.eval()
        logger.info("[depth] Model loaded on: %s", _DEVICE)

    def unload(self) -> None:
        """Remove model from memory and clear CUDA cache."""
        self._extractor = None
        self._model = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[depth] Model unloaded.")

    #  Inference 

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Image.Image:
        """Estimate depth from a PIL RGB image.

        Args:
            image: PIL Image (mode "RGB"), any size
        Returns:
            D0: PIL Image (mode "L") — normalized depth map (0=far, 255=near),
                same spatial size as input.
        """
        if self._model is None or self._extractor is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        w, h = image.size

        # Preprocess and move to device
        inputs = self._extractor(images=image, return_tensors="pt").to(_DEVICE)

        # Inference
        with torch.no_grad():
            depth_raw = self._model(**inputs).predicted_depth  # (1, H', W')

        # Resize to original image dimensions
        depth_resized = torch.nn.functional.interpolate(
            depth_raw.unsqueeze(1).float(),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        )

        # Normalize to [0, 255]
        d_min = depth_resized.amin(dim=[1, 2, 3], keepdim=True)
        d_max = depth_resized.amax(dim=[1, 2, 3], keepdim=True)
        normalized = (depth_resized - d_min) / (d_max - d_min + 1e-8)
        depth_uint8 = (normalized[0, 0].cpu().numpy() * 255).astype(np.uint8)

        return Image.fromarray(depth_uint8).convert("L")

    # Cache helpers 

    def predict_and_cache(
        self,
        image: Image.Image,
        cache_path: Path,
    ) -> Image.Image:
        """Run prediction and save D0 to disk as PNG.

        If cache_path already exists, loads from disk (skips inference).

        Args:
            image: input room image
            cache_path: Path to save/load D0 PNG
        Returns:
            D0: PIL Image (mode "L")
        """
        if cache_path.exists():
            logger.info("[depth] Loading cached D0 from: %s", cache_path)
            return Image.open(cache_path).convert("L")

        logger.info("[depth] Running depth inference...")
        depth_map = self.predict(image)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        depth_map.save(cache_path)
        logger.info("[depth] D0 saved to: %s", cache_path)
        return depth_map


#  Standalone helper functions (for notebooks)

def setup_depth_pipeline(
    model_path: Optional[str] = None,
) -> Tuple[AutoImageProcessor, AutoModelForDepthEstimation]:
    """Load depth processor and model (notebook-friendly).

    Args:
        model_path: local path or HuggingFace ID. If None, reads from registry.
    Returns:
        (extractor, estimator) tuple
    """
    registry = load_model_registry()
    path = model_path or registry.depth
    extractor = AutoImageProcessor.from_pretrained(path, torch_dtype=_DTYPE)
    estimator = AutoModelForDepthEstimation.from_pretrained(
        path, torch_dtype=_DTYPE
    ).to(_DEVICE)
    estimator.eval()
    return extractor, estimator


@torch.inference_mode()
def compute_depth(
    image: Image.Image,
    extractor: AutoImageProcessor,
    estimator: AutoModelForDepthEstimation,
) -> Image.Image:
    """Compute normalized depth map from a PIL image.

    Args:
        image: PIL Image (RGB)
        extractor: loaded AutoImageProcessor
        estimator: loaded AutoModelForDepthEstimation
    Returns:
        D0: PIL Image (mode "L") — normalized depth, 0=far, 255=near
    """
    w, h = image.size
    inputs = extractor(images=image, return_tensors="pt").to(_DEVICE)

    with torch.no_grad():
        depth_raw = estimator(**inputs).predicted_depth

    depth_resized = torch.nn.functional.interpolate(
        depth_raw.unsqueeze(1).float(),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    )

    d_min = depth_resized.amin(dim=[1, 2, 3], keepdim=True)
    d_max = depth_resized.amax(dim=[1, 2, 3], keepdim=True)
    normalized = (depth_resized - d_min) / (d_max - d_min + 1e-8)
    depth_uint8 = (normalized[0, 0].cpu().numpy() * 255).astype(np.uint8)

    return Image.fromarray(depth_uint8).convert("L")
