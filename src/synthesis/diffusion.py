
import logging
import os
from typing import List, Optional

import torch
from diffusers import ControlNetModel, UniPCMultistepScheduler
from diffusers import StableDiffusionXLPipeline
from diffusers.pipelines.controlnet import StableDiffusionControlNetInpaintPipeline
from PIL import Image

from src.config import ModelRegistry, PresetConfig, load_model_registry
from src.memory import apply_memory_optimizations

logger = logging.getLogger(__name__)

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

QUALITY_SUFFIX = "interior design, 4K, high resolution, photorealistic"
SEED = 323 * 111


class DesignPipeline:

    def __init__(self, local_models_dir: Optional[str] = None):
        """
        Args:
            local_models_dir: root folder containing all downloaded models.
                If None, HuggingFace IDs from models.yaml are used (online mode).
        """
        self._registry: ModelRegistry = load_model_registry()
        self._local_dir = local_models_dir

        self._pipeline: Optional[StableDiffusionControlNetInpaintPipeline] = None
        self._guide_pipeline: Optional[StableDiffusionXLPipeline] = None
        self._generator: Optional[torch.Generator] = None

    #  Path resolution 

    def _resolve(self, hf_id: str, subfolder_name: str = "") -> str:
        """Return local path if local_models_dir is set, else HF ID."""
        if self._local_dir:
            # Try several naming conventions used by HF cache / manual clone
            folder = hf_id.replace("/", "--")
            candidates = [
                folder,                          # "h94--IP-Adapter"
                f"models--{folder}",             # "models--h94--IP-Adapter"
                hf_id.split("/")[-1],            # "IP-Adapter"
            ]
            for name in candidates:
                candidate = os.path.join(self._local_dir, name)
                if os.path.isdir(candidate):
                    return candidate
        return hf_id

    def _resolve_controlnet_seg(self) -> str:
        """Segmentation ControlNet: try custom room models first, then official, then HF ID."""
        if self._local_dir:
            for name in ("own_controlnet",):
                candidate = os.path.join(self._local_dir, name)
                if os.path.isdir(candidate):
                    return candidate
        return self._registry.controlnet_seg

    def _resolve_controlnet_depth(self) -> str:
        """Depth ControlNet may be stored as 'controlnet_depth' locally."""
        if self._local_dir:
            candidate = os.path.join(self._local_dir, "controlnet_depth")
            if os.path.isdir(candidate):
                return candidate
        return self._registry.controlnet_depth

    #  Loading 

    def load(self, preset: PresetConfig) -> None:
        """Load all models (ControlNet, SD inpaint, IP-Adapter, SSD-1B guide)."""
        if self._pipeline is not None:
            logger.info("[diffusion] Already loaded.")
            return

        os.environ["HF_HUB_OFFLINE"] = "True"

        # 1. ControlNet models
        depth_path = self._resolve_controlnet_depth()
        seg_path = self._resolve_controlnet_seg()
        logger.info("[diffusion] Loading ControlNet depth from: %s", depth_path)
        depth_controlnet = ControlNetModel.from_pretrained(
            depth_path, torch_dtype=_DTYPE,
        )
        logger.info("[diffusion] Loading ControlNet seg from: %s", seg_path)
        seg_controlnet = ControlNetModel.from_pretrained(
            seg_path, torch_dtype=_DTYPE,
        )

        # 2. SD1.5 inpainting pipeline
        sd_path = self._resolve(self._registry.base_sd15)
        logger.info("[diffusion] Loading SD1.5 inpaint pipeline from: %s", sd_path)
        self._pipeline = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            sd_path,
            controlnet=[depth_controlnet, seg_controlnet],
            safety_checker=None,
            torch_dtype=_DTYPE,
        )
        self._pipeline.scheduler = UniPCMultistepScheduler.from_config(
            self._pipeline.scheduler.config
        )

        # 3. IP-Adapter (before memory optimizations to set correct attn processors)
        ip_path = self._resolve(self._registry.ip_adapter)
        logger.info("[diffusion] Loading IP-Adapter from: %s", ip_path)
        self._pipeline.load_ip_adapter(
            ip_path,
            subfolder=self._registry.ip_adapter_subfolder,
            weight_name=self._registry.ip_adapter_weight_name,
        )
        self._pipeline.set_ip_adapter_scale(preset.phase1.ip_adapter_scale)

        # 4. VRAM optimizations (AFTER IP-Adapter; skip attention_slicing to
        #    avoid overwriting IP-Adapter's attention processors)
        self._pipeline = self._pipeline.to(_DEVICE)
        import copy
        mem_cfg = copy.copy(preset.memory)
        mem_cfg.attention_slicing = False  # incompatible with IP-Adapter
        apply_memory_optimizations(self._pipeline, mem_cfg)

        # 5. SSD-1B guide pipeline (generates style reference image)
        guide_path = self._resolve("segmind/SSD-1B")
        logger.info("[diffusion] Loading guide pipeline (SSD-1B) from: %s", guide_path)
        self._guide_pipeline = StableDiffusionXLPipeline.from_pretrained(
            guide_path,
            torch_dtype=_DTYPE,
            use_safetensors=True,
            variant="fp16",
        )
        self._guide_pipeline.enable_model_cpu_offload()

        # Deterministic generator
        self._generator = torch.Generator(device=_DEVICE).manual_seed(SEED)

        logger.info("[diffusion] All models loaded.")

    def unload(self) -> None:
        """Release all pipelines and free VRAM."""
        self._pipeline = None
        self._guide_pipeline = None
        self._generator = None
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[diffusion] Pipelines unloaded.")

    #  Guide image 

    def generate_guide_image(
        self,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
    ) -> Image.Image:
        """Generate style reference image via SSD-1B.

        Args:
            prompt: full design prompt (already has quality suffix)
            negative_prompt: negative prompt string
            width, height: target dimensions (multiples of 8)
        Returns:
            style reference PIL Image (RGB)
        """
        if self._guide_pipeline is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        logger.info("[diffusion] Generating SSD-1B guide image (%dx%d)...", width, height)
        result = self._guide_pipeline(
            prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            generator=self._generator,
        ).images[0]
        return result

    #  Main generation 

    def generate(
        self,
        room_image: Image.Image,
        mask_image: Image.Image,
        depth_image: Image.Image,
        seg_image: Image.Image,
        prompt: str,
        negative_prompt: str,
        params,   # PhaseParams
    ) -> Image.Image:
        """Run inpainting diffusion pass.

        Args:
            room_image: resized + aligned input room (RGB, W×H multiple of 8)
            mask_image: inpaint mask (RGB, same size; white=inpaint)
            depth_image: depth ControlNet conditioning (RGB, same size)
            seg_image: segmentation ControlNet conditioning (RGB, same size)
            prompt: design prompt (quality suffix already appended)
            negative_prompt: negative prompt string
            params: PhaseParams (steps, guidance_scale, strength, CN scales)
        Returns:
            generated PIL Image (RGB, same size as room_image)
        """
        if self._pipeline is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        # Refresh IP-Adapter scale from params
        self._pipeline.set_ip_adapter_scale(params.ip_adapter_scale)

        # Style guide image
        w, h = room_image.size
        ip_image = self.generate_guide_image(prompt, negative_prompt, w, h)
        ip_image = ip_image.resize((w, h), Image.Resampling.LANCZOS)

        logger.info(
            "[diffusion] Inpainting: steps=%d guidance=%.1f strength=%.2f CN=[%.2f, %.2f]",
            params.steps,
            params.guidance_scale,
            params.strength,
            params.controlnet_depth_scale,
            params.controlnet_seg_scale,
        )

        result = self._pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=params.steps,
            strength=params.strength,
            guidance_scale=params.guidance_scale,
            generator=self._generator,
            image=room_image,
            mask_image=mask_image,
            ip_adapter_image=ip_image,
            control_image=[
                depth_image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC),
                seg_image.convert("RGB").resize((w, h), Image.Resampling.NEAREST),
            ],
            controlnet_conditioning_scale=[
                params.controlnet_depth_scale,
                params.controlnet_seg_scale,
            ],
        ).images[0]

        return result
