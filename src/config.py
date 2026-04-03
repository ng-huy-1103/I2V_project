

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

# Paths 
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_YAML = CONFIGS_DIR / "models.yaml"
PRESETS_YAML = CONFIGS_DIR / "presets.yaml"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEMO_DATASET_DIR = PROJECT_ROOT / "demo_dataset"

# Required model keys 
REQUIRED_MODEL_KEYS = [
    "base_sd15",
    "depth",
    "segmentation",
    "controlnet_depth",
    "controlnet_seg",
    "ip_adapter",
    "vae",
]

OPTIONAL_MODEL_KEYS = [
    "animatediff",
    "rife",
    "realesrgan",
    "ip_adapter_subfolder",
    "ip_adapter_weight_name",
    "ip_adapter_image_encoder",
    "ip_adapter_image_encoder_subfolder",
]

VALID_PRESETS = ["rtx3050_safe", "balanced", "quality"]


# Data classes


@dataclass
class ModelRegistry:
    """Immutable model name registry. All fields are strings (HuggingFace IDs or local paths)."""

    base_sd15: str = ""
    depth: str = ""
    segmentation: str = ""
    controlnet_depth: str = ""
    controlnet_seg: str = ""
    ip_adapter: str = ""
    ip_adapter_subfolder: str = "models"
    ip_adapter_weight_name: str = "ip-adapter_sd15.bin"
    ip_adapter_image_encoder: str = ""
    ip_adapter_image_encoder_subfolder: str = "models/image_encoder"
    animatediff: str = ""
    rife: str = ""
    realesrgan: str = ""
    vae: str = ""

    def validate(self) -> None:
        """Raise if any required model is missing or empty."""
        missing = []
        for key in REQUIRED_MODEL_KEYS:
            val = getattr(self, key, "")
            if not val:
                missing.append(key)
        if missing:
            raise ConfigError(
                f"Missing required model(s) in models.yaml: {missing}. "
                "Do NOT substitute with another model — fix models.yaml."
            )

    def log_loaded(self) -> None:
        """Log all model names for audit trail."""
        logger.info("=== MODEL REGISTRY (loaded from models.yaml) ===")
        for key in REQUIRED_MODEL_KEYS + OPTIONAL_MODEL_KEYS:
            val = getattr(self, key, "")
            status = "OK" if val else "(not set)"
            logger.info("  %-35s : %s %s", key, val, status)
        logger.info("=================================================")

    def as_dict(self) -> Dict[str, str]:
        """Return all model names as a flat dict (for metadata JSON)."""
        return {
            key: getattr(self, key, "")
            for key in REQUIRED_MODEL_KEYS + OPTIONAL_MODEL_KEYS
        }


@dataclass
class MemoryConfig:
    """VRAM optimization settings."""

    fp16: bool = True
    attention_slicing: bool = True
    xformers: bool = True
    cpu_offload: bool = True
    sequential_offload: bool = False
    vae_tiling: bool = True


@dataclass
class PhaseParams:
    """Runtime parameters for one phase."""

    steps: int = 20
    guidance_scale: float = 6.0
    strength: float = 0.50
    controlnet_depth_scale: float = 0.80
    controlnet_seg_scale: float = 0.70
    ip_adapter_scale: float = 0.70
    # Phase 2 only
    num_frames: int = 16
    fps_base: int = 3


@dataclass
class PresetConfig:
    """Full preset configuration."""

    name: str = "balanced"
    description: str = ""
    width: int = 768
    height: int = 512
    fallback_width: int = 512
    fallback_height: int = 512
    phase1: PhaseParams = field(default_factory=PhaseParams)
    phase2: PhaseParams = field(default_factory=PhaseParams)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    optional_modules: Dict[str, bool] = field(default_factory=dict)
    negative_prompt: str = ""


#Exceptions 


class ConfigError(Exception):
    """Raised when configuration is invalid or model names are tampered with."""

    pass


# Loader functions 


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file and return its content as a dict."""
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid YAML structure in {path}")
    return data


def load_model_registry() -> ModelRegistry:
    """Load and validate the immutable model registry from models.yaml."""
    data = _load_yaml(MODELS_YAML)
    models_data = data.get("models", {})
    if not models_data:
        raise ConfigError("No 'models' section found in models.yaml")

    registry = ModelRegistry(**{
        k: v for k, v in models_data.items() if hasattr(ModelRegistry, k)
    })
    registry.validate()
    registry.log_loaded()
    return registry


def load_preset(preset_name: str) -> PresetConfig:
    """Load a named preset from presets.yaml."""
    if preset_name not in VALID_PRESETS:
        raise ConfigError(
            f"Unknown preset '{preset_name}'. Valid: {VALID_PRESETS}"
        )

    data = _load_yaml(PRESETS_YAML)
    presets_data = data.get("presets", {})
    if preset_name not in presets_data:
        raise ConfigError(f"Preset '{preset_name}' not found in presets.yaml")

    raw = presets_data[preset_name]

    # Resolution
    res = raw.get("resolution", {})
    fallback_res = raw.get("fallback_resolution", {})

    # Phase params
    p1_raw = raw.get("phase1", {})
    p2_raw = raw.get("phase2", {})
    phase1 = PhaseParams(
        steps=p1_raw.get("steps", 20),
        guidance_scale=p1_raw.get("guidance_scale", 6.0),
        strength=p1_raw.get("strength", 0.50),
        controlnet_depth_scale=p1_raw.get("controlnet_depth_scale", 0.80),
        controlnet_seg_scale=p1_raw.get("controlnet_seg_scale", 0.70),
        ip_adapter_scale=p1_raw.get("ip_adapter_scale", 0.70),
    )
    phase2 = PhaseParams(
        steps=p2_raw.get("steps", 4),
        guidance_scale=p2_raw.get("guidance_scale", 6.0),
        strength=p2_raw.get("strength", 0.40),
        controlnet_depth_scale=p2_raw.get("controlnet_depth_scale", 0.80),
        controlnet_seg_scale=p2_raw.get("controlnet_seg_scale", 0.70),
        ip_adapter_scale=p2_raw.get("ip_adapter_scale", 0.70),
        num_frames=p2_raw.get("num_frames", 16),
        fps_base=p2_raw.get("fps_base", 3),
    )

    # Memory
    mem_raw = raw.get("memory", {})
    memory = MemoryConfig(
        fp16=mem_raw.get("fp16", True),
        attention_slicing=mem_raw.get("attention_slicing", True),
        xformers=mem_raw.get("xformers", True),
        cpu_offload=mem_raw.get("cpu_offload", True),
        sequential_offload=mem_raw.get("sequential_offload", False),
        vae_tiling=mem_raw.get("vae_tiling", True),
    )

    # Optional modules
    opt = raw.get("optional_modules", {})

    # Negative prompt
    neg_data = data.get("negative_prompts", {})
    neg_prompt = neg_data.get("interior", neg_data.get("default", ""))

    return PresetConfig(
        name=preset_name,
        description=raw.get("description", ""),
        width=res.get("width", 768),
        height=res.get("height", 512),
        fallback_width=fallback_res.get("width", 512),
        fallback_height=fallback_res.get("height", 512),
        phase1=phase1,
        phase2=phase2,
        memory=memory,
        optional_modules=opt,
        negative_prompt=neg_prompt,
    )


def load_oom_fallback() -> Dict[str, Any]:
    """Load OOM fallback strategy from presets.yaml."""
    data = _load_yaml(PRESETS_YAML)
    return data.get("oom_fallback", {})


# Validation helper 


def validate_loaded_model(expected_name: str, actual_name: str, role: str) -> None:
    """
    Check that the model actually loaded matches the registry.
    Call this after loading each model to enforce the freeze policy.
    """
    if expected_name != actual_name:
        raise ConfigError(
            f"MODEL FREEZE VIOLATION for '{role}': "
            f"expected '{expected_name}', got '{actual_name}'. "
            "Model swapping is forbidden. Fix the loading code."
        )


#Quick smoke test 

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("--- Validating models.yaml ---")
    reg = load_model_registry()
    print("\n--- Validating presets.yaml ---")
    for name in VALID_PRESETS:
        p = load_preset(name)
        print(f"  Preset '{name}': {p.width}x{p.height}, "
              f"phase1 steps={p.phase1.steps}, phase2 steps={p.phase2.steps}")
    print("\n--- OOM fallback ---")
    fb = load_oom_fallback()
    print(f"  Threshold: {fb.get('vram_threshold_gb', '?')} GB")
    print(f"  Steps: {len(fb.get('strategy', []))}")
    print("\nAll configs valid.")
