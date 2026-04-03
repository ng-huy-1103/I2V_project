# VKR — Interior Redesign & Video Tour Pipeline

A local generative AI pipeline for interior room redesign and video tour generation. Transforms room photographs into redesigned interior images (Phase 1) and short video tours (Phase 2), targeting **NVIDIA RTX 3050 8GB VRAM** with Python 3.10+.

Built as a graduation thesis project.

## Features

- **Phase 1 — Image Redesign**: Semantically-aware inpainting using dual ControlNet (depth + segmentation), IP-Adapter style transfer, and SSD-1B guidance
- **Phase 2 — Video Tour**: Camera trajectory planning with DIBR parallax warping, diffusion hole-filling, AnimateDiff smoothing, RealESRGAN upscaling, and RIFE frame interpolation
- **Evaluation Suite**: Six metrics covering geometry, layout, depth, style alignment, temporal flicker, and motion consistency
- **Aggressive VRAM Management**: Sequential model loading/unloading, OOM fallback strategy, and runtime memory optimizations to fit within 8GB

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA 12.6 (tested on RTX 3050 8GB)
- FFmpeg (for video encoding)

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd I2V_project

# Install PyTorch with CUDA 12.6
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126

# Install remaining dependencies
pip install -r requirements.txt
```

## Usage

### Windows Setup

```bash
# Always set on Windows before running:
set PYTHONUTF8=1
```

### Phase 1 — Image Redesign

```bash
# Single image with manual prompt
python -m src.phase1 --preset quality --image demo_dataset/image_0.jpg --prompt "A Bauhaus-inspired living room with a sleek black leather sofa"
```

### Phase 2 — Video Tour

```bash
```

Motion types: `pan`, `dolly`, `orbit`

### Evaluation

```bash
```


## Presets

| Preset | Resolution | Description |
|--------|-----------|-------------|
| `rtx3050_safe` | 512x512 | Conservative, lowest VRAM usage |
| `balanced` | 768x512 | Default, recommended for RTX 3050 |
| `quality` | 768x512 | Higher quality with heavy CPU offload |


## Architecture

### Phase 1 Pipeline

```
Room image
  -> UPerNet segmentation (S0)
  -> Depth-Anything depth map (D0)
  -> Inpaint mask from S0
  -> SD1.5 + dual ControlNet (depth + seg) + IP-Adapter + SSD-1B style guide
  -> Redesigned image
```

### Phase 2 Pipeline

```
Redesigned image
  -> Camera trajectory planning (RANSAC floor fit)
  -> DIBR parallax warping
  -> Diffusion inpaint disoccluded holes
  -> AnimateDiff temporal smoothing (optional)
  -> RealESRGAN upscale (optional)
  -> RIFE frame interpolation (3 to 24 FPS)
  -> FFmpeg MP4 encode
```

## License

This project is part of a graduation thesis (VKR).
