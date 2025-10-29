# ECoT Model Inference Setup Guide

This guide provides step-by-step instructions for setting up the environment to run inference with the ECoT (Embodied Chain-of-Thought) model with 4-bit quantization support.

## Table of Contents
- [Overview](#overview)
- [Requirements](#requirements)
- [Quick Setup](#quick-setup)
- [Detailed Setup](#detailed-setup)
- [Troubleshooting](#troubleshooting)
- [Running Inference](#running-inference)

## Overview

The ECoT model requires ~14-16GB of GPU memory in full precision (bfloat16). However, using 4-bit quantization reduces memory usage to ~5-7GB, making it possible to run on consumer GPUs with 8GB of VRAM.

**Note:** The key challenge is ensuring compatible versions between PyTorch, transformers, bitsandbytes, and accelerate. This setup uses tested compatible versions.

## Requirements

### Hardware
- **GPU:** NVIDIA GPU with 8GB+ VRAM (tested with 8GB)
- **System RAM:** 16GB+ recommended

### Software
- **Python:** 3.10
- **CUDA:** 12.1 (comes with PyTorch 2.2.0+cu121)

## Quick Setup

### Option 1: Using Conda Environment File (Recommended)

```bash
# Create environment from YAML file
conda env create -f environment.yml

# Activate environment
conda activate ecot

# Install additional dependencies
pip install opencv-python imageio requests
```

### Option 2: Manual Setup

```bash
# Create conda environment
conda create -n ecot python=3.10 -y
conda activate ecot

# Install PyTorch 2.2.0 with CUDA 12.1
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121

# Install ECoT repository
git clone https://github.com/MichalZawalski/embodied-CoT.git
cd embodied-CoT
pip install -e .

# Install quantization-compatible dependencies
pip install transformers==4.36.2 bitsandbytes==0.45.0 accelerate==0.30.0 tokenizers==0.15.2

# Install additional dependencies
pip install opencv-python imageio requests timm==0.9.10
```

## Detailed Setup

### Critical Dependencies for Quantization

The following versions are **critical** for 4-bit quantization to work properly:

```bash
transformers==4.36.2      # Downgraded from 4.40.1 for bitsandbytes compatibility
bitsandbytes==0.45.0      # Specific version compatible with PyTorch 2.2.0
accelerate==0.30.0        # Downgraded from 1.11.0 to avoid .to() errors
tokenizers==0.15.2        # Matching version for transformers 4.36.2
```

### Why These Versions?

| Package | Why Specific Version | Issue with Other Versions |
|---------|---------------------|---------------------------|
| `transformers==4.36.2` | Compatible with bitsandbytes 0.45.0 | 4.40.1+ has incompatibility with older bitsandbytes |
| `bitsandbytes==0.45.0` | Works with PyTorch 2.2.0 | Newer versions (0.48+) fail with `torch.compiler` attribute errors |
| `accelerate==0.30.0` | Doesn't try to call `.to()` on quantized models | 1.11.0+ causes "`.to()` is not supported for 4-bit models" error |
| `tokenizers==0.15.2` | Required by transformers 4.36.2 | Version mismatch causes import errors |

## Troubleshooting

### Error: `module 'torch.compiler' has no attribute 'is_compiling'`

**Solution:** Downgrade bitsandbytes to 0.45.0
```bash
pip uninstall bitsandbytes -y
pip install bitsandbytes==0.45.0
```

### Error: `.to()` is not supported for 4-bit models

**Solution:** Downgrade accelerate to 0.30.0
```bash
pip uninstall accelerate -y
pip install accelerate==0.30.0
```

### Error: CUDA out of memory

**Solutions:**
1. Ensure you're using quantization (should use ~5-7GB VRAM)
2. Close other GPU processes: `nvidia-smi` to check
3. Try restarting Python to free GPU memory

### Warning: Dependency conflicts

If you see warnings about version conflicts (e.g., tokenizers), they can usually be ignored as the installed versions are specifically chosen for compatibility. However, if you encounter actual errors, uninstall and reinstall:

```bash
pip uninstall transformers bitsandbytes accelerate tokenizers -y
pip install transformers==4.36.2 bitsandbytes==0.45.0 accelerate==0.30.0 tokenizers==0.15.2
```

## Running Inference

### Basic Usage

```bash
conda activate ecot
python batch_inference.py
```

### Customizing Inputs

Edit `batch_inference.py` lines 142-151 to modify test examples:

```python
test_examples = [
    {
        "instruction": "place the watermelon on the towel",
        "image": "https://raw.githubusercontent.com/MichalZawalski/embodied-CoT/main/test_obs.png"
    },
    {
        "instruction": "your custom instruction here",
        "image": "/path/to/your/image.png"  # or URL
    },
]
```

### Outputs

The script generates:
- `inference_results.jsonl` - JSON results with actions and timings
- `inference_outputs/*_reasoning.png` - Visualization images showing image + reasoning

## Environment Verification

To verify your setup is correct:

```bash
conda activate ecot
python -c "from transformers import BitsAndBytesConfig, AutoModelForVision2Seq, AutoProcessor; print('✓ All imports successful')"
```

If this runs without errors, your environment is set up correctly!

## Additional Resources

- [Original ECoT README](README.md)
- [ECoT Paper](https://arxiv.org/pdf/2407.08693)
- [Hugging Face Model](https://huggingface.co/Embodied-CoT/ecot-openvla-7b-bridge)
- [Colab Notebook](https://colab.research.google.com/drive/1CzRKin3T9dl-4HYBVtuULrIskpVNHoAH)

## Version Summary

| Component | Version | Purpose |
|-----------|---------|---------|
| Python | 3.10 | Base environment |
| PyTorch | 2.2.0+cu121 | Deep learning framework |
| transformers | 4.36.2 | Hugging Face transformers |
| bitsandbytes | 0.45.0 | 4-bit quantization |
| accelerate | 0.30.0 | Model acceleration |
| CUDA | 12.1 | GPU support |

---

**Last Updated:** October 2024
**Tested on:** Ubuntu 22.04, NVIDIA RTX 3060 (8GB VRAM)

