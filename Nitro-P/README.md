# AMD Nitro-P

<div>
  <a href="https://rocm.blogs.amd.com/artificial-intelligence/nitro-p/README.html"><img src="https://img.shields.io/badge/ROCm%20Developer%20Blog-red"></a> &ensp;
  <a href="https://huggingface.co/amd/Nitro-P"><img src="https://img.shields.io/badge/Nitro%20P-HuggingFace-yellow"></a> &ensp;
</div>

---
![combined_image_3x3](assets/merged_grid.png)

## 🔆 Introduction

Nitro-P is a VAE-free text-to-image diffusion model that extends Nitro-E into pixel-space generation. Nitro-P adopts a hierarchical semantic-to-pixel architecture, reusing the efficient E-MMDiT design for semantic modeling and coupling it with a lightweight U-Net for direct pixel reconstruction. Trained entirely on public data with AMD Instinct™ MI300X GPUs, and released with open code and checkpoints—including one-step distilled variants—Nitro-P provides a practical, open baseline for efficient pixel-space image generation.

## 📝 Change Log
- __[2026.11.23]__: 🔥 Release our pixel-space text-to-image model [Nitro-P](https://github.com/AMD-AGI/Nitro-E/tree/main/Nitro-P) inference code, along with Nitro-P-512px and Nitro-P-1024px and distilled models on [Hugging Face](https://huggingface.co/amd/Nitro-P).

## Instruction
### Environment

#### Docker Image

When running on AMD Instinct<sup>TM</sup> GPUs, it is recommended to use the [public PyTorch ROCm images](https://hub.docker.com/r/rocm/pytorch-training/) to get optimized performance out-of-the-box.

```bash
docker pull rocm/pytorch:rocm7.0.2_ubuntu22.04_py3.10_pytorch_release_2.9.1
```

#### Dependencies or clone the repository and install Nitro-P as a Python package using pip install -e .
```bash
pip install diffusers==0.36.0 transformers==4.57.3 accelerate==1.12.0 wandb torchmetrics pycocotools torchmetrics[image] mosaicml-streaming==0.11.0 beautifulsoup4 tabulate timm==0.9.1 pyarrow einops omegaconf==2.3.0 sentencepiece==0.2.0 pandas==2.2.3 alive-progress ftfy peft
```

#### Install Flash attention
```bash
git clone https://github.com/ROCm/flash-attention.git
cd flash-attention
MAX_JOBS=`nproc` python setup.py install
```

### Data Processing

The Nitro-P models were trained on a dataset of ~25M images consisting of both real and synthetic data that are openly available on the internet. The data processing pipeline follows the same procedure as Nitro-E. Please refer to the Nitro-E data processing pipeline. Compared with Nitro-E, we additionally include high-quality images from [MiniT2I](https://peppaking8.github.io/#/post/minit2i).

### Model Training

Launch a training session using this script:

```bash
bash scripts/train.sh
```

Please modify `configs/accelerate.yaml` accordingly for multi-GPU / multi-node distributed training setup, torch compile, etc., and specific yaml files in `configs` for experimental settings.

### Model Inference

#### Full-step Model

```python
import torch
from core.tools.inference_pipe import init_pipe

device = torch.device("cuda:0")
dtype = torch.bfloat16
repo_name = "amd/Nitro-P"
resolution = 1024  # or 1024

# 25-step
pipe = init_pipe(device, dtype, resolution, repo_name, "Nitro-P-1024px.safetensors")
images = pipe(prompt="a photo of a vase", width=resolution, height=resolution, num_inference_steps=25, guidance_scale=4.0).images
```

#### Distilled Model

```python
import torch
from core.tools.inference_pipe import init_pipe

device = torch.device("cuda:0")
dtype = torch.bfloat16
repo_name = "amd/Nitro-P"
resolution = 1024  # or 1024

# 1-step distilled
pipe = init_pipe(device, dtype, resolution, repo_name, "Nitro-P-1024px-dist.safetensors")
images = pipe(prompt="a photo of a vase", width=resolution, height=resolution, num_inference_steps=1, guidance_scale=0).images
```

## 🔗 Related Projects
- [Nitro-E](https://github.com/AMD-AGI/Nitro-E): Efficient Training of latent-space text-to-image diffusion models.
- [Nitro-T](https://github.com/AMD-AGI/Nitro-T): Efficient Training of diffusion models.
- [Nitor-1](https://github.com/AMD-AGI/Nitro-1): One-step distillation of diffusion models.


## License

Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.

This project is licensed under the [MIT License](https://mit-license.org/).
