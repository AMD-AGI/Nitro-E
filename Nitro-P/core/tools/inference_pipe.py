# Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier:  [MIT]

import os
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file

from core.conditioner.qwen3_text_encoder import Qwen3TextEncoder
from core.diffusion.base.guidance import simple_guidance_fn
from core.diffusion.flow_matching.adam_sampling import AdamLMSampler
from core.models.emmdit_nitrop import EMMDiTTransformer
from core.utils import LinearScheduler, fp2uint8


def _build_transformer(resolution):
    return EMMDiTTransformer(
        resolution=resolution,
        caption_max_seq_length=128,
        attention_head_dim=48,
        in_channels=3,
        out_channels=3,
        patch_size=16,
        caption_channels=2048,
        caption_projection_dim=1536,
        qk_norm='rms_norm',
        repa_depth=-1,  # REPA projectors are only used by the training loss
        use_sub_attn=False,
    )


def _load_ckpt(path, model):
    # Distilled checkpoints are saved by accelerate in torch's zip format.
    with open(path, 'rb') as f:
        is_torch_zip = f.read(2) == b'PK'
    if is_torch_zip:
        state_dict = torch.load(path, map_location='cpu', weights_only=False)
    else:
        state_dict = load_file(path)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Missing keys ({len(missing)}): {missing[:8]}")
    if unexpected:
        print(f"Unexpected keys ({len(unexpected)}): {unexpected[:8]}")
    return model


def _denoiser_fn(model):
    def _fn(x, condition, t):
        return model(
            hidden_states=x,
            encoder_hidden_states=condition,
            timestep=t,
            return_dict=False,
        )
    return _fn


class NitroPPipeline:
    def __init__(self, model, conditioner, device, dtype, resolution):
        self.model = model
        self.conditioner = conditioner
        self.device = device
        self.dtype = dtype
        self.resolution = resolution
        self.denoiser = _denoiser_fn(model)

    @torch.no_grad()
    def __call__(
        self,
        prompt,
        width=None,
        height=None,
        num_inference_steps=25,
        guidance_scale=4.0,
        negative_prompt="",
        num_images=1,
    ):
        width = width or self.resolution
        height = height or self.resolution
        width = width // 32 * 32
        height = height // 32 * 32

        if guidance_scale is None or guidance_scale <= 1:
            guidance = 1.0
            timeshift = 1.0
        else:
            guidance = float(guidance_scale)
            timeshift = 3.0

        sampler = AdamLMSampler(
            order=2,
            scheduler=LinearScheduler(),
            guidance_fn=simple_guidance_fn,
            num_steps=num_inference_steps,
            guidance=guidance,
            timeshift=timeshift,
        )

        x_t = torch.randn((num_images, 3, height, width), device=self.device, dtype=torch.float32)
        prompts = [prompt] * num_images
        condition, uncondition = self.conditioner(prompts, {"negative_prompt": negative_prompt})

        samples = sampler(self.denoiser, x_t, condition, uncondition)
        images_uint8 = fp2uint8(samples)
        images = [
            Image.fromarray(images_uint8[i].permute(1, 2, 0).cpu().numpy())
            for i in range(images_uint8.shape[0])
        ]
        return SimpleNamespace(images=images)


def init_pipe(device, dtype, resolution, repo_name, ckpt_name, text_encoder_path=None):
    if text_encoder_path is None:
        default_cfg = OmegaConf.load("configs/default_config.yaml")
        text_encoder_path = default_cfg.llama_path

    model = _build_transformer(resolution)
    ckpt_path = ckpt_name if os.path.isfile(ckpt_name) else hf_hub_download(repo_name, ckpt_name)
    model = _load_ckpt(ckpt_path, model)
    model.eval()
    model = model.to(device=device, dtype=dtype)

    conditioner = Qwen3TextEncoder(weight_path=text_encoder_path, embed_dim=2048).to(device)
    conditioner.eval()

    return NitroPPipeline(model, conditioner, device, dtype, resolution)
