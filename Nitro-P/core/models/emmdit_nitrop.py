# Modifications Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from diffusers import ModelMixin
from diffusers.configuration_utils import register_to_config,ConfigMixin
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.utils import is_torch_version, logging
from diffusers.models.embeddings import get_2d_sincos_pos_embed
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.normalization import AdaLayerNormSingle
from diffusers.models.normalization import RMSNorm

from diffusers.models.attention_processor import Attention, AttentionProcessor,  JointAttnProcessor2_0
from diffusers.models.attention import FeedForward, _chunked_feed_forward

from einops import rearrange
from torch.nn.functional import scaled_dot_product_attention as attention
logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

RMS_NORM_EPS = 1e-6

def rms_norm(dim: int) -> RMSNorm:
    return RMSNorm(dim, eps=RMS_NORM_EPS)

#Reference https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/embeddings.py#L524
def cropped_pos_embed(pos_embed, height, width, patch_size=1, pos_embed_max_size=96):
    """Crops positional embeddings for SD3 compatibility."""
    if pos_embed_max_size is None:
        raise ValueError("`pos_embed_max_size` must be set for cropping.")

    height = height // patch_size
    width = width // patch_size
    if height > pos_embed_max_size:
        raise ValueError(
            f"Height ({height}) cannot be greater than `pos_embed_max_size`: {pos_embed_max_size}."
        )
    if width > pos_embed_max_size:
        raise ValueError(
            f"Width ({width}) cannot be greater than `pos_embed_max_size`: {pos_embed_max_size}."
        )

    top = (pos_embed_max_size - height) // 2
    left = (pos_embed_max_size - width) // 2
    spatial_pos_embed = pos_embed.reshape(1, pos_embed_max_size, pos_embed_max_size, -1)
    spatial_pos_embed = spatial_pos_embed[:, top : top + height, left : left + width, :]
    return spatial_pos_embed


class SwiGLUFFN(nn.Module):
    """PixelDiT FeedForward / DeCo TextRefineBlock.mlp"""
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
    
    
#Reference https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention.py#L570
class JointTransformerBlockSingleNorm(nn.Module):
    r"""
    A Transformer block following the MMDiT architecture, introduced in Stable Diffusion 3.

    Reference: https://huggingface.co/papers/2403.03206

    Parameters:
        dim (`int`): The number of channels in the input and output.
        num_attention_heads (`int`): The number of heads to use for multi-head attention.
        attention_head_dim (`int`): The number of channels in each head.
        context_pre_only (`bool`): Boolean to determine if we should add some blocks associated with the
            processing of `context` conditions.
    """
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        context_pre_only: bool = False,
        qk_norm: Optional[str] = None,
        subsample_ratio = 1,
        subsample_seq_len = 1,
    ):
        super().__init__()

        self.context_pre_only = context_pre_only
        context_norm_type = "ada_norm_continous" if context_pre_only else "ada_norm_single"

        self.norm1 = nn.LayerNorm(dim)
        
        assert subsample_ratio >= 1 and subsample_seq_len >= 1
        self.subsample_ratio = subsample_ratio
        self.subsample_seq_len = subsample_seq_len

        self.norm1_context = nn.LayerNorm(dim)

        if hasattr(F, "scaled_dot_product_attention"):
            processor = JointAttnProcessor2_0()
        else:
            raise ValueError(
                "The current PyTorch version does not support the `scaled_dot_product_attention` function."
            )

        self.attn = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            added_kv_proj_dim=dim,
            dim_head=attention_head_dim,
            heads=num_attention_heads,
            out_dim=dim,
            context_pre_only=context_pre_only,
            bias=True,
            processor=processor,
            qk_norm=qk_norm,
            eps=1e-6,
        )

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ff = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate", mult=3)

        if not context_pre_only:
            self.norm2_context = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
            self.ff_context = FeedForward(dim=dim, dim_out=dim, activation_fn="gelu-approximate", mult=3)
        else:
            self.norm2_context = None
            self.ff_context = None

        #AdaLN-affine 
        self.scale_shift_bias = nn.Parameter(torch.randn(6, dim) / dim**0.5)
        self.scale_shift_scale = nn.Parameter(torch.randn(6, dim) / dim**0.5)
        

        if not context_pre_only:
            self.scale_shift_bias_c = nn.Parameter(torch.randn(6, dim) / dim**0.5)
            self.scale_shift_scale_c = nn.Parameter(torch.randn(6, dim) / dim**0.5)

        # let chunk size default to None
        self._chunk_size = None
        self._chunk_dim = 0

    # Copied from diffusers.models.attention.BasicTransformerBlock.set_chunk_feed_forward
    def set_chunk_feed_forward(self, chunk_size: Optional[int], dim: int = 0):
        # Sets chunk feed-forward
        self._chunk_size = chunk_size
        self._chunk_dim = dim

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor,
        temb: torch.FloatTensor,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        embedded_timestep: torch.FloatTensor = None,
    ):
        joint_attention_kwargs = joint_attention_kwargs or {}
        
        batch_size = hidden_states.shape[0]

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_bias[None] + temb.reshape(batch_size, 6, -1) * ( 1 + self.scale_shift_scale[None])
        ).chunk(6, dim=1)
        norm_hidden_states = self.norm1(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_msa) + shift_msa

        if self.context_pre_only:
            norm_encoder_hidden_states = self.norm1_context(encoder_hidden_states)
        else:
            batch_size = hidden_states.shape[0]
            c_shift_msa, c_scale_msa, c_gate_msa, c_shift_mlp, c_scale_mlp, c_gate_mlp = (
                self.scale_shift_bias_c[None] + temb.reshape(batch_size, 6, -1) * (1 + self.scale_shift_scale_c)
            ).chunk(6, dim=1)
            norm_encoder_hidden_states = self.norm1_context(encoder_hidden_states)
            norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_msa) + c_shift_msa

        #Alternating Subregion Attention (ASA)
        #print(self.subsample_ratio)
        
        if self.subsample_ratio > 1:
            #print(norm_hidden_states.shape)
            norm_hidden_states = rearrange(norm_hidden_states, 
                'b (l s n) c -> (b s) (l n) c', 
                n=self.subsample_seq_len, s=self.subsample_ratio)
            #print('=====',self.subsample_seq_len,self.subsample_ratio)
            norm_encoder_hidden_states = rearrange(norm_encoder_hidden_states, 
                'b (l s n) c -> (b s) (l n) c', 
                n=self.subsample_seq_len, s=self.subsample_ratio)
       
        attn_output, context_attn_output = self.attn(
            hidden_states=norm_hidden_states,
            encoder_hidden_states=norm_encoder_hidden_states,
            **joint_attention_kwargs,
        )

        #Alternating Subregion Attention (ASA)
        if self.subsample_ratio > 1:
            
            attn_output = rearrange(attn_output, 
                '(b s) (l n) c -> b (l s n) c', 
                n=self.subsample_seq_len, s=self.subsample_ratio)
            context_attn_output = rearrange(context_attn_output, 
                '(b s) (l n) c -> b (l s n) c', 
                n=self.subsample_seq_len, s=self.subsample_ratio)


        # Process attention outputs for the `hidden_states`.
        attn_output = gate_msa * attn_output
        hidden_states = hidden_states + attn_output


        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (1 + scale_mlp) + shift_mlp
        if self._chunk_size is not None:
            # "feed_forward_chunk_size" can be used to save memory
            ff_output = _chunked_feed_forward(self.ff, norm_hidden_states, self._chunk_dim, self._chunk_size)
        else:
            ff_output = self.ff(norm_hidden_states)
        ff_output = gate_mlp * ff_output

        hidden_states = hidden_states + ff_output

        # Process attention outputs for the `encoder_hidden_states`.
        if self.context_pre_only:
            encoder_hidden_states = None
        else:
            context_attn_output = c_gate_msa * context_attn_output
            encoder_hidden_states = encoder_hidden_states + context_attn_output

            norm_encoder_hidden_states = self.norm2_context(encoder_hidden_states)
            norm_encoder_hidden_states = norm_encoder_hidden_states * (1 + c_scale_mlp) + c_shift_mlp
            if self._chunk_size is not None:
                # "feed_forward_chunk_size" can be used to save memory
                context_ff_output = _chunked_feed_forward(
                    self.ff_context, norm_encoder_hidden_states, self._chunk_dim, self._chunk_size
                )
            else:
                context_ff_output = self.ff_context(norm_encoder_hidden_states)
            encoder_hidden_states = encoder_hidden_states + c_gate_mlp * context_ff_output

        return encoder_hidden_states, hidden_states


class TokenCompressor(nn.Module):
    def __init__(self, n_feat, ratio2x=2, ratio4x=4):
        super(TokenCompressor, self).__init__()
        self.body2x = nn.Sequential(
                                  nn.PixelUnshuffle(ratio2x),
                                  nn.Conv2d(n_feat*(ratio2x*ratio2x), n_feat, kernel_size=1, stride=1, padding=0, bias=True),
                                  torch.nn.GELU('tanh'),
                                  nn.Conv2d(n_feat, n_feat, kernel_size=1, stride=1, padding=0, bias=True))
        
        self.body4x = nn.Sequential(
                                  nn.PixelUnshuffle(ratio4x),
                                  nn.Conv2d(n_feat*(ratio4x*ratio4x), n_feat, kernel_size=1, stride=1, padding=0, bias=True),
                                  torch.nn.GELU('tanh'),
                                  nn.Conv2d(n_feat, n_feat, kernel_size=1, stride=1, padding=0, bias=True))
        
    def forward(self, x, cur_height, cur_width):
        
        hidden_states_2x = self.body2x(rearrange(x, "n (h w) c -> n c h w", h=cur_height, w=cur_width))
        hidden_states_2x = rearrange(hidden_states_2x, "n c h w  -> n (h w) c", h=int(cur_height / 2), w=int(cur_width / 2))

        hidden_states_4x = self.body4x(rearrange(x, "n (h w) c -> n c h w", h=cur_height, w=cur_width))
        hidden_states_4x = rearrange(hidden_states_4x, "n c h w  -> n (h w) c", h=int(cur_height / 4), w=int(cur_width / 4))

        x = torch.cat([hidden_states_2x, hidden_states_4x], dim=1)
        
        return x
                
    
class TokenReconstructor(nn.Module):
    def __init__(self, n_feat, ratio2x=2, ratio4x=4):
        super(TokenReconstructor, self).__init__()
        self.body2x = nn.Sequential(nn.PixelShuffle(ratio2x),
                                  nn.Conv2d(n_feat//(ratio2x*ratio2x), n_feat, kernel_size=1, stride=1, padding=0, bias=True),
                                  torch.nn.GELU('tanh'),
                                  nn.Conv2d(n_feat, n_feat, kernel_size=1, stride=1, padding=0, bias=True))
        self.body4x = nn.Sequential(nn.PixelShuffle(ratio4x),
                                  nn.Conv2d(n_feat//(ratio4x*ratio4x), n_feat, kernel_size=1, stride=1, padding=0, bias=True),
                                  torch.nn.GELU('tanh'),
                                  nn.Conv2d(n_feat, n_feat, kernel_size=1, stride=1, padding=0, bias=True))
        self.mergers = nn.Sequential(
                                  nn.Linear(n_feat*3, n_feat),
                                  torch.nn.GELU('tanh'),
                                  nn.Linear(n_feat, n_feat))
        
    def forward(self, x_2x, x_4x, cur_hidden_states, cur_height, cur_width):
        
        x_2x = self.body2x(rearrange(x_2x, "n (h w) c -> n c h w", h=int(cur_height / 2), w=int(cur_width / 2)))
        x_2x = rearrange(x_2x, "n c h w  -> n (h w) c", h=cur_height, w=cur_width)

        x_4x = self.body4x(rearrange(x_4x, "n (h w) c -> n c h w", h=int(cur_height / 4), w=int(cur_width / 4)))
        x_4x = rearrange(x_4x, "n c h w  -> n (h w) c", h=cur_height, w=cur_width)

        hidden_states = torch.cat([x_2x, x_4x, cur_hidden_states], dim=2)
        hidden_states = self.mergers(hidden_states)
        
        return hidden_states


class Embed(nn.Module):
    def __init__(
            self,
            in_chans: int = 3,
            embed_dim: int = 768,
            norm_layer = None,
            bias: bool = True,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.proj = nn.Linear(in_chans, embed_dim, bias=bias)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        
    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x
    

def modulate(x, shift, scale):
    return x * (1 + scale) + shift
    

class TextRefineBlock(nn.Module):
    def __init__(self, hidden_size, groups,  mlp_ratio=4, ):
        super().__init__()
        self.norm1 = rms_norm(hidden_size)
        self.attn = SelfAttention(hidden_size, num_heads=groups, qkv_bias=False)
        self.norm2 = rms_norm(hidden_size)
    
        mlp_hidden_dim = int(hidden_size * mlp_ratio)  
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim)

        self.adaLN_modulation = nn.Sequential(
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x
    
    
class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[..., None].float() * freqs[None, ...]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(t.dtype)

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb 
    
    
class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.,
        proj_drop: float = 0.,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
      
        # self-attention: one qkv projection
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

        self.q_norm = rms_norm(self.head_dim)
        self.k_norm = rms_norm(self.head_dim)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, pos=None) -> torch.Tensor:
        """
        x:   [B, N, C]
        pos: rotary embedding (freqs_cis)
        """
        B, N, C = x.shape

        # qkv: [3, B, H, N, Hc]
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        # norm
        q = self.q_norm(q.contiguous())
        k = self.k_norm(k.contiguous())

        out = attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)   # [B, H, N, Hc]

        # merge heads
        out = out.transpose(1, 2).reshape(B, N, C)

        out = self.proj(out)
        out = self.proj_drop(out)
        return out
    
    
def create_custom_forward(module):
    """Wrap callables for torch.utils.checkpoint (MicroDiffusion stages are plain functions)."""

    def _forward(*inputs):
        return module(*inputs)

    return _forward


class SPADE(nn.Module):
    def __init__(self, norm_nc: int, label_nc: int, kernel_size: int = 1):
        super().__init__()
        self.norm = nn.LayerNorm(norm_nc, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Conv2d(label_nc, 2 * norm_nc, kernel_size, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        
    def _norm_nchw(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, HW, C]
        x = self.norm(x)
        return x.transpose(1, 2).view(b, c, h, w)
    
    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != c.shape[-2:]:
                c = F.interpolate(c, size=x.shape[-2:], mode='nearest')
                
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        h = modulate(self._norm_nchw(x), shift, scale)
        return h 


def gradient_checkpoint_forward(
    model,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    *args,
    **kwargs,
):
    if use_gradient_checkpointing_offload:
        with torch.autograd.graph.save_on_cpu():
            model_output = torch.utils.checkpoint.checkpoint(
                create_custom_forward(model),
                *args,
                **kwargs,
                use_reentrant=False,
            )
    elif use_gradient_checkpointing:
        model_output = torch.utils.checkpoint.checkpoint(
            create_custom_forward(model),
            *args,
            **kwargs,
            use_reentrant=False,
        )
    else:
        model_output = model(*args, **kwargs)
    return model_output


# reference https://github.com/NJU-PCALab/DiP/blob/main/src/models/transformer/dip.py#L212
class MicroDiffusionModel(nn.Module):
    def __init__(self, in_channels, si_t_hidden_size):
        super().__init__()
        
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool1 = nn.MaxPool2d(2, stride=2) 

        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool2 = nn.MaxPool2d(2, stride=2)  

        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool3 = nn.MaxPool2d(2, stride=2) 
        
        self.enc4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pool4 = nn.MaxPool2d(2, stride=2) 

       
        self.spade_bottleneck = SPADE(norm_nc=512, label_nc=si_t_hidden_size)

        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(512, 512, kernel_size=3, padding=1)
        )
        self.dec4 = nn.Sequential(
            nn.Conv2d(512 + 512, 256, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(256, 256, kernel_size=3, padding=1)
        )
        self.dec3 = nn.Sequential(
            nn.Conv2d(256 + 256, 128, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 128, kernel_size=3, padding=1)
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(128 + 128, 64, kernel_size=3, padding=1),
            nn.SiLU(),
        )

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(64, 64, kernel_size=3, padding=1)
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1),
            nn.SiLU()
        )

        self.out_conv = nn.Conv2d(64, in_channels, kernel_size=1)


    def forward(self, x, c, use_gradient_checkpointing=False, use_gradient_checkpointing_offload=False):

        # ---------- stage 1 (encoder): H -> H/2 ----------
        def _enc_stage_1(x_in):
        
            enc1_out = self.enc1(x_in)              # [B, 64, H,   W]
            p1_out   = self.pool1(enc1_out)         # [B, 64, H/2, W/2]
            return enc1_out, p1_out

        # ---------- stage 2 (encoder): H/2 -> H/4 ----------
        def _enc_stage_2(p_in):
  
            enc2_out = self.enc2(p_in)              # [B, 128, H/2, W/2]
            p2_out   = self.pool2(enc2_out)         # [B, 128, H/4, W/4]
            return enc2_out, p2_out

        # ---------- stage 3 (encoder): H/4 -> H/8 ----------
        def _enc_stage_3(p_in):
            enc3_out = self.enc3(p_in)              # [B, 256, H/4, W/4]
            p3_out   = self.pool3(enc3_out)         # [B, 256, H/8, W/8]
            return enc3_out, p3_out

        # ---------- stage 4 (encoder + bottleneck): H/8 -> H/16 -> bottleneck ----------
        def _enc_stage_4_and_bottleneck(p_in, c_in):
        
            enc4_out = self.enc4(p_in)              # [B, 512, H/8,  W/8]
            p4_out   = self.pool4(enc4_out)         # [B, 512, H/16, W/16]

            bottleneck_out = self.spade_bottleneck(p4_out, c_in)  # [B, 512, H/16, W/16]
            return enc4_out, bottleneck_out

        # ---------- stage 5 (decoder): up4 + dec4 ----------
        def _dec_stage_4(bottleneck_in, enc4_in):
   
            dec4_out = self.up4(bottleneck_in)              # [B, 512, H/8, W/8]
            dec4_out = torch.cat([dec4_out, enc4_in], dim=1)
            dec4_out = self.dec4(dec4_out)                  # [B, 256, H/8, W/8]
            return dec4_out

        # ---------- stage 6 (decoder): up3 + dec3 ----------
        def _dec_stage_3(dec_in, enc3_in):

            dec3_out = self.up3(dec_in)                     # [B, 256, H/4, W/4]
            dec3_out = torch.cat([dec3_out, enc3_in], dim=1)
            dec3_out = self.dec3(dec3_out)                  # [B, 128, H/4, W/4]
            return dec3_out

        # ---------- stage 7 (decoder): up2 + dec2 ----------
        def _dec_stage_2(dec_in, enc2_in):
           
            dec2_out = self.up2(dec_in)                     # [B, 128, H/2, W/2]
            dec2_out = torch.cat([dec2_out, enc2_in], dim=1)
            dec2_out = self.dec2(dec2_out)                  # [B, 64,  H/2, W/2]
            return dec2_out

        # ---------- stage 8 (decoder): up1 + dec1 + out_conv ----------
        def _dec_stage_1_and_out(dec_in, enc1_in):
        
            dec1_out = self.up1(dec_in)                     # [B, 64, H, W]
            dec1_out = torch.cat([dec1_out, enc1_in], dim=1)
            dec1_out = self.dec1(dec1_out)                  # [B, 64, H, W]
            x_out = self.out_conv(dec1_out)                 # [B, C,  H, W]
            return x_out

        _gc = lambda fn, *a: gradient_checkpoint_forward(
            fn, use_gradient_checkpointing, use_gradient_checkpointing_offload, *a,
        )

        # Encoder
        enc1_out, p1_out          = _gc(_enc_stage_1, x)
        enc2_out, p2_out          = _gc(_enc_stage_2, p1_out)
        enc3_out, p3_out          = _gc(_enc_stage_3, p2_out)
        enc4_out, bottleneck_out  = _gc(_enc_stage_4_and_bottleneck, p3_out, c)

        # Decoder
        dec4_out = _gc(_dec_stage_4, bottleneck_out, enc4_out)
        dec3_out = _gc(_dec_stage_3, dec4_out,       enc3_out)
        dec2_out = _gc(_dec_stage_2, dec3_out,       enc2_out)
        x_out    = _gc(_dec_stage_1_and_out, dec2_out, enc1_out)

        return x_out
            
                                      
#copy from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_sd3.py    
class EMMDiTTransformer(ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin):       
    @register_to_config
    def __init__(
        self,
        resolution: int = 256,
        patch_size: int = 1,
        in_channels: int = 32,
        num_layers: int = 24,
        attention_head_dim: int = 32,
        num_attention_heads: int = 24,
        caption_channels: int = 2048,
        caption_max_seq_length: int = 128,  
        caption_projection_dim: int = 768,
        out_channels: int = 32,
        interpolation_scale: int = None,
        pos_embed_max_size: int = 96,
        use_sub_attn: bool=True, 
        qk_norm: str = 'rms_norm',
        repa_depth = -1,
        projector_dim=2048,
        overlap: int = 4,
        z_dims=[768],
    ):
        super().__init__()
        self.block_groups = nn.ModuleList()
        self.tokencompressor = nn.ModuleList()
        self.tokenreconstructor = nn.ModuleList()

        self.use_sub_attn = use_sub_attn # set if use ASA 

        self.block_split_stage = [6, 10, 4]
        
        default_out_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else default_out_channels
        self.inner_dim = self.config.num_attention_heads * self.config.attention_head_dim
        self.repa_depth = repa_depth
        if repa_depth != -1:
            from core.models.projector import build_projector
            self.projectors = nn.ModuleList([build_projector(self.inner_dim, projector_dim, z_dim) for z_dim in z_dims])
            
            assert repa_depth >= 0 and repa_depth < num_layers
        

        pos_embed_lv0 = get_2d_sincos_pos_embed(
                self.inner_dim, pos_embed_max_size, base_size=resolution//self.config.patch_size, 
                interpolation_scale=1, output_type='pt'
            ) 
        
        pos_embed_lv0 = cropped_pos_embed(pos_embed_lv0, resolution//self.config.patch_size, resolution//self.config.patch_size, patch_size=1, pos_embed_max_size=96)

        pos_embed_lv0 = pos_embed_lv0.reshape(1, -1, pos_embed_lv0.shape[-1])      

        self.register_buffer("pos_embed_lv0", pos_embed_lv0.float(), persistent=False)

        self.adaln_single = AdaLayerNormSingle(
            self.inner_dim, use_additional_conditions=False
        )

        if self.use_sub_attn == True:
            subample_ratio_list = [1, 4, 4]
            seq_len_list = [1, 1, 4]
        else:
            subample_ratio_list = [1, 1, 1]
            seq_len_list = [1, 1, 1]
        cur_ind = 0

        
        for grp_ids, cur_bks in enumerate(self.block_split_stage):
            cur_group = []
            for i in range(cur_bks):
                cur_group.append(JointTransformerBlockSingleNorm(
                    dim=self.inner_dim,
                    num_attention_heads=self.config.num_attention_heads,
                    attention_head_dim=self.config.attention_head_dim,
                    context_pre_only=(grp_ids==len(self.block_split_stage)-1) \
                                        and (i == cur_bks - 1),
                    qk_norm=qk_norm,
                    
                    subsample_ratio=subample_ratio_list[cur_ind%len(subample_ratio_list)],
                    subsample_seq_len=seq_len_list[cur_ind%len(seq_len_list)],
                ))
                cur_ind += 1

            cur_group = nn.ModuleList(cur_group)

            self.block_groups.append(cur_group)

        ds_num = int(len(self.block_split_stage) // 2)
       

        for _ in range(ds_num):
            self.tokencompressor.append(nn.ModuleList([TokenCompressor(self.inner_dim, 2, 4)]))
       
        for _ in range(ds_num):
            self.tokenreconstructor.append(nn.ModuleList([TokenReconstructor(self.inner_dim, 2, 4)])) 


        self.gradient_checkpointing = False
        
      
        self.y_pos_embedding = torch.nn.Parameter(
            torch.randn(1, self.config.caption_max_seq_length, self.inner_dim),
            requires_grad=True
        )

        self.y_embedder = Embed(
            self.config.caption_channels,
            self.inner_dim,
            bias=True,
            norm_layer=rms_norm,
        )

        self.t_embedder = TimestepEmbedder(self.inner_dim)

        self.text_refine_blocks = nn.ModuleList([
            TextRefineBlock(self.inner_dim, 24) for _ in range(4)
        ])


        ####overlap=0
        self.overlap=0
        self.kernel_size = self.config.patch_size + 2 * self.overlap  # 24
        self.s_embedder = Embed(in_channels * self.kernel_size ** 2, self.inner_dim, bias=True)
        ####overlap=0
        
        
        w = self.s_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.s_embedder.proj.bias, 0)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
            

        self.local_decoder = MicroDiffusionModel(
            in_channels=self.config.in_channels,
            si_t_hidden_size=self.inner_dim
        )


    def _set_gradient_checkpointing(self, module, value=False):
        if hasattr(module, "gradient_checkpointing"):
            module.gradient_checkpointing = value
                                             
                
    def forward(
        self,
        hidden_states: torch.FloatTensor,
        encoder_hidden_states: torch.FloatTensor = None, 
        timestep: torch.LongTensor = None,
        joint_attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
        skip_layers: Optional[List[int]] = None,
        **kwargs,
    ) -> Union[torch.FloatTensor, Transformer2DModelOutput]:

        #print(hidden_states.shape,self.config.patch_size)
        temb, embedded_timestep = self.adaln_single(
            timestep, None, batch_size=hidden_states.shape[0], hidden_dtype=hidden_states.dtype #[-4.6909,4.7969]
        )

        B, C, H, W = hidden_states.shape

        x_unfolded = torch.nn.functional.unfold(hidden_states, kernel_size=self.kernel_size, stride=self.config.patch_size,padding=self.overlap).transpose(1, 2) #256px [B,256,768]
        
        ypos = self.y_pos_embedding
        encoder_hidden_states = self.y_embedder(encoder_hidden_states).view(B, -1, self.inner_dim) + ypos.to(encoder_hidden_states.dtype)
        t1 = self.t_embedder(timestep.view(-1))
        t2 = t1.view(B, -1, self.inner_dim)
        condition = nn.functional.silu(t2)
        
        for i, block in enumerate(self.text_refine_blocks):
            encoder_hidden_states = block(encoder_hidden_states, condition)
            
        s = self.s_embedder(x_unfolded)+self.pos_embed_lv0 #self.pos_embed_lv0[1,256,1152]            
               
        
        cur_height = self.config.resolution // self.config.patch_size 
        cur_width = self.config.resolution // self.config.patch_size

        zs = None

        
        ds_num = int(len(self.block_split_stage) // 2)
        encoder_feats = []
        for grp_ids, blocks in enumerate(self.block_groups):
            # for encoders
            for index_block, block in enumerate(blocks):
                # Skip specified layers
                is_skip = True if skip_layers is not None and index_block in skip_layers else False

                if torch.is_grad_enabled() and self.gradient_checkpointing and not is_skip:

                    def create_custom_forward(module, return_dict=None):
                        def custom_forward(*inputs):
                            if return_dict is not None:
                                return module(*inputs, return_dict=return_dict)
                            else:
                                return module(*inputs)

                        return custom_forward

                    ckpt_kwargs: Dict[str, Any] = {"use_reentrant": False} if is_torch_version(">=", "1.11.0") else {}
                    encoder_hidden_states, s = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        s,
                        encoder_hidden_states,
                        temb,
                        joint_attention_kwargs,
                        **ckpt_kwargs,
                    )
                elif not is_skip:
                    encoder_hidden_states, s = block(
                        hidden_states=s,
                        encoder_hidden_states=encoder_hidden_states,
                        temb=temb,
                        joint_attention_kwargs=joint_attention_kwargs,
                    )
                
                
            if self.repa_depth != -1 and grp_ids == 0:
                zs = [projector(s) for projector in self.projectors]

            if grp_ids < ds_num:
                encoder_feats.append(s)
                s = self.tokencompressor[grp_ids][0](s, cur_height, cur_width)                
                
            elif grp_ids < len(self.block_split_stage)-1:
                x_2x, x_4x = torch.split(s, [int((cur_height / 2)**2), int((cur_height / 4)**2)], dim=1)
                
                s = self.tokenreconstructor[grp_ids-ds_num][0](x_2x, x_4x, encoder_feats[len(encoder_feats)-1-(grp_ids-ds_num)], cur_height, cur_width)
                      
                s = s + self.pos_embed_lv0 #Position Reinforcement 
       

        s = nn.functional.silu(t2+s)
        batch_size, length, _ = s.shape
        feat_map = s.view(B, cur_height, cur_width, self.inner_dim).permute(0, 3, 1, 2).contiguous() #patch-level semantic feature
        
        # pixel-level unet decoder
        output = self.local_decoder(
            hidden_states,          # (B, C, H, W) noisy image
            feat_map,               # (B, inner_dim, H/16, W/16)
            use_gradient_checkpointing=self.gradient_checkpointing,
            use_gradient_checkpointing_offload=False,
        )
        
        
        if not self.training:

            if not return_dict:
                return (output,)

            return Transformer2DModelOutput(sample=output)
        
        else:
            return output, zs
            
    def enable_gradient_checkpointing(self, nblocks_to_apply_grad_checkpointing):
        self.gradient_checkpointing = True
        
    @property
    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.attn_processors
    def attn_processors(self) -> Dict[str, AttentionProcessor]:
        r"""
        Returns:
            `dict` of attention processors: A dictionary containing all attention processors used in the model with
            indexed by its weight name.
        """
        # set recursively
        processors = {}

        def fn_recursive_add_processors(name: str, module: torch.nn.Module, processors: Dict[str, AttentionProcessor]):
            if hasattr(module, "get_processor"):
                processors[f"{name}.processor"] = module.get_processor()

            for sub_name, child in module.named_children():
                fn_recursive_add_processors(f"{name}.{sub_name}", child, processors)

            return processors

        for name, module in self.named_children():
            fn_recursive_add_processors(name, module, processors)

        return processors

    # Copied from diffusers.models.unets.unet_2d_condition.UNet2DConditionModel.set_attn_processor
    def set_attn_processor(self, processor: Union[AttentionProcessor, Dict[str, AttentionProcessor]]):
        r"""
        Sets the attention processor to use to compute attention.

        Parameters:
            processor (`dict` of `AttentionProcessor` or only `AttentionProcessor`):
                The instantiated processor class or a dictionary of processor classes that will be set as the processor
                for **all** `Attention` layers.

                If `processor` is a dict, the key needs to define the path to the corresponding cross attention
                processor. This is strongly recommended when setting trainable attention processors.

        """
        count = len(self.attn_processors.keys())
        if isinstance(processor, dict) and len(processor) != count:
            raise ValueError(
                f"A dict of processors was passed, but the number of processors {len(processor)} does not match the"
                f" number of attention layers: {count}. Please make sure to pass {count} processor classes."
            )

        def fn_recursive_attn_processor(name: str, module: torch.nn.Module, processor):
            if hasattr(module, "set_processor"):
                if not isinstance(processor, dict):
                    module.set_processor(processor)
                else:
                    module.set_processor(processor.pop(f"{name}.processor"))

            for sub_name, child in module.named_children():
                fn_recursive_attn_processor(f"{name}.{sub_name}", child, processor)

        for name, module in self.named_children():
            fn_recursive_attn_processor(name, module, processor)
