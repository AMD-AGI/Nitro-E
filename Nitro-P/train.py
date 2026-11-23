# Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier:  [MIT]

import argparse
import datetime
import os
from tqdm import tqdm
import logging
import torch
from copy import deepcopy
import wandb
import einops

from accelerate.logging import get_logger
from accelerate import Accelerator, InitProcessGroupKwargs
from accelerate.utils import DistributedType
from diffusers import get_constant_schedule_with_warmup


from torch.utils.data import DataLoader
from safetensors.torch import load_file
from omegaconf import OmegaConf

from core.utils import (token_drop,  
                        ema_update, LinearScheduler)
from core.opt import build_opt
from core.loss import calc_proj_loss
from core.conditioner.qwen3_text_encoder import Qwen3TextEncoder
from torchvision.transforms import Normalize
import math
from omegaconf.listconfig import ListConfig
from omegaconf import ListConfig, DictConfig
from torchvision import transforms
logging.basicConfig(level=logging.INFO)
logger = get_logger(__name__)


def time_shift_fn(t, timeshift=1.0):
    return t/(t+(1-t)*timeshift)

def create_dct_matrix(N: int):
    n = torch.arange(N, dtype=torch.float32)
    k = torch.arange(N, dtype=torch.float32).unsqueeze(1)
    C = torch.cos(math.pi * (2*n + 1) * k / (2.0 * N))
    alpha = torch.sqrt(torch.tensor(2.0) / N) * torch.ones(N)
    alpha[0] = math.sqrt(1.0 / N)
    C = alpha.unsqueeze(1) * C
    return C  # (N,N)

def rgb2ycbcr(x: torch.Tensor):
    """RGB -> YCbCr, x in [B,C,H,W]"""
    r = x[:,0:1,:,:]
    g = x[:,1:2,:,:]
    b = x[:,2:3,:,:]
    y  = 0.299*r + 0.587*g + 0.114*b
    cb = -0.168736*r - 0.331264*g + 0.5*b
    cr = 0.5*r - 0.418688*g -0.081312*b
    return torch.cat([y, cb, cr], dim=1)  # (B,3,H,W)


def dct_8x8(x: torch.Tensor, dct_mat: torch.Tensor):
    """8x8 block DCT"""
    bs = 8
    B, C, H, W = x.shape
    pad_h = (-H) % bs
    pad_w = (-W) % bs
    if pad_h > 0 or pad_w > 0:
        x = torch.nn.functional.pad(x, (0,pad_w,0,pad_h), mode="reflect")
    
    B, C, H2, W2 = x.shape
    Bh, Bw = H2//bs, W2//bs
    blocks = x.unfold(2, bs, bs).unfold(3, bs, bs)
    blocks = blocks.contiguous().view(-1, bs, bs)
    
    Cmat = dct_mat.to(x.device, x.dtype)
    dct_flat = torch.matmul(Cmat.unsqueeze(0), blocks)
    dct_flat = torch.matmul(dct_flat, Cmat.t().unsqueeze(0))
    return dct_flat.view(B, C, Bh, Bw, bs, bs)


def build_freq_weight(quality=85, mode='inv_gamma', gamma=1.0):
    # JPEG luminance & chrominance base tables
    lum_q = torch.tensor([
        [16,11,10,16,24,40,51,61],
        [12,12,14,19,26,58,60,55],
        [14,13,16,24,40,57,69,56],
        [14,17,22,29,51,87,80,62],
        [18,22,37,56,68,109,103,77],
        [24,35,55,64,81,104,113,92],
        [49,64,78,87,103,121,120,101],
        [72,92,95,98,112,100,103,99]], dtype=torch.float32)

    chr_q = torch.tensor([
        [17,18,24,47,99,99,99,99],
        [18,21,26,66,99,99,99,99],
        [24,26,56,99,99,99,99,99],
        [47,66,99,99,99,99,99,99],
        [99,99,99,99,99,99,99,99],
        [99,99,99,99,99,99,99,99],
        [99,99,99,99,99,99,99,99],
        [99,99,99,99,99,99,99,99]], dtype=torch.float32)

    def scale_q(base_q, quality):
        q = max(1, min(100, int(quality)))
        if q < 50:
            scale = 5000 / q
        else:
            scale = 200 - 2*q
        return torch.floor((base_q*scale + 50)/100).clamp(1,255)

    Q_y = scale_q(lum_q, quality)
    Q_cbcr = scale_q(chr_q, quality)

    def q_to_weight(Q):
        if mode == 'inv':
            w = 1.0 / Q
        elif mode == 'inv_gamma':
            w = (Q.mean()/Q) ** gamma
        else:
            raise ValueError("mode must be 'inv' or 'inv_gamma'")
        return w / w.mean()

    # Y -> luminance, Cb/Cr -> chrominance
    w_y = q_to_weight(Q_y)
    w_cb = q_to_weight(Q_cbcr)
    w_cr = q_to_weight(Q_cbcr)

    # stack成 (1,C,1,1,8,8)
    w = torch.stack([w_y, w_cb, w_cr], dim=0)
    return w.unsqueeze(0).unsqueeze(2).unsqueeze(3)  # (1,3,1,1,8,8)
        
def main(args):
    default_cfg = OmegaConf.load("configs/default_config.yaml")
    custom_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(default_cfg, custom_cfg)
    

    proj_dir = os.path.join(cfg.work_root, cfg.exp_name)
    
    #init accelerator
    init_handler = InitProcessGroupKwargs()
    init_handler.timeout = datetime.timedelta(seconds=5400)  # change timeout to avoid a strange NCCL bug
    from accelerate.utils import DistributedDataParallelKwargs
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        log_with='wandb',
        kwargs_handlers=[init_handler,ddp_kwargs],
    )
    logger.info(accelerator.state)
    logger.info(f"Config: {cfg}")


    if accelerator.is_main_process:
        os.makedirs(proj_dir, exist_ok=True)
        OmegaConf.save(config=cfg, f=os.path.join(proj_dir, 'config.yaml'))
        accelerator.init_trackers(project_name=cfg.project_name, 
                                  config=OmegaConf.to_container(cfg, resolve=True), 
                                  init_kwargs={'wandb': {'name': cfg.exp_name, }})


    total_batch_size = cfg.training.train_batch_size * accelerator.num_processes * \
                        cfg.training.gradient_accumulation_steps
    logger.info('***** Running training *****')
    logger.info(f'  Instantaneous batch size per device = {cfg.training.train_batch_size}')
    logger.info(f'  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}')
    logger.info(f'  Gradient Accumulation steps = {cfg.training.gradient_accumulation_steps}')
    logger.info(f'  Total optimization steps = {cfg.training.max_iters}')


    noise_scheduler = LinearScheduler()

    from core.models.emmdit_nitrop import EMMDiTTransformer
    model = EMMDiTTransformer(resolution=cfg.model.resolution,
            caption_max_seq_length=cfg.model.caption_max_seq_length,
            attention_head_dim=cfg.model.attention_head_dim,
            in_channels=cfg.model.in_channels,
            out_channels=cfg.model.out_channels,
            patch_size=cfg.model.patch_size,
            caption_channels=cfg.model.caption_channels,
            caption_projection_dim=cfg.model.caption_projection_dim,
            qk_norm='rms_norm',
            repa_depth=cfg.model.repa_depth,
            projector_dim=cfg.model.projector_dim,
            z_dims=cfg.model.z_dims,
            use_sub_attn = False,
        )

    if cfg.model.repa_depth != -1 and cfg.dataset.precompute_dino_feat is False:
        import timm
        
        # 主进程先下载
        if accelerator.is_main_process:
            visual_encoder = torch.hub.load('facebookresearch/dinov2', f'dinov2_vitb14')
            logger.info("Main process downloaded DINOv2")
        
        # 等待主进程完成
        accelerator.wait_for_everyone()
        
        # 其他进程从缓存加载
        if not accelerator.is_main_process:
            visual_encoder = torch.hub.load('facebookresearch/dinov2', f'dinov2_vitb14')
        
        # 所有进程都执行后续操作
        del visual_encoder.head
        visual_encoder.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(
            visual_encoder.pos_embed.data, [16, 16],
        )
        visual_encoder.head = torch.nn.Identity()
        visual_encoder = visual_encoder.to(accelerator.device)
        visual_encoder.eval()
        visual_encoder = torch.compile(visual_encoder)
        from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    


    with torch.no_grad():
        model_text_encoder = Qwen3TextEncoder(weight_path=cfg.llama_path,embed_dim=2048).to(accelerator.device)
        tok = model_text_encoder.tokenizer([''], truncation=True, max_length=cfg.model.caption_max_seq_length, padding="max_length", return_tensors="pt")
        inputs = tok.input_ids
        inputs=inputs.to(accelerator.device)
        uncond_prompt_attention_mask  = tok.attention_mask.to(accelerator.device)
        uncond_prompt_embeds = model_text_encoder.model(input_ids=inputs, attention_mask=uncond_prompt_attention_mask )[0]
    
    block_size = 8
    dct_mat = create_dct_matrix(block_size).to(accelerator.device)
    freq_w = build_freq_weight(quality=85, mode='inv_gamma', gamma=1.0).to(accelerator.device)
    freq_loss_weight = 1. #cfg.training.get('freq_loss_weight', 1.0)
    
        

    if cfg.model.flashSA is not None:
        if cfg.model.flashSA == 'Joint_SA':
            from core.models.flash_attn_processor import JointAttnProcessor2_0_FA
            model.set_attn_processor(JointAttnProcessor2_0_FA()) 

    if cfg.training.transformer_ckpt != '':
        state_dict = load_file(cfg.training.transformer_ckpt)
        if cfg.model.repa_depth == -1:
            new_state_dict = {}
            for k in state_dict:
                if 'projector' not in k:
                    new_state_dict[k] = state_dict[k]
            state_dict = new_state_dict
        model.load_state_dict(state_dict)

    logger.info(f"{model.__class__.__name__} Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(model)

    #if accelerator.is_main_process:
    #    logger.info("--- Model parameters by module ---")
    #    total = 0
    #    for name, child in model.named_children():
    #        n = sum(p.numel() for p in child.parameters())
    #        total += n
    #        logger.info(f"  {name}: {n:,}")
    #    logger.info(f"  (sum of above: {total:,})")
    #exit(0)

    if cfg.training.use_ema:
        model_ema = deepcopy(model).eval() 

    # mixed_precition training
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16


    # build dataloader
    dataloader_kwargs = {
        "batch_size": cfg.training.train_batch_size,
        "shuffle": True,
        "num_workers": cfg.training.num_workers,
        "pin_memory": True,
    }
    if cfg.dataset.use_dummy_data:
        from core.dataset import DummyDataset
        dataset = DummyDataset(
            latent_size=cfg.model.latent_size,
            caption_max_seq_length=cfg.model.caption_max_seq_length,
            caption_channels=cfg.model.caption_channels,
        )
        train_dataloader = DataLoader(dataset, **dataloader_kwargs)
    else:
        from core.dataset import build_streaming_latents_dataloader
        train_dataloader = build_streaming_latents_dataloader(
            cfg.dataset, resolution=cfg.model.resolution,
            latent_size=cfg.model.latent_size,
            caption_max_seq_length=cfg.model.caption_max_seq_length,
            caption_channels=cfg.model.caption_channels,
            **dataloader_kwargs,
        )

    # Prepare everything
    if cfg.training.use_ema:
        model, model_ema = accelerator.prepare(model, model_ema) 
    else:
        model = accelerator.prepare(model)

    # build optimizer and lr scheduler
    opt_class, opt_kwargs = build_opt(cfg.optimizer.type, cfg.optimizer.opt_kwargs)
    optimizer = opt_class(model.parameters(), **opt_kwargs)
    logger.info('optimizer info')
    logger.info(optimizer)

    # set lr scheduler
    lr_scheduler = get_constant_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=cfg.training.num_warmup_steps,
        )

    optimizer, lr_scheduler = accelerator.prepare(optimizer, lr_scheduler)

    global_step = 0

    latest_path = os.path.join(proj_dir, 'checkpoints', 'checkpoint-latest')
    if os.path.exists(latest_path):
        #with torch.serialization.safe_globals([ListConfig]):
        accelerator.load_state(latest_path)
        logger.info(f'resume training from {cfg.training.resume_from}')
        from glob import glob
        step_info = glob(os.path.join(latest_path, 'step-*.info'))[0]
        global_step = int(step_info.split('-')[-1][:-5]) + 1
        logger.info(f'Resuming from global step {global_step}')

    if cfg.training.resume_from != '':
        accelerator.load_state(cfg.training.resume_from)
        logger.info(f'resume training from {cfg.training.resume_from}')
        global_step = int(cfg.training.resume_from.split('-')[-1]) + 1
        logger.info(f'Resuming from global step {global_step}')

    progress_bar = tqdm(
        total=cfg.training.max_iters,
        initial=global_step,
        desc='Steps',
        disable=not accelerator.is_local_main_process,
    )


    # start training
    while True:
        cnt=0
        for _, batch in enumerate(train_dataloader):
            """ #use dummydata
            image_latents, txt_emb, txt_mask, zs, jpg_tensors = batch
            txt_emb = txt_emb.to(accelerator.device)
            txt_mask = txt_mask.to(accelerator.device)
            zs = zs.to(accelerator.device)
            jpg_tensors = jpg_tensors.to(accelerator.device)
            """
            
            normalized_image, prompts, raw_images = batch
            ####vis
            #pil_img=transforms.ToPILImage()(raw_images[0].detach().cpu())
            #pil_img.save('vis/'+str(cnt)+'.jpg')
            #print(cnt,prompts[0])
            #cnt=cnt+1
            
            ####vis
            
            image_latents = normalized_image.to(accelerator.device)
            
            if cfg.dataset.precompute_txt_emb is False:
                with torch.no_grad():
                    tok = model_text_encoder.tokenizer(prompts, truncation=True, max_length=cfg.model.caption_max_seq_length, padding="max_length", return_tensors="pt")
                    inputs = tok.input_ids
                    inputs=inputs.to(accelerator.device)
                    attention_mask = tok.attention_mask.to(accelerator.device)
                    txt_emb = model_text_encoder.model(input_ids=inputs, attention_mask=attention_mask)[0]
                    
                    txt_mask = attention_mask               
                
            if cfg.dataset.precompute_dino_feat is False:
                with torch.no_grad():
                    if cfg.model.repa_depth != -1:
                       
                        b,c,h,w = raw_images.shape
                        raw_images_norm = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(raw_images)
                        raw_images_norm = torch.nn.functional.interpolate(raw_images_norm, (int(14*h/16), int(14*w/16)), mode='bicubic')
                        raw_images_norm = raw_images_norm.to(accelerator.device)
                        
                        
                        raw_images_norm = raw_images_norm.to(accelerator.device)
                        z = visual_encoder.forward_features(raw_images_norm)
                        z = z['x_norm_patchtokens'] #torch.Size([bs, 256, 768])
                
                        zs = [z]
                    

            image_latents = image_latents.to(weight_dtype)
            txt_mask = txt_mask.to(accelerator.device)
            
            y = txt_emb.to(weight_dtype).to(accelerator.device)
            y_mask = txt_mask.to(weight_dtype)
            y, y_mask = token_drop(y, y_mask,
                                   uncond_prompt_embeds,
                                   uncond_prompt_attention_mask,
                                   cfg.training.class_dropout_prob)

            bs = image_latents.shape[0]
            base_t = torch.randn((bs), device=accelerator.device, dtype=torch.float32).sigmoid()
            t = time_shift_fn(base_t, cfg.training.fm_shift)
            t = t.to(device=accelerator.device)
            noise = torch.randn_like(image_latents)
            alpha = noise_scheduler.alpha(t)
            dalpha = noise_scheduler.dalpha(t)
            sigma = noise_scheduler.sigma(t)
            dsigma = noise_scheduler.dsigma(t)
            
            x_t = alpha * image_latents + noise * sigma 
            v_t = dalpha * image_latents + dsigma * noise#gt
            


            grad_norm = None
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                model_pred, zs_tilde = model(hidden_states=x_t,
                                    encoder_hidden_states=y,
                                    timestep=t,
                                    encoder_attention_mask=y_mask,
                                    added_cond_kwargs={'resolution': None, 'aspect_ratio': None},
                                    return_dict=False)
                
                diff_loss  = ((model_pred - v_t)**2).mean() 

                #calc freq loss
                v_t_freq = dct_8x8(rgb2ycbcr(v_t), dct_mat)
                out_freq = dct_8x8(rgb2ycbcr(model_pred), dct_mat)
                fm_loss_freq = (freq_w * ((out_freq - v_t_freq)**2)).mean()
                #calc freq loss
                if zs_tilde is not None:
                    proj_loss = calc_proj_loss(zs, zs_tilde, )
                    loss = diff_loss + proj_loss * cfg.training.proj_coeff + freq_loss_weight * fm_loss_freq
                else:
                    loss = diff_loss + freq_loss_weight * fm_loss_freq
                    #if cfg.model.repa_depth != -1 and hasattr(model, 'module'):
                    #    # DDP wrapped
                    #    dummy_proj_loss = sum(p.pow(2).sum() for p in model.module.projectors.parameters()) * 0.0
                    #    loss = loss + dummy_proj_loss
                    #elif cfg.model.repa_depth != -1:
                    #    # 非 DDP
                    #    dummy_proj_loss = sum(p.pow(2).sum() for p in model.projectors.parameters()) * 0.0
                    #    loss = loss + dummy_proj_loss
        
                    #loss = diff_loss + freq_loss_weight * fm_loss_freq
                
                accelerator.backward(loss.contiguous())
                if accelerator.sync_gradients:
                    if accelerator.distributed_type == DistributedType.FSDP:
                        grad_norm = accelerator._models[0].clip_grad_norm_(cfg.training.gradient_clip, 2)
                    else:
                        grad_norm = accelerator.clip_grad_norm_(model.parameters(), cfg.training.gradient_clip)
                    if torch.logical_or(grad_norm.isnan(), grad_norm.isinf()):
                        optimizer.zero_grad(set_to_none=True)
                        logger.warning("NaN or Inf detected in grad_norm, skipping iteration...")
                        continue

                optimizer.step()
                lr_scheduler.step()

                if cfg.training.use_ema:
                    if accelerator.sync_gradients: 
                        ema_update(accelerator.unwrap_model(model_ema), accelerator.unwrap_model(model), cfg.training.ema_rate)

            logs = {'diffloss': accelerator.gather(diff_loss).mean().item(), 'totalloss': accelerator.gather(loss).mean().item(), 
                        'lr': lr_scheduler.get_last_lr()[0],'fm_loss_freq': accelerator.gather(fm_loss_freq).mean().item(),}
            if zs_tilde is not None:
                logs['proj_loss'] = accelerator.gather(proj_loss).mean().item()
            if grad_norm is not None:
                logs['grad_norm'] = accelerator.gather(grad_norm).mean().item()

            
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            global_step += 1
            progress_bar.update(1)

            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                if global_step % 2000 == 0:
                    latest_path = os.path.join(proj_dir, 'checkpoints', 'checkpoint-latest')
                    if os.path.exists(latest_path):
                        import glob
                        info_files = glob.glob(os.path.join(latest_path, 'step-*.info'))
                        for file_path in info_files:
                            os.remove(file_path)
                    logger.info(f"Start to save state to {latest_path}")
                    accelerator.save_state(latest_path)
                    with open(os.path.join(latest_path, 'step-%d.info'%global_step), "w") as f:
                        pass
                    logger.info(f"Saved state to {latest_path}")

                if global_step % cfg.training.save_freq == 0:
                    save_path = os.path.join(os.path.join(proj_dir, 'checkpoints'), f"checkpoint-{global_step}")
                    logger.info(f"Start to save state to {save_path}")
                    accelerator.save_state(save_path)
                    logger.info(f"Saved state to {save_path}")

                if global_step and global_step % cfg.validation.validation_frequency == 0:
                    if accelerator.distributed_type == DistributedType.FSDP:
                        model_state_dict = model.state_dict()
                    else:
                        model_state_dict = accelerator.unwrap_model(model).state_dict()
                    
                    torch.cuda.empty_cache()
            accelerator.wait_for_everyone()

            if global_step >= cfg.training.max_iters:
                break

        if global_step >= cfg.training.max_iters:
                break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_path = os.path.join(os.path.join(proj_dir, 'checkpoints'), f"checkpoint-{global_step}")
        logger.info(f"Start to save state to {save_path}")
        accelerator.save_state(save_path)
        logger.info(f"Saved state to {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Arguments for training")
    parser.add_argument('--local-rank', type=int, default=-1)
    parser.add_argument('--config', type=str, default='configs/default_config.yaml')

    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()
    main(args)
    
