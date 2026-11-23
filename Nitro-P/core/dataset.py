# Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier:  [MIT]

from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch
from streaming import Stream, StreamingDataset
from typing import List, Dict, Union, Optional
import os
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torchvision.transforms import InterpolationMode
import torchvision.transforms as transforms
from PIL import Image
from torchvision.transforms import Normalize
from torchvision.transforms.functional import to_tensor


def resize(pil_image, image_size=256):
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )
    return pil_image


def center_crop_fn(image, height, width):
    crop_x = (image.width - width) // 2
    crop_y = (image.height - height) // 2
    return image.crop((crop_x, crop_y, crop_x + width, crop_y + height))


class StreamingLatentsDataset(StreamingDataset):
    """Dataset class for loading precomputed latents from mds format.
    
    Args:
        streams: List of individual streams (in our case streams of individual datasets)
        shuffle: Whether to shuffle the dataset
        latent_size: Size of latents
        caption_max_seq_length: Context length of text-encoder
        caption_channels: Dimension of caption embeddings
        cap_drop_prob: Probability of using all zeros caption embedding (classifier-free guidance)
        batch_size: Batch size for streaming
    """

    def __init__(
        self, resolution: Optional[int]=None,
        streams: Optional[List[Stream]] = None,
        shuffle: bool = False,
        latent_size: Optional[int] = None,
        caption_max_seq_length: Optional[int] = None,
        caption_channels: Optional[int] = None,
        batch_size: Optional[int] = None,
        **kwargs
    ) -> None:
        super().__init__(
            streams=streams,
            shuffle=shuffle,
            batch_size=batch_size,
            cache_limit='10tb',
            shuffle_algo='py1s',
        )

        self.latent_size = latent_size
        self.caption_max_seq_length = caption_max_seq_length
        self.caption_channels = caption_channels
        self.resolution = resolution


        self.transform = transforms.Compose([
                transforms.Resize(512),
                transforms.CenterCrop(512),
                transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_DEFAULT_MEAN, 
                                     IMAGENET_DEFAULT_STD),
            ])
        self.normalize = Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )

    def _process_pil(self, pil_image: Image.Image):

        pil_image = pil_image.convert('RGB')
        
        if min(*pil_image.size) < self.resolution:
            return None

        pil_image = resize(pil_image, self.resolution)
        pil_image = center_crop_fn(pil_image, self.resolution, self.resolution)
        raw_image_tensor = to_tensor(pil_image)
        normalized_image_tensor = self.normalize(raw_image_tensor)
        
        return normalized_image_tensor, raw_image_tensor
    
    def __getitem__(self, index: int) -> Dict[str, Union[torch.Tensor, str, float]]:
        sample = super().__getitem__(index)

        #print(sample.keys()) #"caption", "dino_feat", "jpg", "latents_512", "text_feat", "text_mask"

        prompt = ""
        if 'caption' in sample:
            prompt = sample['caption']
        elif 'caption_syn_pixart_llava15' in sample:
            prompt = sample['caption_syn_pixart_llava15']
        else:
            print("no caption")
            exit(0)  
        if 'jpg' in sample:
            pil_img = sample['jpg']

        processed = self._process_pil(pil_img)
        normalized_image, raw_image = processed              
            
        return normalized_image, prompt, raw_image


def build_streaming_latents_dataloader(
    dataset_config,resolution: int,
    batch_size: int,
    latent_size: int = 16,
    caption_max_seq_length: int = 120,
    caption_channels: int = 1024,
    shuffle: bool = True,
    drop_last: bool = True,
    **dataloader_kwargs
) -> DataLoader:
    """Creates a DataLoader for streaming latents dataset."""

    streams = [Stream(remote=None, local=d) for d in dataset_config.datasets]

    dataset = StreamingLatentsDataset(
        resolution=resolution,
        streams=streams,
        shuffle=shuffle,
        latent_size=latent_size,
        caption_max_seq_length=caption_max_seq_length,
        caption_channels=caption_channels,
        batch_size=batch_size, #shuffle_block_size=26214,
    )

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        sampler=None,
        drop_last=drop_last,
        **dataloader_kwargs,
    )

    return dataloader