# Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier:  [MIT]

export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export TOKENIZERS_PARALLELISM=false

pip install mosaicml-streaming==0.11.0 einops accelerate==1.12.0 wandb diffusers==0.36.0 timm

accelerate launch --config_file configs/accelerate_config.yaml train.py --config configs/256.yaml
#accelerate launch --config_file configs/accelerate_config.yaml train.py --config configs/512.yaml
#accelerate launch --config_file configs/accelerate_config.yaml train.py --config configs/1024.yaml
