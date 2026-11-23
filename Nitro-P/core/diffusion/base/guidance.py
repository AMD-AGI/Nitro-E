# Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier:  [MIT]

import torch

def simple_guidance_fn(out, cfg): 
    uncondition, condtion = out[0].chunk(2, dim=0)
    out = uncondition + cfg * (condtion - uncondition)
    return out

