# Copyright (c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
# SPDX-License-Identifier:  [MIT]

import torch
import torch.nn.functional as F

def calc_proj_loss(dst_feature, src_feature, ids_keep=None):
    total_loss = 0.
    num_pairs = len(dst_feature)
    for i, (dst_, src_) in enumerate(zip(dst_feature, src_feature)):

        cos_sim = torch.nn.functional.cosine_similarity(src_,dst_,dim=-1)
        cos_loss = 1-cos_sim
        total_loss += cos_loss.mean()
    
    return total_loss/num_pairs    
