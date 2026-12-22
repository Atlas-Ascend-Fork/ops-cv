#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK golden for UpsampleNearestExact3d (aclnn/kernel shared).

Reference: torch.nn.functional.interpolate(mode='nearest-exact').
Coordinate math: src = floor((dst + 0.5) * src_size / dst_size), matching
the kernel template isExtra=true in upsample_nearest3d_simt_base.h.
"""

import numpy as np

__spec__ = {"aclnnUpsampleNearestExact3d": "AclnnUpsampleNearestExact3dTestSpec"}


def _np_to_torch(arr):
    import torch

    if torch.is_tensor(arr):
        return arr.detach().cpu()
    arr = np.asarray(arr)
    if str(arr.dtype) == "bfloat16":
        raw = np.ascontiguousarray(arr).view(np.uint16)
        return torch.from_numpy(raw).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _torch_to_np(tensor):
    import torch

    if not isinstance(tensor, torch.Tensor):
        return np.ascontiguousarray(np.asarray(tensor))
    tensor = tensor.detach().cpu()
    if tensor.dtype == torch.bfloat16:
        from ml_dtypes import bfloat16 as np_bf16

        return tensor.contiguous().view(torch.uint16).numpy().view(np_bf16)
    return tensor.contiguous().numpy()


def _gather_exact(x, out_size):
    import torch

    src_sizes = (int(x.shape[2]), int(x.shape[3]), int(x.shape[4]))
    idx_list = []
    for src_size, dst_size in zip(src_sizes, out_size):
        if dst_size <= 0:
            raise ValueError(f"output size must be positive, got {out_size}")
        scale = float(src_size) / float(dst_size)
        idx = torch.arange(dst_size, dtype=torch.float32)
        idx = torch.floor((idx + 0.5) * scale).clamp(0, src_size - 1).long()
        idx_list.append(idx)
    d, h, w = idx_list
    return x[:, :, d][:, :, :, h][:, :, :, :, w]


class AclnnUpsampleNearestExact3dTestSpec:
    @staticmethod
    def golden(
        x, outputSize, scalesD=0.0, scalesH=0.0, scalesW=0.0, out=None, **kwargs
    ):
        x_t = _np_to_torch(x)
        out_size = [int(v) for v in (outputSize or ())]
        scales = (float(scalesD), float(scalesH), float(scalesW))
        if out_size:
            y = _gather_exact(x_t, out_size)
        elif any(s > 0.0 for s in scales):
            resolved = [
                max(1, int(int(x_t.shape[i + 2]) * s))
                if s > 0
                else int(x_t.shape[i + 2])
                for i, s in enumerate(scales)
            ]
            y = _gather_exact(x_t, resolved)
        else:
            y = x_t.clone()
        return [_torch_to_np(y)]

    tolerance = {
        "float32": {"standard": "binary_equal"},
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
    }
