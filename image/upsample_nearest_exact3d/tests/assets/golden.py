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
import torch

__spec__ = {
    "upsample_nearest_exact3d": "UpsampleNearestExact3dTestSpec",
    "aclnnUpsampleNearestExact3d": "AclnnUpsampleNearestExact3dTestSpec",
    "torch.ops.aten._upsample_nearest_exact3d": "TorchUpsampleNearestExact3dE2ETestSpec",
}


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


class TorchUpsampleNearestExact3dE2ETestSpec:
    """``torch.ops.aten._upsample_nearest_exact3d(self, output_size,
    scales_d, scales_h, scales_w)``."""

    def golden(x, output_size, scales_d=0.0, scales_h=0.0, scales_w=0.0, **kwargs):
        x_t = _np_to_torch(x).detach().cpu().to(torch.float32)
        out_size = [int(v) for v in (output_size or [])]
        sd, sh, sw = float(scales_d), float(scales_h), float(scales_w)
        if out_size:
            r = torch.ops.aten._upsample_nearest_exact3d(x_t, out_size, sd, sh, sw)
        elif any(s > 0.0 for s in (sd, sh, sw)):
            resolved = [
                max(1, int(int(x_t.shape[i + 2]) * s))
                if s > 0
                else int(x_t.shape[i + 2])
                for i, s in enumerate((sd, sh, sw))
            ]
            r = torch.ops.aten._upsample_nearest_exact3d(x_t, resolved, sd, sh, sw)
        else:
            r = x_t
        return [_torch_to_np(r)]

    tolerance = {
        "float32": {"standard": "binary_equal"},
        "float16": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
    }


class UpsampleNearestExact3dTestSpec:
    """Kernel entry for UpsampleNearestExact3d.

    Parameters follow upsample_nearest_exact3d_def.cpp (input positional,
    attributes keyword), without the output:

    * ``x``           - 5-D input (N,C,D,H,W)
    * ``output_size`` - ListInt attribute, 0 or 3 elements (D,H,W)
    * ``scale_d`` / ``scale_h`` / ``scale_w`` - Float attributes (0 = derive
      from shapes), each an out/in factor

    ``x`` is a numpy.ndarray; the returned list holds one numpy array of the
    same dtype and physical layout.
    """

    @staticmethod
    def golden(
        x,
        output_size=None,
        scale_d=0.0,
        scale_h=0.0,
        scale_w=0.0,
        **kwargs,
    ):
        x_t = _np_to_torch(x)
        out_size = [int(v) for v in (output_size or ())]
        scales = (float(scale_d), float(scale_h), float(scale_w))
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
