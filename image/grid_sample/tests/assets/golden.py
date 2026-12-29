#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np


def grid_sample_golden(
    x,
    grid,
    interpolation_mode="bilinear",
    padding_mode="zeros",
    align_corners=False,
    channel_last=False,
    scheduler_mode=0,
    **kwargs,
):
    return GridSampleKernelSpec.golden(
        x,
        grid,
        interpolation_mode=interpolation_mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
        channel_last=channel_last,
        scheduler_mode=scheduler_mode,
        **kwargs,
    )


def aclnn_grid_sampler_golden(
    input,
    grid,
    interpolationMode=None,
    paddingMode=None,
    alignCorners=None,
    out=None,
    **kwargs,
):
    if interpolationMode is None:
        interpolationMode = kwargs.get("mode", "bilinear")
    if paddingMode is None:
        paddingMode = kwargs.get("padding_mode", "zeros")
    if alignCorners is None:
        alignCorners = kwargs.get("align_corners", False)
    return AclnnGridSamplerTestSpec.golden(
        input,
        grid,
        interpolationMode=interpolationMode,
        paddingMode=paddingMode,
        alignCorners=alignCorners,
        out=out,
        **kwargs,
    )


__golden__ = {
    "kernel": {"grid_sample": "grid_sample_golden", "GridSample": "grid_sample_golden"},
    "aclnn": {
        "aclnnGridSampler2D": "aclnn_grid_sampler_golden",
        "aclnnGridSampler3D": "aclnn_grid_sampler_golden",
    },
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}

_INTERP_MODES = ["bilinear", "nearest", "bicubic"]
_PADDING_MODES = ["zeros", "border", "reflection"]


def _resolve_interp_mode(value):
    if isinstance(value, str):
        return _INTERP_MODES.index(value)
    return int(value)


def _resolve_padding_mode(value):
    if isinstance(value, str):
        return _PADDING_MODES.index(value)
    return int(value)


def _np_to_torch(arr):
    import torch

    if torch.is_tensor(arr):
        return arr.detach().cpu()
    if hasattr(arr, "numpy") and not isinstance(arr, np.ndarray):
        arr = arr.numpy()
    arr = np.asarray(arr)
    dtype_name = getattr(arr.dtype, "name", str(arr.dtype))
    if dtype_name in ("bfloat16", "bf16"):
        raw = np.ascontiguousarray(arr).view(np.uint16)
        return torch.from_numpy(raw).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _torch_to_np(tensor, orig_dtype):
    import torch

    dtype_name = getattr(orig_dtype, "name", str(orig_dtype))
    if dtype_name in ("bfloat16", "bf16", "torch.bfloat16"):
        raw = tensor.contiguous().view(torch.uint16).cpu().numpy()
        if isinstance(orig_dtype, np.dtype):
            return raw.view(orig_dtype)
        try:
            from ml_dtypes import bfloat16 as np_bf16

            return raw.view(np_bf16)
        except ImportError:
            return raw.view(np.dtype("bfloat16"))
    return tensor.contiguous().cpu().numpy()


def _as_torch_tensor(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value
    return _np_to_torch(value)


def _prepare_tensors(x, grid, channel_last=False):
    import torch

    x_t = _as_torch_tensor(x)
    g_t = _as_torch_tensor(grid)
    orig_dtype = x_t.dtype
    if channel_last:
        if x_t.ndim == 5:
            x_t = x_t.permute(0, 4, 1, 2, 3).contiguous()
        elif x_t.ndim == 4:
            x_t = x_t.permute(0, 3, 1, 2).contiguous()
        else:
            raise ValueError(f"channel_last requires 4D or 5D input, got {x_t.ndim}D")
    if orig_dtype in (torch.float16, torch.bfloat16):
        x_t = x_t.to(torch.float32)
        g_t = g_t.to(torch.float32)
    return x_t, g_t, orig_dtype


class GridSampleKernelSpec:
    """Kernel/GEIR entry for GridSample (2D/3D forward)."""

    @staticmethod
    def golden(
        x,
        grid,
        *,
        interpolation_mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
        channel_last=False,
        scheduler_mode=0,
        **kwargs,
    ):
        import torch

        interp_idx = _resolve_interp_mode(interpolation_mode)
        pad_idx = _resolve_padding_mode(padding_mode)
        x_t, g_t, orig_dtype = _prepare_tensors(x, grid, bool(channel_last))
        result = torch.nn.functional.grid_sample(
            x_t,
            g_t,
            mode=_INTERP_MODES[interp_idx],
            padding_mode=_PADDING_MODES[pad_idx],
            align_corners=bool(align_corners),
        )
        if orig_dtype in (torch.float16, torch.bfloat16):
            result = result.to(orig_dtype)
        return [_torch_to_np(result, orig_dtype)]

    class ThirdPartyImpl:
        def __init__(
            self,
            *,
            interpolation_mode=None,
            padding_mode=None,
            align_corners=None,
            channel_last=False,
            scheduler_mode=0,
            interpolationMode=None,
            paddingMode=None,
            alignCorners=None,
            mode=None,
            **kwargs,
        ):
            self.interpolation_mode = next(
                value
                for value in (interpolationMode, interpolation_mode, mode, "bilinear")
                if value is not None
            )
            self.padding_mode = next(
                value
                for value in (paddingMode, padding_mode, "zeros")
                if value is not None
            )
            self.align_corners = next(
                value
                for value in (alignCorners, align_corners, False)
                if value is not None
            )
            self.channel_last = bool(channel_last)

        def __call__(self, x=None, grid=None, input=None, *args, **kwargs):
            import torch

            if args:
                if x is None:
                    x = args[0]
                if grid is None and len(args) > 1:
                    grid = args[1]
            x = x if x is not None else input
            interp_idx = _resolve_interp_mode(self.interpolation_mode)
            pad_idx = _resolve_padding_mode(self.padding_mode)
            x_t, g_t, orig_dtype = _prepare_tensors(x, grid, self.channel_last)
            if g_t.ndim == 4:
                output = torch.ops.aten.grid_sampler_2d(
                    x_t, g_t, interp_idx, pad_idx, bool(self.align_corners)
                )
            else:
                output = torch.ops.aten.grid_sampler_3d(
                    x_t, g_t, interp_idx, pad_idx, bool(self.align_corners)
                )
            if orig_dtype in (torch.float16, torch.bfloat16):
                output = output.to(orig_dtype)
            return [output]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = dict(_TOLERANCE)


class AclnnGridSamplerTestSpec:
    """ACLNN entry for aclnnGridSampler2D / aclnnGridSampler3D."""

    @staticmethod
    def golden(
        input,
        grid,
        interpolationMode="bilinear",
        paddingMode="zeros",
        alignCorners=False,
        out=None,
        **kwargs,
    ):
        import torch

        interp_idx = _resolve_interp_mode(interpolationMode)
        pad_idx = _resolve_padding_mode(paddingMode)
        x_t, g_t, orig_dtype = _prepare_tensors(input, grid, False)
        result = torch.nn.functional.grid_sample(
            x_t,
            g_t,
            mode=_INTERP_MODES[interp_idx],
            padding_mode=_PADDING_MODES[pad_idx],
            align_corners=bool(alignCorners),
        )
        if orig_dtype in (torch.float16, torch.bfloat16):
            result = result.to(orig_dtype)
        return [result]

    tolerance = dict(_TOLERANCE)
    third_party = {"torch": GridSampleKernelSpec.ThirdPartyImpl}


__spec__ = {
    "grid_sample": "GridSampleKernelSpec",
    "GridSample": "GridSampleKernelSpec",
    "aclnnGridSampler2D": "AclnnGridSamplerTestSpec",
    "aclnnGridSampler3D": "AclnnGridSamplerTestSpec",
}
