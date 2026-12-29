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


def grid_sampler3_d_grad_golden(
    grad,
    x,
    grid,
    interpolation_mode="bilinear",
    padding_mode="zeros",
    align_corners=False,
    **kwargs,
):
    return GridSampler3DGradKernelSpec.golden(
        grad,
        x,
        grid,
        interpolation_mode=interpolation_mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
        **kwargs,
    )


def aclnn_grid_sampler3_d_backward_golden(
    gradOutput,
    input,
    grid,
    interpolationMode=None,
    paddingMode=None,
    alignCorners=None,
    out0=None,
    out1=None,
    **kwargs,
):
    if interpolationMode is None:
        interpolationMode = kwargs.get("mode", "bilinear")
    if paddingMode is None:
        paddingMode = kwargs.get("padding_mode", "zeros")
    if alignCorners is None:
        alignCorners = kwargs.get("align_corners", False)
    return AclnnGridSampler3DBackwardTestSpec.golden(
        gradOutput,
        input,
        grid,
        interpolationMode=interpolationMode,
        paddingMode=paddingMode,
        alignCorners=alignCorners,
        out0=out0,
        out1=out1,
        **kwargs,
    )


__golden__ = {
    "kernel": {
        "grid_sampler3_d_grad": "grid_sampler3_d_grad_golden",
        "GridSampler3DGrad": "grid_sampler3_d_grad_golden",
    },
    "aclnn": {"aclnnGridSampler3DBackward": "aclnn_grid_sampler3_d_backward_golden"},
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


def _prepare_tensors(grad, x, grid):
    import torch

    g_t = _as_torch_tensor(grad)
    x_t = _as_torch_tensor(x)
    grid_t = _as_torch_tensor(grid)
    orig_dtype = x_t.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        g_t = g_t.to(torch.float32)
        x_t = x_t.to(torch.float32)
        grid_t = grid_t.to(torch.float32)
    return g_t, x_t, grid_t, orig_dtype


class GridSampler3DGradKernelSpec:
    """Kernel/GEIR entry for GridSampler3DGrad (3D backward)."""

    @staticmethod
    def golden(
        grad,
        x,
        grid,
        *,
        interpolation_mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
        **kwargs,
    ):
        import torch

        interp_idx = _resolve_interp_mode(interpolation_mode)
        pad_idx = _resolve_padding_mode(padding_mode)
        g_t, x_t, grid_t, orig_dtype = _prepare_tensors(grad, x, grid)
        x_t = x_t.clone().requires_grad_(True)
        grid_t = grid_t.clone().requires_grad_(True)
        y = torch.nn.functional.grid_sample(
            x_t,
            grid_t,
            mode=_INTERP_MODES[interp_idx],
            padding_mode=_PADDING_MODES[pad_idx],
            align_corners=bool(align_corners),
        )
        dx, dgrid = torch.autograd.grad(y, (x_t, grid_t), g_t)
        if orig_dtype in (torch.float16, torch.bfloat16):
            dx = dx.to(orig_dtype)
            dgrid = dgrid.to(orig_dtype)
        return [
            _torch_to_np(dx.detach(), orig_dtype),
            _torch_to_np(dgrid.detach(), orig_dtype),
        ]

    class ThirdPartyImpl:
        def __init__(
            self,
            *,
            interpolation_mode=None,
            padding_mode=None,
            align_corners=None,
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

        def __call__(
            self,
            grad=None,
            x=None,
            grid=None,
            gradOutput=None,
            input=None,
            *args,
            **kwargs,
        ):
            import torch

            if args:
                if grad is None:
                    grad = args[0]
                if x is None and len(args) > 1:
                    x = args[1]
                if grid is None and len(args) > 2:
                    grid = args[2]
            if grad is None:
                grad = gradOutput
            if x is None:
                x = input
            interp_idx = _resolve_interp_mode(self.interpolation_mode)
            pad_idx = _resolve_padding_mode(self.padding_mode)
            g_t, x_t, grid_t, orig_dtype = _prepare_tensors(grad, x, grid)
            dx, dgrid = torch.ops.aten.grid_sampler_3d_backward(
                g_t,
                x_t,
                grid_t,
                interp_idx,
                pad_idx,
                bool(self.align_corners),
                [True, True],
            )
            if orig_dtype in (torch.float16, torch.bfloat16):
                dx = dx.to(orig_dtype)
                dgrid = dgrid.to(orig_dtype)
            return [dx, dgrid]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = dict(_TOLERANCE)


class AclnnGridSampler3DBackwardTestSpec:
    @staticmethod
    def golden(
        gradOutput,
        input,
        grid,
        interpolationMode="bilinear",
        paddingMode="zeros",
        alignCorners=False,
        out0=None,
        out1=None,
        **kwargs,
    ):
        import torch

        interp_idx = _resolve_interp_mode(interpolationMode)
        pad_idx = _resolve_padding_mode(paddingMode)
        g_t, x_t, grid_t, orig_dtype = _prepare_tensors(gradOutput, input, grid)
        x_t = x_t.clone().requires_grad_(True)
        grid_t = grid_t.clone().requires_grad_(True)
        y = torch.nn.functional.grid_sample(
            x_t,
            grid_t,
            mode=_INTERP_MODES[interp_idx],
            padding_mode=_PADDING_MODES[pad_idx],
            align_corners=bool(alignCorners),
        )
        dx, dgrid = torch.autograd.grad(y, (x_t, grid_t), g_t)
        if orig_dtype in (torch.float16, torch.bfloat16):
            dx = dx.to(orig_dtype)
            dgrid = dgrid.to(orig_dtype)
        return [dx.detach(), dgrid.detach()]

    tolerance = dict(_TOLERANCE)
    third_party = {"torch": GridSampler3DGradKernelSpec.ThirdPartyImpl}


__spec__ = {
    "grid_sampler3_d_grad": "GridSampler3DGradKernelSpec",
    "GridSampler3DGrad": "GridSampler3DGradKernelSpec",
    "aclnnGridSampler3DBackward": "AclnnGridSampler3DBackwardTestSpec",
}
