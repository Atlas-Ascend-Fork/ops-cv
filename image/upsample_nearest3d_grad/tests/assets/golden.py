#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""UpsampleNearest3dGrad golden spec for TTK.

Reference implementation uses the ATen backward API
``torch.ops.aten.upsample_nearest3d_backward``, yielding gradInput of shape
input_size from gradOut of shape
(N, C, output_size[0], output_size[1], output_size[2]).

Golden classes split __init__ (attribute parsing, validation and data
conversion) from __call__ (operator computation flow).
"""

import numpy as np
import torch

__spec__ = {
    "aclnnUpsampleNearest3dBackward": "AclnnUpsampleNearest3dBackwardSpec",
    "upsample_nearest3d_grad": "KernelUpsampleNearest3dGradSpec",
    "torch.ops.aten.upsample_nearest3d_backward": "TorchUpsampleNearest3dBackwardE2ETestSpec",
}


def _to_torch(array):
    if torch.is_tensor(array):
        return array
    if "bfloat16" in str(array.dtype):
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _from_torch(tensor):
    if tensor.dtype == torch.bfloat16:
        from ml_dtypes import bfloat16

        return tensor.view(torch.uint16).numpy().view(bfloat16)
    return tensor.numpy()


def _to_list(value):
    if isinstance(value, torch.Tensor):
        return value.reshape(-1).tolist()
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _validate_scales(output_size, input_size, scales):
    scale_vals = [float(v) for v in (scales or (0.0, 0.0, 0.0))]
    for i in range(3):
        attr_scale = scale_vals[i] if i < len(scale_vals) else 0.0
        if attr_scale > 0.0:
            ratio = float(output_size[i]) / float(input_size[2 + i])
            if abs(attr_scale - ratio) > 1e-6:
                raise ValueError(
                    "explicit scale must match output_size/input_size ratio: "
                    f"axis {i}, scale={attr_scale}, ratio={ratio}"
                )


def _prepare_grad(grad_out):
    grad = _to_torch(grad_out)
    return grad.detach().to(device="cpu").contiguous(), grad.dtype


class _AclnnUpsampleNearest3dBackwardGolden:
    def __init__(
        self,
        gradOut,
        outputSize,
        inputSize,
        scalesD=0.0,
        scalesH=0.0,
        scalesW=0.0,
        **kwargs,
    ):
        self.grad_out, self.dtype = _prepare_grad(gradOut)
        self.out_dhw = [int(v) for v in _to_list(outputSize)]
        self.in_shape = [int(v) for v in _to_list(inputSize)]
        self.scales = (float(scalesD), float(scalesH), float(scalesW))
        _validate_scales(self.out_dhw, self.in_shape, self.scales)

    def __call__(self, **kwargs):
        result = torch.ops.aten.upsample_nearest3d_backward(
            self.grad_out,
            self.out_dhw,
            self.in_shape,
            self.scales[0],
            self.scales[1],
            self.scales[2],
        )
        return [result.to(self.dtype)]


class _KernelUpsampleNearest3dGradGolden:
    def __init__(
        self, grad_output, input_size, output_size=None, scales=None, **kwargs
    ):
        self.grad_out, self.dtype = _prepare_grad(grad_output)
        self.in_shape = [int(v) for v in _to_list(input_size)]
        out_dhw = (
            [int(v) for v in _to_list(output_size)] if output_size is not None else []
        )
        if not out_dhw or all(v == 0 for v in out_dhw):
            out_dhw = list(self.grad_out.shape[2:])
        self.out_dhw = out_dhw
        self.scales = (
            [float(v) for v in scales] if scales is not None else [0.0, 0.0, 0.0]
        )
        _validate_scales(self.out_dhw, self.in_shape, self.scales)

    def __call__(self, **kwargs):
        result = torch.ops.aten.upsample_nearest3d_backward(
            self.grad_out,
            self.out_dhw,
            self.in_shape,
            self.scales[0],
            self.scales[1],
            self.scales[2],
        )
        return [_from_torch(result.to(self.dtype))]


def _scatter_axis(grad, axis, in_len, scale):
    out_len = int(grad.shape[axis])
    idx = torch.arange(out_len, dtype=torch.float64, device=grad.device)
    src = torch.floor(idx / float(scale)).long().clamp(0, int(in_len) - 1)
    moved = grad.movedim(axis, -1).contiguous()
    lead = tuple(int(v) for v in moved.shape[:-1])
    flat = moved.reshape(-1, out_len)
    acc = torch.zeros(
        (flat.shape[0], int(in_len)), dtype=torch.float32, device=grad.device
    )
    acc.index_add_(-1, src, flat.to(torch.float32))
    return acc.reshape(*lead, int(in_len)).movedim(-1, axis).contiguous()


def _explicit_backward(grad_out, input_size, scales):
    orig_dtype = grad_out.dtype
    grad_f = grad_out.to(torch.float32)
    in_shape = [int(v) for v in _to_list(input_size)]
    spatial = [int(v) for v in grad_out.shape[2:]]
    _validate_scales(spatial, in_shape, scales)
    out = grad_f
    for i, axis in enumerate((2, 3, 4)):
        scale = float(spatial[i]) / float(in_shape[axis])
        out = _scatter_axis(out, axis, in_shape[axis], scale)
    return out.to(orig_dtype)


class _AclnnUpsampleNearest3dBackwardThirdParty:
    def __init__(
        self,
        outputSize,
        inputSize,
        scalesD=0.0,
        scalesH=0.0,
        scalesW=0.0,
        device=None,
        **kwargs,
    ):
        self.input_size = [int(v) for v in _to_list(inputSize)]
        self.scales = (float(scalesD), float(scalesH), float(scalesW))
        self.device = device or "cpu"

    def __call__(self, gradOut, **kwargs):
        grad = gradOut if torch.is_tensor(gradOut) else _to_torch(gradOut)
        grad = grad.detach().to(self.device)
        return [_explicit_backward(grad, self.input_size, self.scales)]


class _KernelUpsampleNearest3dGradThirdParty:
    def __init__(
        self,
        output_size=None,
        input_size=None,
        scales_d=0.0,
        scales_h=0.0,
        scales_w=0.0,
        device=None,
        **kwargs,
    ):
        self.input_size = [int(v) for v in _to_list(input_size)]
        self.scales = (float(scales_d), float(scales_h), float(scales_w))
        self.device = device or "cpu"

    def __call__(self, grad_output, **kwargs):
        grad = grad_output if torch.is_tensor(grad_output) else _to_torch(grad_output)
        grad = grad.detach().to(self.device)
        return [_explicit_backward(grad, self.input_size, self.scales)]


_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L0"},
    "float16": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
}


class AclnnUpsampleNearest3dBackwardSpec:
    golden = _AclnnUpsampleNearest3dBackwardGolden
    third_party = {"torch": _AclnnUpsampleNearest3dBackwardThirdParty}
    tolerance = _TOLERANCE


class KernelUpsampleNearest3dGradSpec:
    golden = _KernelUpsampleNearest3dGradGolden
    third_party = {"torch": _KernelUpsampleNearest3dGradThirdParty}
    tolerance = _TOLERANCE


class TorchUpsampleNearest3dBackwardE2ETestSpec:
    """``torch.ops.aten.upsample_nearest3d_backward(grad_output,
    output_size, input_size, scales_d, scales_h, scales_w)``."""

    def golden(
        grad_output,
        output_size,
        input_size,
        scales_d=0.0,
        scales_h=0.0,
        scales_w=0.0,
        **kwargs,
    ):
        g = (
            grad_output.detach().cpu().to(torch.float32)
            if torch.is_tensor(grad_output)
            else _to_torch(grad_output).to(torch.float32)
        )
        out_dhw = [int(v) for v in _to_list(output_size)]
        in_shape = [int(v) for v in _to_list(input_size)]
        sd, sh, sw = float(scales_d), float(scales_h), float(scales_w)
        _validate_scales(out_dhw, in_shape, (sd, sh, sw))
        return [
            torch.ops.aten.upsample_nearest3d_backward(g, out_dhw, in_shape, sd, sh, sw)
        ]

    class _E2EThirdParty:
        def __init__(
            self,
            output_size=None,
            input_size=None,
            scales_d=0.0,
            scales_h=0.0,
            scales_w=0.0,
            device=None,
            **kwargs,
        ):
            self.in_shape = [int(v) for v in _to_list(input_size)]
            self.scales = (float(scales_d), float(scales_h), float(scales_w))
            self.device = device or "cpu"

        def __call__(self, grad_output, **kwargs):
            g = grad_output if torch.is_tensor(grad_output) else _to_torch(grad_output)
            g = g.detach().to(self.device)
            return [_explicit_backward(g, self.in_shape, self.scales)]

    third_party = {"torch": _E2EThirdParty}
    tolerance = {
        "float32": {"standard": "mix_tolerance"},
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
    }
