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

"""UpsampleNearestExact3dGrad golden spec for TTK.

Reference implementation mirrors the ATK golden: autograd of
``torch.nn.functional.interpolate(..., mode="nearest-exact")``, yielding
gradInput of shape input_size from gradOut of shape
(N, C, output_size[0], output_size[1], output_size[2]).

Golden classes split __init__ (attribute parsing, validation and data
conversion) from __call__ (operator computation flow).
"""

import numpy as np
import torch
import torch.nn.functional as F

__spec__ = {
    "aclnnUpsampleNearestExact3dBackward": "AclnnUpsampleNearestExact3dBackwardSpec",
    "upsample_nearest_exact3d_grad": "KernelUpsampleNearestExact3dGradSpec",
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


def _compute(grad_out, output_size, input_size):
    grad = _to_torch(grad_out)
    orig_dtype = grad.dtype
    in_shape = [int(v) for v in _to_list(input_size)]
    out_dhw = [int(v) for v in _to_list(output_size)]
    x = torch.zeros(in_shape, dtype=torch.float32, requires_grad=True)
    y = F.interpolate(x, size=out_dhw, mode="nearest-exact")
    y.backward(grad.detach().to(device="cpu", dtype=torch.float32).contiguous())
    return x.grad.to(orig_dtype)


class _AclnnUpsampleNearestExact3dBackwardGolden:
    def __init__(
        self, outputSize, inputSize, scalesD=0.0, scalesH=0.0, scalesW=0.0, **kwargs
    ):
        del scalesD, scalesH, scalesW
        self.out_dhw = [int(v) for v in _to_list(outputSize)]
        self.in_shape = [int(v) for v in _to_list(inputSize)]

    def __call__(self, gradOut, **kwargs):
        return [_compute(gradOut, self.out_dhw, self.in_shape)]


class _KernelUpsampleNearestExact3dGradGolden:
    def __init__(
        self, grad_output, input_size, output_size=None, scales=None, **kwargs
    ):
        del scales
        self.grad_out = _to_torch(grad_output)
        self.in_shape = [int(v) for v in _to_list(input_size)]
        out_dhw = (
            [int(v) for v in _to_list(output_size)] if output_size is not None else []
        )
        if not out_dhw or all(v == 0 for v in out_dhw):
            out_dhw = list(self.grad_out.shape[2:])
        self.out_dhw = out_dhw

    def __call__(self, **kwargs):
        result = _compute(self.grad_out, self.out_dhw, self.in_shape)
        return [_from_torch(result)]


_TOLERANCE = {
    "float32": {"standard": "binary_equal"},
    "float16": {"standard": "binary_equal"},
    "bfloat16": {"standard": "binary_equal"},
}


class AclnnUpsampleNearestExact3dBackwardSpec:
    golden = _AclnnUpsampleNearestExact3dBackwardGolden
    tolerance = _TOLERANCE


class KernelUpsampleNearestExact3dGradSpec:
    golden = _KernelUpsampleNearestExact3dGradGolden
    tolerance = _TOLERANCE
