#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""col2im（Col2im / aclnnIm2colBackward）在 Kernel 与 ACLNN 测试路径下的 golden。

功能：实现 Im2col 的反向映射（Col2Im），将按滑窗展开的 gradOutput 重排为
inputSize 指定的梯度张量；多个滑窗映射到同一输出位置时对相应元素求和。
这一语义与 torch 的 ``F.fold`` 完全一致（fold 即 col2im），因此 golden 与
third_party 共用 ``_fold_core`` 计算核心，禁止裸 numpy 计算。

Kernel 入口（Col2im）参数与 col2im_def.cpp 一致：
    grad_out   - [N, C, kH*kW, L]（4D，arch35 tiling/infershape 强制 4 维；
                 与 aclnnIm2colBackward 内部 Reshape 后送 kernel 的布局一致，
                 即 torch fold 输入 [N, C*kH*kW, L] 的连续 reshape）
    output_size - 值依赖 int32 张量 [H, W]（CSV 里以 attributes 填值，positional 传入）
    属性 kernel_size / dilation / padding / stride（ListInt）
ACLNN 入口（aclnnIm2colBackward）参数与 aclnn_im2col_backward.h 一致：
    gradOutput / inputSize / kernelSize / dilation / padding / stride / out
    gradOutput 为 2D [C*kH*kW, L] 或 3D [N, C*kH*kW, L]（公开接口约定）
"""

__spec__ = {
    "col2im": "Col2imTestSpec",
    "aclnnIm2colBackward": "AclnnIm2colBackwardTestSpec",
    "torch.ops.aten.col2im": "TorchCol2imTestSpec",
}

import numpy as np
import torch
import torch.nn.functional as F


def _is_bf16_dtype(dtype):
    if getattr(dtype, "name", str(dtype)) == "bfloat16":
        return True
    return getattr(dtype, "kind", None) == "V" and getattr(dtype, "itemsize", None) == 2


def _numpy_to_torch(array):
    if _is_bf16_dtype(array.dtype):
        return torch.from_numpy(np.ascontiguousarray(array).view(np.int16)).view(
            torch.bfloat16
        )
    return torch.from_numpy(np.ascontiguousarray(array))


def _torch_to_numpy(tensor, dtype):
    tensor = tensor.detach().cpu()
    if _is_bf16_dtype(dtype):
        return (
            tensor.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(dtype)
        )
    return tensor.numpy().astype(dtype, copy=False)


def _as_int(v):
    if torch.is_tensor(v):
        v = v.detach().cpu().numpy()
    return int(np.asarray(v).reshape(-1)[0])


def _as_pair(v):
    return (_as_int(v[0]), _as_int(v[1]))


def _fold_core(grad_out, output_size, kernel_size, dilation, padding, stride):
    """纯 torch 计算：col2im = F.fold（im2col 反向映射），golden 与 third_party 共用。

    支持三种输入布局：
      - 4D [N, C, kH*kW, L]（Kernel 原生入口）：连续 reshape 为 [N, C*kH*kW, L] 后 fold
      - 3D [N, C*kH*kW, L]（ACLNN 入口带 batch）：直接 fold
      - 2D [C*kH*kW, L]（ACLNN 入口无 batch）：补 batch 维 fold 后压缩回去
    """
    x = grad_out
    squeeze = x.dim() == 2
    if squeeze:
        x = x.unsqueeze(0)
    if x.dim() == 4:
        n, c, k, length = x.shape
        x = x.reshape(n, c * k, length)
    out = F.fold(
        x,
        output_size=output_size,
        kernel_size=kernel_size,
        dilation=dilation,
        padding=padding,
        stride=stride,
    )
    if squeeze:
        out = out.squeeze(0)
    return out


class Col2imTestSpec:
    """Kernel 流程 — golden 收到 numpy.ndarray，third_party 收到 torch.Tensor。"""

    def golden(
        grad_out,
        output_size,
        *,
        kernel_size,
        dilation,
        padding,
        stride,
        **kwargs,
    ):
        t = _numpy_to_torch(grad_out)
        out = _fold_core(
            t,
            _as_pair(output_size),
            _as_pair(kernel_size),
            _as_pair(dilation),
            _as_pair(padding),
            _as_pair(stride),
        )
        return [_torch_to_numpy(out, grad_out.dtype)]

    class ThirdPartyImpl:
        """torch vendor 小算子拼接；__init__ 预处理属性，__call__ 只做计算。"""

        def __init__(
            self,
            grad_out,
            output_size,
            *,
            kernel_size,
            dilation,
            padding,
            stride,
            **kwargs,
        ):
            self.output_size = _as_pair(output_size)
            self.kernel_size = _as_pair(kernel_size)
            self.dilation = _as_pair(dilation)
            self.padding = _as_pair(padding)
            self.stride = _as_pair(stride)

        def __call__(self, grad_out, output_size, **kwargs):
            return [
                _fold_core(
                    grad_out,
                    self.output_size,
                    self.kernel_size,
                    self.dilation,
                    self.padding,
                    self.stride,
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class AclnnIm2colBackwardTestSpec:
    """ACLNN 流程 — golden 与 third_party 均收到 torch.Tensor。"""

    def golden(
        gradOutput,
        inputSize,
        kernelSize,
        dilation,
        padding,
        stride,
        out=None,
        **kwargs,
    ):
        t = gradOutput.detach().cpu() if torch.is_tensor(gradOutput) else gradOutput
        return [
            _fold_core(
                t,
                _as_pair(inputSize),
                _as_pair(kernelSize),
                _as_pair(dilation),
                _as_pair(padding),
                _as_pair(stride),
            )
        ]

    class ThirdPartyImpl:
        def __init__(
            self,
            inputSize,
            kernelSize,
            dilation,
            padding,
            stride,
            **kwargs,
        ):
            self.inputSize = _as_pair(inputSize)
            self.kernelSize = _as_pair(kernelSize)
            self.dilation = _as_pair(dilation)
            self.padding = _as_pair(padding)
            self.stride = _as_pair(stride)

        def __call__(self, gradOutput, out=None, **kwargs):
            return [
                _fold_core(
                    gradOutput,
                    self.inputSize,
                    self.kernelSize,
                    self.dilation,
                    self.padding,
                    self.stride,
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class TorchCol2imTestSpec:
    """torch.ops.aten.col2im E2E 流程 — golden 收到 CPU torch.Tensor。"""

    def golden(
        grad_output,
        output_size,
        kernel_size,
        dilation,
        padding,
        stride,
        **kwargs,
    ):
        out = _fold_core(
            grad_output,
            _as_pair(output_size),
            _as_pair(kernel_size),
            _as_pair(dilation),
            _as_pair(padding),
            _as_pair(stride),
        )
        return [out]

    class ThirdPartyImpl:
        def __init__(
            self,
            output_size,
            kernel_size,
            dilation,
            padding,
            stride,
            **kwargs,
        ):
            self.output_size = _as_pair(output_size)
            self.kernel_size = _as_pair(kernel_size)
            self.dilation = _as_pair(dilation)
            self.padding = _as_pair(padding)
            self.stride = _as_pair(stride)

        def __call__(self, grad_output, **kwargs):
            return [
                _fold_core(
                    grad_output,
                    self.output_size,
                    self.kernel_size,
                    self.dilation,
                    self.padding,
                    self.stride,
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
