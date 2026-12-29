#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""ACLNN golden for aclnnUpsampleBilinear2dAABackward (backward of 2D bilinear antialias).

golden 直调 ``torch.ops.aten._upsample_bilinear2d_aa_backward``；third_party 用手写
AA 三角形滤波正向 + autograd 反传（与 ATen 独立），供 cross_check 交叉校验。
"""

import numpy as np
import torch

__spec__ = {
    "aclnnUpsampleBilinear2dAABackward": "UpsampleBilinear2dAABackwardTestSpec",
    "upsample_bilinear2d_aa_backward": "KernelUpsampleBilinear2dAABackwardTestSpec",
    "torch.ops.aten._upsample_bilinear2d_aa_backward": "TorchUpsampleBilinear2dAABackwardE2ETestSpec",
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

        return tensor.view(torch.uint16).cpu().numpy().view(bfloat16)
    return tensor.cpu().numpy()


def _to_list(value):
    if isinstance(value, torch.Tensor):
        return value.reshape(-1).tolist()
    if isinstance(value, np.ndarray):
        return value.reshape(-1).tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _opt_scale(v):
    """acl OUT/IN scale -> ATen Optional[float]; <=0 表示未指定。"""
    if v is None:
        return None
    s = float(v.reshape(-1)[0]) if torch.is_tensor(v) else float(v)
    return s if s > 0.0 else None


def _aa_triangle(x):
    """AA 三角形滤波核 w(x)=max(0, 1-|x|)。"""
    return np.maximum(0.0, 1.0 - np.abs(np.asarray(x, dtype=np.float64)))


def _aa_scale(in_size, out_size, align_corners, s):
    """AA in/out scale（attr 的 scales 为 OUT/IN，>0 时取倒数）。"""
    if align_corners:
        return (in_size - 1.0) / (out_size - 1.0) if out_size > 1 else 0.0
    if s is not None and s > 0:
        return 1.0 / float(s)
    if in_size == out_size:
        return 1.0
    return in_size / float(out_size)


def _aa_axis_tables(in_size, out_size, align_corners, s):
    """逐输出点生成 (源索引, 归一化权重) 稀疏表。"""
    scale = _aa_scale(in_size, out_size, align_corners, s)
    support = 2.0 * scale if scale >= 1.0 else 2.0
    invscale = 1.0 / scale if scale > 1.0 else 1.0
    max_interp = int(np.ceil(support)) * 2 + 1
    tables = []
    for dst in range(out_size):
        center = (dst + 0.5) * scale
        x_min = max(0, int(np.floor(center + 0.5 - support)))
        x_max = min(in_size, int(np.floor(center + 0.5 + support)))
        count = max(0, min(x_max - x_min, max_interp))
        if count <= 0:
            tables.append((np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)))
            continue
        idx = np.arange(x_min, x_min + count)
        w = _aa_triangle((idx + 0.5 - center) * invscale)
        total = w.sum()
        if total != 0.0:
            w = w / total
        tables.append((idx, w.astype(np.float64)))
    return tables


def _aa_forward(x, out_h, out_w, align_corners, s_h, s_w):
    """手写 AA bilinear 正向（可分离两次 matmul），x 为 (N, C, ih, iw) float。"""
    n, c, ih, iw = x.shape
    xt = x.to(torch.float64)

    def _dense(tables, in_size, out_size):
        m = torch.zeros((out_size, in_size), dtype=torch.float64)
        for dst, (idx, w) in enumerate(tables):
            if idx.size:
                m[dst, torch.from_numpy(np.ascontiguousarray(idx))] = torch.from_numpy(
                    np.ascontiguousarray(w)
                )
        return m

    ww = _dense(_aa_axis_tables(iw, out_w, align_corners, s_w), iw, out_w)
    wh = _dense(_aa_axis_tables(ih, out_h, align_corners, s_h), ih, out_h)
    mid = torch.matmul(xt, ww.transpose(0, 1))  # (N, C, ih, ow)
    return torch.matmul(wh, mid)  # (N, C, oh, ow)


class _UpsampleBilinear2dAABackwardGolden:
    def __init__(
        self,
        gradOutput,
        outputSize,
        inputSize,
        alignCorners=False,
        scalesH=0.0,
        scalesW=0.0,
        **kwargs,
    ):
        t = gradOutput if torch.is_tensor(gradOutput) else _to_torch(gradOutput)
        self.go = t.detach().cpu().contiguous()
        self.dtype = self.go.dtype
        if self.dtype in (torch.float16, torch.bfloat16):
            self.go = self.go.to(torch.float32)
        self.out_hw = [int(v) for v in _to_list(outputSize)]
        self.in_shape = [int(v) for v in _to_list(inputSize)]
        self.align_corners = bool(alignCorners)
        self.scales = (float(scalesH), float(scalesW))

    def __call__(self, **kwargs):
        ac = self.align_corners
        gx = torch.ops.aten._upsample_bilinear2d_aa_backward(
            self.go,
            self.out_hw,
            self.in_shape,
            ac,
            None if ac else _opt_scale(self.scales[0]),
            None if ac else _opt_scale(self.scales[1]),
        )
        return [gx.to(self.dtype)]


class _UpsampleBilinear2dAABackwardThirdParty:
    def __init__(
        self,
        outputSize,
        inputSize,
        alignCorners=False,
        scalesH=0.0,
        scalesW=0.0,
        device=None,
        **kwargs,
    ):
        self.out_hw = [int(v) for v in _to_list(outputSize)]
        self.in_shape = [int(v) for v in _to_list(inputSize)]
        self.align_corners = bool(alignCorners)
        self.scales = (float(scalesH), float(scalesW))
        self.device = device or "cpu"

    def __call__(self, gradOutput, **kwargs):
        go = gradOutput if torch.is_tensor(gradOutput) else _to_torch(gradOutput)
        go = go.detach().to(self.device)
        orig = go.dtype
        if orig in (torch.float16, torch.bfloat16):
            go = go.to(torch.float32)
        oh, ow = self.out_hw
        x = torch.zeros(
            self.in_shape, dtype=go.dtype, requires_grad=True, device=go.device
        ).contiguous()
        y = _aa_forward(x, oh, ow, self.align_corners, self.scales[0], self.scales[1])
        (gx,) = torch.autograd.grad(
            y.view_as(go) if tuple(y.shape) == tuple(go.shape) else y,
            x,
            grad_outputs=go,
        )
        return [gx.to(orig)]


_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L0"},
    "float16": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
}


class UpsampleBilinear2dAABackwardTestSpec:
    golden = _UpsampleBilinear2dAABackwardGolden
    third_party = {"torch": _UpsampleBilinear2dAABackwardThirdParty}
    tolerance = _TOLERANCE


class _KernelUpsampleBilinear2dAABackwardGolden:
    def __init__(
        self,
        grad_output,
        output_size=None,
        input_size=None,
        align_corners=False,
        scales_h=0.0,
        scales_w=0.0,
        **kwargs,
    ):
        t = grad_output if torch.is_tensor(grad_output) else _to_torch(grad_output)
        self.go = t.detach().cpu().contiguous()
        self.dtype = self.go.dtype
        if self.dtype in (torch.float16, torch.bfloat16):
            self.go = self.go.to(torch.float32)
        self.in_shape = [int(v) for v in _to_list(input_size)]
        out = [int(v) for v in _to_list(output_size)] if output_size is not None else []
        if not out or all(v == 0 for v in out):
            out = list(self.go.shape[2:])
        self.out_hw = out
        self.align_corners = bool(align_corners)
        self.scales = (float(scales_h), float(scales_w))

    def __call__(self, **kwargs):
        ac = self.align_corners
        gx = torch.ops.aten._upsample_bilinear2d_aa_backward(
            self.go,
            self.out_hw,
            self.in_shape,
            ac,
            None if ac else _opt_scale(self.scales[0]),
            None if ac else _opt_scale(self.scales[1]),
        )
        return [_from_torch(gx.to(self.dtype))]


class _KernelUpsampleBilinear2dAABackwardThirdParty:
    def __init__(
        self,
        output_size=None,
        input_size=None,
        align_corners=False,
        scales_h=0.0,
        scales_w=0.0,
        device=None,
        **kwargs,
    ):
        self.in_shape = [int(v) for v in _to_list(input_size)]
        self.align_corners = bool(align_corners)
        self.scales = (float(scales_h), float(scales_w))
        self.device = device or "cpu"
        out = [int(v) for v in _to_list(output_size)] if output_size is not None else []
        self.out_hw = out if out and not all(v == 0 for v in out) else []

    def __call__(self, grad_output, **kwargs):
        go = grad_output if torch.is_tensor(grad_output) else _to_torch(grad_output)
        go = go.detach().to(self.device)
        orig = go.dtype
        if orig in (torch.float16, torch.bfloat16):
            go = go.to(torch.float32)
        oh, ow = self.out_hw or list(go.shape[2:])
        x = torch.zeros(
            self.in_shape, dtype=go.dtype, requires_grad=True, device=go.device
        ).contiguous()
        y = _aa_forward(x, oh, ow, self.align_corners, self.scales[0], self.scales[1])
        (gx,) = torch.autograd.grad(
            y.view_as(go) if tuple(y.shape) == tuple(go.shape) else y,
            x,
            grad_outputs=go,
        )
        return [gx.to(orig)]


class KernelUpsampleBilinear2dAABackwardTestSpec:
    golden = _KernelUpsampleBilinear2dAABackwardGolden
    third_party = {"torch": _KernelUpsampleBilinear2dAABackwardThirdParty}
    tolerance = _TOLERANCE


class TorchUpsampleBilinear2dAABackwardE2ETestSpec:
    """``torch.ops.aten._upsample_bilinear2d_aa_backward(grad_output,
    output_size, input_size, align_corners, scales_h, scales_w)``."""

    def golden(
        grad_output,
        output_size,
        input_size,
        align_corners=False,
        scales_h=0.0,
        scales_w=0.0,
        **kwargs,
    ):
        t = grad_output if torch.is_tensor(grad_output) else _to_torch(grad_output)
        orig = t.dtype
        g = t.detach().cpu().contiguous()
        if orig in (torch.float16, torch.bfloat16):
            g = g.to(torch.float32)
        out_hw = [int(v) for v in _to_list(output_size)]
        in_shape = [int(v) for v in _to_list(input_size)]
        ac = bool(align_corners)
        r = torch.ops.aten._upsample_bilinear2d_aa_backward(
            g,
            out_hw,
            in_shape,
            ac,
            None if ac else _opt_scale(scales_h),
            None if ac else _opt_scale(scales_w),
        )
        return [_from_torch(r.to(orig))]

    third_party = {"torch": _KernelUpsampleBilinear2dAABackwardThirdParty}
    tolerance = _TOLERANCE
