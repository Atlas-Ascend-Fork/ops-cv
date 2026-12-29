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

"""ACLNN golden for aclnnUpsampleBicubic2dAAGrad (backward of 2D bicubic antialias).

golden 通过对 ``torch.ops.aten._upsample_bicubic2d_aa`` 做 autograd；third_party 用手写
Keys 三次滤波（A=-0.5）正向 + autograd 反传（与 ATen 独立），供 cross_check 交叉校验。
"""

import numpy as np
import torch

__spec__ = {
    "aclnnUpsampleBicubic2dAAGrad": "UpsampleBicubic2dAAGradTestSpec",
}

_CUBIC_A = -0.5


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


def _w_keys(x, a=_CUBIC_A):
    """Keys 三次卷积核（PIL 兼容，A=-0.5）。"""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    out = np.zeros_like(ax)
    m1 = ax <= 1.0
    m2 = (ax > 1.0) & (ax < 2.0)
    out[m1] = (a + 2.0) * ax[m1] ** 3 - (a + 3.0) * ax[m1] ** 2 + 1.0
    out[m2] = a * ax[m2] ** 3 - 5.0 * a * ax[m2] ** 2 + 8.0 * a * ax[m2] - 4.0 * a
    return out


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
    """逐输出点生成 (源索引, 归一化权重) 稀疏表（Keys 核）。"""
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
        w = _w_keys((idx + 0.5 - center) * invscale)
        total = w.sum()
        if total != 0.0:
            w = w / total
        tables.append((idx, w.astype(np.float64)))
    return tables


def _aa_forward(x, out_h, out_w, align_corners, s_h, s_w):
    """手写 AA bicubic 正向（可分离两次 matmul），x 为 (N, C, ih, iw) float。"""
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


class _UpsampleBicubic2dAAGradGolden:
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
        x = torch.zeros(
            self.in_shape, dtype=self.go.dtype, requires_grad=True
        ).contiguous()
        y = torch.ops.aten._upsample_bicubic2d_aa(
            x,
            self.out_hw,
            ac,
            None if ac else _opt_scale(self.scales[0]),
            None if ac else _opt_scale(self.scales[1]),
        )
        (gx,) = torch.autograd.grad(
            y.view_as(self.go) if tuple(y.shape) == tuple(self.go.shape) else y,
            x,
            grad_outputs=self.go,
        )
        return [gx.to(self.dtype)]


class _UpsampleBicubic2dAAGradThirdParty:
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


class UpsampleBicubic2dAAGradTestSpec:
    golden = _UpsampleBicubic2dAAGradGolden
    third_party = {"torch": _UpsampleBicubic2dAAGradThirdParty}
    tolerance = _TOLERANCE
