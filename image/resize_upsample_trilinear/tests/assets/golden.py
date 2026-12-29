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

"""ACLNN golden for aclnnUpsampleTrilinear3d (forward trilinear resize, NCDHW).

golden 用 ``@staticmethod``（按 param-plan 位置绑定，兼容 C 头入参名 ``self``）直调
``torch.ops.aten.upsample_trilinear3d``；third_party 用手写坐标 + 三轴 lerp（与 ATen
独立），供 cross_check 交叉校验。third_party 的 ``__call__`` 实例槽改名 ``impl``，
把 ``self`` 让给输入形参（xpu/binding 的 self 名输入位置送达语义）。
"""

import numpy as np
import torch

__spec__ = {
    "aclnnUpsampleTrilinear3d": "UpsampleTrilinear3dTestSpec",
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


def _trilinear_ref(x, out_dhw, align_corners):
    """手写 trilinear：坐标 + 三轴 lerp（与 ATen 独立，作为 cross_check 三方标杆）。"""
    id_, ih, iw = int(x.shape[2]), int(x.shape[3]), int(x.shape[4])
    od, oh, ow = out_dhw
    dev = x.device

    def _axis(in_size, out_size):
        if align_corners:
            scale = (in_size - 1.0) / (out_size - 1.0) if out_size > 1 else 0.0
            src = torch.arange(out_size, dtype=torch.float32, device=dev) * scale
        else:
            scale = in_size / float(out_size) if out_size > 0 else 1.0
            src = (
                torch.arange(out_size, dtype=torch.float32, device=dev) + 0.5
            ) * scale - 0.5
            src = src.clamp(min=0.0)
        s0 = src.floor().long().clamp(0, in_size - 1)
        s1 = (s0 + 1).clamp(0, in_size - 1)
        frac = (src - s0.float()).clamp(0.0, 1.0)
        return s0, s1, frac

    def _interp_axis(t, axis, s0, s1, frac):
        moved = t.movedim(axis, -1)
        t0 = moved[..., s0]
        t1 = moved[..., s1]
        return (t0 + (t1 - t0) * frac).movedim(-1, axis)

    d0, d1, fd = _axis(id_, od)
    h0, h1, fh = _axis(ih, oh)
    w0, w1, fw = _axis(iw, ow)
    y = _interp_axis(x, 2, d0, d1, fd)
    y = _interp_axis(y, 3, h0, h1, fh)
    y = _interp_axis(y, 4, w0, w1, fw)
    return y


class _UpsampleTrilinear3dThirdParty:
    def __init__(
        self,
        outputSize,
        alignCorners=False,
        scalesD=0.0,
        scalesH=0.0,
        scalesW=0.0,
        device=None,
        **kwargs,
    ):
        self.out_dhw = [int(v) for v in _to_list(outputSize)]
        self.align_corners = bool(alignCorners)
        self.device = device or "cpu"

    def __call__(impl, self, **kwargs):
        t = self if torch.is_tensor(self) else _to_torch(self)
        t = t.detach().to(impl.device).contiguous()
        orig = t.dtype
        if orig in (torch.float16, torch.bfloat16):
            t = t.to(torch.float32)
        y = _trilinear_ref(t, impl.out_dhw, impl.align_corners)
        return [y.to(orig)]


_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L0"},
    "float16": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
}


class UpsampleTrilinear3dTestSpec:
    @staticmethod
    def golden(
        self,
        outputSize,
        alignCorners=False,
        scalesD=0.0,
        scalesH=0.0,
        scalesW=0.0,
        out=None,
        **kwargs,
    ):
        t = self.detach().cpu() if torch.is_tensor(self) else _to_torch(self)
        if t.dim() != 5:
            raise ValueError(
                f"aclnnUpsampleTrilinear3d expects 5-D NCDHW, got {tuple(t.shape)}"
            )
        osz = [int(v) for v in _to_list(outputSize)]
        orig = t.dtype
        if orig in (torch.float16, torch.bfloat16):
            t = t.to(torch.float32)
        ac = bool(alignCorners)
        y = torch.ops.aten.upsample_trilinear3d(
            t,
            osz,
            ac,
            None if ac else _opt_scale(scalesD),
            None if ac else _opt_scale(scalesH),
            None if ac else _opt_scale(scalesW),
        )
        y = y.to(orig)
        return [_from_torch(y) if not torch.is_tensor(self) else y]

    third_party = {"torch": _UpsampleTrilinear3dThirdParty}
    tolerance = _TOLERANCE
