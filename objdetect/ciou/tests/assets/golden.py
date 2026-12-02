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

"""CIoU Ascend950 RegBase golden (align kernel): promote to fp32, alpha eps
1e-7(fp16)/1e-16(fp32), ManualAtan 5/7-term Min; branch at tan(pi/8).
"""

from __future__ import annotations

import math

import numpy as np
import torch

__golden__ = {
    "kernel": {"ciou": "ciou_golden"},
}


def _manual_atan(x: torch.Tensor) -> torch.Tensor:
    def do_taylor(t: torch.Tensor) -> torch.Tensor:
        square = t * t
        res = t.new_full((), 1.0 / 9)
        for coef in (-1.0 / 7, 1.0 / 5, -1.0 / 3, 1.0):
            res = res * square + coef
        res = res * t
        x2 = ((t - 0.41421356) / (t * 0.41421356 + 1)).abs()
        square2 = x2 * x2
        res_new = t.new_full((), 1.0 / 13)
        for coef in (-1.0 / 11, 1.0 / 9, -1.0 / 7, 1.0 / 5, -1.0 / 3, 1.0):
            res_new = res_new * square2 + coef
        res_new = res_new * x2 + 0.39269908
        return torch.minimum(res, res_new)

    return torch.minimum(
        do_taylor(x), do_taylor(((x - 1) / (x + 1)).abs()) + 0.78539816
    )


def ciou_golden(
    bboxes,
    gtboxes,
    *,
    trans=False,
    is_cross=False,
    mode="iou",
    atan_sub_flag=True,
    **kwargs,
):
    """
    Golden for CIoU.

    Args:
        bboxes: np.ndarray [4, N]
        gtboxes: np.ndarray [4, N] (is_cross=false only)
        trans: True=xywh, False=xyxy
        is_cross: must be False for current Ascend950 path
        mode: "iou" or "iof"
        atan_sub_flag: must be True for current Ascend950 path

    Returns:
        overlap: [1, N]
        atan_sub: [1, N]
    """
    if is_cross:
        raise ValueError("ciou_golden currently supports is_cross=False only")
    if not atan_sub_flag:
        raise ValueError("ciou_golden currently supports atan_sub_flag=True only")

    out_dtype = np.dtype(bboxes.dtype)
    b = torch.from_numpy(np.asarray(bboxes).astype(np.float32, copy=False))
    g = torch.from_numpy(np.asarray(gtboxes).astype(np.float32, copy=False))
    box1 = b.T
    box2 = g.T
    if trans:
        (x1, y1, w1, h1) = box1.chunk(4, -1)
        (x2, y2, w2, h2) = box2.chunk(4, -1)
        b1_x1, b1_x2 = x1 - w1 / 2, x1 + w1 / 2
        b1_y1, b1_y2 = y1 - h1 / 2, y1 + h1 / 2
        b2_x1, b2_x2 = x2 - w2 / 2, x2 + w2 / 2
        b2_y1, b2_y2 = y2 - h2 / 2, y2 + h2 / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)

    w1 = b1_x2 - b1_x1
    h1 = b1_y2 - b1_y1 + 1e-9
    w2 = b2_x2 - b2_x1
    h2 = b2_y2 - b2_y1 + 1e-9
    s1 = (w1 + 1e-16) * (h1 + 1e-16)
    s2 = (w2 + 1e-16) * (h2 + 1e-16)
    w_div_h1 = torch.clamp(w1 / (h1 + 1e-9), max=10000)
    w_div_h2 = torch.clamp(w2 / (h2 + 1e-9), max=10000)
    inter = (torch.minimum(b1_x2, b2_x2) - torch.maximum(b1_x1, b2_x1)).clamp(min=0) * (
        torch.minimum(b1_y2, b2_y2) - torch.maximum(b1_y1, b2_y1) + 1e-9
    ).clamp(min=0)
    cw = torch.maximum(b1_x2, b2_x2) - torch.minimum(b1_x1, b2_x1)
    ch = torch.maximum(b1_y2, b2_y2) - torch.minimum(b1_y1, b2_y1)
    c2 = cw * cw + ch * ch + 1e-16
    rho2 = (
        (b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 + (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2
    ) * 0.25
    atan_sub = _manual_atan(w_div_h2) - _manual_atan(w_div_h1)
    v = atan_sub.pow(2) * (4.0 / (math.pi**2))
    union = (s1 + s2 - inter) if mode == "iou" else s2
    iou = inter / union
    alpha_eps = 1e-7 if out_dtype == np.float16 else 1e-16
    alpha = v / (v - iou + 1.0 + alpha_eps)
    overlap = (iou - rho2 / c2 - alpha * v).T.contiguous()
    atan_out = atan_sub.T.contiguous()

    overlap_np = overlap.numpy().astype(out_dtype, copy=False)
    atan_np = atan_out.numpy().astype(out_dtype, copy=False)
    return overlap_np, atan_np
