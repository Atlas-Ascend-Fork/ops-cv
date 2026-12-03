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

import numpy as np
import torch

__spec__ = {"rotated_box_encode": "RotatedBoxEncodeTestSpec"}


def _compute(a, g, weight):
    ax0, ay0, ax1, ay1, aang = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    gx0, gy0, gx1, gy1, gang = g[:, 0], g[:, 1], g[:, 2], g[:, 3], g[:, 4]

    wa = torch.maximum(ax1 - ax0, torch.ones_like(ax1))
    ha = torch.maximum(ay1 - ay0, torch.ones_like(ay1))
    cxa = ax0 + wa * 0.5
    cya = ay0 + ha * 0.5

    wg = torch.maximum(gx1 - gx0, torch.ones_like(gx1))
    hg = torch.maximum(gy1 - gy0, torch.ones_like(gy1))
    cxg = gx0 + wg * 0.5
    cyg = gy0 + hg * 0.5

    wx, wy, ww, wh, wa_w = weight

    # tan-difference 恒等式保持不变：tan(θg)-tan(θa) = sin(Δθ)/(cosθg·cosθa)，
    # 消除 θg≈θa 时的灾难性抵消，近零输出仍保持相对精度。
    dx = (cxg - cxa) / wa * wx
    dy = (cyg - cya) / ha * wy
    # dw/dh 分段计算 ln(wg/wa)（issue #1521）：
    # - 近等/中段（|t| < 0.5，t=(wg-wa)/wa）：log1p(t)。该区间 wg-wa 由 Sterbenz
    #   引理保证精确，近零输出保持相对精度，与旧实现逐位一致。
    # - 远比例（|t| >= 0.5）：log(wg/wa)。FP32 大数减法可使 t 舍入为恰好 -1
    #   （如 wa=16777220、wg=1），令 log1p(-1) = -inf；直接求比值恒为正、结果有限。
    # clamp 仅作用于 where 未选中的 log1p 分支：该分支 t 可为 -1，导数 1/(1+t)
    # 无穷大，反向传播 0*inf=NaN 会污染梯度（TorchImpl 参与梯度对照）；
    # min=-0.5 在选中通道（t>-0.5）恒不激活，前向结果不变。
    diff_w = (wg - wa) / wa
    diff_h = (hg - ha) / ha
    near_w = torch.abs(diff_w) < 0.5
    near_h = torch.abs(diff_h) < 0.5
    dw = (
        torch.where(
            near_w, torch.log1p(torch.clamp(diff_w, min=-0.5)), torch.log(wg / wa)
        )
        * ww
    )
    dh = (
        torch.where(
            near_h, torch.log1p(torch.clamp(diff_h, min=-0.5)), torch.log(hg / ha)
        )
        * wh
    )

    aang_rad = aang * (np.pi / 180.0)
    gang_rad = gang * (np.pi / 180.0)
    dtheta = (
        torch.sin(gang_rad - aang_rad) / (torch.cos(gang_rad) * torch.cos(aang_rad))
    ) * wa_w

    return torch.stack([dx, dy, dw, dh, dtheta], dim=1)


class RotatedBoxEncodeTestSpec:
    """rotated_box_encode 算子测试规范

    将 anchor_box 与 gt_box 之间的几何偏差编码为 5 通道回归 delta (dx, dy, dw, dh, dθ)。
    输入输出均为 3D 张量 (B, 5, N)，5 通道按 corner form (x0, y0, x1, y1, θ_deg) 组织。
    golden 和 third_party 均用 torch 算子拼接实现，供 cross_check 交叉比对。
    """

    def golden(anchor_box, gt_box, *, weight=(1.0, 1.0, 1.0, 1.0, 1.0), **kwargs):
        x_dtype = anchor_box.dtype
        if anchor_box.size == 0:
            return [np.empty_like(anchor_box)]

        B, C, N = anchor_box.shape
        a = (
            torch.from_numpy(anchor_box.astype(np.float32))
            .permute(0, 2, 1)
            .reshape(B * N, C)
        )
        g = (
            torch.from_numpy(gt_box.astype(np.float32))
            .permute(0, 2, 1)
            .reshape(B * N, C)
        )
        w = [float(v) for v in weight]

        out = _compute(a, g, w)
        out = out.reshape(B, N, C).permute(0, 2, 1)
        return [out.numpy().astype(x_dtype)]

    class TorchImpl:
        """torch 算子拼接实现：用 torch.maximum + torch.log + torch.tan 拼接编码公式。"""

        def __init__(self, *, weight=(1.0, 1.0, 1.0, 1.0, 1.0), **kwargs):
            self.weight = [float(v) for v in weight]

        def __call__(self, anchor_box, gt_box, **kwargs):
            x_dtype = anchor_box.dtype
            B, C, N = anchor_box.shape
            a = anchor_box.to(torch.float32).permute(0, 2, 1).reshape(B * N, C)
            g = gt_box.to(torch.float32).permute(0, 2, 1).reshape(B * N, C)

            out = _compute(a, g, self.weight)
            out = out.reshape(B, N, C).permute(0, 2, 1)
            return [out.to(x_dtype)]

    third_party = {
        "torch": TorchImpl,
    }

    tolerance = {
        "float32": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
    }
