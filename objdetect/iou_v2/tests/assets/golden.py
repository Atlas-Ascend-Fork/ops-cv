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
"""IouV2 / aclnnIou 在 Kernel 与 ACLNN 测试路径下的 golden。

功能：对两个矩形框集合计算交并比（IoU）或前景交叉比（IoF）。计算公式（与
iou_v2_not_align_iou.h / iou_v2_align_iou.h 实现一致，eps 加到每个边长上）：

    area1 = (x1 - x0 + eps) * (y1 - y0 + eps)         # bBox 面积
    area2 = (x3 - x2 + eps) * (y3 - y2 + eps)         # gtBox 面积
    iw = max(min(x1, x3) + eps - max(x0, x2), 0)
    ih = max(min(y1, y3) + eps - max(y0, y2), 0)
    area3 = iw * ih
    IoU = area3 / (area1 + area2 - area3)
    IoF = area3 / area2

Kernel 原生入口（IouV2）的布局契约：
    aligned=False: bboxes [m, 4] / gtboxes [n, 4] -> overlap [n, m]（转置输出）
    aligned=True : bboxes [4, m] / gtboxes [4, n] -> overlap [n, 1]（m == n）
ACLNN 入口（aclnnIou）的布局契约（公开接口）：
    bBoxes [m, 4] / gtBoxes [n, 4] -> overlap [m, n]（aligned=False）或 [m, 1]（aligned=True）
"""

__spec__ = {
    "iou_v2": "IouV2TestSpec",
    "aclnnIou": "AclnnIouTestSpec",
    "torch_npu.npu_iou": "TorchNpuIouTestSpec",
}

import numpy as np
import torch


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


def _iou_pairs(b, g, mode, eps):
    """逐对计算：b/g 形状 [N, 4]，返回 [N, 1]。"""
    area_b = (b[..., 2] - b[..., 0] + eps) * (b[..., 3] - b[..., 1] + eps)
    area_g = (g[..., 2] - g[..., 0] + eps) * (g[..., 3] - g[..., 1] + eps)
    iw = torch.clamp(
        torch.minimum(b[..., 2], g[..., 2]) + eps - torch.maximum(b[..., 0], g[..., 0]),
        min=0.0,
    )
    ih = torch.clamp(
        torch.minimum(b[..., 3], g[..., 3]) + eps - torch.maximum(b[..., 1], g[..., 1]),
        min=0.0,
    )
    inter = iw * ih
    if mode == "iof":
        out = inter / area_g
    elif mode == "iou":
        out = inter / (area_b + area_g - inter)
    else:
        raise ValueError(f"unsupported mode {mode!r} (expected 'iou'/'iof')")
    return out.unsqueeze(-1)


def _iou_matrix(b, g, mode, eps):
    """b [m, 4] / g [n, 4] -> [m, n]，位置 (i, j) = IoU(b[i], g[j])。"""
    area_b = (b[:, 2] - b[:, 0] + eps) * (b[:, 3] - b[:, 1] + eps)  # [m]
    area_g = (g[:, 2] - g[:, 0] + eps) * (g[:, 3] - g[:, 1] + eps)  # [n]
    iw = torch.clamp(
        torch.minimum(b[:, 2][:, None], g[:, 2][None, :])
        + eps
        - torch.maximum(b[:, 0][:, None], g[:, 0][None, :]),
        min=0.0,
    )
    ih = torch.clamp(
        torch.minimum(b[:, 3][:, None], g[:, 3][None, :])
        + eps
        - torch.maximum(b[:, 1][:, None], g[:, 1][None, :]),
        min=0.0,
    )
    inter = iw * ih
    if mode == "iof":
        out = inter / area_g[None, :]
    elif mode == "iou":
        out = inter / (area_b[:, None] + area_g[None, :] - inter)
    else:
        raise ValueError(f"unsupported mode {mode!r} (expected 'iou'/'iof')")
    return out


class IouV2TestSpec:
    """Kernel 原生入口 — golden 收到 numpy.ndarray。"""

    def golden(bboxes, gtboxes, *, mode="iou", eps=1.0, aligned=False, **kwargs):
        b = _numpy_to_torch(bboxes)
        g = _numpy_to_torch(gtboxes)
        if aligned:
            # 原生 [4, m] / [4, n] 转置布局 -> [n, 1]
            out = _iou_pairs(b.t().contiguous(), g.t().contiguous(), mode, float(eps))
        else:
            # 原生 [m, 4] / [n, 4] -> [n, m] 转置输出
            out = _iou_matrix(b, g, mode, float(eps)).t().contiguous()
        return [_torch_to_numpy(out, bboxes.dtype)]

    class ThirdPartyImpl:
        def __init__(self, *, mode="iou", eps=1.0, aligned=False, **kwargs):
            self.mode = _parse_iou_mode(mode)
            self.eps = float(eps)
            self.aligned = bool(aligned)

        def __call__(self, bboxes, gtboxes, **kwargs):
            b = bboxes if torch.is_tensor(bboxes) else _numpy_to_torch(bboxes)
            g = gtboxes if torch.is_tensor(gtboxes) else _numpy_to_torch(gtboxes)
            if self.aligned:
                out = _iou_pairs(
                    b.t().contiguous(), g.t().contiguous(), self.mode, self.eps
                )
            else:
                out = _iou_matrix(b, g, self.mode, self.eps).t().contiguous()
            return [out]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class AclnnIouTestSpec:
    """ACLNN 公开入口 — golden / third_party 收到 torch.Tensor。"""

    def golden(
        bBoxes, gtBoxes, mode="iou", eps=1.0, aligned=False, overlap=None, **kwargs
    ):
        b = bBoxes.detach().cpu() if torch.is_tensor(bBoxes) else bBoxes
        g = gtBoxes.detach().cpu() if torch.is_tensor(gtBoxes) else gtBoxes
        if aligned:
            out = _iou_pairs(b, g, mode, float(eps))
        else:
            out = _iou_matrix(b, g, mode, float(eps))
        return [out]

    class ThirdPartyImpl:
        def __init__(self, mode="iou", eps=1.0, aligned=False, **kwargs):
            self.mode = _parse_iou_mode(mode)
            self.eps = float(eps)
            self.aligned = bool(aligned)

        def __call__(self, bBoxes, gtBoxes, overlap=None, **kwargs):
            if self.aligned:
                out = _iou_pairs(bBoxes, gtBoxes, self.mode, self.eps)
            else:
                out = _iou_matrix(bBoxes, gtBoxes, self.mode, self.eps)
            return [out]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


def _parse_iou_mode(mode):
    if isinstance(mode, str) and mode.lower() in ("iou", "iof"):
        return mode.lower()
    return "iof" if int(mode) == 1 else "iou"


class _TorchNpuIouThirdParty:
    def __init__(self, mode=0, **kwargs):
        self.mode = _parse_iou_mode(mode)
        self.eps = 0.01

    def __call__(self, bboxes, gtboxes, **kwargs):
        return [_iou_matrix(bboxes, gtboxes, self.mode, self.eps).t().contiguous()]


class TorchNpuIouTestSpec:
    """torch_npu.npu_iou E2E 流程 — 对齐 op-plugin 实现 (eps=0.01, aligned=False, 输出 [n, m])。"""

    def golden(bboxes, gtboxes, mode=0, **kwargs):
        m = _parse_iou_mode(mode)
        b = bboxes.detach().cpu() if torch.is_tensor(bboxes) else bboxes
        g = gtboxes.detach().cpu() if torch.is_tensor(gtboxes) else gtboxes
        out = _iou_matrix(b, g, m, 0.01).t().contiguous()
        return [out]

    third_party = {"torch": _TorchNpuIouThirdParty}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }
