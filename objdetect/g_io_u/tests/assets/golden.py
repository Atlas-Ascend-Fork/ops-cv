#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""GIoU golden: 逐对广义交并比度量（正向算子）。

数值契约（与反向算子 g_io_u_grad 的 golden 口径一致，保证 950 正反向数值对齐）：

  * overlap = I / (D + eps) - (Ac - D) / (Ac + eps)，eps = 1e-9
    - I  交面积（负宽高截断为 0）
    - Ac 最小闭合框面积
    - D  mode="iou" 时为并集 U = Ab + Ag - I；mode="iof" 时为前景面积 Ag
  * mode="iou" 基准为 torchvision.ops.generalized_box_iou_loss(
        boxes1, boxes2, reduction="none", eps=1e-9) 的 1 - loss
    （等价 generalized_box_iou 的 eps 化形式，与 g_io_u_grad 的 EPS=1e-9 配套）；
  * mode="iof" 为 CANN 检测家族扩展语义，torchvision 无对应接口，用独立 fp32 链实现；
  * trans=True 时输入行序为 (xc, yc, w, h)，先转角点再计算（fp32 域，同 torchvision）；
  * 精度策略：保持收到输入的精度并对面积等风险运算升精度计算——fp16 输入按 kernel
    内圈精度升 fp32（README 约定）；fp32 输入内部用 fp64 计算（极值坐标下面积乘积
    不再溢出为 nan）后回 fp32 输出；fp64 输入全程 fp64（cross_check Promote 精度不降）。
    输出统一回输入 dtype。
"""

import numpy as np

EPS = 1e-9
MODES = ("iou", "iof")


def _dtype(x):
    return str(x.dtype).split(".")[-1]


def _validate(bboxes, gtboxes, is_cross, mode):
    if is_cross:
        raise ValueError("GIoU golden only supports is_cross=False (paired mode)")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got '{mode}'")
    if (
        bboxes.ndim != 2
        or bboxes.shape[0] != 4
        or gtboxes.ndim != 2
        or gtboxes.shape[0] != 4
    ):
        raise ValueError(
            f"bboxes and gtboxes must have shape (4, N), got {tuple(bboxes.shape)} and {tuple(gtboxes.shape)}"
        )
    if bboxes.shape[1] != gtboxes.shape[1]:
        raise ValueError(
            f"is_cross=False requires N == M, got {bboxes.shape[1]} vs {gtboxes.shape[1]}"
        )
    if len({_dtype(bboxes), _dtype(gtboxes)}) != 1 or _dtype(bboxes) not in (
        "float16",
        "float32",
        "float64",
    ):
        raise TypeError("bboxes and gtboxes must share a supported floating dtype")


def _to_xyxy_cols(t, trans):
    """(N, 4) 布局 -> 角点 8 元组；trans=True 时列序为 (xc, yc, w, h)。"""
    if not trans:
        return t[:, 0], t[:, 1], t[:, 2], t[:, 3]
    return (
        t[:, 0] - t[:, 2] / 2,
        t[:, 1] - t[:, 3] / 2,
        t[:, 0] + t[:, 2] / 2,
        t[:, 1] + t[:, 3] / 2,
    )


def _giou_chain(b_x0, b_y0, b_x1, b_y1, g_x0, g_y0, g_x1, g_y1, mode):
    """torchvision 同序的 fp32 计算链（eps=1e-9 加在分母）。"""
    import torch

    b_area = (b_x1 - b_x0) * (b_y1 - b_y0)
    g_area = (g_x1 - g_x0) * (g_y1 - g_y0)
    iw = (torch.minimum(b_x1, g_x1) - torch.maximum(b_x0, g_x0)).clamp(min=0)
    ih = (torch.minimum(b_y1, g_y1) - torch.maximum(b_y0, g_y0)).clamp(min=0)
    inter = iw * ih
    ow = torch.maximum(b_x1, g_x1) - torch.minimum(b_x0, g_x0)
    oh = torch.maximum(b_y1, g_y1) - torch.minimum(b_y0, g_y0)
    enclose = ow * oh
    if mode == "iou":
        denom = b_area + g_area - inter
    else:
        denom = g_area
    return inter / (denom + EPS) - (enclose - denom) / (enclose + EPS)


class GIoUSpec:
    @staticmethod
    def golden(bboxes, gtboxes, *, trans=False, is_cross=False, mode="iou", **kwargs):
        import torch

        _validate(bboxes, gtboxes, is_cross, mode)
        if bboxes.size == 0:
            return [np.empty((1, 0), dtype=bboxes.dtype)]
        # 精度策略：fp16 -> fp32（kernel 内圈精度，README 约定，fp16 坐标幅值不至溢出）；
        # fp32 -> fp64（面积/闭合框乘积在极值坐标 ~1.85e19 下溢出为 nan，升精度后精确可表示）；
        # fp64 -> fp64（cross_check Promote 输入精度保持，不降回 fp32）。
        compute = torch.float32 if bboxes.dtype == np.float16 else torch.float64
        b_t = torch.from_numpy(bboxes.T.copy()).to(compute)
        g_t = torch.from_numpy(gtboxes.T.copy()).to(compute)

        if mode == "iou":
            from torchvision.ops import generalized_box_iou_loss

            if trans:
                xy, wh = b_t[:, :2], b_t[:, 2:]
                b_t = torch.cat((xy - wh / 2, xy + wh / 2), dim=-1)
                xy, wh = g_t[:, :2], g_t[:, 2:]
                g_t = torch.cat((xy - wh / 2, xy + wh / 2), dim=-1)
            loss = generalized_box_iou_loss(b_t, g_t, reduction="none", eps=EPS)
            overlap = (1.0 - loss).reshape(1, -1)
        else:
            b_x0, b_y0, b_x1, b_y1 = _to_xyxy_cols(b_t, trans)
            g_x0, g_y0, g_x1, g_y1 = _to_xyxy_cols(g_t, trans)
            overlap = _giou_chain(
                b_x0, b_y0, b_x1, b_y1, g_x0, g_y0, g_x1, g_y1, mode
            ).reshape(1, -1)
        return [overlap.numpy().astype(bboxes.dtype)]

    # 生效判据说明（TTK resolve_tolerance 路由）：判据由 CLI --compare > 本 Spec 的
    # tolerance.standard > dtype 默认 决定。本声明 standard=stat_rel_err 生效，阈值取
    # THRESHOLDS 表（fp16 2^-10、fp32 2^-13）；CSV 列 absolute_precision /
    # precision_tolerances 仅注入 legacy 命名空间，stat_rel_err 判据不消费（静默忽略），
    # 因此 CSV 的 1e-08 不会对 fp16 形成逐点绝对阈值比较。
    tolerance = {
        dtype: {"standard": "stat_rel_err"} for dtype in ("float16", "float32")
    }


class GIoUThirdParty:
    """独立第三方参考（cross_check 三方比对用，与 golden 实现互不引用）。

    mode="iou"：torchvision.ops.generalized_box_iou_loss —— 与 golden 相互独立的官方
    竞品实现，按 (4,N)->(N,4) 布局转置与 1-loss 语义适配；精度策略与 golden 一致
    （fp16 -> fp32，其余 fp64 计算，输出回输入 dtype）。
    mode="iof"：无合格独立第三方候选（torchvision 无 IoF 接口；组合 torch 原语只会
    复刻 golden 自身链路、失去三方独立性），显式抛 NotImplementedError——cross_check
    对 iof 用例诚实失败，而不是提供伪参考。
    """

    def __call__(
        self, bboxes, gtboxes, *, trans=False, is_cross=False, mode="iou", **kwargs
    ):
        import torch

        if is_cross:
            raise NotImplementedError(
                "third_party only supports is_cross=False (paired mode)"
            )
        if mode != "iou":
            raise NotImplementedError(
                "no independent third-party reference for mode='%s' (torchvision has no IoF API); "
                "cross_check stays unsupported for this mode" % mode
            )
        from torchvision.ops import generalized_box_iou_loss

        _validate(bboxes, gtboxes, is_cross, mode)
        if bboxes.size == 0:
            return [np.empty((1, 0), dtype=bboxes.dtype)]
        compute = torch.float32 if bboxes.dtype == np.float16 else torch.float64
        b_t = torch.from_numpy(bboxes.T.copy()).to(compute)
        g_t = torch.from_numpy(gtboxes.T.copy()).to(compute)
        if trans:
            xy, wh = b_t[:, :2], b_t[:, 2:]
            b_t = torch.cat((xy - wh / 2, xy + wh / 2), dim=-1)
            xy, wh = g_t[:, :2], g_t[:, 2:]
            g_t = torch.cat((xy - wh / 2, xy + wh / 2), dim=-1)
        loss = generalized_box_iou_loss(b_t, g_t, reduction="none", eps=EPS)
        return [(1.0 - loss).reshape(1, -1).numpy().astype(bboxes.dtype)]


GIoUSpec.third_party = GIoUThirdParty


__spec__ = {"g_io_u": "GIoUSpec"}
