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
"""DIoU (d_io_u) forward golden for the Kernel / GEIR paths.

Inputs  : bboxes[4, N], gtboxes[4, M]   (float16 / float32, ND)
Output  : overlap[1, N]                 (same dtype as the inputs)
Attrs   : trans (False=xyxy, True=cx,cy,w,h), is_cross (operator only supports False),
          mode  ("iou" = inter/union, "iof" = inter/gt_area)

NPU definition (d_io_u/op_kernel/d_io_u.py) uses float32 internally and eps = 1e-9:
    c2   = cw^2 + ch^2 + eps
    rho2 = ((x1+x2)-(gx1+gx2))^2/4 + ((y1+y2)-(gy1+gy2))^2/4
    diou = ratio - rho2 / c2

GPU third-party reference:
    * The GPU reference uses the pure torch pointwise DIoU expression in
      ``_fused_diou_metric``.  It computes ratio and centre penalty directly,
      without the torchvision loss / 1 - loss round trip.
    * This expression is evaluated eagerly for accuracy.  Fusing it with
      torch.compile or Triton changes float32 rounding on cancellation-heavy
      inputs, so those single-kernel variants are performance-only baselines,
      not the accuracy reference.
    * The fused expression only covers is_cross=False.  The operator rejects
      is_cross=True, so that branch falls back to the small-op implementation.
    * torchvision is an optional fallback only when the GPU path is unavailable;
      it is not the primary GPU reference.

The golden runs on CPU with float32 inputs; the third_party implementation runs
on the XPU (GPU) with float32 and evaluates the fused expression inside
``__call__``.
"""

__spec__ = {"d_io_u": "DIoUKernelSpec", "DIoU": "DIoUKernelSpec"}

import torch

EPS = 1e-9


def _as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def _as_mode(value):
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("iou", "iof"):
            return text
        if text in ("0", "1"):
            return "iof" if text == "1" else "iou"
        raise ValueError("mode must be 'iou' or 'iof', got %r" % (value,))
    return "iof" if int(value) == 1 else "iou"


def _to_xyxy(boxes, trans):
    if trans:
        cx, cy, w, h = boxes[0], boxes[1], boxes[2], boxes[3]
        half_w = w * 0.5
        half_h = h * 0.5
        return cx - half_w, cy - half_h, cx + half_w, cy + half_h
    return boxes[0], boxes[1], boxes[2], boxes[3]


def _center_penalty(bx1, by1, bx2, by2, gx1, gy1, gx2, gy2):
    cw = torch.maximum(bx2, gx2) - torch.minimum(bx1, gx1)
    ch = torch.maximum(by2, gy2) - torch.minimum(by1, gy1)
    c2 = cw * cw + ch * ch + EPS
    rho2 = 0.25 * (((bx1 + bx2) - (gx1 + gx2)) ** 2 + ((by1 + by2) - (gy1 + gy2)) ** 2)
    return rho2 / c2


def _small_op_diou(bx1, by1, bx2, by2, gx1, gy1, gx2, gy2, mode):
    inter_w = torch.clamp(torch.minimum(bx2, gx2) - torch.maximum(bx1, gx1), min=0.0)
    inter_h = torch.clamp(torch.minimum(by2, gy2) - torch.maximum(by1, gy1), min=0.0)
    inter = inter_w * inter_h

    area_g = (gx2 - gx1) * (gy2 - gy1)
    if mode == "iou":
        area_b = (bx2 - bx1) * (by2 - by1)
        denom = area_b + area_g - inter + EPS
    else:
        denom = area_g + EPS
    ratio = inter / denom
    return ratio - _center_penalty(bx1, by1, bx2, by2, gx1, gy1, gx2, gy2)


def _fused_diou_metric(boxes, gtboxes, trans, mode):
    """Pure pointwise DIoU for the GPU fused third-party path (non-cross only)."""
    b = boxes.to(dtype=torch.float32)
    g = gtboxes.to(dtype=torch.float32)

    if trans:
        bx1 = b[0] - b[2] * 0.5
        by1 = b[1] - b[3] * 0.5
        bx2 = b[0] + b[2] * 0.5
        by2 = b[1] + b[3] * 0.5
        gx1 = g[0] - g[2] * 0.5
        gy1 = g[1] - g[3] * 0.5
        gx2 = g[0] + g[2] * 0.5
        gy2 = g[1] + g[3] * 0.5
    else:
        bx1, by1, bx2, by2 = b[0], b[1], b[2], b[3]
        gx1, gy1, gx2, gy2 = g[0], g[1], g[2], g[3]

    inter = torch.relu(torch.minimum(bx2, gx2) - torch.maximum(bx1, gx1)) * torch.relu(
        torch.minimum(by2, gy2) - torch.maximum(by1, gy1)
    )
    area_b = (bx2 - bx1) * (by2 - by1)
    area_g = (gx2 - gx1) * (gy2 - gy1)
    if mode == "iou":
        denom = area_b + area_g - inter + EPS
    else:
        denom = area_g + EPS
    ratio = inter / denom

    cw = torch.maximum(bx2, gx2) - torch.minimum(bx1, gx1)
    ch = torch.maximum(by2, gy2) - torch.minimum(by1, gy1)
    c2 = cw * cw + ch * ch + EPS
    dx = (bx1 + bx2) - (gx1 + gx2)
    dy = (by1 + by2) - (gy1 + gy2)
    rho2 = (dx * dx + dy * dy) * 0.25
    return ratio - rho2 / c2


def _cpu_diou_metric(
    boxes, gtboxes, trans, is_cross, mode, compute_dtype=torch.float32
):
    b = boxes.to(dtype=compute_dtype)
    g = gtboxes.to(dtype=compute_dtype)

    bx1, by1, bx2, by2 = _to_xyxy(b, trans)
    gx1, gy1, gx2, gy2 = _to_xyxy(g, trans)

    if is_cross:
        bx1, by1, bx2, by2 = (t.unsqueeze(0) for t in (bx1, by1, bx2, by2))
        gx1, gy1, gx2, gy2 = (t.unsqueeze(1) for t in (gx1, gy1, gx2, gy2))
    elif bx1.shape[0] != gx1.shape[0]:
        raise ValueError(
            "is_cross=False requires bboxes.N == gtboxes.M, got %d and %d"
            % (bx1.shape[0], gx1.shape[0])
        )

    inter_w = torch.relu(torch.minimum(bx2, gx2) - torch.maximum(bx1, gx1))
    inter_h = torch.relu(torch.minimum(by2, gy2) - torch.maximum(by1, gy1))
    inter = inter_w * inter_h

    area_b = (bx2 - bx1) * (by2 - by1)
    area_g = (gx2 - gx1) * (gy2 - gy1)
    if mode == "iou":
        denom = area_b + area_g
        denom = denom - inter
        denom = denom + EPS
    else:
        denom = area_g + EPS
    ratio = inter / denom

    cw = torch.maximum(bx2, gx2) - torch.minimum(bx1, gx1)
    ch = torch.maximum(by2, gy2) - torch.minimum(by1, gy1)
    c2 = cw * cw
    c2 = c2 + ch * ch
    c2 = c2 + EPS

    dx = (bx1 + bx2) - (gx1 + gx2)
    dy = (by1 + by2) - (gy1 + gy2)
    rho2 = dx * dx
    rho2 = rho2 + dy * dy
    rho2 = rho2 * 0.25

    dioterm = rho2 / c2
    return ratio - dioterm


def _get_torchvision_loss():
    try:
        from torchvision.ops import distance_box_iou_loss
    except ImportError as exc:
        raise ImportError(
            "DIoU golden requires torchvision.ops.distance_box_iou_loss "
            "(torchvision >= 0.9). Install a compatible torchvision instead of "
            "falling back to a hand-written IoU path."
        ) from exc
    return distance_box_iou_loss


def _get_mmcv_bbox_overlaps(device):
    try:
        from mmcv.ops import bbox_overlaps
    except ImportError:
        return {}
    probe = torch.zeros((2, 4), dtype=torch.float32, device=device)
    supported = {}
    for mode in ("diou", "iof"):
        try:
            out = bbox_overlaps(probe, probe, mode=mode, is_aligned=True, eps=EPS)
            if torch.isfinite(out).all():
                supported[mode] = bbox_overlaps
        except (RuntimeError, TypeError, ValueError):
            continue
    return supported


def _diou_metric(
    boxes,
    gtboxes,
    trans,
    is_cross,
    mode,
    compute_dtype,
    direct_loss,
    direct_metric=None,
):
    b = boxes.to(dtype=compute_dtype)
    g = gtboxes.to(dtype=compute_dtype)

    bx1, by1, bx2, by2 = _to_xyxy(b, trans)
    gx1, gy1, gx2, gy2 = _to_xyxy(g, trans)

    if is_cross:
        bx1, by1, bx2, by2 = (t.unsqueeze(0) for t in (bx1, by1, bx2, by2))
        gx1, gy1, gx2, gy2 = (t.unsqueeze(1) for t in (gx1, gy1, gx2, gy2))
    elif bx1.shape[0] != gx1.shape[0]:
        raise ValueError(
            "is_cross=False requires bboxes.N == gtboxes.M, got %d and %d"
            % (bx1.shape[0], gx1.shape[0])
        )

    # mmcv bbox_overlaps returns the metric directly; torchvision returns the
    # loss and needs the final 1 - loss.
    if mode == "iou":
        if direct_metric and not is_cross and "diou" in direct_metric:
            return direct_metric["diou"](
                torch.stack([bx1, by1, bx2, by2], dim=-1),
                torch.stack([gx1, gy1, gx2, gy2], dim=-1),
                mode="diou",
                is_aligned=True,
                eps=EPS,
            )
        if direct_loss is None:
            return _small_op_diou(bx1, by1, bx2, by2, gx1, gy1, gx2, gy2, mode)
        loss = direct_loss(
            torch.stack([bx1, by1, bx2, by2], dim=-1),
            torch.stack([gx1, gy1, gx2, gy2], dim=-1),
            reduction="none",
            eps=EPS,
        )
        return 1.0 - loss

    if mode == "iof" and direct_metric and not is_cross and "iof" in direct_metric:
        ratio = direct_metric["iof"](
            torch.stack([bx1, by1, bx2, by2], dim=-1),
            torch.stack([gx1, gy1, gx2, gy2], dim=-1),
            mode="iof",
            is_aligned=True,
            eps=EPS,
        )
        return ratio - _center_penalty(bx1, by1, bx2, by2, gx1, gy1, gx2, gy2)

    return _small_op_diou(bx1, by1, bx2, by2, gx1, gy1, gx2, gy2, mode)


_FUSED_WRAPPERS = {}


def _precompile_fused_wrappers():
    if not torch.cuda.is_available():
        return
    for trans in (False, True):
        for mode in ("iou", "iof"):
            _FUSED_WRAPPERS[(trans, mode)] = _fused_diou_metric


_precompile_fused_wrappers()


class DIoUKernelSpec:
    """Kernel / GEIR path: golden receives numpy.ndarray and returns numpy arrays."""

    def golden(bboxes, gtboxes, *, trans=False, is_cross=True, mode="iou", **kwargs):
        trans = _as_bool(trans)
        is_cross = _as_bool(is_cross)
        mode = _as_mode(mode)

        b_t = torch.from_numpy(bboxes)
        g_t = torch.from_numpy(gtboxes)

        out = _cpu_diou_metric(b_t, g_t, trans, is_cross, mode)
        if not is_cross:
            out = out.reshape(1, -1)
        return [out.to(b_t.dtype).numpy()]

    class ThirdPartyImpl:
        """GPU fused reference: precompiled pointwise DIoU for iou/iof, non-cross."""

        def __init__(self, bboxes, *, trans=False, is_cross=True, mode="iou", **kwargs):
            self.out_dtype = bboxes.dtype
            self.trans = _as_bool(trans)
            self.is_cross = _as_bool(is_cross)
            self.mode = _as_mode(mode)
            self.direct_metric = None
            self.direct_loss = None
            self.fused_metric = None
            if not self.is_cross and bboxes.is_cuda:
                self.fused_metric = _FUSED_WRAPPERS.get((self.trans, self.mode))
            if self.fused_metric is None:
                try:
                    self.direct_loss = _get_torchvision_loss()
                except ImportError:
                    self.direct_loss = None

        def __call__(self, bboxes, gtboxes, **kwargs):
            if self.fused_metric is not None and not self.is_cross:
                out = self.fused_metric(bboxes, gtboxes, self.trans, self.mode)
            else:
                out = _diou_metric(
                    bboxes,
                    gtboxes,
                    self.trans,
                    self.is_cross,
                    self.mode,
                    compute_dtype=torch.float32,
                    direct_loss=self.direct_loss,
                    direct_metric=self.direct_metric,
                )
            if not self.is_cross:
                out = out.reshape(1, -1)
            return [out.to(self.out_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }
