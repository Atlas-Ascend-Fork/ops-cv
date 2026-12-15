#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""Independent CPU reference for YoloBoxesEncode (TTK kernel/GEIR path)."""

import numpy as np
import torch

__spec__ = {"yolo_boxes_encode": "YoloBoxesEncodeKernelSpec"}


def _get_device():
    return torch.device("cpu")


def _divide(numerator, denominator):
    return numerator / denominator


def _metadata(anchor_boxes, gt_bboxes, stride, performance_mode):
    """Validate only the public metadata; no value-domain restriction."""
    if performance_mode not in ("high_precision", "high_performance"):
        raise ValueError("performance_mode must be high_precision or high_performance")
    if not all(isinstance(t, torch.Tensor) for t in (anchor_boxes, gt_bboxes, stride)):
        raise TypeError("all three inputs must be tensors")
    if (
        anchor_boxes.dtype not in (torch.float16, torch.float32)
        or gt_bboxes.dtype != anchor_boxes.dtype
    ):
        raise TypeError("box inputs must have the same float16 or float32 dtype")
    if stride.dtype != torch.int32:
        raise TypeError("stride must be int32")
    if (
        anchor_boxes.ndim != 2
        or anchor_boxes.shape[1] != 4
        or gt_bboxes.shape != anchor_boxes.shape
    ):
        raise ValueError("boxes must have matching [N,4] shapes")
    if not 1 <= anchor_boxes.shape[0] <= 20480 or stride.shape != (
        anchor_boxes.shape[0],
    ):
        raise ValueError("positive N in [1,20480] and stride[N] required")
    if not all(t.is_contiguous() for t in (anchor_boxes, gt_bboxes, stride)):
        raise ValueError("contiguous ND tensors required")
    if gt_bboxes.device != anchor_boxes.device or stride.device != anchor_boxes.device:
        raise ValueError("inputs must share a device")


def _half_roundtrip(value):
    """C32(C16(value)); explicit RNE overflow threshold, no finite saturation."""
    result = value.to(torch.float16).to(torch.float32)
    result = torch.where(value >= 65520, torch.full_like(result, float("inf")), result)
    return torch.where(value <= -65520, torch.full_like(result, -float("inf")), result)


def _clip32(value, lower, upper):
    # Do not assume the device's raw maximum/minimum NaN selection convention.
    lo = torch.full_like(value, lower)
    hi = torch.full_like(value, upper)
    result = torch.minimum(torch.maximum(value, lo), hi)
    return torch.where(torch.isnan(value), value, result)


def yolo_boxes_encode_golden_cpu(
    anchor_boxes: torch.Tensor,
    gt_bboxes: torch.Tensor,
    stride: torch.Tensor,
    performance_mode: str = "high_precision",
) -> torch.Tensor:
    """Frozen SPEC's ordered FP32 math, returning the public box dtype."""
    _metadata(anchor_boxes, gt_bboxes, stride, performance_mode)
    device = _get_device()
    anchor_boxes = anchor_boxes.to(device)
    gt_bboxes = gt_bboxes.to(device)
    stride = stride.to(device)
    output_dtype = anchor_boxes.dtype
    if performance_mode == "high_performance":
        anchor = _half_roundtrip(anchor_boxes)
        ground = _half_roundtrip(gt_bboxes)
    else:
        anchor = anchor_boxes.to(torch.float32)
        ground = gt_bboxes.to(torch.float32)
    scale = _half_roundtrip(stride)
    # Separate eager operations: sum -> multiply, then difference -> divide -> add.
    ax = (anchor[:, 0] + anchor[:, 2]) * 0.5
    ay = (anchor[:, 1] + anchor[:, 3]) * 0.5
    aw = anchor[:, 2] - anchor[:, 0]
    ah = anchor[:, 3] - anchor[:, 1]
    gx = (ground[:, 0] + ground[:, 2]) * 0.5
    gy = (ground[:, 1] + ground[:, 3]) * 0.5
    gw = ground[:, 2] - ground[:, 0]
    gh = ground[:, 3] - ground[:, 1]
    tx = _clip32(_divide(gx - ax, scale) + 0.5, 1e-6, 1.0 - 1e-6)
    ty = _clip32(_divide(gy - ay, scale) + 0.5, 1e-6, 1.0 - 1e-6)
    tw = torch.log(_clip32(_divide(gw, aw), 1e-6, 65504.0))
    th = torch.log(_clip32(_divide(gh, ah), 1e-6, 65504.0))
    result = torch.stack((tx, ty, tw, th), dim=1)
    if performance_mode == "high_performance":
        result = _half_roundtrip(result)
    return result.to(output_dtype)


class YoloBoxesEncodeKernelSpec:
    """YoloBoxesEncode kernel/GEIR test specification."""

    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }

    @staticmethod
    def golden(
        anchor_boxes,
        gt_bboxes,
        stride,
        performance_mode="high_precision",
        **kwargs,
    ):
        """Convert the TTK numpy inputs and run the frozen CPU reference."""
        anchor = torch.from_numpy(np.array(anchor_boxes, copy=True))
        ground = torch.from_numpy(np.array(gt_bboxes, copy=True))
        scale = torch.from_numpy(np.array(stride, copy=True))
        result = yolo_boxes_encode_golden_cpu(anchor, ground, scale, performance_mode)
        return [result.numpy()]
