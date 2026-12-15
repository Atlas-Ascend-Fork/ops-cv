#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""Independent IoU/IoF reference for Iou (TTK kernel/GEIR path)."""

import numpy as np

__spec__ = {"iou": "IouKernelSpec"}


def _as_boxes(boxes, aligned):
    """Return the input in the documented [N, 4] box layout."""
    box = np.asarray(boxes, dtype=np.float32)
    if box.ndim != 2:
        raise ValueError("boxes must be rank 2")
    if aligned:
        if box.shape[0] != 4:
            raise ValueError("aligned boxes must be [4, N]")
        return box.T
    if box.shape[1] != 4:
        raise ValueError("cross boxes must be [N, 4]")
    return box


class IouKernelSpec:
    """Iou kernel/GEIR test specification."""

    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }

    @staticmethod
    def golden(bboxes, gtboxes, mode="iou", eps=1.0, aligned=False, **kwargs):
        """Compute overlap from the actual device inputs."""
        dtype = np.asarray(bboxes).dtype
        if isinstance(aligned, str):
            aligned = aligned.lower() == "true"
        else:
            aligned = bool(aligned)

        b = _as_boxes(bboxes, aligned)
        g = _as_boxes(gtboxes, aligned)
        offset = np.float32(float(eps))

        if aligned:
            count = b.shape[0]
            if g.shape[0] != count:
                raise ValueError("aligned boxes must have matching counts")
            b = b.reshape(count, 1, 4)
            g = g.reshape(count, 1, 4)
            delta = offset
        else:
            b = b.reshape(1, b.shape[0], 4)
            g = g.reshape(g.shape[0], 1, 4)
            delta = np.float32(1 if offset == np.float32(1) else 0)

        area_b = (b[..., 2] - b[..., 0] + offset) * (b[..., 3] - b[..., 1] + offset)
        area_g = (g[..., 2] - g[..., 0] + offset) * (g[..., 3] - g[..., 1] + offset)
        dx = np.maximum(
            np.minimum(b[..., 2], g[..., 2]) - np.maximum(b[..., 0], g[..., 0]) + delta,
            0,
        )
        dy = np.maximum(
            np.minimum(b[..., 3], g[..., 3]) - np.maximum(b[..., 1], g[..., 1]) + delta,
            0,
        )
        intersection = dx * dy
        denominator = (area_b - intersection) + area_g if mode == "iou" else area_g
        result = (intersection / denominator).astype(np.float32)
        return [result.astype(dtype)]
