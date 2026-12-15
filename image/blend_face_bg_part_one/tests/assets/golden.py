#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
"""Independent reference for BlendFaceBgPartOne (TTK kernel/GEIR path)."""

import numpy as np

__spec__ = {"blend_face_bg_part_one": "BlendFaceBgPartOneKernelSpec"}


class BlendFaceBgPartOneKernelSpec:
    """BlendFaceBgPartOne kernel/GEIR test specification."""

    tolerance = {
        "float32": {"standard": "mix_tolerance"},
    }

    @staticmethod
    def golden(
        face_img,
        face_rect,
        face_mask,
        acc_face,
        acc_mask,
        max_mask,
        **kwargs,
    ):
        """Apply the face rectangle to the three in-place accumulators."""
        img = np.asarray(face_img, dtype=np.float32)
        rect = np.asarray(face_rect, dtype=np.int32)
        mask = np.asarray(face_mask, dtype=np.float32)
        face = np.array(acc_face, dtype=np.float32, copy=True)
        mask_acc = np.array(acc_mask, dtype=np.float32, copy=True)
        max_acc = np.array(max_mask, dtype=np.float32, copy=True)

        left = int(rect[0])
        top = int(rect[1])
        height, width = img.shape[0], img.shape[1]

        for row in range(height):
            for col in range(width):
                m = mask[row, col, 0] if mask.ndim == 3 else mask[row, col]
                dst_row = row + top
                dst_col = left + col
                face[dst_row, dst_col, :] += img[row, col, :] * m
                mask_acc[dst_row, dst_col, :] += m
                max_acc[dst_row, dst_col, :] = np.maximum(
                    max_acc[dst_row, dst_col, :], m
                )

        return [face, mask_acc, max_acc]
