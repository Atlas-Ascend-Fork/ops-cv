/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// TE: Portions of this code were AI-generated and have been
// technically reviewed for functional accuracy and security

/*!
 * \file blend_face_bg_part_one_proto.h
 * \brief REG_OP declaration for BlendFaceBgPartOne (GEIR).
 *
 * The three outputs are in-place: their names equal the accumulator inputs, so
 * the framework binds the same storage and only the rectangle region changes.
 */
#ifndef BLEND_FACE_BG_PART_ONE_PROTO_H_
#define BLEND_FACE_BG_PART_ONE_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Accumulate one face rectangle into the background accumulation buffers
 *        (part one of the BlendFaceBg pipeline).
 *
 *   m        = face_mask[r, x, 0]
 *   acc_face[dst_row, dst_col, c] += face_img[r, x, c] * m
 *   acc_mask[dst_row, dst_col, c] += m
 *   max_mask[dst_row, dst_col, c] = max(max_mask[dst_row, dst_col, c], m)
 *   with dst_row = r + top, dst_col = left + x, c in [0, 3)
 *
 * @par Inputs:
 * Six inputs, including:
 * @li face_img: A 3-D tensor of type float32 or uint8, shape (h, w, 3). The face image.
 * @li face_rect: A 1-D int32 tensor with 4 elements [left, top, right, bottom].
 *     Only left/top place the face image; the caller guarantees the mapped
 *     rectangle fits inside the background tensors.
 * @li face_mask: A 3-D float32 tensor, shape (h, w, 1). Broadcast to 3 channels.
 * @li acc_face: A 3-D float32 in-place accumulator, shape (H, W, 3).
 * @li acc_mask: A 3-D float32 in-place accumulator, shape (H, W, 3).
 * @li max_mask: A 3-D float32 in-place accumulator, shape (H, W, 3).
 *
 * @par Outputs:
 * @li acc_face: A 3-D float32 tensor, shape (H, W, 3). In-place update of input "acc_face".
 * @li acc_mask: A 3-D float32 tensor, shape (H, W, 3). In-place update of input "acc_mask".
 * @li max_mask: A 3-D float32 tensor, shape (H, W, 3). In-place update of input "max_mask".
 */
REG_OP(BlendFaceBgPartOne)
    .INPUT(face_img, TensorType({DT_UINT8, DT_FLOAT}))
    .INPUT(face_rect, TensorType({DT_INT32}))
    .INPUT(face_mask, TensorType({DT_FLOAT}))
    .INPUT(acc_face, TensorType({DT_FLOAT}))
    .INPUT(acc_mask, TensorType({DT_FLOAT}))
    .INPUT(max_mask, TensorType({DT_FLOAT}))
    .OUTPUT(acc_face, TensorType({DT_FLOAT}))
    .OUTPUT(acc_mask, TensorType({DT_FLOAT}))
    .OUTPUT(max_mask, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(BlendFaceBgPartOne)

} // namespace ge

#endif // BLEND_FACE_BG_PART_ONE_PROTO_H_
