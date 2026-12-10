/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file g_io_u_proto.h
 * \brief Operator IR definition of GIoU (same signature as the built-in canndev GIoU).
 */
#ifndef OP_GRAPH_G_IO_U_PROTO_H
#define OP_GRAPH_G_IO_U_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief First calculate the minimum closure area of the two boxes, IoU,
 * the proportion of the closed area that does not belong to the two boxes in the closure area,
 * and finally subtract this proportion from IoU to get GIoU . \n

 * @par Inputs:
 * Two inputs, including:
 * @li bboxes: Predicted boxes, a 2D Tensor of type float16 or float32 with
 * shape (4, N), row-major. "N" indicates the number of bounding boxes, and
 * the value "4" refers to [x1, y1, x2, y2] (trans=false) or [x, y, w, h]
 * (trans=true).
 * @li gtboxes: Ground-truth boxes, a 2D Tensor of the same dtype as bboxes
 * with shape (4, M). Only M == N is supported (is_cross=false, pairwise) . \n

 * @par Attributes:
 * @li trans: An optional bool, true for 'xywh', false for 'xyxy'.
 * @li is_cross: An optional bool; defaults to true (same as the built-in
 * GIoU). Only false (one-to-one pairing) is currently supported, so set it
 * to false explicitly.
 * @li mode: Computation mode, a character string with the value range of
 * [iou, iof] . \n

 * @par Outputs:
 * overlap: A 2D Tensor of the same dtype as the inputs with shape [1, N],
 * specifying the GIoU metric in [-1, 1] . \n

 * @attention Constraints:
 * Both float16 and float32 are supported, and both inputs must share the
 * same dtype. The value range of the output is [-1, 1]; no internal scaling
 * is applied to the input.
 */
REG_OP(GIoU)
    .INPUT(bboxes, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(gtboxes, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(overlap, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(trans, Bool, false)
    .ATTR(is_cross, Bool, true)
    .ATTR(mode, String, "iou")
    .OP_END_FACTORY_REG(GIoU)
} // namespace ge

#endif // OP_GRAPH_G_IO_U_PROTO_H
