/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_OP_PROTO_INC_CIOU_H_
#define OPS_OP_PROTO_INC_CIOU_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
* @brief First calculate the minimum closure area of the two boxes, IoU,
* The CIoU is obtained by combining the center distance and width to height ratio and IoU. \n

* @par Inputs:
* Two inputs, including:
* @li bboxes: Bounding boxes, a 2D tensor of type float16 or float32 with
* shape (4, N). "N" indicates the number of bounding boxes, and the value
* "4" refers to [x1, y1, x2, y2] or [x, y, w, h].
* @li gtboxes: Ground-truth boxes, a 2D tensor of type float16 or float32
* with shape (4, M). "M" indicates the number of ground truth boxes, and
* the value "4" refers to [x1, y1, x2, y2] or [x, y, w, h]. Data type should
* be the same with bboxes. \n

* @par Attributes:
* @li trans: An optional bool, true for 'xywh', false for 'xyxy'.
* @li is_cross: An optional bool, control whether the output shape is [M, N] or [1, N].
* The output shape is [M, N] if is_cross is true. The output shape is [1, N] if is_cross is false.
* @li mode: An optional string, computation mode, a character string with the value range of [iou, iof].
* @li atan_sub_flag: An optional bool, control whether to output atan_sub.
* If true, output atan_sub. If false, not output atan_sub. \n

* @par Outputs:
* Two outputs, including:
* @li overlap: A 2D tensor of type float16 or float32 with shape [M, N] or [1, N],
* specifying the IoU(Intersection over Union) or IoF(Intersection over Foreground) ratio.
* Data type should be the same with inputs.
* @li atan_sub: A 2D tensor of type float16 or float32 with shape [M, N] or [1, N],
* specifying the atan difference. Data type should be the same with inputs.
* The shape of atan_sub is the same with overlap. \n

* @attention Constraints:
* @li When is_cross=false, bboxes.N and gtboxes.N must be equal (N >= 0).
* @li "is_cross" only support false, "atan_sub_flag" only support true.
*/
#ifndef OPS_PROTO_DEF_CIOU
#define OPS_PROTO_DEF_CIOU
REG_OP(CIoU)
    .INPUT(bboxes, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(gtboxes, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(overlap, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(atan_sub, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(trans, Bool, false)
    .ATTR(is_cross, Bool, true)
    .ATTR(mode, String, "iou")
    .ATTR(atan_sub_flag, Bool, false)
    .OP_END_FACTORY_REG(CIoU)
#endif

} // namespace ge

#endif // OPS_OP_PROTO_INC_CIOU_H_
