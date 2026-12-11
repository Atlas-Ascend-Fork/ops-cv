/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_OP_PROTO_INC_RESIZE_TRILINEAR_H_
#define OPS_OP_PROTO_INC_RESIZE_TRILINEAR_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Resize images to size using trilinear interpolation . \n
 *
 * @par Inputs:
 * Input images must be a 5-D tensor. Inputs include:
 * @li x: A 5-D tensor, type must be float16, float32 or double. Must set the format, supported format list
is ["NCDHW, NDHWC"] .
 * @li size: A 1-D tensor, type must be int32. Contains 3 elements: new_depth, new_height, new_width.
Set the shape of output y . \n
 *
 * @par Attributes:
 * @li align_corners: If true, the centers of the 8 corner pixels of the input and
output tensors are aligned, preserving the values at the corner pixels.
Defaults to false .
 * @li half_pixel_centers: An optional bool. Defaults to false . \n
 * @par Outputs:
 * y: 5-D with shape [batch, channels, new_depth, new_height, new_width] . \n
 *
 * @par Third-party framework compatibility
 * Compatible with onnx Resize operator using trilinear interpolation.
 */

REG_OP(ResizeTrilinear)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .INPUT(size, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .ATTR(align_corners, Bool, false)
    .ATTR(half_pixel_centers, Bool, false)
    .OP_END_FACTORY_REG(ResizeTrilinear)
} // namespace ge

#endif // OPS_OP_PROTO_INC_RESIZE_TRILINEAR_H_
