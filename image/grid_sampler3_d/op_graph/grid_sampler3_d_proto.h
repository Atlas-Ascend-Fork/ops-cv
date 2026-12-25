/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CV_GRID_SAMPLER3_D_PROTO_H
#define OPS_CV_GRID_SAMPLER3_D_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief This operation samples 3d input x by using interpolation based on
*flow field grid, which is usually gennerated by affine_grid.

* @par Inputs:
* @li x: 5-D Tensor with shape `[batch, channels, depth, height, width]`.
* Must be one of the following types: float16, float, double.
* The format support NDHWC, NCDHW, ND.
* @li grid: flow field grid, 5-D Tensor with shape `[batch, depth, height,
* width, 3]` and has same dtype as `x`. The format support ND.
* Must be one of the following types: float16, float, double. \n

* @par Attributes:
* @li interpolation_mode: An optional string specifying the interpolation
* method, either 'bilinear' or 'nearest'. Defaults to "bilinear".
* @li padding_mode: An optional string specifying the pad method,
* either 'zeros', 'border' or 'reflection'. Defaults to "zeros".
* @li data_format: An optional string specifying the data formats,
* either 'NCDHW', 'NDHWC' or 'ND'. Defaults to "NCDHW".
* @li align_corners: An optional bool. If "true", the centers of the corner
* pixels of the input and output tensors are aligned. Defaults to "false" . \n

* @par Outputs:
* y: Returns 5-D Tensor with the same format and dtype as `x`.
* Must be one of the following types: float16, float, double.
* The format support NDHWC, NCDHW, ND. \n

* @par Third-party framework compatibility
* Compatible with pytorch GridSampler3D operator.
*/
#ifndef OPS_PROTO_DEF_GRIDSAMPLER3D
#define OPS_PROTO_DEF_GRIDSAMPLER3D
REG_OP(GridSampler3D)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .INPUT(grid, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .ATTR(interpolation_mode, String, "bilinear")
    .ATTR(padding_mode, String, "zeros")
    .ATTR(data_format, String, "NCDHW")
    .ATTR(align_corners, Bool, false)
    .OP_END_FACTORY_REG(GridSampler3D)
#endif // OPS_PROTO_DEF_GRIDSAMPLER3D
} // namespace ge

#endif
