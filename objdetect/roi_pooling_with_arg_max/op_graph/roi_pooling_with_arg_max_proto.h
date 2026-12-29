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
 * \file roi_pooling_with_arg_max_proto.h
 * \brief
 */
#ifndef OPS_CV_OBJDETECT_ROI_POOLING_WITH_ARG_MAX_PROTO_H
#define OPS_CV_OBJDETECT_ROI_POOLING_WITH_ARG_MAX_PROTO_H

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Performs Region of Interest (ROI) Pooling . \n

* @par Inputs:
* Three inputs, including:
* @li x: A tensor of type float16 or float32, describing the feature
* map, with shape [N, C, H, W]. Note that shape[0] N should not exceed 1024.
* @li rois: A tensor of type float16 or float32, with 2D shape
* [batch, 5], describing the ROIs. Each ROI consists of five
* elements: "batch_id", "x1", "y1", "x2", and "y2", which "batch_id" indicates
* the index of the input feature map, "x1", "y1", "x2", or "y2" must be
* greater than or equal to "0.0". Note that shape[0] batch should not exceed 1024.
* It has the same data type with x.
* @li roi_actual_num: An optional tensor of type int32, specifying
* the number of ROIs per batch . \n

* @par Attributes:
* @li pooled_h: A required int32, specifying the pooled H. Must be greater
* than 0.
* @li pooled_w: A required int32, specifying the pooled W. Must be greater
* than 0.
* @li spatial_scale_h: A required scaling factor for mapping the input
* coordinates of height to the ROI coordinates.
* @li spatial_scale_w: A required scaling factor for mapping the input
* coordinates of width to the ROI coordinates .
* @li pool_channel: A required int32, secifying the pooling channel. \n

* @par Outputs:
* Two outputs, including:
* @li y: A tensor of type float16 or float32, describing the result,
* with shape [batch, C, pooled_h, pooled_w]. It has the same data type with x.
* @li argmax: A tensor of type int32, describing the index of the result,
* with shape [batch, C, pooled_h, pooled_w]. \n

* @attention Constraints:
* @li "pool_channel" only support equal to the channel of "x".
* @li "roi_actual_num" only support equal to the number of "rois".
* @li NPU not support Channel of "x" being unaligned to 16. \n

* @par Third-party framework compatibility
* It has a corresponding operator in MMCV.
*/
#ifndef OPS_PROTO_DEF_ROIPOOLINGWITHARGMAX
#define OPS_PROTO_DEF_ROIPOOLINGWITHARGMAX
REG_OP(RoiPoolingWithArgMax)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(rois, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OPTIONAL_INPUT(roi_actual_num, TensorType({DT_INT32}))
    .REQUIRED_ATTR(pooled_h, Int)
    .REQUIRED_ATTR(pooled_w, Int)
    .REQUIRED_ATTR(spatial_scale_h, Float)
    .REQUIRED_ATTR(spatial_scale_w, Float)
    .REQUIRED_ATTR(pool_channel, Int)
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(argmax, TensorType({DT_INT32}))
    .OP_END_FACTORY_REG(RoiPoolingWithArgMax)
#endif
} // namespace ge
#endif // OPS_CV_OBJDETECT_ROI_POOLING_WITH_ARG_MAX_PROTO_H
