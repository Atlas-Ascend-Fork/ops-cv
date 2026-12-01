/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_PROTO_ROI_EXTRACTOR_PROTO_H_
#define OP_PROTO_ROI_EXTRACTOR_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Obtains the ROI feature matrix from the feature map list (multi-level FPN).
 * Customized fused operator for mmdetection SingleRoIExtractor.
 *
 * @par Inputs:
 * @li features: A list of 4D ND tensors (logical NCHW [N,C,H,W]), one per FPN level, types: float16, float32.
 * @li rois: A 2D tensor of shape (N, 5): [batch_idx, x0, y0, x1, y1] in original-image
 * coordinates; (N, 4) legacy form [x0, y0, x1, y1] with batch_idx fixed to 0.
 * @li index: Optional int32 tensor, inserted by fusion pass; ignored by this kernel
 * (legacy non-310P behavior).
 *
 * @par Attributes:
 * @li finest_scale: Int, default 56. Base scale for FPN level assignment.
 * @li roi_scale_factor: Float, default 0. IR-reserved; not used in computation (legacy behavior).
 * @li spatial_scale: ListFloat, default {1/4, 1/8, 1/16, 1/32}. Spatial scale per level.
 * @li pooled_height: Int, default 7. Output H.
 * @li pooled_width: Int, default 7. Output W.
 * @li sample_num: Int, default 0. Sampling points per bin; 0 = adaptive ceil(bin).
 * @li pool_mode: String, default "avg". Only "avg" is supported.
 * @li aligned: Bool, default true. Half-pixel corner alignment (-0.5 after scaling).
 *
 * @par Outputs:
 * y: A 4D ND tensor of shape (N, C, pooled_height, pooled_width), same type as features.
 */
#ifndef OPS_PROTO_DEF_ROIEXTRACTOR
#define OPS_PROTO_DEF_ROIEXTRACTOR
REG_OP(RoiExtractor)
    .DYNAMIC_INPUT(features, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(rois, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(index, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(finest_scale, Int, 56)
    .ATTR(roi_scale_factor, Float, 0)
    .ATTR(spatial_scale, ListFloat, {1.f / 4, 1.f / 8, 1.f / 16, 1.f / 32})
    .ATTR(pooled_height, Int, 7)
    .ATTR(pooled_width, Int, 7)
    .ATTR(sample_num, Int, 0)
    .ATTR(pool_mode, String, "avg")
    .ATTR(aligned, Bool, true)
    .OP_END_FACTORY_REG(RoiExtractor)
#endif

} // namespace ge

#endif // OP_PROTO_ROI_EXTRACTOR_PROTO_H_
