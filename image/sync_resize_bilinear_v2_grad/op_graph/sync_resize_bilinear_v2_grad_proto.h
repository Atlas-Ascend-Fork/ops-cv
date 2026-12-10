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
 * \file sync_resize_bilinear_v2_grad_proto.h
 * \brief SyncResizeBilinearV2Grad算子原型（GEIR）
 */

#ifndef OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_GRAD_H_
#define OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_GRAD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Gradient of SyncResizeBilinearV2 with width crop offsets.
 * Inputs: 4D float32 grads and floating original_image in the same NCHW/NHWC format and with matching N/C.
 * Output: float32 y with the shape/format of original_image, whose data is not read.
 * size/ori_image_size: optional [H1,W1]/[H0,W0]; [] uses the input shapes.
 * src_start_w/dst_start_w: source/destination width crop offsets, default 0.
 * align_corners/half_pixel_centers: optional mutually exclusive modes, default false.
 */
#ifndef OPS_PROTO_DEF_SYNCRESIZEBILINEARV2GRAD
#define OPS_PROTO_DEF_SYNCRESIZEBILINEARV2GRAD
REG_OP(SyncResizeBilinearV2Grad)
    .INPUT(grads, TensorType({DT_FLOAT}))
    .INPUT(original_image, TensorType::FloatingDataType())
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(size, ListInt, {})
    .ATTR(ori_image_size, ListInt, {})
    .ATTR(src_start_w, Int, 0)
    .ATTR(dst_start_w, Int, 0)
    .ATTR(align_corners, Bool, false)
    .ATTR(half_pixel_centers, Bool, false)
    .OP_END_FACTORY_REG(SyncResizeBilinearV2Grad)
#endif // OPS_PROTO_DEF_SYNCRESIZEBILINEARV2GRAD

} // namespace ge

#endif // OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_GRAD_H_
