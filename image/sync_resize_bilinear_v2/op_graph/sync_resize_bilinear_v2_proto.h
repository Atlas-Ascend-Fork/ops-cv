/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See License in the root of the software repository for the full text of the License.
 */

/*!
 * \file sync_resize_bilinear_v2_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_H_
#define OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
#ifndef OPS_PROTO_DEF_SYNCRESIZEBILINEARV2
#define OPS_PROTO_DEF_SYNCRESIZEBILINEARV2
REG_OP(SyncResizeBilinearV2)
    .INPUT(x, TensorType({DT_FLOAT}))
    .INPUT(size, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(ori_image_size, ListInt, {})
    .ATTR(split_size, ListInt, {})
    .ATTR(src_start_w, Int, 0)
    .ATTR(dst_start_w, Int, 0)
    .ATTR(align_corners, Bool, false)
    .ATTR(half_pixel_centers, Bool, false)
    .OP_END_FACTORY_REG(SyncResizeBilinearV2)
#endif

} // namespace ge

#endif // OPS_OP_PROTO_INC_SYNC_RESIZE_BILINEAR_V2_H_
