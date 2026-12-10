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
 * \file upsample_trilinear3d_backward_tiling_data.h
 * \brief upsample_trilinear3d_backward_tiling_data.h
 */

#ifndef _UPSAMPLE_TRILINEAR3D_BACKWARD_REGBASE_TILING_DATA_H_
#define _UPSAMPLE_TRILINEAR3D_BACKWARD_REGBASE_TILING_DATA_H_

struct UpsampleTrilinear3dBackwardRegBaseTilingData {
    int64_t blkProcessNum;
    int64_t lenN;
    int64_t lenC;
    int64_t inD;
    int64_t inH;
    int64_t inW;
    int64_t outD;
    int64_t outH;
    int64_t outW;
    int32_t tailBlockNum;
    int32_t alignCorners;
    float scaleD;
    float scaleH;
    float scaleW;
};
#endif
