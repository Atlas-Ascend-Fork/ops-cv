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
 * \file sync_resize_bilinear_v2_tiling.h
 * \brief sync_resize_bilinear_v2_tiling
 */
#ifndef CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_SYNC_RESIZE_BILINEAR_V2_ASCENDC_H_
#define CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_SYNC_RESIZE_BILINEAR_V2_ASCENDC_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SyncResizeBilinearV2TilingData)
TILING_DATA_FIELD_DEF(int64_t, tilingKey);
TILING_DATA_FIELD_DEF(int64_t, realCoreNum);
TILING_DATA_FIELD_DEF(int64_t, ubSize);
TILING_DATA_FIELD_DEF(int64_t, alignCorners);
TILING_DATA_FIELD_DEF(int64_t, halfPixelCenters);
TILING_DATA_FIELD_DEF(int64_t, lenN);
TILING_DATA_FIELD_DEF(int64_t, lenC);
TILING_DATA_FIELD_DEF(int64_t, lenSrcH);
TILING_DATA_FIELD_DEF(int64_t, lenSrcW);
TILING_DATA_FIELD_DEF(int64_t, lenDesH);
TILING_DATA_FIELD_DEF(int64_t, lenDesW);
TILING_DATA_FIELD_DEF(int64_t, nFactor);
TILING_DATA_FIELD_DEF(int64_t, hFactor);
TILING_DATA_FIELD_DEF(int64_t, wFactor);
TILING_DATA_FIELD_DEF(int64_t, cFactor);
TILING_DATA_FIELD_DEF(int64_t, hwFactor);
TILING_DATA_FIELD_DEF(int64_t, ubNFactor);
TILING_DATA_FIELD_DEF(int64_t, ubHFactor);
TILING_DATA_FIELD_DEF(int64_t, ubWFactor);
TILING_DATA_FIELD_DEF(int64_t, ubCFactor);
TILING_DATA_FIELD_DEF(int64_t, splitBlockFactor);     // for simt
TILING_DATA_FIELD_DEF(int64_t, splitBlockTailFactor); // for simt
TILING_DATA_FIELD_DEF(int64_t, srcStartW);            // sync: W offset of local window in source global image
TILING_DATA_FIELD_DEF(int64_t, dstStartW);            // sync: W offset of local window in output global image
TILING_DATA_FIELD_DEF(int64_t, copyLineC); // sync: channel elems in one continuous W line (NCHW=1, NHWC=lenC)
TILING_DATA_FIELD_DEF(float, scaleW);
TILING_DATA_FIELD_DEF(float, scaleH);
TILING_DATA_FIELD_DEF(int64_t, ubHWFactor);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SyncResizeBilinearV2, SyncResizeBilinearV2TilingData)

// 平台参数（coreNum/UB）在 Tiling 内通过 TilingContext::GetPlatformInfo 直接获取（HOST-4），
// CompileInfo 不再承载运行时平台参数（也不再用 int32 承载 ubSize）。
struct SyncResizeBilinearV2CompileInfo {};
} // namespace optiling

#endif // CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_SYNC_RESIZE_BILINEAR_V2_ASCENDC_H_
