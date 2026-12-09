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
 * \brief sync_resize_bilinear_v2 tiling data definition for kernel UT
 */

#ifndef SYNC_RESIZE_BILINEAR_V2_TILING_DEFH
#define SYNC_RESIZE_BILINEAR_V2_TILING_DEFH

#include <cstdint>
#include <cstring>
#include "kernel_tiling/kernel_tiling.h"

// Define struct directly in UT directory (no dependency on op_kernel layer)
// 字段名/类型/顺序必须与 op_host/arch35/sync_resize_bilinear_v2_tiling_arch35.h 中
// BEGIN_TILING_DATA_DEF(SyncResizeBilinearV2TilingData) 的声明保持完全一致
// （25 个 int64 + 相邻打包的两个 float scaleW/scaleH + 末尾 int64 ubHWFactor）。
struct SyncResizeBilinearV2TilingData {
    int64_t tilingKey;
    int64_t realCoreNum;
    int64_t ubSize;
    int64_t alignCorners;
    int64_t halfPixelCenters;
    int64_t lenN;
    int64_t lenC;
    int64_t lenSrcH;
    int64_t lenSrcW;
    int64_t lenDesH;
    int64_t lenDesW;
    int64_t nFactor;
    int64_t hFactor;
    int64_t wFactor;
    int64_t cFactor;
    int64_t hwFactor;
    int64_t ubNFactor;
    int64_t ubHFactor;
    int64_t ubWFactor;
    int64_t ubCFactor;
    int64_t splitBlockFactor;
    int64_t splitBlockTailFactor;
    int64_t srcStartW; // sync: W offset of local window in source global image
    int64_t dstStartW; // sync: W offset of local window in output global image
    int64_t copyLineC; // sync: channel elems in one continuous W line (NCHW=1, NHWC=lenC)
    float scaleW;
    float scaleH;
    int64_t ubHWFactor;
};

#define __aicore__
#ifdef __NPU_TILING__
inline __aicore__ void InitTilingData(const __gm__ uint8_t* tiling, SyncResizeBilinearV2TilingData* constData)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)constData;
    for (auto i = 0; i < sizeof(SyncResizeBilinearV2TilingData) / 4; i++)
        *(dst + i) = *(src + i);
}
#else
inline void InitTilingData(uint8_t* tiling, SyncResizeBilinearV2TilingData* constData)
{
    memcpy(constData, tiling, sizeof(SyncResizeBilinearV2TilingData));
}
#endif // __NPU_TILING__

#define CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)              \
    __ubuf__ tilingStruct* tilingDataPointer = reinterpret_cast<__ubuf__ tilingStruct*>( \
        (__ubuf__ uint8_t*)(tilingPointer));

#define INIT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer) \
    CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer);

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
    SyncResizeBilinearV2TilingData tilingData; \
    InitTilingData(tilingArg, &tilingData)

#define REGISTER_TILING_DEFAULT(T)

#endif // SYNC_RESIZE_BILINEAR_V2_TILING_DEFH
