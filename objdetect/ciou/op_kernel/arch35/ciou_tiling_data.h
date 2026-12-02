/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CIOU_TILING_DATA_H_
#define CIOU_TILING_DATA_H_

struct CIoUTilingData {
    int32_t totalNum = 0;
    // RegBase tile schedule (numCores == SetBlockDim)
    int32_t tileN = 0;
    int32_t tileNTail = 0;
    int32_t numTiles = 0;
    int32_t numCores = 0;
    int32_t tilesMain = 0;
    int32_t coresTail = 0;
    int32_t perBufBytes = 0;
};

#endif // CIOU_TILING_DATA_H_
