/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONNECTED_COMPONENTS_WITH_STATS_TILING_DATA_H
#define CONNECTED_COMPONENTS_WITH_STATS_TILING_DATA_H
#include <cstdint>
constexpr uint32_t CC_CONTROL_BYTES = 5120;
constexpr uint32_t CC_STATS_BATCH = 4096;
constexpr uint32_t CC_MAX_DIM = 4096;
constexpr uint32_t CC_MAX_CORES = 40;
struct ConnectedComponentsWithStatsTilingData {
    uint32_t height;
    uint32_t width;
    uint32_t connectivity;
    uint32_t capacity;
    uint32_t tileHeight;
};
// Node1 starts on a cache line; each logical row has a multiple of 16 slots.
// Row boundaries stay 64B-aligned even with packed records, isolating writers.
struct CcRunNode {
    uint32_t size;
    uint16_t left, top, right, bottom;
    uint32_t area;
    uint16_t start, length;
    uint32_t label;
    uint64_t sumX, sumY;
};
static_assert(sizeof(CcRunNode) == 40, "packed GM node size");
// Geometry and parents occupy separate uint32 planes. The union size is
// reused for the compact label only after all unions have completed.
constexpr uint32_t CC_ROW_NODE_PREFIX_BYTES = 32;
struct CcRowNode {
    uint32_t sizeOrLabel, area;
    uint16_t left, top, right, bottom;
    uint64_t sumX, sumY;
};
static_assert(sizeof(CcRowNode) == 32, "row root statistics size");
#endif
