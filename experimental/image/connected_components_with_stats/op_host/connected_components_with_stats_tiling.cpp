/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/connected_components_with_stats_tiling_data.h"
#include "../op_kernel/connected_components_with_stats_tiling_key.h"
namespace optiling {
struct CcCompileInfo {};
constexpr uint32_t MIN_TILED_PIXELS = 262144;
constexpr uint32_t MIN_TILE_DIM = 32;
constexpr uint32_t TILE_WIDTH = 64;
constexpr uint32_t DEFAULT_TILE_HEIGHT = 32;
constexpr uint32_t SHORT_TILE_HEIGHT = 16;
constexpr uint32_t SHORT_TILE_COST_NUMERATOR = 7;
constexpr uint32_t SHORT_TILE_COST_DENOMINATOR = 8;
constexpr uint32_t MIN_PARALLEL_PIXELS = 256;
constexpr uint32_t SMALL_IMAGE_PIXELS = 4096;
constexpr uint32_t SMALL_IMAGE_CORE_LIMIT = 16;
constexpr uint32_t MEDIUM_IMAGE_CORE_LIMIT = 32;
constexpr uint32_t MIN_PAIR_MATRIX_PIXELS = 1048576;
static uint32_t CcTileHeight(uint32_t height, uint32_t width, uint32_t cores)
{
    if (height * width < MIN_TILED_PIXELS || height < MIN_TILE_DIM || width < MIN_TILE_DIM) {
        return DEFAULT_TILE_HEIGHT;
    }
    const uint32_t columns = (width + TILE_WIDTH - 1) / TILE_WIDTH;
    auto busiest = [=](uint32_t tileHeight) {
        const uint32_t tiles = ((height + tileHeight - 1) / tileHeight) * columns;
        auto prefix = [=](uint32_t tile) {
            const uint32_t y = std::min(height, tile / columns * tileHeight);
            return y * width + std::min(tileHeight, height - y) * std::min(width, tile % columns * TILE_WIDTH);
        };
        uint32_t work = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            work = std::max(work, prefix(tiles * (core + 1) / cores) - prefix(tiles * core / cores));
        }
        return work;
    };
    // Use valid pixel areas at the real contiguous partition boundaries. This
    // avoids treating a one-column/one-row edge tile like a full tile.
    return busiest(SHORT_TILE_HEIGHT) * SHORT_TILE_COST_DENOMINATOR <=
                   busiest(DEFAULT_TILE_HEIGHT) * SHORT_TILE_COST_NUMERATOR ?
               SHORT_TILE_HEIGHT :
               DEFAULT_TILE_HEIGHT;
}

static ge::graphStatus CcTiling(gert::TilingContext* context)
{
    const auto* input = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    if (input == nullptr || desc == nullptr || desc->GetDataType() != ge::DT_UINT8 ||
        desc->GetStorageFormat() != ge::FORMAT_ND) {
        return ge::GRAPH_FAILED;
    }
    const auto& shape = input->GetStorageShape();
    if (shape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t h = shape.GetDim(0), w = shape.GetDim(1);
    if (h <= 0 || w <= 0 || h > CC_MAX_DIM || w > CC_MAX_DIM) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* attr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    const int64_t connectivity = attr == nullptr ? 8 : *attr;
    if (connectivity != 4 && connectivity != 8) {
        return ge::GRAPH_FAILED;
    }
    const int64_t capacity = 1 + (connectivity == 4 ? (h * w + 1) / 2 : ((h + 1) / 2) * ((w + 1) / 2));
    const gert::Shape expected[] = {gert::Shape({1}), shape, gert::Shape({capacity, 5}), gert::Shape({capacity, 2})};
    for (size_t i = 0; i < 4; ++i) {
        const auto* output = context->GetOutputShape(i);
        const auto* od = context->GetOutputDesc(i);
        if (output == nullptr || od == nullptr || output->GetStorageShape() != expected[i] ||
            od->GetDataType() != (i == 3 ? ge::DT_FLOAT : ge::DT_INT32) || od->GetStorageFormat() != ge::FORMAT_ND) {
            return ge::GRAPH_FAILED;
        }
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aivCores = platform.GetCoreNumAiv();
    if (aivCores == 0) {
        OP_LOGE(context->GetNodeName(), "ConnectedComponentsWithStats requires at least one AIV core.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    // Three uint32 rows, uint8 input, padded half input, three bit masks,
    // integer statistics and centroids.
    const uint64_t rowBytes = (w + 31) / 32 * 32;
    const uint64_t declaredUb = 8192 + 12 * rowBytes + (w + 127) / 128 * 256 + 3 * ((w + 255) / 256 * 32) +
                                CC_STATS_BATCH * 28;
    if (ub < declaredUb + 8192) {
        return ge::GRAPH_FAILED;
    }
    auto* data = context->GetTilingData<ConnectedComponentsWithStatsTilingData>();
    if (data == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data->height = h;
    data->width = w;
    data->connectivity = connectivity;
    data->capacity = capacity;
    uint32_t cores = h * w < MIN_PARALLEL_PIXELS ? 1 : std::min(CC_MAX_CORES, aivCores);
    const uint32_t rows = connectivity == 8 ? (h + 1) / 2 : h;
    const bool parallelLine = (h == 1 || w == 1) && h * w >= MIN_PARALLEL_PIXELS;
    cores = std::min(cores, parallelLine ? static_cast<uint32_t>(h * w) : rows);
    if (h * w < MIN_TILED_PIXELS) {
        cores = std::min(cores, MEDIUM_IMAGE_CORE_LIMIT);
    }
    if (h * w < SMALL_IMAGE_PIXELS) {
        cores = std::min(cores, SMALL_IMAGE_CORE_LIMIT);
    }
    data->tileHeight = CcTileHeight(h, w, cores);
    context->SetBlockDim(cores);
    uint64_t mode = h >= MIN_TILE_DIM && w >= MIN_TILE_DIM && h * w >= MIN_TILED_PIXELS ?
                        (connectivity == 4 ? 0 : 2) + (data->tileHeight == SHORT_TILE_HEIGHT ? 1 : 2) :
                        (connectivity == 4 ? 0 : 5);
    // Specialize the measured large32-row geometry. Other tiles retain
    // exact provisional pixel labels; existing workspace remains sufficient.
    if (connectivity == 8 && h >= MIN_TILE_DIM && w >= MIN_TILE_DIM && h * w >= MIN_PAIR_MATRIX_PIXELS &&
        data->tileHeight == DEFAULT_TILE_HEIGHT) {
        mode = 6;
    }
    if (parallelLine) {
        mode = 7;
    }
    context->SetTilingKey(GET_TPL_TILING_KEY(mode));
    if (cores > 1 && context->SetScheduleMode(1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t parentSlots = static_cast<uint64_t>(rows) * (((w + 1) / 2 + 15) / 16 * 16);
    const uint64_t runSlots = parentSlots + 1;
    workspace[0] = platform.GetLibApiWorkSpaceSize() + CC_CONTROL_BYTES + rows * 64ULL + CC_ROW_NODE_PREFIX_BYTES +
                   runSlots * sizeof(CcRowNode) + parentSlots * 2 * sizeof(uint32_t);
    if (h * w >= MIN_TILED_PIXELS && h >= MIN_TILE_DIM && w >= MIN_TILE_DIM) {
        const uint64_t tileHeight = data->tileHeight;
        const uint64_t tiles = ((h + tileHeight - 1) / tileHeight) * ((w + TILE_WIDTH - 1) / TILE_WIDTH);
        const uint64_t tileStride = (TILE_WIDTH * tileHeight / (connectivity == 4 ? 2 : 4) + 16) / 16 * 16;
        const uint64_t tileSlots = tiles * tileStride;
        const uint64_t tileWorkspace = CC_CONTROL_BYTES + tiles * 64 + tileSlots * (sizeof(CcRunNode) + 4) +
                                       (connectivity == 8 && h * w >= MIN_PAIR_MATRIX_PIXELS ?
                                            tiles * (144 * tileHeight + 512) :
                                            0);
        workspace[0] = std::max(workspace[0], platform.GetLibApiWorkSpaceSize() + tileWorkspace);
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus CcParse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(ConnectedComponentsWithStats).Tiling(CcTiling).TilingParse<CcCompileInfo>(CcParse);
} // namespace optiling
