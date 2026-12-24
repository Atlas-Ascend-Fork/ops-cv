/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "clahe_validation.h"
#include "../op_kernel/clahe_tiling_data.h"
#include "../op_kernel/clahe_tiling_key.h"

namespace optiling {
struct ClaheCompileInfo {};
namespace {
constexpr uint64_t SYSTEM_WORKSPACE = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t ARENA_BYTES = 184320ULL;
constexpr uint64_t UB_RESERVE = 8192ULL;

struct ClaheMeta {
    uint64_t n = 1ULL;
    int64_t h = 0;
    int64_t w = 0;
    int64_t gx = 0;
    int64_t gy = 0;
    uint64_t th = 0ULL;
    uint64_t tw = 0ULL;
    float clip = 0.0f;
    ge::DataType dtype = ge::DT_UNDEFINED;
    uint32_t cores = 0U;
};

ge::graphStatus Failure(gert::TilingContext* ctx, const char* message)
{
    OP_LOGE(ctx == nullptr ? "Clahe" : ctx->GetNodeName(), "%s", message);
    return ge::GRAPH_FAILED;
}

ge::graphStatus ParseClaheInputs(gert::TilingContext* ctx, ClaheMeta& meta)
{
    if (ctx == nullptr || ctx->GetInputShape(0) == nullptr || ctx->GetInputDesc(0) == nullptr ||
        ctx->GetOutputShape(0) == nullptr || ctx->GetOutputDesc(0) == nullptr || ctx->GetAttrs() == nullptr) {
        return Failure(ctx, "input, output or attributes are null");
    }
    const auto& shape = ctx->GetInputShape(0)->GetStorageShape();
    const auto& out = ctx->GetOutputShape(0)->GetStorageShape();
    meta.dtype = ctx->GetInputDesc(0)->GetDataType();
    if (!ClaheHost::ValidShape(shape, false) || shape != out ||
        (meta.dtype != ge::DT_UINT8 && meta.dtype != ge::DT_UINT16) ||
        ctx->GetOutputDesc(0)->GetDataType() != meta.dtype) {
        return Failure(ctx, "expected matching uint8/uint16 tensors [H,W], [N,H,W] or [N,1,H,W], N in [1,256]");
    }
    const auto* clip = ctx->GetAttrs()->GetAttrPointer<float>(0);
    const auto* grid = ctx->GetAttrs()->GetListInt(1);
    if (clip == nullptr || !std::isfinite(*clip) || grid == nullptr || grid->GetSize() != 2 ||
        grid->GetData() == nullptr) {
        return Failure(ctx, "clip_limit must be finite and tile_grid_size must have two integers");
    }
    meta.clip = *clip;
    meta.gx = grid->GetData()[0];
    meta.gy = grid->GetData()[1];
    const auto rank = shape.GetDimNum();
    meta.h = shape.GetDim(rank - 2);
    meta.w = shape.GetDim(rank - 1);
    meta.n = (rank == 2U) ? 1ULL : static_cast<uint64_t>(shape.GetDim(0));

    constexpr int64_t LIMIT = std::numeric_limits<int32_t>::max();
    if (meta.gx < 1 || meta.gy < 1 || meta.gx > LIMIT || meta.gy > LIMIT || meta.gx > LIMIT / meta.gy ||
        meta.h > LIMIT || meta.w > LIMIT) {
        return Failure(ctx, "image or grid dimensions exceed the OpenCV int32 range");
    }
    const bool extend = meta.h % meta.gy != 0 || meta.w % meta.gx != 0;
    const uint64_t eh = static_cast<uint64_t>(meta.h) +
                        (extend ? static_cast<uint64_t>(meta.gy - meta.h % meta.gy) : 0ULL);
    const uint64_t ew = static_cast<uint64_t>(meta.w) +
                        (extend ? static_cast<uint64_t>(meta.gx - meta.w % meta.gx) : 0ULL);
    meta.th = eh / static_cast<uint64_t>(meta.gy);
    meta.tw = ew / static_cast<uint64_t>(meta.gx);
    if (eh > static_cast<uint64_t>(LIMIT) || ew > static_cast<uint64_t>(LIMIT) ||
        meta.th > static_cast<uint64_t>(LIMIT) / meta.tw ||
        static_cast<uint64_t>(meta.h) * static_cast<uint64_t>(meta.w) > static_cast<uint64_t>(INT64_MAX) / meta.n) {
        return Failure(ctx, "padded dimensions, tile area or tensor element count overflow");
    }
    if (ctx->GetPlatformInfo() == nullptr) {
        return Failure(ctx, "platform information is null");
    }
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    uint64_t ub = 0ULL;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    meta.cores = platform.GetCoreNumAiv();
    if (meta.cores == 0U || ub < ARENA_BYTES + UB_RESERVE) {
        return Failure(ctx, "Clahe requires AIV cores and at least 192512 bytes of UB");
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FillClaheTilingData(gert::TilingContext* ctx, const ClaheMeta& meta)
{
    auto* data = ctx->GetTilingData<ClaheTilingData>();
    auto* workspace = ctx->GetWorkspaceSizes(1);
    if (data == nullptr || workspace == nullptr) {
        return Failure(ctx, "tiling data or workspace buffer is null");
    }
    *data = {};
    data->batch = static_cast<uint32_t>(meta.n);
    data->height = static_cast<uint32_t>(meta.h);
    data->width = static_cast<uint32_t>(meta.w);
    data->tilesX = static_cast<uint32_t>(meta.gx);
    data->tilesY = static_cast<uint32_t>(meta.gy);
    data->tileWidth = static_cast<uint32_t>(meta.tw);
    data->tileHeight = static_cast<uint32_t>(meta.th);
    data->bins = (meta.dtype == ge::DT_UINT8) ? 256U : 65536U;
    const uint64_t area = meta.th * meta.tw;
    if (meta.clip > 0.0f) {
        const double normalized = static_cast<double>(meta.clip) * area / data->bins;
        data->clipCount = (normalized >= area) ? static_cast<uint32_t>(area) :
                                                 std::max<uint32_t>(1U, static_cast<uint32_t>(normalized));
    }
    data->imageElements = static_cast<uint64_t>(meta.h) * static_cast<uint64_t>(meta.w);
    const uint64_t tileCount = meta.n * static_cast<uint64_t>(meta.gx) * static_cast<uint64_t>(meta.gy);
    if (tileCount > static_cast<uint64_t>(INT64_MAX) / (static_cast<uint64_t>(data->bins) * sizeof(uint16_t))) {
        return Failure(ctx, "LUT workspace size overflows int64");
    }
    data->lutElements = tileCount * static_cast<uint64_t>(data->bins);
    data->regionCount = meta.n * (static_cast<uint64_t>(meta.gx) + 1ULL) * (static_cast<uint64_t>(meta.gy) + 1ULL);
    data->coreNum = static_cast<uint32_t>(
        std::min<uint64_t>(meta.cores, std::max<uint64_t>(tileCount, data->regionCount)));
    data->wideHistogram = (meta.dtype == ge::DT_UINT16 && area > 65534ULL &&
                           (data->clipCount == 0U || data->clipCount > 65534U)) ?
                              1U :
                              0U;
    data->lutScale = static_cast<float>(data->bins - 1U) / static_cast<float>(area);
    data->invTileWidth = 1.0f / static_cast<float>(meta.tw);
    data->invTileHeight = 1.0f / static_cast<float>(meta.th);
    const uint64_t lutBytes = data->lutElements * sizeof(uint16_t);
    const uint64_t histogramBytes = data->wideHistogram != 0U ? static_cast<uint64_t>(data->coreNum) * 65536ULL * 4ULL :
                                                                0ULL;
    if (lutBytes > static_cast<uint64_t>(INT64_MAX) - histogramBytes - SYSTEM_WORKSPACE) {
        return Failure(ctx, "workspace size overflows int64");
    }
    workspace[0] = SYSTEM_WORKSPACE + lutBytes + histogramBytes;
    if (ctx->SetBlockDim(data->coreNum) != ge::GRAPH_SUCCESS ||
        ctx->SetTilingKey(CLAHE_SCH_MODE) != ge::GRAPH_SUCCESS) {
        return Failure(ctx, "SetBlockDim or SetTilingKey failed");
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingCLAHE(gert::TilingContext* ctx)
{
    ClaheMeta meta{};
    if (ParseClaheInputs(ctx, meta) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return FillClaheTilingData(ctx, meta);
}
} // namespace

static ge::graphStatus ParseCLAHE(gert::TilingParseContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("Clahe", "TilingParseContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Clahe).Tiling(TilingCLAHE).TilingParse<ClaheCompileInfo>(ParseCLAHE);
} // namespace optiling
