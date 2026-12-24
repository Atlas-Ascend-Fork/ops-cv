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
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "median_filter3_d_validation.h"
#include "../op_kernel/median_filter3_d_tiling_data.h"
#include "../op_kernel/median_filter3_d_tiling_key.h"
namespace optiling {
namespace {
constexpr uint64_t UB_RESERVE_BYTES = 8192U;
constexpr uint64_t TILE_ALIGN_LANES = 32U;
constexpr uint64_t MAX_TILE_LANES = 256U;

struct MedianParsed {
    uint32_t k[3]{0, 0, 0};
    uint32_t mode = 0;
    float cval = 0.0f;
    uint32_t count = 0;
    uint32_t padded = 1;
    uint32_t tile = 0;
    uint32_t cores = 0;
    uint64_t sysWorkspaceSize = 0;
};

ge::graphStatus ValidateInputsAndPlatform(gert::TilingContext* ctx, MedianParsed& parsed)
{
    if (ctx == nullptr) {
        OP_LOGE("MedianFilter3D", "TilingContext is nullptr.");
        return ge::GRAPH_FAILED;
    }
    if (ctx->GetInputShape(0) == nullptr || ctx->GetOutputShape(0) == nullptr || ctx->GetInputDesc(0) == nullptr ||
        ctx->GetOutputDesc(0) == nullptr || ctx->GetPlatformInfo() == nullptr) {
        OP_LOGE(ctx->GetNodeName(), "Missing input/output shape, descriptor, or platform info.");
        return ge::GRAPH_FAILED;
    }
    const auto& s = ctx->GetInputShape(0)->GetStorageShape();
    const auto dt = ctx->GetInputDesc(0)->GetDataType();
    if (!MedianFilter3DHost::ValidShape(s, false) || s != ctx->GetOutputShape(0)->GetStorageShape() ||
        !MedianFilter3DHost::Dtype(dt) || dt != ctx->GetOutputDesc(0)->GetDataType() ||
        !MedianFilter3DHost::Parse(ctx->GetAttrs(), parsed.k, parsed.mode, parsed.cval) ||
        (parsed.mode == 1 && dt == ge::DT_UINT8 &&
         (!std::isfinite(parsed.cval) || parsed.cval < 0 || parsed.cval > 255))) {
        OP_LOGE(ctx->GetNodeName(), "Invalid shape/dtype/attributes: rank 3-5, positive dims, <=INT32_MAX elements, "
                                    "window product <=1024, REFLECT/CONSTANT; uint8 CONSTANT cval in [0,255].");
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    parsed.cores = platform.GetCoreNumAiv();
    parsed.sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    parsed.count = parsed.k[0] * parsed.k[1] * parsed.k[2];
    parsed.padded = 1;
    while (parsed.padded < parsed.count) {
        parsed.padded *= 2;
    }
    // Planes + comparator temp + fp16 cast temp + input/output queues (one slot each).
    const uint64_t perLane = static_cast<uint64_t>(parsed.padded) * 4U + 4U + 2U + 2U * 4U;
    if (parsed.cores == 0 || ub <= UB_RESERVE_BYTES + TILE_ALIGN_LANES * perLane) {
        OP_LOGE(ctx->GetNodeName(), "Insufficient AIV cores or UB size for MedianFilter3D.");
        return ge::GRAPH_FAILED;
    }
    parsed.tile = static_cast<uint32_t>(
        std::min<uint64_t>(MAX_TILE_LANES, ((ub - UB_RESERVE_BYTES) / perLane / TILE_ALIGN_LANES) * TILE_ALIGN_LANES));
    if (parsed.tile == 0) {
        OP_LOGE(ctx->GetNodeName(), "Computed zero tile width for MedianFilter3D.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

struct MedianFilter3DCompileInfo {};

static ge::graphStatus TilingMedianFilter3D(gert::TilingContext* ctx)
{
    MedianParsed parsed;
    if (ValidateInputsAndPlatform(ctx, parsed) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto* t = ctx->GetTilingData<MedianFilter3DTilingData>();
    auto* ws = ctx->GetWorkspaceSizes(1);
    if (t == nullptr || ws == nullptr) {
        OP_LOGE(ctx->GetNodeName(), "TilingData or workspace buffer is nullptr.");
        return ge::GRAPH_FAILED;
    }
    *t = {};
    const auto& s = ctx->GetInputShape(0)->GetStorageShape();
    const size_t rank = s.GetDimNum();
    t->d = static_cast<uint32_t>(s.GetDim(rank - 3));
    t->h = static_cast<uint32_t>(s.GetDim(rank - 2));
    t->w = static_cast<uint32_t>(s.GetDim(rank - 1));
    t->rows = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        t->rows *= static_cast<uint64_t>(s.GetDim(i));
    }
    t->kd = parsed.k[0];
    t->kh = parsed.k[1];
    t->kw = parsed.k[2];
    t->count = parsed.count;
    t->padded = parsed.padded;
    t->tile = parsed.tile;
    t->tilesPerRow = static_cast<uint32_t>((static_cast<uint64_t>(t->w) - 1U) / parsed.tile + 1U);
    t->tasks = t->rows * t->tilesPerRow;
    t->cores = static_cast<uint32_t>(std::min<uint64_t>(parsed.cores, t->tasks));
    t->mode = parsed.mode;
    t->cval = parsed.cval;
    if (t->cores == 0 || ctx->SetBlockDim(t->cores) != ge::GRAPH_SUCCESS || ctx->SetTilingKey(0) != ge::GRAPH_SUCCESS) {
        OP_LOGE(ctx->GetNodeName(), "Failed to set block dim or tiling key.");
        return ge::GRAPH_FAILED;
    }
    ws[0] = parsed.sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseMedianFilter3D(gert::TilingParseContext* ctx)
{
    if (ctx == nullptr) {
        OP_LOGE("MedianFilter3D", "TilingParseContext is nullptr.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MedianFilter3D)
    .Tiling(TilingMedianFilter3D)
    .TilingParse<MedianFilter3DCompileInfo>(ParseMedianFilter3D);
} // namespace optiling
