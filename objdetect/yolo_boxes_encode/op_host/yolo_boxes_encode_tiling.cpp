/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "YoloBoxesEncodeKey_tilingkey.h"
#include "YoloBoxesEncodeTiling_tiling.h"
#include "yolo_boxes_encode_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
namespace optiling {
struct YoloBoxesEncodeCompileInfo {};
static ge::graphStatus Tiling(gert::TilingContext* ctx)
{
    if (!ctx || !ctx->GetPlatformInfo() || !ctx->GetAttrs() || !ctx->GetOutputDesc(0) || !ctx->GetInputDesc(0) ||
        !ctx->GetInputDesc(1) || !ctx->GetInputDesc(2))
        return ge::GRAPH_FAILED;
    const auto dtype = ctx->GetInputDesc(0)->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16) || ctx->GetInputDesc(1)->GetDataType() != dtype ||
        ctx->GetInputDesc(2)->GetDataType() != ge::DT_INT32 || ctx->GetOutputDesc(0)->GetDataType() != dtype)
        return ge::GRAPH_FAILED;
    const char* mode = ctx->GetAttrs()->GetStr(0);
    if (!mode || (std::strcmp(mode, "high_precision") && std::strcmp(mode, "high_performance")))
        return ge::GRAPH_FAILED;
    const auto* a = ctx->GetRequiredInputShape(0);
    const auto* g = ctx->GetRequiredInputShape(1);
    const auto* s = ctx->GetRequiredInputShape(2);
    const auto* o = ctx->GetOutputShape(0);
    if (!a || !g || !s || !o)
        return ge::GRAPH_FAILED;
    const auto& as = a->GetStorageShape();
    const auto& gs = g->GetStorageShape();
    const auto& ss = s->GetStorageShape();
    const auto& os = o->GetStorageShape();
    if (as.GetDimNum() != 2 || gs.GetDimNum() != 2 || ss.GetDimNum() != 1 || os.GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    const int64_t n = as.GetDim(0);
    if (n < 1 || n > 20480 || as.GetDim(1) != 4 || gs.GetDim(0) != n || gs.GetDim(1) != 4 || ss.GetDim(0) != n ||
        os.GetDim(0) != n || os.GetDim(1) != 4)
        return ge::GRAPH_FAILED;
    const int64_t tasks = (n + 63) / 64;
    const int64_t budget = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo()).GetCoreNumAiv();
    if (budget <= 0)
        return ge::GRAPH_FAILED;
    const int64_t cores = std::min({int64_t{28}, budget, tasks});
    auto* raw = ctx->GetRawTilingData();
    auto* ws = ctx->GetWorkspaceSizes(1);
    if (!raw || !ws || !raw->GetData() || raw->GetCapacity() < sizeof(YoloBoxesEncodeTiling))
        return ge::GRAPH_FAILED;
    auto* tiling = ctx->GetTilingData<YoloBoxesEncodeTiling>();
    if (!tiling)
        return ge::GRAPH_FAILED;
    tiling->N = n;
    tiling->groups_per_core = (tasks + cores - 1) / cores;
    raw->SetDataSize(sizeof(YoloBoxesEncodeTiling));
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(std::strcmp(mode, "high_performance") == 0)));
    ctx->SetBlockDim(static_cast<uint32_t>(cores));
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(YoloBoxesEncode).Tiling(Tiling).TilingParse<YoloBoxesEncodeCompileInfo>(Parse);
} // namespace optiling
