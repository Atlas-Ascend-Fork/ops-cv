/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "RotatedIouKey_tilingkey.h"
#include "rotated_iou_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
namespace optiling {
struct RotatedIouCompileInfo {};
static ge::graphStatus Tiling(gert::TilingContext* ctx)
{
    if (!ctx || !ctx->GetPlatformInfo() || !ctx->GetAttrs() || !ctx->GetInputDesc(0) || !ctx->GetInputDesc(1) ||
        !ctx->GetOutputDesc(0))
        return ge::GRAPH_FAILED;
    if (ctx->GetInputDesc(0)->GetDataType() != ge::DT_FLOAT || ctx->GetInputDesc(1)->GetDataType() != ge::DT_FLOAT ||
        ctx->GetOutputDesc(0)->GetDataType() != ge::DT_FLOAT)
        return ge::GRAPH_FAILED;
    const bool* trans = ctx->GetAttrs()->GetBool(0);
    const char* mode = ctx->GetAttrs()->GetStr(1);
    const bool* isCross = ctx->GetAttrs()->GetBool(2);
    const float* vThreshold = ctx->GetAttrs()->GetFloat(3);
    const float* eThreshold = ctx->GetAttrs()->GetFloat(4);
    if (!trans || !mode || !isCross || !vThreshold || !eThreshold ||
        (std::strcmp(mode, "iou") != 0 && std::strcmp(mode, "iof") != 0) || *vThreshold != 0.0F || *eThreshold != 0.0F)
        return ge::GRAPH_FAILED;
    const auto* b = ctx->GetRequiredInputShape(0);
    const auto* g = ctx->GetRequiredInputShape(1);
    const auto* o = ctx->GetOutputShape(0);
    if (!b || !g || !o)
        return ge::GRAPH_FAILED;
    const auto& bs = b->GetStorageShape();
    const auto& gs = g->GetStorageShape();
    const auto& os = o->GetStorageShape();
    if (bs.GetDimNum() != 3 || gs.GetDimNum() != 3 || os.GetDimNum() != 3 || bs.GetDim(1) != 5 || gs.GetDim(1) != 5)
        return ge::GRAPH_FAILED;
    const int64_t batch = bs.GetDim(0);
    const int64_t n = bs.GetDim(2);
    const int64_t k = gs.GetDim(2);
    if (batch < 1 || n < 1 || k < 1 || gs.GetDim(0) != batch || batch > 8 || n > 65472 || k > 2000)
        return ge::GRAPH_FAILED;
    if (*isCross) {
        if (os.GetDim(0) != batch || os.GetDim(1) != n || os.GetDim(2) != k)
            return ge::GRAPH_FAILED;
    } else {
        if (n != k || os.GetDim(0) != batch || os.GetDim(1) != n || os.GetDim(2) != 1)
            return ge::GRAPH_FAILED;
    }
    if (batch * n * k > 31426560)
        return ge::GRAPH_FAILED;
    const int64_t tiles = (k + 63) / 64;
    const int64_t tasks = *isCross ? batch * n * tiles : batch * ((n + 63) / 64);
    const int64_t budget = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo()).GetCoreNumAiv();
    if (budget <= 0 || tasks <= 0)
        return ge::GRAPH_FAILED;
    const int64_t cores = std::min(tasks, budget);
    RotatedIouTilingData tiling;
    auto* raw = ctx->GetRawTilingData();
    auto* ws = ctx->GetWorkspaceSizes(1);
    if (!raw || !ws || !raw->GetData() || raw->GetCapacity() < tiling.GetDataSize())
        return ge::GRAPH_FAILED;
    tiling.set_batch(batch);
    tiling.set_n(n);
    tiling.set_k(k);
    tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tiling.GetDataSize());
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(*trans ? 1 : 0),
                                         static_cast<uint64_t>(std::strcmp(mode, "iou") == 0 ? 0 : 1),
                                         static_cast<uint64_t>(*isCross ? 1 : 0)));
    ctx->SetBlockDim(static_cast<uint32_t>(cores));
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(RotatedIou).Tiling(Tiling).TilingParse<RotatedIouCompileInfo>(Parse);
} // namespace optiling
