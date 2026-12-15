/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "IouKey_tilingkey.h"
#include "iou_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
namespace optiling {
struct IouCompileInfo {};
static ge::graphStatus Tiling(gert::TilingContext* ctx)
{
    if (!ctx || !ctx->GetPlatformInfo() || !ctx->GetAttrs() || !ctx->GetInputDesc(0) || !ctx->GetInputDesc(1) ||
        !ctx->GetOutputDesc(0))
        return ge::GRAPH_FAILED;
    const auto dtype = ctx->GetInputDesc(0)->GetDataType();
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) || ctx->GetInputDesc(1)->GetDataType() != dtype ||
        ctx->GetOutputDesc(0)->GetDataType() != dtype)
        return ge::GRAPH_FAILED;
    const char* mode = ctx->GetAttrs()->GetStr(0);
    const float* eps = ctx->GetAttrs()->GetFloat(1);
    const bool* aligned = ctx->GetAttrs()->GetBool(2);
    if (!mode || !eps || !aligned || (std::strcmp(mode, "iou") != 0 && std::strcmp(mode, "iof") != 0) ||
        (*eps != 0.0F && *eps != 0.01F && *eps != 1.0F))
        return ge::GRAPH_FAILED;
    const auto* b = ctx->GetRequiredInputShape(0);
    const auto* g = ctx->GetRequiredInputShape(1);
    const auto* o = ctx->GetOutputShape(0);
    if (!b || !g || !o)
        return ge::GRAPH_FAILED;
    const auto& bs = b->GetStorageShape();
    const auto& gs = g->GetStorageShape();
    const auto& os = o->GetStorageShape();
    if (bs.GetDimNum() != 2 || gs.GetDimNum() != 2 || os.GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    int64_t n = 0, m = 0;
    if (*aligned) {
        n = bs.GetDim(1);
        m = n;
        if (bs.GetDim(0) != 4 || gs.GetDim(0) != 4 || gs.GetDim(1) != n || os.GetDim(0) != n || os.GetDim(1) != 1)
            return ge::GRAPH_FAILED;
    } else {
        n = bs.GetDim(0);
        m = gs.GetDim(0);
        if (bs.GetDim(1) != 4 || gs.GetDim(1) != 4 || os.GetDim(0) != m || os.GetDim(1) != n)
            return ge::GRAPH_FAILED;
    }
    if (n <= 0 || m <= 0 || n > std::numeric_limits<int64_t>::max() / m ||
        n * m > std::numeric_limits<int64_t>::max() / 4)
        return ge::GRAPH_FAILED;
    const int64_t groupRows = *aligned ? 1 : 8 / std::gcd(n, int64_t{8});
    const int64_t work = *aligned ? (n + 255) / 256 : (n > 256 ? (n * m + 255) / 256 : (m + groupRows - 1) / groupRows);
    const int64_t budget = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo()).GetCoreNumAiv();
    if (budget <= 0 || work <= 0)
        return ge::GRAPH_FAILED;
    const int64_t cores = std::min(work, budget);
    IouTilingData tiling;
    auto* raw = ctx->GetRawTilingData();
    auto* ws = ctx->GetWorkspaceSizes(1);
    if (!raw || !ws || !raw->GetData() || raw->GetCapacity() < tiling.GetDataSize())
        return ge::GRAPH_FAILED;
    tiling.set_N(n);
    tiling.set_M(m);
    tiling.set_group_rows(groupRows);
    tiling.set_groups_per_core((work + cores - 1) / cores);
    tiling.set_k0(2.5849394142282115e-26F);
    tiling.set_k1(1.401298464324817e-45F);
    tiling.set_eps(*eps);
    tiling.set_delta(*aligned ? *eps : (*eps == 1.0F ? 1.0F : 0.0F));
    tiling.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tiling.GetDataSize());
    ctx->SetTilingKey(GET_TPL_TILING_KEY(static_cast<uint64_t>(*aligned ? 1 : 0),
                                         static_cast<uint64_t>(std::strcmp(mode, "iou") == 0 ? 0 : 1)));
    ctx->SetBlockDim(static_cast<uint32_t>(cores));
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(Iou).Tiling(Tiling).TilingParse<IouCompileInfo>(Parse);
} // namespace optiling
