/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include <cstring>
namespace optiling {
static ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (!ctx || !ctx->GetAttrs())
        return ge::GRAPH_FAILED;
    const char* mode = ctx->GetAttrs()->GetAttrPointer<char>(0);
    const auto* a = ctx->GetInputShape(0);
    const auto* g = ctx->GetInputShape(1);
    const auto* s = ctx->GetInputShape(2);
    auto* o = ctx->GetOutputShape(0);
    if (!mode || (std::strcmp(mode, "high_precision") && std::strcmp(mode, "high_performance")) || !a || !g || !s ||
        !o || a->GetDimNum() != 2 || g->GetDimNum() != 2 || s->GetDimNum() != 1)
        return ge::GRAPH_FAILED;
    const int64_t n = a->GetDim(0);
    if (n == 0 || n < -1 || n > 20480 || a->GetDim(1) != 4 || g->GetDim(1) != 4 ||
        (n >= 0 && g->GetDim(0) >= 0 && n != g->GetDim(0)) || (n >= 0 && s->GetDim(0) >= 0 && n != s->GetDim(0)) ||
        g->GetDim(0) < -1 || s->GetDim(0) < -1 || g->GetDim(0) > 20480 || s->GetDim(0) > 20480)
        return ge::GRAPH_FAILED;
    o->SetDimNum(2);
    o->SetDim(0, n);
    o->SetDim(1, 4);
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (!ctx)
        return ge::GRAPH_FAILED;
    const auto dtype = ctx->GetInputDataType(0);
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) || ctx->GetInputDataType(1) != dtype ||
        ctx->GetInputDataType(2) != ge::DT_INT32)
        return ge::GRAPH_FAILED;
    return ctx->SetOutputDataType(0, dtype);
}
IMPL_OP_INFERSHAPE(YoloBoxesEncode).InferShape(InferShape).InferDataType(InferDataType);
} // namespace optiling
