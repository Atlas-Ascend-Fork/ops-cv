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
namespace optiling {
static ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    if (!ctx || !ctx->GetAttrs())
        return ge::GRAPH_FAILED;
    const bool* isCross = ctx->GetAttrs()->GetAttrPointer<bool>(2);
    const auto* b = ctx->GetInputShape(0);
    const auto* g = ctx->GetInputShape(1);
    auto* out = ctx->GetOutputShape(0);
    if (!isCross || !b || !g || !out || b->GetDimNum() != 3 || g->GetDimNum() != 3)
        return ge::GRAPH_FAILED;
    if (b->GetDim(1) != 5 || g->GetDim(1) != 5)
        return ge::GRAPH_FAILED;
    if (b->GetDim(0) != g->GetDim(0))
        return ge::GRAPH_FAILED;
    out->SetDimNum(3);
    out->SetDim(0, b->GetDim(0));
    out->SetDim(1, b->GetDim(2));
    if (*isCross) {
        out->SetDim(2, g->GetDim(2));
    } else {
        if (b->GetDim(2) != g->GetDim(2))
            return ge::GRAPH_FAILED;
        out->SetDim(2, 1);
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (!ctx)
        return ge::GRAPH_FAILED;
    if (ctx->GetInputDataType(0) != ge::DT_FLOAT || ctx->GetInputDataType(1) != ge::DT_FLOAT)
        return ge::GRAPH_FAILED;
    return ctx->SetOutputDataType(0, ge::DT_FLOAT);
}
IMPL_OP_INFERSHAPE(RotatedIou).InferShape(InferShape).InferDataType(InferDataType);
} // namespace optiling
