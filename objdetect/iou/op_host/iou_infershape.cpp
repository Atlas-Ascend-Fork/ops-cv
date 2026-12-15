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
    const auto* aligned = ctx->GetAttrs()->GetAttrPointer<bool>(2);
    const auto* b = ctx->GetInputShape(0);
    const auto* g = ctx->GetInputShape(1);
    auto* out = ctx->GetOutputShape(0);
    if (!aligned || !b || !g || !out || b->GetDimNum() != 2 || g->GetDimNum() != 2)
        return ge::GRAPH_FAILED;
    out->SetDimNum(2);
    if (*aligned) {
        if (b->GetDim(0) != 4 || g->GetDim(0) != 4 || b->GetDim(1) < -1 || g->GetDim(1) < -1 ||
            (b->GetDim(1) >= 0 && g->GetDim(1) >= 0 && b->GetDim(1) != g->GetDim(1)))
            return ge::GRAPH_FAILED;
        out->SetDim(0, b->GetDim(1));
        out->SetDim(1, 1);
    } else {
        if (b->GetDim(1) != 4 || g->GetDim(1) != 4 || b->GetDim(0) < -1 || g->GetDim(0) < -1)
            return ge::GRAPH_FAILED;
        out->SetDim(0, g->GetDim(0));
        out->SetDim(1, b->GetDim(0));
    }
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* ctx)
{
    if (!ctx)
        return ge::GRAPH_FAILED;
    const auto dtype = ctx->GetInputDataType(0);
    if ((dtype != ge::DT_FLOAT16 && dtype != ge::DT_FLOAT) || ctx->GetInputDataType(1) != dtype)
        return ge::GRAPH_FAILED;
    return ctx->SetOutputDataType(0, dtype);
}
IMPL_OP_INFERSHAPE(Iou).InferShape(InferShape).InferDataType(InferDataType);
} // namespace optiling
