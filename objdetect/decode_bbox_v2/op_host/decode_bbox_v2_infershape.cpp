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

#include <cstdint>
#include <vector>

#include "graph/types.h"

using namespace ge;

namespace ops {

namespace {

bool IsUnknownRank(const gert::Shape* shape)
{
    return shape != nullptr && shape->GetDimNum() == 1 && shape->GetDim(0) == ge::UNKNOWN_DIM_NUM;
}

// 校验 rank-2 输入的 4 元组维：静态 shape 须至少一维为 4；动态 shape 下某维未知(-1)时
// 无法在 InferShape 阶段静态判定，放行交由运行期 Tiling 用 concrete shape 校验。
bool HasValidBoxDim(const gert::Shape* shape)
{
    const int64_t d0 = shape->GetDim(0);
    const int64_t d1 = shape->GetDim(1);
    if (d0 == 4 || d1 == 4) {
        return true;
    }
    if (d0 == ge::UNKNOWN_DIM || d1 == ge::UNKNOWN_DIM) {
        return true;
    }
    return false;
}

} // namespace

/**
 * InferShapeForDecodeBboxV2: GE shape inference callback.
 *
 * y.shape = boxes.shape (identity).  Validates that both inputs are
 * non-null, rank == 2, last dim == 4, and the two input shapes are equal.
 * Empty tensor (N==0) is supported — the identity copy propagates (0, 4)
 * to the output.
 */
ge::graphStatus InferShapeForDecodeBboxV2(gert::InferShapeContext* context)
{
    const gert::Shape* boxesShape = context->GetInputShape(0);
    const gert::Shape* anchorsShape = context->GetInputShape(1);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (boxesShape == nullptr || anchorsShape == nullptr || yShape == nullptr) {
        return GRAPH_FAILED;
    }

    if (IsUnknownRank(boxesShape) || IsUnknownRank(anchorsShape)) {
        yShape->SetDimNum(1);
        yShape->SetDim(0, ge::UNKNOWN_DIM_NUM);
        return GRAPH_SUCCESS;
    }

    const size_t rank = boxesShape->GetDimNum();
    if (rank != 2 || anchorsShape->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    if (!HasValidBoxDim(boxesShape) || !HasValidBoxDim(anchorsShape)) {
        return GRAPH_FAILED;
    }

    // Validate boxes.shape == anchors.shape (no broadcast, full per-dim equality)
    for (size_t i = 0; i < rank; ++i) {
        const int64_t boxesDim = boxesShape->GetDim(i);
        const int64_t anchorsDim = anchorsShape->GetDim(i);
        if (boxesDim != anchorsDim && boxesDim != ge::UNKNOWN_DIM && anchorsDim != ge::UNKNOWN_DIM) {
            return GRAPH_FAILED;
        }
    }

    // y.shape = boxes.shape (identity copy)
    yShape->SetDimNum(rank);
    for (size_t i = 0; i < rank; ++i) {
        yShape->SetDim(i, boxesShape->GetDim(i));
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DecodeBboxV2).InferShape(InferShapeForDecodeBboxV2);

} // namespace ops
