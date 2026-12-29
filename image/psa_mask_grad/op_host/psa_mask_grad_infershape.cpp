/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file psa_mask_grad_infershape.cpp
 * \brief PSAMaskGrad infershape
 */

#include <string>

#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kYGradIdx = 0U;
constexpr size_t kXGradIdx = 0U;
constexpr size_t kDimNIdx = 0U;
constexpr size_t kDimCIdx = 1U;
constexpr size_t kDimHIdx = 2U;
constexpr size_t kDimWIdx = 3U;
constexpr size_t kInputRank = 4U;
constexpr size_t kHMaskAttrIdx = 4U;
constexpr size_t kWMaskAttrIdx = 5U;

ge::graphStatus InferShapePSAMaskGrad(gert::InferShapeContext* context)
{
    const auto* yGradShape = context->GetInputShape(kYGradIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, yGradShape);
    auto* xGradShape = context->GetOutputShape(kXGradIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, xGradShape);

    // 未知 rank 输入：输出同样置为未知 rank
    if (Ops::Base::IsUnknownRank(*yGradShape)) {
        OP_LOGD(context->GetNodeName(), "input is UnknownRank, set output as UnknownRank.");
        Ops::Base::SetUnknownRank(*xGradShape);
        return ge::GRAPH_SUCCESS;
    }

    if (yGradShape->GetDimNum() != kInputRank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "y_grad", std::to_string(yGradShape->GetDimNum()).c_str(),
                                     "4");
        return ge::GRAPH_FAILED;
    }

    // 输出为 [N, h_mask*w_mask, H, W]，通道维由属性 h_mask、w_mask 决定
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* hMaskPtr = attrs->GetAttrPointer<int64_t>(kHMaskAttrIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, hMaskPtr);
    const int64_t* wMaskPtr = attrs->GetAttrPointer<int64_t>(kWMaskAttrIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, wMaskPtr);

    xGradShape->SetDimNum(kInputRank);
    xGradShape->SetDim(kDimNIdx, yGradShape->GetDim(kDimNIdx));
    xGradShape->SetDim(kDimCIdx, *hMaskPtr * *wMaskPtr);
    xGradShape->SetDim(kDimHIdx, yGradShape->GetDim(kDimHIdx));
    xGradShape->SetDim(kDimWIdx, yGradShape->GetDim(kDimWIdx));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypePSAMaskGrad(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kXGradIdx, context->GetInputDataType(kYGradIdx));
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(PSAMaskGrad).InferShape(InferShapePSAMaskGrad).InferDataType(InferDataTypePSAMaskGrad);
} // namespace ops
