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
 * \file psa_mask_infershape.cpp
 * \brief PSAMask infershape
 */

#include <string>

#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kXIdx = 0U;
constexpr size_t kYIdx = 0U;
constexpr size_t kDimNIdx = 0U;
constexpr size_t kDimCIdx = 1U;
constexpr size_t kDimHIdx = 2U;
constexpr size_t kDimWIdx = 3U;
constexpr size_t kInputRank = 4U;

ge::graphStatus InferShapePSAMask(gert::InferShapeContext* context)
{
    const auto* xShape = context->GetInputShape(kXIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    auto* yShape = context->GetOutputShape(kYIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // 未知 rank 输入：输出同样置为未知 rank
    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "input is UnknownRank, set output as UnknownRank.");
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }

    if (xShape->GetDimNum() != kInputRank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(xShape->GetDimNum()).c_str(), "4");
        return ge::GRAPH_FAILED;
    }

    // 输出为 [N, H*W, H, W]，H 或 W 未知时通道维同样置为未知
    const int64_t dimH = xShape->GetDim(kDimHIdx);
    const int64_t dimW = xShape->GetDim(kDimWIdx);
    yShape->SetDimNum(kInputRank);
    yShape->SetDim(kDimNIdx, xShape->GetDim(kDimNIdx));
    if (dimH == ge::UNKNOWN_DIM || dimW == ge::UNKNOWN_DIM) {
        yShape->SetDim(kDimCIdx, ge::UNKNOWN_DIM);
    } else {
        yShape->SetDim(kDimCIdx, dimH * dimW);
    }
    yShape->SetDim(kDimHIdx, dimH);
    yShape->SetDim(kDimWIdx, dimW);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypePSAMask(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kYIdx, context->GetInputDataType(kXIdx));
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(PSAMask).InferShape(InferShapePSAMask).InferDataType(InferDataTypePSAMask);
} // namespace ops
