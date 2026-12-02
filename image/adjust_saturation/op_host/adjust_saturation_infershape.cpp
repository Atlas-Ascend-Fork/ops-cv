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
 * \file adjust_saturation_infershape.cpp
 * \brief AdjustSaturation infershape
 */

#include <string>

#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kImagesIdx = 0U;
constexpr size_t kScaleIdx = 1U;
constexpr size_t kOutputIdx = 0U;
constexpr size_t kMinImagesRank = 3U;

ge::graphStatus InferShapeAdjustSaturation(gert::InferShapeContext* context)
{
    const auto* images = context->GetInputShape(kImagesIdx);
    auto* output = context->GetOutputShape(kOutputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, images);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);

    if (!Ops::Base::IsUnknownRank(*images) && images->GetDimNum() < kMinImagesRank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "images", std::to_string(images->GetDimNum()).c_str(),
                                     "at least 3");
        return ge::GRAPH_FAILED;
    }
    *output = *images;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeAdjustSaturation(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kOutputIdx, context->GetInputDataType(kImagesIdx));
    return ge::GRAPH_SUCCESS;
}
} // namespace

// Preserve the scale value dependency used by DVPP.
IMPL_OP_INFERSHAPE(AdjustSaturation)
    .InferShape(InferShapeAdjustSaturation)
    .InferDataType(InferDataTypeAdjustSaturation)
    .InputsDataDependency({kScaleIdx});
} // namespace ops
