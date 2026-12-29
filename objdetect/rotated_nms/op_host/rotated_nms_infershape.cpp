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
 * \file rotated_nms_infershape.cpp
 * \brief RotatedNMS infershape
 */

#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kBoxesIdx = 0U;
constexpr size_t kScoresIdx = 1U;
constexpr size_t kLabelsIdx = 2U;
constexpr size_t kSelectedDetectionsIdx = 0U;
constexpr size_t kKeepIndicesIdx = 1U;
constexpr size_t kBoxesRank = 2U;
constexpr size_t kScoresRank = 1U;
constexpr size_t kSelectedDetectionsRank = 2U;
constexpr size_t kKeepIndicesRank = 1U;
constexpr int64_t kBoxInfoLen = 5;

ge::graphStatus CheckInputShape(gert::InferShapeContext* context)
{
    const auto* boxes = context->GetInputShape(kBoxesIdx);
    const auto* scores = context->GetInputShape(kScoresIdx);
    const auto* labels = context->GetInputShape(kLabelsIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, boxes);
    OP_CHECK_NULL_WITH_CONTEXT(context, scores);
    OP_CHECK_NULL_WITH_CONTEXT(context, labels);

    if (boxes->GetDimNum() != kBoxesRank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "boxes", std::to_string(boxes->GetDimNum()).c_str(), "2");
        return ge::GRAPH_FAILED;
    }
    if (scores->GetDimNum() != kScoresRank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "scores", std::to_string(scores->GetDimNum()).c_str(),
                                     "1");
        return ge::GRAPH_FAILED;
    }

    const int64_t boxNum = boxes->GetDim(0);
    const int64_t scoreNum = scores->GetDim(0);
    if (boxNum != ge::UNKNOWN_DIM && scoreNum != ge::UNKNOWN_DIM && boxNum != scoreNum) {
        OP_LOGE(context->GetNodeName(), "boxes first dim [%ld] must be equal to scores first dim [%ld], please check.",
                boxNum, scoreNum);
        return ge::GRAPH_FAILED;
    }

    const int64_t boxInfoLen = boxes->GetDim(1);
    if (boxInfoLen != ge::UNKNOWN_DIM && boxInfoLen != kBoxInfoLen) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "boxes", std::to_string(boxInfoLen).c_str(), "5");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeRotatedNms(gert::InferShapeContext* context)
{
    const ge::graphStatus ret = CheckInputShape(context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    auto* selectedDetections = context->GetOutputShape(kSelectedDetectionsIdx);
    auto* keepIndices = context->GetOutputShape(kKeepIndicesIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, selectedDetections);
    OP_CHECK_NULL_WITH_CONTEXT(context, keepIndices);

    selectedDetections->SetDimNum(kSelectedDetectionsRank);
    selectedDetections->SetDim(0, ge::UNKNOWN_DIM);
    selectedDetections->SetDim(1, kBoxInfoLen);

    keepIndices->SetDimNum(kKeepIndicesRank);
    keepIndices->SetDim(0, ge::UNKNOWN_DIM);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeRangeRotatedNms(gert::InferShapeRangeContext* context)
{
    const auto* boxesRange = context->GetInputShapeRange(kBoxesIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, boxesRange);
    OP_CHECK_NULL_WITH_CONTEXT(context, boxesRange->GetMax());

    auto* selectedDetectionsRange = context->GetOutputShapeRange(kSelectedDetectionsIdx);
    auto* keepIndicesRange = context->GetOutputShapeRange(kKeepIndicesIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, selectedDetectionsRange);
    OP_CHECK_NULL_WITH_CONTEXT(context, keepIndicesRange);
    OP_CHECK_NULL_WITH_CONTEXT(context, selectedDetectionsRange->GetMax());
    OP_CHECK_NULL_WITH_CONTEXT(context, selectedDetectionsRange->GetMin());
    OP_CHECK_NULL_WITH_CONTEXT(context, keepIndicesRange->GetMax());
    OP_CHECK_NULL_WITH_CONTEXT(context, keepIndicesRange->GetMin());

    const int64_t boxNum = boxesRange->GetMax()->GetDim(0);
    selectedDetectionsRange->GetMax()->SetDimNum(kSelectedDetectionsRank);
    selectedDetectionsRange->GetMax()->SetDim(0, boxNum);
    selectedDetectionsRange->GetMax()->SetDim(1, kBoxInfoLen);
    selectedDetectionsRange->GetMin()->SetDimNum(kSelectedDetectionsRank);
    selectedDetectionsRange->GetMin()->SetDim(0, 0);
    selectedDetectionsRange->GetMin()->SetDim(1, kBoxInfoLen);

    keepIndicesRange->GetMax()->SetDimNum(kKeepIndicesRank);
    keepIndicesRange->GetMax()->SetDim(0, boxNum);
    keepIndicesRange->GetMin()->SetDimNum(kKeepIndicesRank);
    keepIndicesRange->GetMin()->SetDim(0, 0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeRotatedNms(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kSelectedDetectionsIdx, context->GetInputDataType(kBoxesIdx));
    context->SetOutputDataType(kKeepIndicesIdx, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(RotatedNMS)
    .InferShape(InferShapeRotatedNms)
    .InferShapeRange(InferShapeRangeRotatedNms)
    .InferDataType(InferDataTypeRotatedNms);
} // namespace ops
