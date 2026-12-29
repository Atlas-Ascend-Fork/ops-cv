/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file background_replace_infershape.cpp
 * \brief Shape and dtype inference for BackgroundReplace.
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
using namespace ge;
namespace ge {
namespace {
constexpr size_t MIN_HW_RANK = 2;
constexpr size_t HWC_RANK = 3;
constexpr size_t CHANNEL_DIM = 2;
constexpr int64_t CHANNEL_C1 = 1;
constexpr int64_t CHANNEL_C3 = 3;

bool IsUnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1U && shape.GetDim(0) == ge::UNKNOWN_RANK[0];
}

bool IsSupportedImageDtype(ge::DataType dtype) { return dtype == ge::DT_FLOAT16 || dtype == ge::DT_UINT8; }

bool HasValidRankAndDims(const gert::Shape& shape)
{
    const size_t rank = shape.GetDimNum();
    if (rank < MIN_HW_RANK || rank > HWC_RANK) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        if (shape.GetDim(i) < ge::UNKNOWN_DIM) {
            return false;
        }
    }
    return true;
}

int64_t GetChannel(const gert::Shape& shape)
{
    return shape.GetDimNum() < HWC_RANK ? CHANNEL_C1 : shape.GetDim(CHANNEL_DIM);
}

bool SpatialDimsMatch(const gert::Shape& lhs, const gert::Shape& rhs)
{
    const int64_t lhsH = lhs.GetDim(0);
    const int64_t rhsH = rhs.GetDim(0);
    if (lhsH != ge::UNKNOWN_DIM && rhsH != ge::UNKNOWN_DIM && lhsH != rhsH) {
        return false;
    }
    const int64_t lhsW = lhs.GetDim(1);
    const int64_t rhsW = rhs.GetDim(1);
    if (lhsW != ge::UNKNOWN_DIM && rhsW != ge::UNKNOWN_DIM && lhsW != rhsW) {
        return false;
    }
    return true;
}
} // namespace

static ge::graphStatus InferShape4BackgroundReplace(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* bkgShape = context->GetInputShape(0);
    const gert::Shape* srcShape = context->GetInputShape(1);
    const gert::Shape* maskShape = context->GetInputShape(2);
    gert::Shape* outShape = context->GetOutputShape(0);
    if (bkgShape == nullptr || srcShape == nullptr || maskShape == nullptr || outShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (IsUnknownRank(*bkgShape)) {
        *outShape = *bkgShape;
        return ge::GRAPH_SUCCESS;
    }
    if (!HasValidRankAndDims(*bkgShape)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t bkgChannel = GetChannel(*bkgShape);
    if (bkgChannel != ge::UNKNOWN_DIM && bkgChannel != CHANNEL_C1 && bkgChannel != CHANNEL_C3) {
        return ge::GRAPH_FAILED;
    }
    if (!IsUnknownRank(*srcShape)) {
        if (!HasValidRankAndDims(*srcShape) || !SpatialDimsMatch(*bkgShape, *srcShape)) {
            return ge::GRAPH_FAILED;
        }
        const int64_t srcChannel = GetChannel(*srcShape);
        if (srcChannel != ge::UNKNOWN_DIM) {
            if (srcChannel != CHANNEL_C1 && srcChannel != CHANNEL_C3) {
                return ge::GRAPH_FAILED;
            }
            if (bkgChannel != ge::UNKNOWN_DIM && srcChannel != bkgChannel) {
                return ge::GRAPH_FAILED;
            }
        }
    }
    if (!IsUnknownRank(*maskShape)) {
        if (!HasValidRankAndDims(*maskShape) || !SpatialDimsMatch(*bkgShape, *maskShape)) {
            return ge::GRAPH_FAILED;
        }
        const int64_t maskChannel = GetChannel(*maskShape);
        if (maskChannel != ge::UNKNOWN_DIM && maskChannel != CHANNEL_C1) {
            return ge::GRAPH_FAILED;
        }
    }
    *outShape = *bkgShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4BackgroundReplace(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType bkgDtype = context->GetInputDataType(0);
    const ge::DataType srcDtype = context->GetInputDataType(1);
    const ge::DataType maskDtype = context->GetInputDataType(2);
    if (!IsSupportedImageDtype(bkgDtype) || srcDtype != bkgDtype || maskDtype != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, bkgDtype);
}

IMPL_OP_INFERSHAPE(BackgroundReplace)
    .InferShape(InferShape4BackgroundReplace)
    .InferDataType(InferDataType4BackgroundReplace);
} // namespace ge
