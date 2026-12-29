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
 * \file voxelization_infershape.cpp
 * \brief Voxelization infershape
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kPointsIdx = 0U;
constexpr size_t kVoxelsIdx = 0U;
constexpr size_t kCoorsIdx = 1U;
constexpr size_t kNumPointsPerVoxelIdx = 2U;
constexpr size_t kVoxelNumIdx = 3U;
constexpr size_t kAttrMaxPointsIdx = 0U;
constexpr size_t kVoxelsRank = 3U;
constexpr size_t kCoorsRank = 2U;
constexpr size_t kOneDimRank = 1U;
constexpr int64_t kCoorDim = 3;
constexpr int64_t kVoxelNumDim = 1;
constexpr size_t kPointsRank = 2U;
// max_points 为 -1 时不限制单个体素内的点数，输出第二维为未知
constexpr int64_t kUnlimited = -1;

ge::graphStatus InferShapeVoxelization(gert::InferShapeContext* context)
{
    const auto* points = context->GetInputShape(kPointsIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, points);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* maxPoints = attrs->GetAttrPointer<int64_t>(kAttrMaxPointsIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxPoints);

    OP_CHECK_IF(points->GetDimNum() != kPointsRank,
                OP_LOGE(context, "points rank must be %zu, but got %zu.", kPointsRank, points->GetDimNum()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*maxPoints < kUnlimited,
                OP_LOGE(context, "max_points must be no less than %ld, but got %ld.", kUnlimited, *maxPoints),
                return ge::GRAPH_FAILED);

    auto* voxels = context->GetOutputShape(kVoxelsIdx);
    auto* coors = context->GetOutputShape(kCoorsIdx);
    auto* numPointsPerVoxel = context->GetOutputShape(kNumPointsPerVoxelIdx);
    auto* voxelNum = context->GetOutputShape(kVoxelNumIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, voxels);
    OP_CHECK_NULL_WITH_CONTEXT(context, coors);
    OP_CHECK_NULL_WITH_CONTEXT(context, numPointsPerVoxel);
    OP_CHECK_NULL_WITH_CONTEXT(context, voxelNum);

    const int64_t pointNum = points->GetDim(0);
    const int64_t featureNum = points->GetDim(1);

    voxels->SetDimNum(kVoxelsRank);
    voxels->SetDim(0, pointNum);
    voxels->SetDim(1, *maxPoints);
    voxels->SetDim(2, featureNum);

    coors->SetDimNum(kCoorsRank);
    coors->SetDim(0, pointNum);
    coors->SetDim(1, kCoorDim);

    numPointsPerVoxel->SetDimNum(kOneDimRank);
    numPointsPerVoxel->SetDim(0, pointNum);

    voxelNum->SetDimNum(kOneDimRank);
    voxelNum->SetDim(0, kVoxelNumDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeVoxelization(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kVoxelsIdx, context->GetInputDataType(kPointsIdx));
    context->SetOutputDataType(kCoorsIdx, ge::DT_INT32);
    context->SetOutputDataType(kNumPointsPerVoxelIdx, ge::DT_INT32);
    context->SetOutputDataType(kVoxelNumIdx, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(Voxelization).InferShape(InferShapeVoxelization).InferDataType(InferDataTypeVoxelization);
} // namespace ops
