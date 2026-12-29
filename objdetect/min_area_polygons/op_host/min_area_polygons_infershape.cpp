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
 * \file min_area_polygons_infershape.cpp
 * \brief MinAreaPolygons infershape
 */

#include <string>

#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t kPointsetsIdx = 0U;
constexpr size_t kPolygonsIdx = 0U;
constexpr size_t kPolygonsRank = 2U;
constexpr size_t kBatchDim = 0U;
constexpr size_t kPolygonPointDim = 1U;
constexpr int64_t kPolygonPointNum = 8;
constexpr size_t kPointsetsRank = 2U;
constexpr int64_t kPointsetPointNum = 18;
constexpr int64_t kDynamicDim = -1;

ge::graphStatus InferShapeMinAreaPolygons(gert::InferShapeContext* context)
{
    const auto* pointsets = context->GetInputShape(kPointsetsIdx);
    auto* polygons = context->GetOutputShape(kPolygonsIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, pointsets);
    OP_CHECK_NULL_WITH_CONTEXT(context, polygons);

    OP_CHECK_IF(pointsets->GetDimNum() != kPointsetsRank,
                OP_LOGE(context, "pointsets rank must be %zu, but got %zu.", kPointsetsRank, pointsets->GetDimNum()),
                return ge::GRAPH_FAILED);
    const int64_t pointNum = pointsets->GetDim(kPolygonPointDim);
    OP_CHECK_IF(pointNum != kPointsetPointNum && pointNum != kDynamicDim,
                OP_LOGE(context, "pointsets dim 1 must be %ld, but got %ld.", kPointsetPointNum, pointNum),
                return ge::GRAPH_FAILED);

    polygons->SetDimNum(kPolygonsRank);
    polygons->SetDim(kBatchDim, pointsets->GetDim(kBatchDim));
    polygons->SetDim(kPolygonPointDim, kPolygonPointNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeMinAreaPolygons(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(kPolygonsIdx, context->GetInputDataType(kPointsetsIdx));
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(MinAreaPolygons).InferShape(InferShapeMinAreaPolygons).InferDataType(InferDataTypeMinAreaPolygons);
} // namespace ops
