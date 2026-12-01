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
#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_BBOXES = 0;
static constexpr int64_t IDX_GTBOXES = 1;
static constexpr int64_t IDX_OVERLAP = 0;
static constexpr int64_t IDX_ATAN_SUB = 1;
static constexpr int64_t SHAPE_DIM_NUM = 2;
static constexpr int64_t BOX_DIM0 = 4;
static constexpr int64_t OUT_DIM0_SIZE = 1;

static void SetUnknownPairShape(gert::Shape* overlapShape, gert::Shape* atanSubShape)
{
    Ops::Base::SetUnknownRank(*overlapShape);
    Ops::Base::SetUnknownRank(*atanSubShape);
    overlapShape->SetDimNum(SHAPE_DIM_NUM);
    atanSubShape->SetDimNum(SHAPE_DIM_NUM);
    overlapShape->SetDim(0, ge::UNKNOWN_DIM);
    overlapShape->SetDim(1, ge::UNKNOWN_DIM);
    atanSubShape->SetDim(0, ge::UNKNOWN_DIM);
    atanSubShape->SetDim(1, ge::UNKNOWN_DIM);
}

static ge::graphStatus ValidateCIoUInputShapes(gert::InferShapeContext* context, const gert::Shape* bboxesShape,
                                               const gert::Shape* gtboxesShape)
{
    if (bboxesShape->GetDimNum() != SHAPE_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "bboxes", std::to_string(bboxesShape->GetDimNum()).c_str(),
                                     "2");
        return GRAPH_FAILED;
    }
    if (gtboxesShape->GetDimNum() != SHAPE_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "gtboxes",
                                     std::to_string(gtboxesShape->GetDimNum()).c_str(), "2");
        return GRAPH_FAILED;
    }
    if (bboxesShape->GetDim(0) != ge::UNKNOWN_DIM && bboxesShape->GetDim(0) != BOX_DIM0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "bboxes",
                                              std::to_string(bboxesShape->GetDim(0)).c_str(), "dim[0] must be 4");
        return GRAPH_FAILED;
    }
    if (gtboxesShape->GetDim(0) != ge::UNKNOWN_DIM && gtboxesShape->GetDim(0) != BOX_DIM0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "gtboxes",
                                              std::to_string(gtboxesShape->GetDim(0)).c_str(), "dim[0] must be 4");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

static void FillCIoUOutputShapes(const gert::Shape* bboxesShape, gert::Shape* overlapShape, gert::Shape* atanSubShape)
{
    overlapShape->SetDimNum(SHAPE_DIM_NUM);
    overlapShape->SetDim(0, OUT_DIM0_SIZE);
    overlapShape->SetDim(1, bboxesShape->GetDim(1));
    atanSubShape->SetDimNum(SHAPE_DIM_NUM);
    atanSubShape->SetDim(0, OUT_DIM0_SIZE);
    atanSubShape->SetDim(1, bboxesShape->GetDim(1));
}

static ge::graphStatus InferShapeCIoU(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeCIoU");

    const gert::Shape* bboxesShape = context->GetInputShape(IDX_BBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesShape);
    const gert::Shape* gtboxesShape = context->GetInputShape(IDX_GTBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, gtboxesShape);

    gert::Shape* overlapShape = context->GetOutputShape(IDX_OVERLAP);
    OP_CHECK_NULL_WITH_CONTEXT(context, overlapShape);
    gert::Shape* atanSubShape = context->GetOutputShape(IDX_ATAN_SUB);
    OP_CHECK_NULL_WITH_CONTEXT(context, atanSubShape);

    if (Ops::Base::IsUnknownRank(*bboxesShape) || Ops::Base::IsUnknownRank(*gtboxesShape)) {
        Ops::Base::SetUnknownRank(*overlapShape);
        Ops::Base::SetUnknownRank(*atanSubShape);
        return GRAPH_SUCCESS;
    }

    if (ValidateCIoUInputShapes(context, bboxesShape, gtboxesShape) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    if (bboxesShape->GetDim(0) == ge::UNKNOWN_DIM) {
        SetUnknownPairShape(overlapShape, atanSubShape);
        return GRAPH_SUCCESS;
    }

    FillCIoUOutputShapes(bboxesShape, overlapShape, atanSubShape);
    OP_LOGD(context->GetNodeName(), "End to do InferShapeCIoU");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CIoU).InferShape(InferShapeCIoU);
} // namespace ops
