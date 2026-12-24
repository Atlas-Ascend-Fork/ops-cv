/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file c_io_u_infershape.cpp
 * \brief Shape and dtype inference for CIoU.
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static bool IsUnknownRankShape(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1U && shape.GetDim(0) == ge::UNKNOWN_RANK[0];
}

static bool IsSupportedCIoUDtype(ge::DataType dtype) { return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16; }

static ge::graphStatus InferShapeCIoU(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeCIoU");

    const gert::Shape* bboxesShape = context->GetInputShape(0);
    const gert::Shape* gtboxesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gtboxesShape);

    gert::Shape* overlapShape = context->GetOutputShape(0);
    gert::Shape* atanSubShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, overlapShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, atanSubShape);

    if (IsUnknownRankShape(*bboxesShape) || IsUnknownRankShape(*gtboxesShape)) {
        overlapShape->SetDimNum(1);
        overlapShape->SetDim(0, ge::UNKNOWN_RANK[0]);
        atanSubShape->SetDimNum(1);
        atanSubShape->SetDim(0, ge::UNKNOWN_RANK[0]);
        return GRAPH_SUCCESS;
    }

    OP_CHECK_IF(bboxesShape->GetDimNum() != 2U || gtboxesShape->GetDimNum() != 2U,
                OP_LOGE(context, "CIoU inputs must both be rank 2, got %zu and %zu", bboxesShape->GetDimNum(),
                        gtboxesShape->GetDimNum()),
                return GRAPH_FAILED);

    const int64_t b0 = bboxesShape->GetDim(0);
    const int64_t b1 = bboxesShape->GetDim(1);
    const int64_t g0 = gtboxesShape->GetDim(0);
    const int64_t g1 = gtboxesShape->GetDim(1);
    OP_CHECK_IF((b0 < 0 && b0 != ge::UNKNOWN_DIM) || (b1 < 0 && b1 != ge::UNKNOWN_DIM) ||
                    (g0 < 0 && g0 != ge::UNKNOWN_DIM) || (g1 < 0 && g1 != ge::UNKNOWN_DIM),
                OP_LOGE(context, "CIoU input dims must be non-negative or UNKNOWN_DIM"), return GRAPH_FAILED);
    OP_CHECK_IF((b0 != ge::UNKNOWN_DIM && b0 != 4) || (g0 != ge::UNKNOWN_DIM && g0 != 4),
                OP_LOGE(context, "CIoU input first dimensions must be 4, got %ld and %ld", static_cast<long>(b0),
                        static_cast<long>(g0)),
                return GRAPH_FAILED);
    OP_CHECK_IF(b1 != ge::UNKNOWN_DIM && g1 != ge::UNKNOWN_DIM && b1 != g1,
                OP_LOGE(context, "CIoU bboxes and gtboxes second dimensions must match, got %ld and %ld",
                        static_cast<long>(b1), static_cast<long>(g1)),
                return GRAPH_FAILED);

    const int64_t outN = (b1 != ge::UNKNOWN_DIM) ? b1 : g1;
    overlapShape->SetDimNum(2);
    overlapShape->SetDim(0, 1);
    overlapShape->SetDim(1, outN);

    atanSubShape->SetDimNum(2);
    atanSubShape->SetDim(0, 1);
    atanSubShape->SetDim(1, outN);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeCIoU");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeCIoU(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto bDtype = context->GetInputDataType(0);
    const auto gDtype = context->GetInputDataType(1);
    if (bDtype != ge::DT_UNDEFINED) {
        OP_CHECK_IF(!IsSupportedCIoUDtype(bDtype),
                    OP_LOGE(context, "CIoU: unsupported bboxes dtype %d", static_cast<int32_t>(bDtype)),
                    return ge::GRAPH_FAILED);
    }
    if (gDtype != ge::DT_UNDEFINED) {
        OP_CHECK_IF(!IsSupportedCIoUDtype(gDtype),
                    OP_LOGE(context, "CIoU: unsupported gtboxes dtype %d", static_cast<int32_t>(gDtype)),
                    return ge::GRAPH_FAILED);
    }
    if (bDtype != ge::DT_UNDEFINED && gDtype != ge::DT_UNDEFINED) {
        OP_CHECK_IF(bDtype != gDtype,
                    OP_LOGE(context, "CIoU: bboxes dtype (%d) and gtboxes dtype (%d) must match",
                            static_cast<int32_t>(bDtype), static_cast<int32_t>(gDtype)),
                    return ge::GRAPH_FAILED);
    }
    const auto outDtype = (bDtype != ge::DT_UNDEFINED) ? bDtype : gDtype;
    context->SetOutputDataType(0, outDtype);
    context->SetOutputDataType(1, outDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CIoU).InferShape(InferShapeCIoU).InferDataType(InferDataTypeCIoU);
} // namespace ops
