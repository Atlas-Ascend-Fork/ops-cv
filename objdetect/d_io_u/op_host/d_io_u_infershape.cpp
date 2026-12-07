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
 * \file d_io_u_infershape.cpp
 * \brief Shape and dtype inference for the DIoU operator.
 *
 * Constraints: bboxes/gtboxes are 2D with leading dim 4, N == M, and both inputs
 * share the same dtype. Checks that do not depend on an unknown dim (dtype, a known
 * leading dim, N == M when both are known) still run for dynamic shapes.
 * The output is [1, N]; unknown rank stays unknown, N falls back to a known M, and
 * [1, -1] is produced only when both are unknown.
 */
#include <string>

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_BBOXES = 0;
static constexpr int64_t IDX_GTBOXES = 1;
static constexpr int64_t IDX_OVERLAP = 0;
static constexpr int64_t BOX_COORD_DIM = 4;
static constexpr int64_t SHAPE_DIM_2D = 2;

static ge::graphStatus InferShapeDIoU(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeDIoU");

    const gert::Shape* bboxesShape = context->GetInputShape(IDX_BBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesShape);
    const gert::Shape* gtboxesShape = context->GetInputShape(IDX_GTBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, gtboxesShape);
    gert::Shape* overlapShape = context->GetOutputShape(IDX_OVERLAP);
    OP_CHECK_NULL_WITH_CONTEXT(context, overlapShape);

    if (Ops::Base::IsUnknownRank(*bboxesShape) || Ops::Base::IsUnknownRank(*gtboxesShape)) {
        Ops::Base::SetUnknownRank(*overlapShape);
        return GRAPH_SUCCESS;
    }

    if (bboxesShape->GetDimNum() != SHAPE_DIM_2D) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "bboxes", std::to_string(bboxesShape->GetDimNum()).c_str(),
                                     std::to_string(SHAPE_DIM_2D).c_str());
        return GRAPH_FAILED;
    }
    if (gtboxesShape->GetDimNum() != SHAPE_DIM_2D) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "gtboxes",
                                     std::to_string(gtboxesShape->GetDimNum()).c_str(),
                                     std::to_string(SHAPE_DIM_2D).c_str());
        return GRAPH_FAILED;
    }

    const int64_t bDim0 = bboxesShape->GetDim(0);
    const int64_t bDim1 = bboxesShape->GetDim(1);
    const int64_t gDim0 = gtboxesShape->GetDim(0);
    const int64_t gDim1 = gtboxesShape->GetDim(1);

    // Dtype consistency does not depend on the shape dims, so validate it before any dynamic-shape handling.
    const auto* bboxesDesc = context->GetInputDesc(IDX_BBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesDesc);
    const auto* gtboxesDesc = context->GetInputDesc(IDX_GTBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, gtboxesDesc);
    if (bboxesDesc->GetDataType() != gtboxesDesc->GetDataType()) {
        const std::string dtypeMsg = "bboxes=" + std::to_string(static_cast<int32_t>(bboxesDesc->GetDataType())) +
                                     ", gtboxes=" + std::to_string(static_cast<int32_t>(gtboxesDesc->GetDataType()));
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "bboxes, gtboxes", dtypeMsg.c_str(),
                                               "bboxes and gtboxes dtype must be equal");
        return GRAPH_FAILED;
    }

    // A known leading dim must be 4; an unknown one cannot be checked at this stage.
    if (bDim0 != ge::UNKNOWN_DIM && bDim0 != BOX_COORD_DIM) {
        const std::string reason = "dim[0] must be " + std::to_string(BOX_COORD_DIM);
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "bboxes", std::to_string(bDim0).c_str(),
                                              reason.c_str());
        return GRAPH_FAILED;
    }
    if (gDim0 != ge::UNKNOWN_DIM && gDim0 != BOX_COORD_DIM) {
        const std::string reason = "dim[0] must be " + std::to_string(BOX_COORD_DIM);
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "gtboxes", std::to_string(gDim0).c_str(),
                                              reason.c_str());
        return GRAPH_FAILED;
    }
    // N == M is validated only when both are known.
    if (bDim1 != ge::UNKNOWN_DIM && gDim1 != ge::UNKNOWN_DIM && bDim1 != gDim1) {
        const std::string shapeMsg = "bboxes.N=" + std::to_string(bDim1) + ", gtboxes.N=" + std::to_string(gDim1);
        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(context->GetNodeName(), "bboxes, gtboxes", shapeMsg.c_str(),
                                                   "bboxes.N must equal gtboxes.N");
        return GRAPH_FAILED;
    }

    // Output is [1, N]. N and M must be equal, so prefer whichever is known; -1 only when both are unknown.
    int64_t outDim = bDim1;
    if (outDim == ge::UNKNOWN_DIM) {
        outDim = gDim1;
    }

    overlapShape->SetDimNum(static_cast<size_t>(SHAPE_DIM_2D));
    overlapShape->SetDim(0, 1);
    overlapShape->SetDim(1, outDim);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeDIoU");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DIoU).InferShape(InferShapeDIoU);
} // namespace ops
