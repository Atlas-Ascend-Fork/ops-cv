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

#include <cstdint>
#include <string>
#include <vector>

#include "error_report_util.h"
#include "graph/types.h"
#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"

using namespace ge;

namespace ops {

namespace {

constexpr int64_t BBD_IDX_ROIS = 0;
constexpr int64_t BBD_IDX_DELTAS = 1;
constexpr int64_t BBD_IDX_OUT = 0;
constexpr size_t BBD_N_DIM_IDX = 0;
constexpr size_t BBD_RANK = 2;
constexpr size_t BBD_LAST_DIM_IDX = 1;
constexpr int64_t BBD_BOX_COORD_NUM = 4;

// Validate one box input (rank == 2, last dim == 4) only when statically known:
// an unknown-rank ([-2]) input skips the whole check and an UNKNOWN_DIM (-1)
// dim skips its own check, preserving the dynamic shape/rank contract declared
// in def.cpp; the runtime tiling PreCheck re-validates with resolved shapes.
// Same pattern as CheckBoxShape in bounding_box_encode_infershape.cpp.
ge::graphStatus CheckBoxShape(gert::InferShapeContext* context, const gert::Shape& shape, const char* name)
{
    if (Ops::Base::IsUnknownRank(shape)) {
        return GRAPH_SUCCESS;
    }
    if (shape.GetDimNum() != BBD_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), name,
                                                  std::to_string(shape.GetDimNum()).c_str(),
                                                  "the rank of rois and deltas must be 2");
        return GRAPH_FAILED;
    }
    const int64_t lastDim = shape.GetDim(BBD_LAST_DIM_IDX);
    if (lastDim != ge::UNKNOWN_DIM && lastDim != BBD_BOX_COORD_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), name, std::to_string(lastDim).c_str(),
                                                  "the last dimension of rois and deltas must be 4");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}

} // namespace

/**
 * InferShapeForBoundingBoxDecode: GE shape inference callback.
 *
 * boxes.shape = anchor_box.shape (identity).  Each input is validated
 * independently when statically known (rank == 2, last dim == 4), and the two
 * input shapes are compared on known dims only (DESIGN §3.1).  Unknown-rank
 * ([-2]) and UNKNOWN_DIM (-1) states are tolerated per the dynamic shape/rank
 * contract and re-validated by the runtime tiling PreCheck.  Empty tensor
 * (N==0) is supported — the identity copy propagates (0, 4) to the output.
 */
ge::graphStatus InferShapeForBoundingBoxDecode(gert::InferShapeContext* context)
{
    const gert::Shape* anchorShape = context->GetInputShape(BBD_IDX_ROIS);
    const gert::Shape* deltasShape = context->GetInputShape(BBD_IDX_DELTAS);
    gert::Shape* boxesShape = context->GetOutputShape(BBD_IDX_OUT);
    if (anchorShape == nullptr || deltasShape == nullptr || boxesShape == nullptr) {
        error_report::ReportInferShapeStageError(
            context->GetNodeName(),
            "rois/deltas/bboxes shape is null in the infershape context; check the InferShapeContext construction");
        return GRAPH_FAILED;
    }

    if (CheckBoxShape(context, *anchorShape, "rois") != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (CheckBoxShape(context, *deltasShape, "deltas") != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    // Validate anchor_box.shape == deltas.shape (no broadcast, DESIGN §3.1);
    // compare only when both ranks are known, and skip UNKNOWN_DIM dims.
    if (!Ops::Base::IsUnknownRank(*anchorShape) && !Ops::Base::IsUnknownRank(*deltasShape)) {
        const int64_t anchorN = anchorShape->GetDim(BBD_N_DIM_IDX);
        const int64_t deltasN = deltasShape->GetDim(BBD_N_DIM_IDX);
        if (anchorN != deltasN && anchorN != ge::UNKNOWN_DIM && deltasN != ge::UNKNOWN_DIM) {
            const std::string nMsg = std::to_string(anchorN) + " and " + std::to_string(deltasN);
            OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "rois and deltas", nMsg.c_str(),
                                                      "the first dimension (N) of rois and deltas must be the same");
            return GRAPH_FAILED;
        }
    }

    // boxes.shape = anchor_box.shape (identity copy; propagates -1 dims and [-2] unknown rank as-is)
    *boxesShape = *anchorShape;
    return GRAPH_SUCCESS;
}

/**
 * IMPL_OP_INFERSHAPE(BoundingBoxDecode).InferShape(...):
 *   Registers the shape inference function at static init time.  When the
 *   framework needs to determine the output shape of a BoundingBoxDecode node,
 *   it calls InferShapeForBoundingBoxDecode.  This static registration is
 *   required by the GE runtime (NnopbaseExecutorDoTiling) to locate the op
 *   implementation via the op_impl_registry.
 */
IMPL_OP_INFERSHAPE(BoundingBoxDecode).InferShape(InferShapeForBoundingBoxDecode);

} // namespace ops
