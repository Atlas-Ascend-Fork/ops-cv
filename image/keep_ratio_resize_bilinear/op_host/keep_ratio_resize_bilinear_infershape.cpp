/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You may not use this file except in compliance with the License.
 * You can obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file keep_ratio_resize_bilinear_infershape.cpp
 * \brief KeepRatioResizeBilinear graph infer resource: shape (keep-ratio computation) and
 * dtype (y fixed to float32), migrated line by line from the canndev legacy op_proto
 * implementation (ops/built-in/op_proto/image_ops.cc KeepRatioResizeBilinearInferShape,
 * registered there via COMMON_INFER_FUNC_REG with the datatype set inside the shape
 * function). The new framework splits the two derivations into separate registered
 * functions; the computation and every failure path keep the legacy behavior.
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "graph/types.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace {
constexpr size_t kInputImagesIdx = 0;
constexpr size_t kOutputYIdx = 0;
constexpr size_t kDimSize4 = 4;
// Attr index in the IR declaration order: min_dimension, max_dimension
// (REQUIRED_ATTR(min_dimension), REQUIRED_ATTR(max_dimension)).
constexpr int64_t kAttrMinDimensionIdx = 0;
constexpr int64_t kAttrMaxDimensionIdx = 1;
// Dim indices of the 4-dim images shape.
constexpr size_t kIdx0 = 0;
constexpr size_t kIdx1 = 1;
constexpr size_t kIdx2 = 2;
constexpr size_t kIdx3 = 3;
} // namespace

namespace ops {
/*
 * Ported from the legacy KeepRatioResizeBilinearInferShape (canndev image_ops.cc):
 *  - min_dimension / max_dimension attr read failure -> GRAPH_FAILED (same log);
 *  - min or max dimension is 0 -> GRAPH_FAILED (same log);
 *  - images shape not 4-dim -> GRAPH_FAILED (same log);
 *  - only FORMAT_NHWC / FORMAT_NCHW supported, other primary formats ->
 *    GRAPH_FAILED (same log);
 *  - keep-ratio dual-candidate computation, line by line: short-side scaled to
 *    min_dimension first, and if the longer side of that candidate exceeds
 *    max_dimension, recompute by scaling the longer side to max_dimension;
 *  - output y assembled in the input layout order, dtype fixed to DT_FLOAT.
 */
ge::graphStatus InferShapeKeepRatioResizeBilinear(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "KeepRatioResizeBilinearInferShape begin");

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* minDimsPtr = attrs->GetAttrPointer<int64_t>(kAttrMinDimensionIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, minDimsPtr);
    const int64_t* maxDimsPtr = attrs->GetAttrPointer<int64_t>(kAttrMaxDimensionIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, maxDimsPtr);
    const int64_t minDims = *minDimsPtr;
    const int64_t maxDims = *maxDimsPtr;
    OP_CHECK_IF(minDims == 0 || maxDims == 0,
                OP_LOGE(context->GetNodeName(), "min_dimension and max_dimension should not be 0."),
                return ge::GRAPH_FAILED);

    const float minDimsFloat = static_cast<float>(minDims);
    const float maxDimsFloat = static_cast<float>(maxDims);
    int64_t batchDims = 0;
    int64_t heightDims = 0;
    int64_t widthDims = 0;
    int64_t channelDims = 0;

    const auto* imagesShape = context->GetInputShape(kInputImagesIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, imagesShape);
    OP_CHECK_IF(imagesShape->GetDimNum() != kDimSize4, OP_LOGE(context->GetNodeName(), "images shape must be 4-dim"),
                return ge::GRAPH_FAILED);
    std::vector<int64_t> inputImagesShape;
    for (size_t i = 0; i < imagesShape->GetDimNum(); ++i) {
        inputImagesShape.push_back(imagesShape->GetDim(i));
    }

    const auto* imagesDesc = context->GetInputDesc(kInputImagesIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, imagesDesc);
    const auto inputFormat = static_cast<ge::Format>(
        ge::GetPrimaryFormat(static_cast<ge::Format>(imagesDesc->GetFormat().GetStorageFormat())));
    if (inputFormat == ge::FORMAT_NHWC) {
        batchDims = inputImagesShape[kIdx0];
        heightDims = inputImagesShape[kIdx1];
        widthDims = inputImagesShape[kIdx2];
        channelDims = inputImagesShape[kIdx3];
    } else if (inputFormat == ge::FORMAT_NCHW) {
        batchDims = inputImagesShape[kIdx0];
        heightDims = inputImagesShape[kIdx2];
        widthDims = inputImagesShape[kIdx3];
        channelDims = inputImagesShape[kIdx1];
    } else {
        OP_LOGE(context->GetNodeName(), "Not supported this format, expected FORMAT_NHWC, FORMAT_NCHW");
        return ge::GRAPH_FAILED;
    }
    const int64_t minShapeDims = std::min(heightDims, widthDims);
    const int64_t maxShapeDims = std::max(heightDims, widthDims);
    const float minShapeDimsFloat = static_cast<float>(minShapeDims);
    const float maxShapeDimsFloat = static_cast<float>(maxShapeDims);

    // get min scale
    float resizeScale = minShapeDimsFloat / minDimsFloat;
    const float minNewShapeH = std::floor((heightDims / resizeScale) + 0.5);
    const float minNewShapeW = std::floor((widthDims / resizeScale) + 0.5);
    const float minNewShapeMaxDim = std::max(minNewShapeH, minNewShapeW);

    // get max scale
    resizeScale = maxShapeDimsFloat / maxDimsFloat;
    const float maxNewShapeH = std::floor((heightDims / resizeScale) + 0.5);
    const float maxNewShapeW = std::floor((widthDims / resizeScale) + 0.5);

    std::vector<int64_t> outputShapeVec;
    if (minNewShapeMaxDim > maxDimsFloat) {
        outputShapeVec.push_back(static_cast<int64_t>(maxNewShapeH));
        outputShapeVec.push_back(static_cast<int64_t>(maxNewShapeW));
    } else {
        outputShapeVec.push_back(static_cast<int64_t>(minNewShapeH));
        outputShapeVec.push_back(static_cast<int64_t>(minNewShapeW));
    }

    std::vector<int64_t> yShape;
    if (inputFormat == ge::FORMAT_NHWC) {
        yShape.push_back(batchDims);
        yShape.push_back(outputShapeVec[kIdx0]);
        yShape.push_back(outputShapeVec[kIdx1]);
        yShape.push_back(channelDims);
    } else {
        yShape.push_back(batchDims);
        yShape.push_back(channelDims);
        yShape.push_back(outputShapeVec[kIdx0]);
        yShape.push_back(outputShapeVec[kIdx1]);
    }

    auto* yOutShape = context->GetOutputShape(kOutputYIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, yOutShape);
    yOutShape->SetDimNum(yShape.size());
    for (size_t i = 0; i < yShape.size(); ++i) {
        yOutShape->SetDim(i, yShape[i]);
    }

    OP_LOGD(context->GetNodeName(), "KeepRatioResizeBilinearInferShape success");
    return ge::GRAPH_SUCCESS;
}

/*
 * Ported from the legacy dtype behavior: the shape function always set the output
 * desc dtype to DT_FLOAT (TensorDesc td = ...; td.SetDataType(DT_FLOAT)), regardless
 * of the input dtype.
 */
ge::graphStatus InferDataTypeKeepRatioResizeBilinear(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeKeepRatioResizeBilinear");
    OP_CHECK_IF(context->SetOutputDataType(kOutputYIdx, ge::DT_FLOAT) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "failed to set y dtype"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeKeepRatioResizeBilinear");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(KeepRatioResizeBilinear)
    .InferShape(InferShapeKeepRatioResizeBilinear)
    .InferDataType(InferDataTypeKeepRatioResizeBilinear);
} // namespace ops
