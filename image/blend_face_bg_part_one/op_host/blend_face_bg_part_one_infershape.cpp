/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// TE: Portions of this code were AI-generated and have been
// technically reviewed for functional accuracy and security

/*!
 * \file blend_face_bg_part_one_infershape.cpp
 * \brief Shape/dtype inference for BlendFaceBgPartOne.
 *
 * The three outputs are in-place accumulators: acc_face/acc_mask/max_mask
 * outputs keep the shape of the same-named accumulator inputs (indices 3/4/5)
 * and stay float32.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t kIdxFaceImg = 0;
constexpr size_t kIdxFaceMask = 2;
constexpr size_t kIdxAccFace = 3;
constexpr size_t kIdxAccMask = 4;
constexpr size_t kIdxMaxMask = 5;
constexpr int64_t kChannels = 3;
constexpr int64_t kRectSize = 4;
constexpr size_t kExpectRank = 3;
constexpr int64_t kUnknownRankDim = -2;

bool IsUnknownRank(const gert::Shape& shape) { return shape.GetDimNum() == 1 && shape.GetDim(0) == kUnknownRankDim; }

ge::graphStatus CheckShapeConsistent(gert::InferShapeContext* context, const gert::Shape& refShape, size_t inputIdx,
                                     const char* inputName)
{
    const gert::Shape* other = context->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, other);
    OP_CHECK_IF(other->GetDimNum() != refShape.GetDimNum(),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), inputName,
                    (std::to_string(other->GetDimNum()) + ", " + std::to_string(refShape.GetDimNum())).c_str(),
                    "rank must equal acc_face"),
                return GRAPH_FAILED);
    for (size_t d = 0; d < refShape.GetDimNum(); ++d) {
        OP_CHECK_IF(
            other->GetDim(d) != refShape.GetDim(d),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), inputName,
                                                   (std::to_string(d) + ", " + std::to_string(other->GetDim(d)) + ", " +
                                                    std::to_string(d) + ", " + std::to_string(refShape.GetDim(d)))
                                                       .c_str(),
                                                   "dim must equal acc_face"),
            return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

ge::graphStatus CheckInputDtypes(gert::InferShapeContext* context)
{
    const auto* imgDesc = context->GetInputDesc(kIdxFaceImg);
    OP_CHECK_NULL_WITH_CONTEXT(context, imgDesc);
    const ge::DataType imgDtype = imgDesc->GetDataType();
    OP_CHECK_IF(
        imgDtype != ge::DT_FLOAT && imgDtype != ge::DT_UINT8,
        OP_LOGE(context->GetNodeName(), "face_img dtype must be FLOAT or UINT8, got=%d", static_cast<int>(imgDtype)),
        return GRAPH_FAILED);

    const auto* rectDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, rectDesc);
    const ge::DataType rectDtype = rectDesc->GetDataType();
    OP_CHECK_IF(rectDtype != ge::DT_INT32,
                OP_LOGE(context->GetNodeName(), "face_rect dtype must be INT32, got=%d", static_cast<int>(rectDtype)),
                return GRAPH_FAILED);

    for (size_t idx = kIdxFaceMask; idx <= kIdxMaxMask; ++idx) {
        const auto* desc = context->GetInputDesc(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        const ge::DataType dtype = desc->GetDataType();
        OP_CHECK_IF(dtype != ge::DT_FLOAT,
                    OP_LOGE(context->GetNodeName(), "input %d dtype must be FLOAT, got=%d", static_cast<int>(idx),
                            static_cast<int>(dtype)),
                    return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

ge::graphStatus InferShapeBlendFaceBgPartOne(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShapeBlendFaceBgPartOne");

    if (CheckInputDtypes(context) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    const gert::Shape* imgShape = context->GetInputShape(kIdxFaceImg);
    OP_CHECK_NULL_WITH_CONTEXT(context, imgShape);
    if (IsUnknownRank(*imgShape)) {
        for (size_t i = 0; i < 3; ++i) {
            const gert::Shape* accShape = context->GetInputShape(kIdxAccFace + i);
            OP_CHECK_NULL_WITH_CONTEXT(context, accShape);
            gert::Shape* outShape = context->GetOutputShape(i);
            OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
            *outShape = *accShape;
        }
        return GRAPH_SUCCESS;
    }

    OP_CHECK_IF(imgShape->GetDimNum() != kExpectRank,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "face_img",
                                                         std::to_string(imgShape->GetDimNum()).c_str(),
                                                         "face_img rank must be 3 (H,W,C)"),
                return GRAPH_FAILED);
    OP_CHECK_IF(imgShape->GetDim(2) != kChannels,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "face_img",
                                                         std::to_string(imgShape->GetDim(2)).c_str(),
                                                         "face_img channel dim must be 3"),
                return GRAPH_FAILED);
    for (size_t d = 0; d < kExpectRank; ++d) {
        OP_CHECK_IF(
            imgShape->GetDim(d) == 0,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "face_img", std::to_string(d).c_str(),
                                                     "face_img dim=0, empty tensor is not supported"),
            return GRAPH_FAILED);
    }

    const gert::Shape* maskShape = context->GetInputShape(kIdxFaceMask);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskShape);
    OP_CHECK_IF(maskShape->GetDimNum() != kExpectRank || maskShape->GetDim(0) != imgShape->GetDim(0) ||
                    maskShape->GetDim(1) != imgShape->GetDim(1) || maskShape->GetDim(2) != 1,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "face_mask",
                    (std::to_string(maskShape->GetDimNum()) + ", " + std::to_string(maskShape->GetDim(0)) + ", " +
                     std::to_string(maskShape->GetDim(1)) + ", " + std::to_string(maskShape->GetDim(2)))
                        .c_str(),
                    "face_mask must be (H,W,1) matching face_img"),
                return GRAPH_FAILED);

    const gert::Shape* rectShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, rectShape);
    OP_CHECK_IF(rectShape->GetDimNum() != 1 || rectShape->GetDim(0) != kRectSize,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "face_rect",
                    (std::to_string(rectShape->GetDimNum()) + ", " + std::to_string(rectShape->GetDim(0))).c_str(),
                    "face_rect must be a 1-D tensor with 4 elements"),
                return GRAPH_FAILED);

    const gert::Shape* accShape = context->GetInputShape(kIdxAccFace);
    OP_CHECK_NULL_WITH_CONTEXT(context, accShape);
    OP_CHECK_IF(accShape->GetDimNum() != kExpectRank,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "acc_face",
                                                         std::to_string(accShape->GetDimNum()).c_str(),
                                                         "acc_face rank must be 3 (H_out,W_out,3)"),
                return GRAPH_FAILED);
    OP_CHECK_IF(accShape->GetDim(2) != kChannels,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "acc_face",
                                                         std::to_string(accShape->GetDim(2)).c_str(),
                                                         "acc_face channel dim must be 3"),
                return GRAPH_FAILED);
    for (size_t d = 0; d < kExpectRank; ++d) {
        OP_CHECK_IF(
            accShape->GetDim(d) == 0,
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "acc_face", std::to_string(d).c_str(),
                                                     "acc_face dim=0, empty tensor is not supported"),
            return GRAPH_FAILED);
    }
    if (CheckShapeConsistent(context, *accShape, kIdxAccMask, "acc_mask") != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    if (CheckShapeConsistent(context, *accShape, kIdxMaxMask, "max_mask") != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }

    // In-place outputs mirror the corresponding accumulator inputs.
    for (size_t i = 0; i < 3; ++i) {
        const gert::Shape* inShape = context->GetInputShape(kIdxAccFace + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
        gert::Shape* outShape = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
        *outShape = *inShape;
    }
    return GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeBlendFaceBgPartOne(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(BlendFaceBgPartOne)
    .InferShape(InferShapeBlendFaceBgPartOne)
    .InferDataType(InferDataTypeBlendFaceBgPartOne);
} // namespace ops
