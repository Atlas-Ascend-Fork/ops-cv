/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file resize_linear_grad_infershape.cpp
 * \brief resize_linear_grad_infershape
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "error_report_util.h"

using namespace ge;
namespace ops {
static constexpr size_t IN_GRADS = 0;
static constexpr size_t IN_ORIGINAL_IMAGE = 1;
static constexpr size_t OUT_Y = 0;
static constexpr size_t IN_GRADS_DIMS = 3;
static constexpr size_t IN_SIZE_NUM = 1;
static constexpr size_t IDX_N = 0;
static constexpr size_t IDX_C = 1;
static constexpr size_t IDX_L = 2;
static constexpr size_t INDEX_INPUT_SIZE = 2;

// input_size为3维（N、C、L）时表示输出shape信息，此时忽略original_image（不对original_image做合法性校验，
// aclnn场景original_image传入shape为0的tensor），使用input_size推导输出shape；input_size取值需满足
// N大于等于0且C、L均大于0；input_size为默认值{-1}或不为3维时，表示input_size输入非法，
// 需要使用original_image输入，根据original_image推导输出shape并校验original_image合法性。
ge::graphStatus ResizeLinearGradInferShape(gert::InferShapeContext* context)
{
    OP_LOGI(context->GetNodeName(), "Begin to do ResizeLinearGradInferShape runtime 2.0");

    auto nodeName = context->GetNodeName();

    auto yShape = context->GetOutputShape(OUT_Y);
    OP_CHECK_IF(
        yShape == nullptr,
        error_report::ReportInferShapeStageError(context->GetNodeName(), "y shape is null in the infershape context"),
        return GRAPH_FAILED);

    const gert::ContinuousVector* inputSize = nullptr;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > INDEX_INPUT_SIZE) {
        inputSize = attrs->GetAttrPointer<gert::ContinuousVector>(INDEX_INPUT_SIZE);
    }
    if (inputSize != nullptr && inputSize->GetSize() == IN_GRADS_DIMS) {
        const int64_t* inputSizeData = reinterpret_cast<const int64_t*>(inputSize->GetData());
        OP_CHECK_IF(inputSizeData == nullptr,
                    error_report::ReportInferShapeStageError(
                        nodeName, "inputSizeData is null in the infershape context; check the operator registration"),
                    return GRAPH_FAILED);
        OP_CHECK_IF(inputSizeData[IDX_N] < 0 || inputSizeData[IDX_C] <= 0 || inputSizeData[IDX_L] <= 0,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        nodeName, "input_size",
                        ("[" + std::to_string(inputSizeData[IDX_N]) + ", " + std::to_string(inputSizeData[IDX_C]) +
                         ", " + std::to_string(inputSizeData[IDX_L]) + "]")
                            .c_str(),
                        "When input_size is a 3-element list carrying the (N, C, L) shape of the output y, N must "
                        "be greater than or equal to 0, and C and L must be greater than 0"),
                    return GRAPH_FAILED);
        yShape->SetDimNum(IN_GRADS_DIMS);
        for (size_t i = 0; i < IN_GRADS_DIMS; ++i) {
            yShape->SetDim(i, inputSizeData[i]);
        }
        OP_LOGI(context->GetNodeName(), "End to do ResizeLinearGradInferShape runtime 2.0");
        return ge::GRAPH_SUCCESS;
    }
    auto imageShape = context->GetInputShape(IN_ORIGINAL_IMAGE);
    OP_CHECK_IF(imageShape == nullptr,
                error_report::ReportInferShapeStageError(context->GetNodeName(),
                                                         "original_image shape is null in the infershape context"),
                return GRAPH_FAILED);

    if (Ops::Base::IsUnknownRank(*imageShape)) {
        Ops::Base::SetUnknownShape(IN_GRADS_DIMS, *yShape);
    } else {
        OP_CHECK_IF(imageShape->GetDimNum() != IN_GRADS_DIMS,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        nodeName, "original_image", std::to_string(imageShape->GetDimNum()).c_str(),
                        "The shape of input original_image must be 3D, where L is the 2nd axis"),
                    return GRAPH_FAILED);
        OP_CHECK_IF(
            imageShape->GetDim(IDX_L) == 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "original_image", Ops::Base::ToString(*imageShape).c_str(),
                                                  "The L-dimension of input original_image must be greater "
                                                  "than 0"),
            return GRAPH_FAILED);
        *yShape = *imageShape;
    }

    OP_LOGI(context->GetNodeName(), "End to do ResizeLinearGradInferShape runtime 2.0");
    return ge::GRAPH_SUCCESS;
}

graphStatus ResizeLinearGradInferDtype(gert::InferDataTypeContext* context)
{
    OP_LOGI(context->GetNodeName(), "Begin to do ResizeLinearGradInferDtype");

    auto gradsDtype = context->GetInputDataType(IN_GRADS);
    OP_CHECK_IF((gradsDtype != ge::DT_FLOAT) && (gradsDtype != ge::DT_FLOAT16) && (gradsDtype != ge::DT_BF16),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "grads", Ops::Base::ToString(gradsDtype).c_str(),
                                          "float, float16 or bfloat16"),
                return GRAPH_FAILED);

    context->SetOutputDataType(OUT_Y, gradsDtype);

    OP_LOGI(context->GetNodeName(), "End to do ResizeLinearGradInferDtype");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ResizeLinearGrad).InferShape(ResizeLinearGradInferShape).InferDataType(ResizeLinearGradInferDtype);
} // namespace ops
