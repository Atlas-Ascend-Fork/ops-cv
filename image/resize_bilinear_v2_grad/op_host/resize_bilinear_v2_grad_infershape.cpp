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
 * \file resize_bilinear_v2_grad_infershape.cpp
 * \brief resize_bilinear_v2_grad_infershape
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "infershape_utils.h"
#include "error_report_util.h"

using namespace ge;
namespace ops {

static constexpr size_t ATTR_INPUT_SIZE_IDX = 3;
static constexpr size_t INPUT_SIZE_DIM_NUM = 4;

// input_size为4维时表示输出shape信息，此时忽略original_image（不对original_image做合法性校验，
// aclnn场景original_image传入shape为0的tensor），使用input_size推导输出shape；input_size取值需满足
// N大于等于0且C、H、W均大于0（元素顺序与输出的数据格式一致，NCHW为{N,C,H,W}，NHWC为{N,H,W,C}）；
// input_size为默认值{-1}或不为4维时，表示input_size输入非法，需要使用original_image输入，
// 根据original_image推导输出shape并校验original_image合法性。
static ge::graphStatus InferShape4ResizeBilinearV2Grad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "begin to do InferShape4ResizeBilinearV2Grad");
    const gert::Shape* grad_shape = context->GetInputShape(0);
    OP_CHECK_IF(grad_shape == nullptr,
                error_report::ReportInferShapeStageError(context->GetNodeName(),
                                                         "grads shape is null in the infershape context"),
                return ge::GRAPH_FAILED);
    gert::Shape* y_shape = context->GetOutputShape(0);
    OP_CHECK_IF(
        y_shape == nullptr,
        error_report::ReportInferShapeStageError(context->GetNodeName(), "y shape is null in the infershape context"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!Ops::Base::IsUnknownRank(*grad_shape) && grad_shape->GetDimNum() != 4,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "grads",
                                                         std::to_string(grad_shape->GetDimNum()).c_str(),
                                                         "The shape of input grads must be 4D"),
                return GRAPH_FAILED);

    const gert::ContinuousVector* input_size = nullptr;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() > ATTR_INPUT_SIZE_IDX) {
        input_size = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_INPUT_SIZE_IDX);
    }
    if (input_size != nullptr && input_size->GetSize() == INPUT_SIZE_DIM_NUM) {
        const int64_t* inputSizeData = reinterpret_cast<const int64_t*>(input_size->GetData());
        if (inputSizeData == nullptr) {
            error_report::ReportInferShapeStageError(context->GetNodeName(),
                                                     "input_size data is null in the infershape context");
            return ge::GRAPH_FAILED;
        }
        std::string inputSizeMsg = "[" + std::to_string(inputSizeData[0]) + ", " + std::to_string(inputSizeData[1]) +
                                   ", " + std::to_string(inputSizeData[2]) + ", " + std::to_string(inputSizeData[3]) +
                                   "]";
        OP_CHECK_IF(inputSizeData[0] < 0 || inputSizeData[1] <= 0 || inputSizeData[2] <= 0 || inputSizeData[3] <= 0,
                    OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                        context->GetNodeName(), "input_size", inputSizeMsg.c_str(),
                        "When input_size is a 4-element list carrying the NCHW or NHWC shape of the output y, N must "
                        "be greater than or equal to 0, and C, H and W must be greater than 0"),
                    return GRAPH_FAILED);
        y_shape->SetDimNum(INPUT_SIZE_DIM_NUM);
        for (size_t i = 0; i < INPUT_SIZE_DIM_NUM; ++i) {
            y_shape->SetDim(i, inputSizeData[i]);
        }
        OP_LOGD(context->GetNodeName(), "output y = %s", Ops::Base::ToString(*y_shape).c_str());
        OP_LOGD(context->GetNodeName(), "Do InferShape4ResizeBilinearV2Grad success");
        return ge::GRAPH_SUCCESS;
    }

    const gert::Shape* original_image_shape = context->GetInputShape(1);
    OP_CHECK_IF(original_image_shape == nullptr,
                error_report::ReportInferShapeStageError(context->GetNodeName(),
                                                         "original_image shape is null in the infershape context"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!Ops::Base::IsUnknownRank(*original_image_shape) && original_image_shape->GetDimNum() != 4,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "original_image",
                                                         std::to_string(original_image_shape->GetDimNum()).c_str(),
                                                         "The shape of input original_image must be 4D"),
                return GRAPH_FAILED);

    auto image_desc = context->GetInputDesc(1);
    OP_CHECK_IF(image_desc == nullptr,
                error_report::ReportInferShapeStageError(context->GetNodeName(),
                                                         "original_image desc is null in the infershape context"),
                return ge::GRAPH_FAILED);
    ge::Format input_format = image_desc->GetOriginFormat();

    OP_CHECK_IF(input_format != FORMAT_NHWC && input_format != FORMAT_NCHW,
                OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                    context->GetNodeName(), "original_image", Ops::Base::ToString(input_format).c_str(),
                    "The format of input original_image only supports NCHW and NHWC"),
                return GRAPH_FAILED);

    *y_shape = *original_image_shape;
    OP_LOGD(context->GetNodeName(), "output y = %s", Ops::Base::ToString(*y_shape).c_str());
    OP_LOGD(context->GetNodeName(), "Do InferShape4ResizeBilinearV2Grad success");

    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDtype4ResizeBilinearV2Grad(gert::InferDataTypeContext* context)
{
    auto originalImageDtype = context->GetInputDataType(1);
    context->SetOutputDataType(0, originalImageDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ResizeBilinearV2Grad)
    .InferShape(InferShape4ResizeBilinearV2Grad)
    .InferDataType(InferDtype4ResizeBilinearV2Grad);
} // namespace ops
