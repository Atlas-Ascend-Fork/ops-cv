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

static ge::graphStatus InferShape4ResizeBilinearV2Grad(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "begin to do InferShape4ResizeBilinearV2Grad");
    const gert::Shape* grad_shape = context->GetInputShape(0);
    const gert::Shape* original_image_shape = context->GetInputShape(1);
    OP_CHECK_IF(grad_shape == nullptr,
                error_report::ReportInferShapeStageError(context->GetNodeName(),
                                                         "grads shape is null in the infershape context"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(original_image_shape == nullptr,
                error_report::ReportInferShapeStageError(context->GetNodeName(),
                                                         "original_image shape is null in the infershape context"),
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
