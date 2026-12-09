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
 * \file resize_nearest_neighbor_v2_grad_infershape.cpp
 * \brief resize_nearest_neighbor_v2_grad_infershape.cpp
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "infershape_utils.h"
#include "../../../common/inc/op_api/error_report_util.h"

using namespace ge;
namespace ops {
static constexpr size_t IN_X = 0;
static constexpr size_t IN_SIZE = 1;
static constexpr size_t ATTR_2_IDX = 2;
static constexpr size_t OUT_Y = 0;
static constexpr size_t SIZE_NUM_2D = 2;
static constexpr size_t SIZE_DIM_1D = 1;
static const int64_t OUTPUT_DIM_NUM = 4;
static constexpr size_t IDX_DEPENDCY = 1;

struct OutInfo {
    int64_t output_h{0};
    int64_t output_w{0};
    int64_t output_d{0};
};

template <typename T>
static bool GetSizeValueFor2D(const gert::InferShapeContext* context, const gert::Tensor* size_tensor,
                              OutInfo& out_size)
{
    const T* size_value = size_tensor->GetData<T>();
    const size_t size_dim = size_tensor->GetStorageShape().GetDimNum();
    OP_CHECK_IF(size_dim != SIZE_DIM_1D,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "size",
                                                         std::to_string(size_dim).c_str(), "rank must be 1"),
                return false);
    const size_t size_num = size_tensor->GetShapeSize();
    OP_CHECK_IF(size_num != SIZE_NUM_2D,
                OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "size", std::to_string(size_num).c_str(),
                                             std::to_string(SIZE_NUM_2D).c_str()),
                return false);

    out_size.output_h = static_cast<int64_t>(size_value[0]);
    out_size.output_w = static_cast<int64_t>(size_value[1]);

    return true;
}

static bool GetSizeFor2D(const gert::InferShapeContext* context, const gert::Tensor* size_tensor, OutInfo& out_size)
{
    if (!Ops::Cv::IsConstTensor(size_tensor)) {
        OP_LOGW(context->GetNodeName(), "the input is not const tensor, out_size will be -1.");
        out_size.output_h = ge::UNKNOWN_DIM;
        out_size.output_w = ge::UNKNOWN_DIM;
        return true;
    }
    ge::DataType size_dtype = size_tensor->GetDataType();
    switch (size_dtype) {
        case ge::DT_INT32: {
            // 首错已由 GetSizeValueFor2D 以正式码上报，此处仅记录日志并透传
            OP_CHECK_IF(!GetSizeValueFor2D<int32_t>(context, size_tensor, out_size),
                        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Get size const (int32) failed, size shape=%s.",
                                               Ops::Base::ToString(size_tensor->GetStorageShape()).c_str()),
                        return false);
            break;
        }
        case ge::DT_INT64: {
            OP_CHECK_IF(!GetSizeValueFor2D<int64_t>(context, size_tensor, out_size),
                        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Get size const (int64) failed, size shape=%s.",
                                               Ops::Base::ToString(size_tensor->GetStorageShape()).c_str()),
                        return false);
            break;
        }
        default:
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "size", Ops::Base::ToString(size_dtype).c_str(),
                                      "int32 or int64");
            return false;
    }
    return true;
}

static bool ResizeInfershapeFor2D(const gert::InferShapeContext* context, const gert::Shape* x_shape,
                                  const ge::Format input_format, const OutInfo& out_info, gert::Shape* y_shape)
{
    OP_LOGD(context->GetNodeName(), "Begin to do ResizeInfershape");
    OP_LOGD(context->GetNodeName(), "input x shape = %s", Ops::Base::ToString(*x_shape).c_str());
    OP_LOGD(context->GetNodeName(), "input x format = %s", Ops::Base::ToString(input_format).c_str());
    OP_CHECK_IF(input_format != FORMAT_NHWC && input_format != FORMAT_NCHW,
                OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(context->GetNodeName(), "grads",
                                                       Ops::Base::ToString(input_format).c_str(),
                                                       "only NHWC and NCHW are supported"),
                return false);

    // -2 infer shape
    if (Ops::Base::IsUnknownRank(*x_shape)) {
        OP_LOGD(context->GetNodeName(), "x_shape is UnknownRank, set output_shape to (-1, -1, -1, -1)");
        Ops::Base::SetUnknownShape(OUTPUT_DIM_NUM, *y_shape);
    } else {
        constexpr size_t output_len = OUTPUT_DIM_NUM;
        const size_t input_dim_size = x_shape->GetDimNum();
        OP_CHECK_IF(input_dim_size != output_len,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "grads",
                                                             std::to_string(input_dim_size).c_str(), "rank must be 4"),
                    return false);

        *y_shape = *x_shape;
    }

    const size_t image_h_idx = input_format == FORMAT_NHWC ? 1 : 2;
    const size_t image_w_idx = input_format == FORMAT_NHWC ? 2 : 3;
    y_shape->SetDim(image_h_idx, out_info.output_h);
    y_shape->SetDim(image_w_idx, out_info.output_w);

    OP_LOGD(context->GetNodeName(), "output y = %s", Ops::Base::ToString(*y_shape).c_str());
    OP_LOGD(context->GetNodeName(), "End to do ResizeInfershape");

    return true;
}

static ge::graphStatus InferShape4Resize2DWithConstSize(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "begin to do InferShape4Resize2DWithConstSize");
    const gert::Shape* x_shape = context->GetInputShape(IN_X);
    OP_CHECK_IF(x_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "grads"),
                return ge::GRAPH_FAILED);
    gert::Shape* y_shape = context->GetOutputShape(OUT_Y);
    OP_CHECK_IF(y_shape == nullptr,
                error_report::ReportInferShapeStageError(
                    context->GetNodeName(), "Cannot infer output shape of operator: the shape of output y is missing"),
                return ge::GRAPH_FAILED);
    const gert::Tensor* size_tensor = context->GetInputTensor(IN_SIZE);
    OP_CHECK_IF(size_tensor == nullptr,
                error_report::ReportInferShapeStageError(
                    context->GetNodeName(), "Cannot infer output shape of operator: the size input tensor is missing"),
                return ge::GRAPH_FAILED);

    OutInfo out_size;
    OP_LOGD(context->GetNodeName(), "begin to get size from input %zu.", IN_SIZE);
    // 首错已由 GetSizeFor2D 以正式码上报，此处仅记录日志并透传
    OP_CHECK_IF(!GetSizeFor2D(context, size_tensor, out_size),
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Get size const failed, size dtype=%s.",
                                       Ops::Base::ToString(size_tensor->GetDataType()).c_str()),
                return ge::GRAPH_FAILED);

    auto x_runtime_desc = context->GetInputDesc(IN_X);
    OP_CHECK_IF(x_runtime_desc == nullptr,
                error_report::ReportInferShapeStageError(
                    context->GetNodeName(),
                    "Cannot infer output shape of operator: the dtype or format of grads input is missing"),
                return ge::GRAPH_FAILED);
    ge::Format input_format = x_runtime_desc->GetOriginFormat();
    OP_CHECK_IF(!ResizeInfershapeFor2D(context, x_shape, input_format, out_size, y_shape),
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Do ResizeInfershape failed, input format=%s.",
                                       Ops::Base::ToString(input_format).c_str()),
                return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "Do InferShape4Resize2DWithConstSize success");

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ResizeNearestNeighborV2Grad)
    .InferShape(InferShape4Resize2DWithConstSize)
    .InputsDataDependency({IN_SIZE});
} // namespace ops
