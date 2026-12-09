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
 * \file sync_resize_bilinear_v2_infershape.cpp
 * \brief sync_resize_bilinear_v2_infershape
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "infershape_utils.h"

using namespace ge;
namespace ops {

struct OutInfo {
    int64_t output_h{0};
    int64_t output_w{0};
    int64_t output_d{0};
};

static constexpr size_t IN_X = 0;
static constexpr size_t IN_SIZE = 1;
static constexpr size_t OUT_Y = 0;
static constexpr size_t ATTR_SPLIT_SIZE_IDX = 1;
static constexpr size_t SIZE_NUM_2D = 2;
static const int64_t OUTPUT_DIM_NUM = 4;

template <typename T>
static bool GetSizeValueFor2D(const gert::InferShapeContext* context, const gert::Tensor* size_tensor,
                              OutInfo& out_size)
{
    const T* size_value = size_tensor->GetData<T>();
    const size_t size_num = size_tensor->GetShapeSize();
    if (size_num != SIZE_NUM_2D) {
        std::string sizeNumStr = std::to_string(size_num);
        OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "size", sizeNumStr.c_str(), "2");
        return false;
    }

    out_size.output_h = static_cast<int64_t>(size_value[0]);
    out_size.output_w = static_cast<int64_t>(size_value[1]);
    // 对齐内置旧版语义：size 某维 == 0 为合法退化（输出该维为 0 的空张量，算子返回成功、不做计算）；
    // 仅 size 某维 < 0 视为非法输入（返回失败）。x 的 N/C/H/W 非空校验在 ResizeInfershapeFor2D 保持不变。
    if ((out_size.output_h < 0) || (out_size.output_w < 0)) {
        std::string sizeValStr = std::to_string(out_size.output_h) + "," + std::to_string(out_size.output_w);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "size", sizeValStr.c_str(),
                                              "output H and W from the size input must not be negative");
        return false;
    }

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
            OP_CHECK_IF(!GetSizeValueFor2D<int32_t>(context, size_tensor, out_size),
                        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Get size const for int32 failed!"),
                        return false);
            break;
        }
        default:
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "size", Ops::Base::ToString(size_dtype).c_str(), "int32");
            return false;
    }
    return true;
}

// sync 语义：split_size 有效（2 元素）时决定输出 y 的本地 H、W；缺省/非 2 元素返回
// split_valid=false，由调用方回退 size 张量值（与 golden/ST/内置旧框架 InferShape 一致）。
static bool GetSplitSizeFor2D(const gert::InferShapeContext* context, OutInfo& out_size, bool& split_valid)
{
    split_valid = false;
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context->GetNodeName(), "GetAttrs failed!"), return false);
    const gert::ContinuousVector* split_size = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_SPLIT_SIZE_IDX);
    if (split_size == nullptr || split_size->GetSize() != SIZE_NUM_2D) {
        OP_LOGD(context->GetNodeName(), "split_size is absent or not 2 elements, fallback to size tensor.");
        return true;
    }
    const int64_t* split_value = reinterpret_cast<const int64_t*>(split_size->GetData());
    OP_CHECK_IF(split_value == nullptr, OP_LOGE(context->GetNodeName(), "split_size data is null!"), return false);
    out_size.output_h = split_value[0];
    out_size.output_w = split_value[1];
    if ((out_size.output_h < 0) || (out_size.output_w < 0)) {
        std::string splitValStr = std::to_string(out_size.output_h) + "," + std::to_string(out_size.output_w);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "split_size", splitValStr.c_str(),
                                              "split_size H and W must not be negative");
        return false;
    }
    split_valid = true;
    return true;
}

static bool ResizeInfershapeFor2D(const gert::InferShapeContext* context, const gert::Shape* x_shape,
                                  const ge::Format input_format, const OutInfo& out_info, gert::Shape* y_shape)
{
    OP_LOGD(context->GetNodeName(), "Begin to do ResizeInfershape");
    OP_LOGD(context->GetNodeName(), "input x shape = %s", Ops::Base::ToString(*x_shape).c_str());
    OP_LOGD(context->GetNodeName(), "input x format = %s", Ops::Base::ToString(input_format).c_str());
    OP_CHECK_IF(input_format != FORMAT_NHWC && input_format != FORMAT_NCHW,
                OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "x", Ops::Base::ToString(input_format).c_str(),
                                           "NHWC, NCHW"),
                return false);

    // -2 infer shape
    if (Ops::Base::IsUnknownRank(*x_shape)) {
        OP_LOGD(context->GetNodeName(), "x_shape is UnknownRank, set output_shape to (-1, -1, -1, -1)");
        Ops::Base::SetUnknownShape(OUTPUT_DIM_NUM, *y_shape);
    } else {
        constexpr size_t output_len = OUTPUT_DIM_NUM;
        const size_t input_dim_size = x_shape->GetDimNum();
        if (input_dim_size != output_len) {
            std::string dimStr = std::to_string(input_dim_size);
            OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", dimStr.c_str(), "4");
            return false;
        }

        const size_t x_h_idx = input_format == FORMAT_NHWC ? 1 : 2;
        const size_t x_w_idx = input_format == FORMAT_NHWC ? 2 : 3;
        if ((x_shape->GetDim(x_h_idx) == 0) || (x_shape->GetDim(x_w_idx) == 0)) {
            std::string hwStr = std::to_string(x_shape->GetDim(x_h_idx)) + "," +
                                std::to_string(x_shape->GetDim(x_w_idx));
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "x", hwStr.c_str(),
                                                      "the H and W of input x must be greater than 0");
            return false;
        }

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
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    gert::Shape* y_shape = context->GetOutputShape(OUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    const gert::Tensor* size_tensor = context->GetInputTensor(IN_SIZE);

    OutInfo out_size;
    bool split_valid = false;
    OP_CHECK_IF(!GetSplitSizeFor2D(context, out_size, split_valid),
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Get split_size failed!"), return ge::GRAPH_FAILED);
    if (!split_valid) {
        OP_CHECK_NULL_WITH_CONTEXT(context, size_tensor);
        OP_LOGD(context->GetNodeName(), "begin to get size from input %zu.", IN_SIZE);
        OP_CHECK_IF(!GetSizeFor2D(context, size_tensor, out_size),
                    OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Get size const failed!"), return ge::GRAPH_FAILED);
    }

    auto x_runtime_desc = context->GetInputDesc(IN_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_runtime_desc);
    ge::Format input_format = x_runtime_desc->GetOriginFormat();
    OP_CHECK_IF(!ResizeInfershapeFor2D(context, x_shape, input_format, out_size, y_shape),
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Do ResizeInfershape failed!"), return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "Do InferShape4Resize2DWithConstSize success");

    return ge::GRAPH_SUCCESS;
}

// HOST-1：InferDataType 的实现与注册已移至 op_graph/sync_resize_bilinear_v2_graph_infer.cpp，
// op_host 仅承载 InferShape。
IMPL_OP_INFERSHAPE(SyncResizeBilinearV2).InferShape(InferShape4Resize2DWithConstSize).InputsDataDependency({IN_SIZE});
} // namespace ops
