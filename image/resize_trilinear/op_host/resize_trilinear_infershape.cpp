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
 * \file resize_trilinear_infershape.cpp
 * \brief ResizeTrilinear infershape
 *
 * Output shape: y = x with D/H/W dims (NCDHW: 2/3/4, NDHWC: 1/2/3) replaced by size[0..2].
 * Ported from canndev RT2 resize_trilinear.cc, restyled to ops-cv error reporting macros.
 */

#include <string>

#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

namespace {
constexpr size_t kXIdx = 0U;
constexpr size_t kSizeIdx = 1U;
constexpr size_t kYIdx = 0U;
constexpr size_t kDIdx = 0U;
constexpr size_t kHIdx = 1U;
constexpr size_t kWIdx = 2U;
constexpr size_t kSizeElementNum = 3U;
constexpr size_t kOutputDimNum = 5U;
} // namespace

namespace ops {

struct OutSizeInfo {
    int64_t output_d;
    int64_t output_h;
    int64_t output_w;
};

// Read new_depth/new_height/new_width from the const size input tensor.
// When size is non-const its values are unavailable; keep D/H/W as UNKNOWN_DIM.
static bool GetSizeFor3D(const gert::InferShapeContext* context, const gert::Tensor* sizeTensor, OutSizeInfo& outSize)
{
    outSize.output_d = ge::UNKNOWN_DIM;
    outSize.output_h = ge::UNKNOWN_DIM;
    outSize.output_w = ge::UNKNOWN_DIM;
    OP_CHECK_IF(sizeTensor->GetAddr() == nullptr,
                OP_LOGD(context->GetNodeName(), "size is non-const tensor, keep D/H/W as UNKNOWN_DIM"), return true);
    OP_CHECK_IF(sizeTensor->GetDataType() != ge::DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "size",
                                          Ops::Base::ToString(sizeTensor->GetDataType()).c_str(), "int32"),
                return false);
    const int32_t* sizeValue = sizeTensor->GetData<int32_t>();
    OP_CHECK_NULL_WITH_CONTEXT(context, sizeValue);
    const size_t sizeNum = static_cast<size_t>(sizeTensor->GetShapeSize());
    OP_CHECK_IF(sizeNum != kSizeElementNum,
                OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "size", std::to_string(sizeNum).c_str(), "3"),
                return false);
    outSize.output_d = static_cast<int64_t>(sizeValue[kDIdx]);
    outSize.output_h = static_cast<int64_t>(sizeValue[kHIdx]);
    outSize.output_w = static_cast<int64_t>(sizeValue[kWIdx]);
    return true;
}

static bool ResizeInfershapeFor3D(const gert::InferShapeContext* context, const gert::Shape* xShape,
                                  const ge::Format inputFormat, const OutSizeInfo& outInfo, gert::Shape* yShape)
{
    OP_CHECK_IF(
        inputFormat != ge::FORMAT_NDHWC && inputFormat != ge::FORMAT_NCDHW,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(inputFormat).c_str(),
                                              "format only support [NDHWC,NCDHW]"),
        return false);

    // -2 infer shape: unknown rank resolves to a 5-D all-unknown shape, D/H/W filled from size below
    if (Ops::Base::IsUnknownRank(*xShape)) {
        yShape->SetDimNum(kOutputDimNum);
        for (size_t i = 0; i < kOutputDimNum; ++i) {
            yShape->SetDim(i, ge::UNKNOWN_DIM);
        }
    } else {
        const size_t inputDimSize = xShape->GetDimNum();
        OP_CHECK_IF(
            inputDimSize != kOutputDimNum,
            OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(inputDimSize).c_str(), "5"),
            return false);
        *yShape = *xShape;
    }

    const size_t imageDIdx = inputFormat == ge::FORMAT_NCDHW ? 2 : 1;
    const size_t imageHIdx = inputFormat == ge::FORMAT_NCDHW ? 3 : 2;
    const size_t imageWIdx = inputFormat == ge::FORMAT_NCDHW ? 4 : 3;
    yShape->SetDim(imageDIdx, outInfo.output_d);
    yShape->SetDim(imageHIdx, outInfo.output_h);
    yShape->SetDim(imageWIdx, outInfo.output_w);
    return true;
}

static ge::graphStatus InferShape4ResizeTrilinear(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(kXIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(kYIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    const gert::Tensor* sizeTensor = context->GetInputTensor(kSizeIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, sizeTensor);

    OutSizeInfo outSize;
    OP_CHECK_IF(!GetSizeFor3D(context, sizeTensor, outSize), OP_LOGE(context->GetNodeName(), "Get size const failed!"),
                return ge::GRAPH_FAILED);

    const auto* xDesc = context->GetInputDesc(kXIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    ge::Format inputFormat = xDesc->GetOriginFormat();
    OP_CHECK_IF(!ResizeInfershapeFor3D(context, xShape, inputFormat, outSize, yShape),
                OP_LOGE(context->GetNodeName(), "Do ResizeInfershape failed!"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4ResizeTrilinear(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Output dtype follows input x (aligned with def.cpp Output("y").DataType({float16, float, double}))
    context->SetOutputDataType(kYIdx, context->GetInputDataType(kXIdx));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ResizeTrilinear)
    .InferShape(InferShape4ResizeTrilinear)
    .InferDataType(InferDataType4ResizeTrilinear)
    .InputsDataDependency({kSizeIdx});
} // namespace ops
