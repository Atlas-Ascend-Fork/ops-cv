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
 * \file upsample_trilinear3d_infershape.cpp
 * \brief UpsampleTrilinear3d infershape
 *
 * Output shape: y = x with D/H/W dims (2/3/4) replaced by output_size, or scaled by scales.
 * Ported from canndev RT2 upsampletrilinear3d.cc, restyled to ops-cv error reporting macros.
 * The source registers InferShape only; InferDataType is intentionally not added.
 */

#include <string>

#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

namespace {
constexpr size_t kXIdx = 0U;
constexpr size_t kYIdx = 0U;
constexpr size_t kSupportedDimNum = 5U;
constexpr size_t kSupportedOutputDimNum = 3U;
constexpr size_t kIndexOutputSize = 0U;
constexpr size_t kIndexScales = 1U;
constexpr size_t kNotChangeDim = 2U;
} // namespace

namespace ops {

static ge::graphStatus InferShape4UpsampleTrilinear3d(gert::InferShapeContext* context)
{
    const gert::Shape* input_shape = context->GetInputShape(kXIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);
    gert::Shape* output_shape = context->GetOutputShape(kYIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);
    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto* output_size = attrs->GetAttrPointer<gert::TypedContinuousVector<int64_t>>(kIndexOutputSize);
    const auto* output_size_data = reinterpret_cast<const int64_t*>(output_size->GetData());

    const auto* scales = attrs->GetAttrPointer<gert::TypedContinuousVector<float>>(kIndexScales);
    const auto* scales_data = reinterpret_cast<const float*>(scales->GetData());

    const size_t input_dim = input_shape->GetDimNum();

    OP_CHECK_IF(input_dim != kSupportedDimNum,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(input_dim).c_str(), "5"),
                return ge::GRAPH_FAILED);

    *output_shape = *input_shape;

    if (output_size->GetSize() != 0 && scales->GetSize() == 0) {
        OP_CHECK_IF(output_size->GetSize() != kSupportedOutputDimNum,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "output_size",
                                                  std::to_string(output_size->GetSize()).c_str(), "3"),
                    return ge::GRAPH_FAILED);

        for (size_t i = 0; i < kSupportedOutputDimNum; i++) {
            output_shape->SetDim(i + kNotChangeDim, output_size_data[i]);
        }
    } else if (output_size->GetSize() == 0 && scales->GetSize() != 0) {
        OP_CHECK_IF(scales->GetSize() != kSupportedOutputDimNum,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "scales",
                                                  std::to_string(scales->GetSize()).c_str(), "3"),
                    return ge::GRAPH_FAILED);

        for (size_t i = 0; i < kSupportedOutputDimNum; i++) {
            output_shape->SetDim(i + kNotChangeDim, input_shape->GetDim(i + kNotChangeDim) * scales_data[i]);
        }
    } else {
        OP_LOGE(context->GetNodeName(),
                "only one of attr::output_size or attr::scales should be defined as a non-empty value.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(UpsampleTrilinear3d).InferShape(InferShape4UpsampleTrilinear3d);
} // namespace ops
