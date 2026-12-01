/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
namespace ops {
static ge::graphStatus InferCcShape(gert::InferShapeContext* context)
{
    const auto* shape = context->GetInputShape(0);
    if (shape == nullptr || shape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const auto* attrs = context->GetAttrs();
    const auto* attr = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(0);
    const int64_t connectivity = attr == nullptr ? 8 : *attr;
    if (connectivity != 4 && connectivity != 8) {
        return ge::GRAPH_FAILED;
    }
    const int64_t h = shape->GetDim(0), w = shape->GetDim(1);
    if (h == 0 || w == 0 || h < -1 || w < -1 || h > 4096 || w > 4096) {
        return ge::GRAPH_FAILED;
    }
    const int64_t c = h < 0 || w < 0 ? -1 : 1 + (connectivity == 4 ? (h * w + 1) / 2 : ((h + 1) / 2) * ((w + 1) / 2));
    for (size_t i = 0; i < 4; ++i) {
        if (context->GetOutputShape(i) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }
    *context->GetOutputShape(0) = gert::Shape({1});
    *context->GetOutputShape(1) = *shape;
    *context->GetOutputShape(2) = gert::Shape({c, 5});
    *context->GetOutputShape(3) = gert::Shape({c, 2});
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(ConnectedComponentsWithStats).InferShape(InferCcShape);
} // namespace ops
