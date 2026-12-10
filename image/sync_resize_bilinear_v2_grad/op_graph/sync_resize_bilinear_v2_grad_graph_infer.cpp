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
 * \file sync_resize_bilinear_v2_grad_graph_infer.cpp
 * \brief SyncResizeBilinearV2Grad算子的数据类型推理实现
 */

#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t ORIGINAL_IMAGE_IDX = 1;
constexpr size_t Y_IDX = 0;

static ge::graphStatus InferDtype4SyncResizeBilinearV2Grad(gert::InferDataTypeContext* context)
{
    auto originalImageDtype = context->GetInputDataType(ORIGINAL_IMAGE_IDX);
    context->SetOutputDataType(Y_IDX, originalImageDtype);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP(SyncResizeBilinearV2Grad).InferDataType(InferDtype4SyncResizeBilinearV2Grad);
} // namespace ops
