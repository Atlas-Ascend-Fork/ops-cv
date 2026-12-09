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
 * \file sync_resize_bilinear_v2_graph_infer.cpp
 * \brief sync_resize_bilinear_v2 graph infer (InferDataType).
 *        HOST-1：InferDataType 的实现与注册放在 op_graph，op_host 仅承载 InferShape。
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {
using namespace ge;

static ge::graphStatus InferDataTypeSyncResizeBilinearV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeSyncResizeBilinearV2");

    // 旧版语义：y 与 x 同 dtype（图模式 REG_OP 中 x/y 均为 DT_FLOAT）
    ge::DataType xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeSyncResizeBilinearV2");
    return GRAPH_SUCCESS;
}

IMPL_OP(SyncResizeBilinearV2).InferDataType(InferDataTypeSyncResizeBilinearV2);

}; // namespace ops
