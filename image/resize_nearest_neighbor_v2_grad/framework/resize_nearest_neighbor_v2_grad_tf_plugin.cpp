/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/register.h"

#include "log/log.h"

namespace domi {
const int POS_0 = 0;
const int POS_1 = 1;

static Status ParseResizeNearestNeighborV2Grad(const ge::Operator& op_src, ge::Operator& op)
{
    if (AutoMappingByOpFn(op_src, op) != SUCCESS) {
        return FAILED;
    }
    ge::TensorDesc input_tensor = op.GetInputDesc(POS_0);
    input_tensor.SetOriginFormat(ge::FORMAT_NHWC);
    input_tensor.SetFormat(ge::FORMAT_NHWC);
    auto ret = op.UpdateInputDesc(POS_0, input_tensor);
    if (ret != ge::GRAPH_SUCCESS) {
        // UpdateInputDesc 的首错由 GE 下层产生，本层仅记录日志并透传，返回值保持不变
        OP_LOGE_WITHOUT_REPORT(TbeGetName(op).c_str(), "update input format failed, status=%u.", ret);
        return FAILED;
    }
    ge::TensorDesc output_tensor = op.GetOutputDesc(POS_0);
    output_tensor.SetOriginFormat(ge::FORMAT_NHWC);
    output_tensor.SetFormat(ge::FORMAT_NHWC);
    auto ret_output = op.UpdateOutputDesc(POS_0, output_tensor);
    if (ret_output != ge::GRAPH_SUCCESS) {
        // UpdateOutputDesc 的首错由 GE 下层产生，本层仅记录日志并透传，返回值保持不变
        OP_LOGE_WITHOUT_REPORT(TbeGetName(op).c_str(), "update output format failed, status=%u.", ret_output);
        return FAILED;
    }
    return SUCCESS;
}
// register ResizeNearestNeighborV2Grad op to GE
REGISTER_CUSTOM_OP("ResizeNearestNeighborV2Grad")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("ResizeNearestNeighborGrad")
    .ParseParamsByOperatorFn(ParseResizeNearestNeighborV2Grad)
    .ImplyType(ImplyType::TVM);
} // namespace domi
