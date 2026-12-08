/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "resize_linear_grad.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ResizeLinearGrad);

static const aclTensor* ResizeLinearGradAICORE(const aclTensor* gradOut, const aclTensor* image, bool alignCorners,
                                               const float scale, const aclIntArray* inputSize, aclTensor* y,
                                               aclOpExecutor* executor)
{
    L0_DFX(ResizeLinearGradAICORE, gradOut, image, alignCorners, scale, inputSize, y);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ResizeLinearGrad, OP_INPUT(gradOut, image), OP_OUTPUT(y),
                                           OP_ATTR(alignCorners, scale, inputSize));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "ResizeLinearGradAiCore ADD_TO_LAUNCHER_LIST_AICORE failed; "
                                                        "propagate the lower-layer first error"),
        return nullptr);

    return y;
}

const aclTensor* ResizeLinearGrad(const aclTensor* grads, const aclTensor* originalImage, const bool alignCorners,
                                  const float scale, const aclIntArray* inputSize, const aclTensor* out,
                                  aclOpExecutor* executor)
{
    // input_size为3维（N、C、L）时表示输出shape信息，此时忽略original_image（aclnn场景传入shape为0的tensor），
    // 由host侧使用input_size推导输出shape；否则从original_image推导输出shape。
    const aclIntArray* inputSizeAttr = inputSize;
    if (inputSizeAttr == nullptr) {
        const int64_t defaultInputSizeList[] = {-1};
        inputSizeAttr = executor->AllocIntArray(defaultInputSizeList, 1);
        if (inputSizeAttr == nullptr) {
            OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "alloc default input_size array failed");
            return nullptr;
        }
    }

    auto y = executor->AllocTensor(out->GetViewShape(), out->GetDataType(), out->GetViewFormat());
    if (y == nullptr) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                               "ResizeLinearGrad alloc resize_linear_grad out tensor failed; return internal null "
                               "errno");
        return nullptr;
    }

    return ResizeLinearGradAICORE(grads, originalImage, alignCorners, scale, inputSizeAttr, y, executor);
}

} // namespace l0op
