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
 * \file resize_linear_grad.h
 * \brief resize_linear_grad
 */

#ifndef PTA_NPU_OP_API_INC_LEVEL0_OP_RESIZE_LINEAR_GRAD_OP_H_
#define PTA_NPU_OP_API_INC_LEVEL0_OP_RESIZE_LINEAR_GRAD_OP_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor* ResizeLinearGrad(const aclTensor* grads, const aclTensor* originalImage, const bool alignCorners,
                                  const float scale, const aclIntArray* inputSize, const aclTensor* out,
                                  aclOpExecutor* executor);
}
#endif // PTA_NPU_OP_API_INC_LEVEL0_OP_RESIZE_LINEAR_GRAD_OP_H_
