/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CV_OBJDETECT_ROTATED_NMS_AICPU_H
#define OPS_CV_OBJDETECT_ROTATED_NMS_AICPU_H

#include <cstdint>
#include <utility>
#include <vector>

#include "cpu_kernel.h"

namespace aicpu {
class RotatedNmsCpuKernel : public CpuKernel {
public:
    ~RotatedNmsCpuKernel() = default;
    RotatedNmsCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t GetInputAndCheck(CpuKernelContext& ctx);
    void GetSortedIndexByScore(const Tensor* tensor, std::vector<std::pair<float, int32_t>>& scoreIndexVec);

    Tensor* boxesTensor = nullptr;
    Tensor* scoresTensor = nullptr;
    Tensor* selectedBoxTensor = nullptr;
    Tensor* selectedIdxTensor = nullptr;

    float iouThreshold = 0.2F;
    bool isAngle = true; // true: 角度制；false: 弧度制
    int32_t mode = 0; // 0: 输入为 (x, y, w, h, angle) 且角度顺时针；1: 输入为 (x1, y1, x2, y2, angle) 且角度逆时针
};
} // namespace aicpu
#endif
