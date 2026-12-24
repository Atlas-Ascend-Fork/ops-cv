/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_RESIZE_BILINEAR_V2_GRAD_H
#define AICPU_KERNELS_NORMALIZED_RESIZE_BILINEAR_V2_GRAD_H

#include <vector>

#include "Eigen/Core"
#include "cpu_kernel.h"

namespace aicpu {
struct CachedInterpolation_gradv2 {
    int64_t in_height;
    int64_t out_height;
    int64_t in_width;
    int64_t out_width;
    float h0lambda;
    float h1lambda;
    float w0lambda;
    float w1lambda;
    float height_scale_;
    float width_scale_;
    bool align_corners;
};

class ResizeBilinearV2GradCpuKernel : public CpuKernel {
public:
    ~ResizeBilinearV2GradCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t GetInputAndCheck(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoCompute(const CpuKernelContext& ctx);

    std::vector<int64_t> size_;
    std::vector<int64_t> shape_;
    float height_scale_ = 0;
    float width_scale_ = 0;
    DataType dtype_ = DT_INT32;
    bool align_corners_ = false;
};
} // namespace aicpu
#endif // AICPU_KERNELS_NORMALIZED_RESIZE_BILINEAR_V2_GRAD_H
