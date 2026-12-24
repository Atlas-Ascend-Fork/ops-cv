/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_PT_KERNELS_RESIZE_GRAD_H
#define AICPU_KERNELS_NORMALIZED_PT_KERNELS_RESIZE_GRAD_H

#include <string>
#include <vector>

#include "Eigen/Core"
#include "cpu_kernel.h"

namespace aicpu {
class ResizeGradCpuKernel : public CpuKernel {
public:
    ResizeGradCpuKernel() = default;
    ~ResizeGradCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    uint32_t GetInputAndCheck(CpuKernelContext& ctx);

    uint32_t GetAttrAndCheck(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoLinearCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoNearestCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoBicubicCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoBicubicSameSizeCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoBicubicGeneralCompute(CpuKernelContext& ctx);

    std::vector<int64_t> original_size_;
    std::vector<int64_t> grads_shape_;
    std::string mode_ = "nearest";
    std::string nearest_mode_ = "round_prefer_floor";
    bool align_corners_ = false;
    int64_t batch_size_;
    int64_t channel_;
    int64_t channels_;
    int64_t in_height_;
    int64_t in_width_;
    int64_t out_height_;
    int64_t out_width_;
    int64_t out_hw_size_;
    int64_t in_hw_size_;
    size_t ndim_;
    size_t odim_;
    double scale_h_ = 0.;
    double scale_w_ = 0.;
    float cubic_coeff_a_ = -0.75;
};
} // namespace aicpu
#endif // #ifndef AICPU_KERNELS_NORMALIZED_PT_KERNELS_RESIZE_GRAD_H
