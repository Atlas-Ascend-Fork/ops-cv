/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_RESIZE_H
#define AICPU_KERNELS_NORMALIZED_RESIZE_H

#include <string>
#include <vector>

#include "Eigen/Core"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/kernel_util.h"

namespace aicpu {
class ResizeCpuKernel : public CpuKernel {
public:
    ResizeCpuKernel() = default;
    ~ResizeCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t GetInputAndCheckValid(CpuKernelContext& ctx);

    uint32_t GetAttrAndCheckValid(CpuKernelContext& ctx);

    uint32_t DoInit(CpuKernelContext& ctx);

    uint32_t CheckAndInit(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoComputeByNearest(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoComputeByLinear(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoComputeByBiCubic(CpuKernelContext& ctx);

    template <typename T>
    uint32_t BiCubicInnerCompute(CpuKernelContext& ctx);

    std::string mode;

    std::vector<int64_t> x_dim_sizes_;
    std::vector<int64_t> y_dim_sizes_;

    size_t batch_size_;
    size_t channel_;
    size_t bc_;
    size_t in_height_;
    size_t in_width_;
    size_t out_height_;
    size_t out_width_;

    int64_t input_num_;
    int64_t output_num_;
    size_t out_hw_size_;
    size_t in_hw_size_;
    size_t bhwc_size_;

    bool align_corners_ = false;
    float cubic_coeff_a_ = -0.75;
    float height_scale_ = 0;
    float width_scale_ = 0;

    float scales_h_ = 0;
    float scales_w_ = 0;
};
} // namespace aicpu
#endif // #ifndef AICPU_KERNELS_NORMALIZED_RESIZE_H
