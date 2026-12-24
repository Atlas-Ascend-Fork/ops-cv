/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_GRID_SAMPLER2_D_AICPU_H_
#define AICPU_KERNELS_GRID_SAMPLER2_D_AICPU_H_

#include "Eigen/Core"
#include "cpu_kernel.h"

namespace aicpu {
class GridSampler2DCpuKernel : public CpuKernel {
public:
    GridSampler2DCpuKernel() = default;
    ~GridSampler2DCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    static uint32_t GridSampler2DCompute(CpuKernelContext& ctx);

    static uint32_t GridSampler2DComputeHalf(CpuKernelContext& ctx);

    template <typename T>
    static T GridSamplerComputeSourceIndex(T coord, int64_t size, const std::string& padding_mode, bool align_corners);

    template <typename T>
    static T ReflectCoordinates(T coord, int64_t twice_low, int64_t twice_high);

    static bool WithinBounds2d(int64_t h, int64_t w, int64_t h_max, int64_t w_max);

    template <typename T>
    static void Bilinear(T x, T y, const T* x_data_addr, T* y_data_addr, int64_t y_c,
                         const std::vector<int64_t>& x_dims, const int64_t* y_stride, const int64_t* x_stride,
                         int64_t x_ptr_NC, int64_t y_ptr_NCHW);

    template <typename T>
    static void Nearest(T x, T y, const T* x_data_addr, T* y_data_addr, int64_t y_c, const std::vector<int64_t>& x_dims,
                        const int64_t* y_stride, const int64_t* x_stride, int64_t x_ptr_NC, int64_t y_ptr_NCHW);

    static void BilinearHalf(float x, float y, const Eigen::half* x_data_addr, Eigen::half* y_data_addr, int64_t y_c,
                             const std::vector<int64_t>& x_dims, const int64_t* y_stride, const int64_t* x_stride,
                             int64_t x_ptr_NC, int64_t y_ptr_NCHW);

    static void NearestHalf(float x, float y, const Eigen::half* x_data_addr, Eigen::half* y_data_addr, int64_t y_c,
                            const std::vector<int64_t>& x_dims, const int64_t* y_stride, const int64_t* x_stride,
                            int64_t x_ptr_NC, int64_t y_ptr_NCHW);

    template <typename T>
    static void Call1(const T* x_data_addr, T* y_data_addr, const T* grid_data_addr, const std::vector<int64_t>& x_dims,
                      const std::vector<int64_t>& y_dims, const int64_t* y_stride, const int64_t* x_stride,
                      const int64_t* grid_stride, const std::string& interpolation_mode,
                      const std::string& padding_mode, bool align_corners);

    template <typename T>
    static uint32_t Call2(const CpuKernelContext& ctx, const T* x_data_addr, T* y_data_addr, const T* grid_data_addr,
                          const std::vector<int64_t>& x_dims, const std::vector<int64_t>& y_dims,
                          const int64_t* y_stride, const int64_t* x_stride, const int64_t* grid_stride,
                          const std::string& interpolation_mode, const std::string& padding_mode, bool align_corners);

    static void Call1Half(const Eigen::half* x_data_addr, Eigen::half* y_data_addr, const Eigen::half* grid_data_addr,
                          const std::vector<int64_t>& x_dims, const std::vector<int64_t>& y_dims,
                          const int64_t* y_stride, const int64_t* x_stride, const int64_t* grid_stride,
                          const std::string& interpolation_mode, const std::string& padding_mode, bool align_corners);

    static uint32_t Call2Half(const CpuKernelContext& ctx, const Eigen::half* x_data_addr, Eigen::half* y_data_addr,
                              const Eigen::half* grid_data_addr, const std::vector<int64_t>& x_dims,
                              const std::vector<int64_t>& y_dims, const int64_t* y_stride, const int64_t* x_stride,
                              const int64_t* grid_stride, const std::string& interpolation_mode,
                              const std::string& padding_mode, bool align_corners);

    template <typename T>
    static T SafeDowngradeToIntRange(T x);

    template <typename T>
    static T SafeDowngradeToIntRangeSetZero(T x);
};
} // namespace aicpu
#endif // AICPU_KERNELS_GRID_SAMPLER2_D_AICPU_H_
