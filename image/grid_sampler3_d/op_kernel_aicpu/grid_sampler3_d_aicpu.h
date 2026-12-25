/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef AICPU_KERNELS_NORMALIZED_GRIDSAMPLER3D_H_
#define AICPU_KERNELS_NORMALIZED_GRIDSAMPLER3D_H_

#include "Eigen/Core"
#include "cpu_kernel.h"

namespace aicpu {
class GridSampler3DCpuKernel : public CpuKernel {
public:
    GridSampler3DCpuKernel() = default;
    ~GridSampler3DCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    uint32_t GridSampler3DCompute(CpuKernelContext& ctx);

    uint32_t GridSampler3DComputeHalf(const CpuKernelContext& ctx);

    bool check_attr(const CpuKernelContext& ctx);

    std::vector<int64_t> stride_comput(const std::vector<int64_t>& shape);

    bool NextIndex(const std::vector<int64_t>& shape, std::vector<int64_t>& iter) const;

    template <typename T>
    void bilinear_compute(std::vector<T*> addr, std::vector<T> location, const int64_t y_c, int64_t x_ptr_NC,
                          int64_t y_ptr_NCDHW);

    void bilinear_compute_half(std::vector<Eigen::half*> addr, std::vector<float> location, const int64_t y_c,
                               int64_t x_ptr_NC, int64_t y_ptr_NCDHW);

    template <typename T>
    void nearest_compute(std::vector<T*> addr, std::vector<T> location, const int64_t y_c, int64_t x_ptr_NC,
                         int64_t y_ptr_NCDHW);

    void nearest_compute_half(std::vector<Eigen::half*> addr, std::vector<float> location, const int64_t y_c,
                              int64_t x_ptr_NC, int64_t y_ptr_NCDHW);

#if (defined __ARM_ARCH) || (defined PLATFORM_AARCH64)
    uint32_t ComputeByNeon(CpuKernelContext& ctx, int64_t max_core_num);
    void compute_h_neon(const CpuKernelContext& ctx, const float* input, const float* grid, float* y);
    void bilinear_compute_neon(const float* x, float* y, float pos_d, float pos_h, float pos_w, const int channels);
#endif

    template <typename T>
    T grid_sampler_compute_source_index(T coord, int64_t size);

    template <typename T>
    T reflect_coordinates(T coord, int64_t twice_low, int64_t twice_high);

    bool within_bounds_3d(int64_t d, int64_t h, int64_t w, const std::vector<int64_t>& shape) const;

    uint32_t InitConst(const CpuKernelContext& ctx);

    template <typename T>
    void SetResult(const CpuKernelContext& ctx, size_t start, size_t end);

    void SetResultHalf(const CpuKernelContext& ctx, size_t start, size_t end);

    template <typename T>
    static T safe_downgrade_to_int_range(T x);

    template <typename T>
    static T safe_downgrade_to_int_range_set_zero(T x);

    std::vector<int64_t> x_dims;
    std::vector<int64_t> y_dims;
    std::vector<int64_t> grid_dims;

    std::vector<int64_t> x_stride;
    std::vector<int64_t> grid_stride;
    std::vector<int64_t> y_stride;

    std::string interpolation_mode;
    std::string padding_mode;
    std::string data_format;
    bool align_corners;
};
} // namespace aicpu
#endif
