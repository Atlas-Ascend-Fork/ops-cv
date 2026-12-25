/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#if (defined __ARM_ARCH) || (defined PLATFORM_AARCH64)
#include <arm_neon.h>
#endif

#include "grid_sampler3_d_aicpu.h"

#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kGridSampler3D = "GridSampler3D";
const uint32_t kInputNum = 2;
const uint32_t kOutputNum = 1;
const uint64_t kOutputSize = 64 * 1024;
const uint32_t kTwo = 2;
const uint32_t kThree = 3;
const uint32_t kFour = 4;
const uint32_t kFive = 5;
const uint32_t kDivision = 4;
const int64_t UINT100 = -100;

#if (defined __ARM_ARCH) || (defined PLATFORM_AARCH64)
bool is_unknown_shape(const std::vector<int64_t>& shape_vec)
{
    auto found = find(shape_vec.begin(), shape_vec.end(), -1);
    return found != shape_vec.end();
}
#endif
#define GRIDSAMPLER3D_COMPUTE_CASE(DTYPE, TYPE, CTX)                  \
    case (DTYPE): {                                                   \
        uint32_t result = GridSampler3DCompute<TYPE>(CTX);            \
        if (result != static_cast<uint32_t>(KERNEL_STATUS_OK)) {      \
            KERNEL_LOG_ERROR("GridSampler3D kernel compute failed."); \
            return result;                                            \
        }                                                             \
        break;                                                        \
    }

#define GRIDSAMPLER3D_COMPUTE_CASE_HALF(DTYPE, CTX)                   \
    case (DTYPE): {                                                   \
        uint32_t result = GridSampler3DComputeHalf(CTX);              \
        if (result != static_cast<uint32_t>(KERNEL_STATUS_OK)) {      \
            KERNEL_LOG_ERROR("GridSampler3D kernel compute failed."); \
            return result;                                            \
        }                                                             \
        break;                                                        \
    }
} // namespace

namespace aicpu {
uint32_t GridSampler3DCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "GridSampler3D check input and output number failed.");
    Tensor* x_data = ctx.Input(0);
    Tensor* grid_data = ctx.Input(1);
    DataType x_type = x_data->GetDataType();
    DataType grid_type = grid_data->GetDataType();
    if (InitConst(ctx) != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    if (x_type != grid_type) {
        KERNEL_LOG_ERROR("Input[0] and input[1] must have same dtype, but get [%s] and [%s].", DTypeStr(x_type).c_str(),
                         DTypeStr(grid_type).c_str());
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    switch (x_type) {
        GRIDSAMPLER3D_COMPUTE_CASE_HALF(DT_FLOAT16, ctx)
        GRIDSAMPLER3D_COMPUTE_CASE(DT_FLOAT, float, ctx)
        GRIDSAMPLER3D_COMPUTE_CASE(DT_DOUBLE, double, ctx)
        default:
            KERNEL_LOG_ERROR("Input data type[%s] not supported.", DTypeStr(x_type).c_str());
            return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

uint32_t GridSampler3DCpuKernel::InitConst(const CpuKernelContext& ctx)
{
    x_dims = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    grid_dims = ctx.Input(1)->GetTensorShape()->GetDimSizes();
    y_dims = ctx.Output(0)->GetTensorShape()->GetDimSizes();
    x_stride = stride_comput(x_dims);
    grid_stride = stride_comput(grid_dims);
    y_stride = stride_comput(y_dims);
    if (!check_attr(ctx)) {
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

template <typename T>
void GridSampler3DCpuKernel::SetResult(const CpuKernelContext& ctx, size_t start, size_t end)
{
    auto x_data_addr = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto grid_data_addr = reinterpret_cast<T*>(ctx.Input(1)->GetData());
    auto y_data_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    for (size_t i = start; i < end; i++) {
        std::vector<int64_t> y_iter(kFive, 0);
        y_iter[1] = static_cast<int64_t>(i);
        size_t count = INPUT_NUM4;
        while (y_iter[1] > 0 && count != 1) {
            y_iter[count] = y_iter[1] % y_dims[count];
            y_iter[1] /= y_dims[count--];
        }
        y_iter[0] = y_iter[1] % y_dims[0];
        y_iter[1] /= y_dims[0];
        const int64_t y_c = y_dims[1];
        int64_t grid_offset = y_iter[0] * grid_stride[0] + y_iter[kTwo] * grid_stride[1] +
                              y_iter[kThree] * grid_stride[kTwo] + y_iter[kFour] * grid_stride[kThree];
        T x = grid_data_addr[grid_offset];
        T y = grid_data_addr[grid_offset + grid_stride[kFour]];
        T z = grid_data_addr[grid_offset + kTwo * grid_stride[kFour]];
        x = grid_sampler_compute_source_index(x, x_dims[kFour]);
        y = grid_sampler_compute_source_index(y, x_dims[kThree]);
        z = grid_sampler_compute_source_index(z, x_dims[kTwo]);
        auto x_ptr_NC = y_iter[0] * x_stride[0];
        auto y_ptr_NCDHW = y_iter[0] * y_stride[0] + y_iter[kTwo] * y_stride[kTwo] + y_iter[kThree] * y_stride[kThree] +
                           y_iter[kFour] * y_stride[kFour];
        std::vector<T*> addr = {x_data_addr, y_data_addr};
        std::vector<T> location = {x, y, z};
        if (interpolation_mode == "bilinear") {
            bilinear_compute(addr, location, y_c, x_ptr_NC, y_ptr_NCDHW);
        } else if (interpolation_mode == "nearest") {
            nearest_compute(addr, location, y_c, x_ptr_NC, y_ptr_NCDHW);
        }
    }
}

template <typename T>
uint32_t GridSampler3DCpuKernel::GridSampler3DCompute(CpuKernelContext& ctx)
{
    if (grid_dims[0] != x_dims[0]) {
        KERNEL_LOG_ERROR(
            "The first dimension of the shape of x must be equal to that of grid, but got [%ld] and [%ld].", x_dims[0],
            grid_dims[0]);
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    uint64_t y_data_size = ctx.Output(0)->GetDataSize();
    int64_t data_num = y_dims[0] * y_dims[kTwo] * y_dims[kThree] * y_dims[kFour];

#if (defined __ARM_ARCH) || (defined PLATFORM_AARCH64)
    DataType x_dtype = ctx.Input(0)->GetDataType();
    bool is_static_shape = (!is_unknown_shape(x_dims)) && (!is_unknown_shape(grid_dims));
    if ((is_static_shape == true) && (x_dtype == DT_FLOAT) && (data_format == "NDHWC") &&
        (x_dims[kFour] % kDivision == 0)) {
        uint32_t min_core_num = 1;
        int64_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kTwo);
        return static_cast<uint32_t>(ComputeByNeon(ctx, max_core_num));
    }
#endif
    if (y_data_size < kOutputSize) {
        SetResult<T>(ctx, 0, data_num);
    } else {
        uint32_t min_core_num = 1;
        int64_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kTwo);
        if (max_core_num > data_num) {
            max_core_num = data_num;
        }
        auto shard_compute = [&](size_t start, size_t end) { SetResult<T>(ctx, start, end); };
        if (max_core_num == 0) {
            KERNEL_LOG_ERROR("max_core_num could not be 0.");
        }
        KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shard_compute),
                            "GridSampler3D Compute failed.")
    }
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

bool GridSampler3DCpuKernel::check_attr(const CpuKernelContext& ctx)
{
    AttrValue* attr1 = ctx.GetAttr("interpolation_mode");
    if (attr1 == nullptr) {
        interpolation_mode = "bilinear";
    } else {
        interpolation_mode = attr1->GetString();
    }
    if (interpolation_mode != "bilinear" && interpolation_mode != "nearest") {
        KERNEL_LOG_ERROR("The value of interpolation_mode must be bilinear or nearest, but get [%s].",
                         interpolation_mode.c_str());
        return false;
    }
    AttrValue* attr2 = ctx.GetAttr("padding_mode");
    if (attr2 == nullptr) {
        padding_mode = "zeros";
    } else {
        padding_mode = attr2->GetString();
    }
    if (padding_mode != "zeros" && padding_mode != "border" && padding_mode != "reflection") {
        KERNEL_LOG_ERROR("The value of padding_mode must be one of border, reflection and zeros, but get [%s].",
                         padding_mode.c_str());
        return false;
    }
    AttrValue* attr_data_format = ctx.GetAttr("data_format");
    if (attr_data_format == nullptr) {
        data_format = "NCDHW";
    } else {
        data_format = attr_data_format->GetString();
    }
    if (data_format != "NCDHW" && data_format != "NDHWC") {
        KERNEL_LOG_ERROR("The value of data_format must be one of NCDHW and NDHWC, but get [%s].", data_format.c_str());
        return false;
    }
    AttrValue* attr3 = ctx.GetAttr("align_corners");
    if (attr3 == nullptr) {
        align_corners = false;
    } else {
        align_corners = attr3->GetBool();
    }
    return true;
}

std::vector<int64_t> GridSampler3DCpuKernel::stride_comput(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> stride;
    size_t size = shape.size();
    int64_t stride_tmp = 1;
    for (size_t i = size - 1; static_cast<int32_t>(i) > -1; --i) {
        stride.insert(stride.begin(), stride_tmp);
        stride_tmp *= shape[i];
    }
    return stride;
}

bool GridSampler3DCpuKernel::NextIndex(const std::vector<int64_t>& shape, std::vector<int64_t>& iter) const
{
    int64_t carry = 1;
    for (size_t id = shape.size() - 1; static_cast<int32_t>(id) > -1; --id) {
        if (id == 1) {
            continue;
        }
        int64_t iter_val = iter[id] + carry;
        if (iter_val == shape[id]) {
            iter[id] = 0;
        } else {
            iter[id] = iter_val;
            carry = 0;
            break;
        }
    }
    return (carry == 0);
}

void GridSampler3DCpuKernel::SetResultHalf(const CpuKernelContext& ctx, size_t start, size_t end)
{
    auto x_data_addr = reinterpret_cast<Eigen::half*>(ctx.Input(0)->GetData());
    auto grid_data_addr = reinterpret_cast<Eigen::half*>(ctx.Input(1)->GetData());
    auto y_data_addr = reinterpret_cast<Eigen::half*>(ctx.Output(0)->GetData());
    for (size_t i = start; i < end; i++) {
        int64_t y_iter[kFive] = {0};
        y_iter[1] = static_cast<int64_t>(i);
        size_t count = kFour;
        while (y_iter[1] > 0 && count != 1) {
            y_iter[count] = y_iter[1] % y_dims[count];
            y_iter[1] /= y_dims[count--];
        }
        y_iter[0] = y_iter[1] % y_dims[0];
        y_iter[1] /= y_dims[0];
        const int64_t y_c = y_dims[1];
        int64_t grid_offset = y_iter[0] * grid_stride[0] + y_iter[kTwo] * grid_stride[1] +
                              y_iter[kThree] * grid_stride[kTwo] + y_iter[kFour] * grid_stride[kThree];
        float x = static_cast<float>(grid_data_addr[grid_offset]);
        float y = static_cast<float>(grid_data_addr[grid_offset + grid_stride[kFour]]);
        float z = static_cast<float>(grid_data_addr[grid_offset + kTwo * grid_stride[kFour]]);
        x = grid_sampler_compute_source_index(x, x_dims[kFour]);
        y = grid_sampler_compute_source_index(y, x_dims[kThree]);
        z = grid_sampler_compute_source_index(z, x_dims[kTwo]);
        auto x_ptr_NC = y_iter[0] * x_stride[0];
        auto y_ptr_NCDHW = y_iter[0] * y_stride[0] + y_iter[kTwo] * y_stride[kTwo] + y_iter[kThree] * y_stride[kThree] +
                           y_iter[kFour] * y_stride[kFour];
        std::vector<Eigen::half*> addr = {x_data_addr, y_data_addr};
        std::vector<float> location = {x, y, z};
        if (interpolation_mode == "bilinear") {
            bilinear_compute_half(addr, location, y_c, x_ptr_NC, y_ptr_NCDHW);
        } else if (interpolation_mode == "nearest") {
            nearest_compute_half(addr, location, y_c, x_ptr_NC, y_ptr_NCDHW);
        }
    }
}

uint32_t GridSampler3DCpuKernel::GridSampler3DComputeHalf(const CpuKernelContext& ctx)
{
    if (grid_dims[0] != x_dims[0]) {
        KERNEL_LOG_ERROR(
            "The first dimension of the shape of x must be equal to that of grid, but got [%ld] and [%ld].", x_dims[0],
            grid_dims[0]);
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }

    uint64_t y_data_size = ctx.Output(0)->GetDataSize();
    int64_t data_num = y_dims[0] * y_dims[kTwo] * y_dims[kThree] * y_dims[kFour];
    if (y_data_size < kOutputSize) {
        SetResultHalf(ctx, 0, data_num);
    } else {
        uint32_t min_core_num = 1;
        int64_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - kTwo);
        if (max_core_num > data_num) {
            max_core_num = data_num;
        }
        auto shard_compute = [&](size_t start, size_t end) { SetResultHalf(ctx, start, end); };
        if (max_core_num == 0) {
            KERNEL_LOG_ERROR("max_core_num could not be 0.");
        }
        KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shard_compute),
                            "GridSampler3D Compute failed.")
    }
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

#if (defined __ARM_ARCH) || (defined PLATFORM_AARCH64)
uint32_t GridSampler3DCpuKernel::ComputeByNeon(CpuKernelContext& ctx, int64_t max_core_num)
{
    int64_t data_num = y_dims[0] * y_dims[1] * y_dims[kTwo];
    float* x_data_addr = static_cast<float*>(ctx.Input(0)->GetData());
    float* grid_data_addr = static_cast<float*>(ctx.Input(1)->GetData());
    float* y_data_addr = static_cast<float*>(ctx.Output(0)->GetData());
    uint64_t y_data_size = ctx.Output(0)->GetDataSize();
    if (y_data_size < kOutputSize) {
        for (int64_t i = 0; i < data_num; i++) {
            size_t n = i / (y_dims[1] * y_dims[2]);
            size_t d = i % (y_dims[1] * y_dims[2]) / y_dims[2];
            size_t h = i % (y_dims[1] * y_dims[2]) % y_dims[2];
            float* x = x_data_addr + n * x_stride[0];
            float* grid = grid_data_addr + n * grid_stride[0] + d * grid_stride[1] + h * grid_stride[2];
            float* y = y_data_addr + n * y_stride[0] + d * y_stride[1] + h * y_stride[2];
            compute_h_neon(ctx, x, grid, y);
        }
        return static_cast<uint32_t>(KERNEL_STATUS_OK);
    }
    if (max_core_num > data_num) {
        max_core_num = data_num;
    }
    auto shard_compute = [&](size_t start, size_t end) {
        // grid 和y偏移n*h*w，x只偏移N
        for (size_t i = start; i < end; i++) {
            size_t n = i / (y_dims[1] * y_dims[2]);
            size_t d = i % (y_dims[1] * y_dims[2]) / y_dims[2];
            size_t h = i % (y_dims[1] * y_dims[2]) % y_dims[2];
            float* x = x_data_addr + n * x_stride[0];
            float* grid = grid_data_addr + n * grid_stride[0] + d * grid_stride[1] + h * grid_stride[2];
            float* y = y_data_addr + n * y_stride[0] + d * y_stride[1] + h * y_stride[2];
            compute_h_neon(ctx, x, grid, y);
        }
    };
    if (max_core_num == 0) {
        KERNEL_LOG_ERROR("max_core_num could not be 0.");
    }
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shard_compute),
                        "GridSampler3D Compute failed.")
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

void GridSampler3DCpuKernel::compute_h_neon(const CpuKernelContext& ctx, const float* input, const float* grid,
                                            float* y)
{
    // 输出输入格式均为NDHWC，grid格式为NDHW3 按照H切分多核
    // x的起始位置要算好N的偏移，grid/y的起始位置已考虑ndh的偏移，此时只需要计算w的偏移即可
    for (int64_t i = 0; i < y_dims[kThree]; i++) {
        const float* grid_addr = grid + i * grid_stride[kThree];
        // 坐标依次是(w, h, d)
        float pos_w = *grid_addr;
        float pos_h = *(grid_addr + grid_stride[kFour]);
        float pos_d = *(grid_addr + kTwo * grid_stride[kFour]);

        pos_w = grid_sampler_compute_source_index(pos_w, x_dims[kThree]);
        pos_h = grid_sampler_compute_source_index(pos_h, x_dims[kTwo]);
        pos_d = grid_sampler_compute_source_index(pos_d, x_dims[1]);

        bilinear_compute_neon(input, y + i * y_stride[kThree], pos_d, pos_h, pos_w, (int)x_dims[kFour]);
    }
}

void GridSampler3DCpuKernel::bilinear_compute_neon(const float* x, float* y, float pos_d, float pos_h, float pos_w,
                                                   const int channels)
{
    std::vector<float> zero_vec(channels, 0.0);
    int64_t low_d = static_cast<int64_t>(std::floor(pos_d));
    int64_t low_h = static_cast<int64_t>(std::floor(pos_h));
    int64_t low_w = static_cast<int64_t>(std::floor(pos_w));
    int64_t high_d = low_d + 1;
    int64_t high_h = low_h + 1;
    int64_t high_w = low_w + 1;

    float dist_ld = pos_d - low_d;
    float dist_lh = pos_h - low_h;
    float dist_lw = pos_w - low_w;
    float dist_hd = 1 - dist_ld;
    float dist_hh = 1 - dist_lh;
    float dist_hw = 1 - dist_lw;

    // w-h-d(x-y-z) cartesian coordinate: from bottom to top, anticlockwise
    float w1 = dist_hd * dist_hh * dist_hw;
    float w2 = dist_hd * dist_hh * dist_lw;
    float w3 = dist_hd * dist_lh * dist_lw;
    float w4 = dist_hd * dist_lh * dist_hw;
    float w5 = dist_ld * dist_hh * dist_hw;
    float w6 = dist_ld * dist_hh * dist_lw;
    float w7 = dist_ld * dist_lh * dist_lw;
    float w8 = dist_ld * dist_lh * dist_hw;

    const float* v1 = zero_vec.data();
    const float* v2 = zero_vec.data();
    const float* v3 = zero_vec.data();
    const float* v4 = zero_vec.data();
    const float* v5 = zero_vec.data();
    const float* v6 = zero_vec.data();
    const float* v7 = zero_vec.data();
    const float* v8 = zero_vec.data();

    // 根据NDHWC的数据格式重新计算偏移
    if (x_stride[kThree] != channels) {
        KERNEL_LOG_ERROR("x_stride[kThree] != channels");
    }
    if (low_d >= 0 && low_h >= 0 && low_w >= 0) {
        v1 = x + low_d * x_stride[1] + low_h * x_stride[kTwo] + low_w * x_stride[kThree];
    }
    if (low_d >= 0 && low_h >= 0 && high_w < x_dims[kThree]) {
        v2 = x + low_d * x_stride[1] + low_h * x_stride[kTwo] + high_w * x_stride[kThree];
    }
    if (low_d >= 0 && high_h < x_dims[kTwo] && high_w < x_dims[kThree]) {
        v3 = x + low_d * x_stride[1] + high_h * x_stride[kTwo] + high_w * x_stride[kThree];
    }
    if (low_d >= 0 && high_h < x_dims[kTwo] && low_w >= 0) {
        v4 = x + low_d * x_stride[1] + high_h * x_stride[kTwo] + low_w * x_stride[kThree];
    }
    if (high_d < x_dims[1] && low_h >= 0 && low_w >= 0) {
        v5 = x + high_d * x_stride[1] + low_h * x_stride[kTwo] + low_w * x_stride[kThree];
    }
    if (high_d < x_dims[1] && low_h >= 0 && high_w < x_dims[kThree]) {
        v6 = x + high_d * x_stride[1] + low_h * x_stride[kTwo] + high_w * x_stride[kThree];
    }
    if (high_d < x_dims[1] && high_h < x_dims[kTwo] && high_w < x_dims[kThree]) {
        v7 = x + high_d * x_stride[1] + high_h * x_stride[kTwo] + high_w * x_stride[kThree];
    }
    if (high_d < x_dims[1] && high_h < x_dims[kTwo] && low_w >= 0) {
        v8 = x + high_d * x_stride[1] + high_h * x_stride[kTwo] + low_w * x_stride[kThree];
    }

    // neon计算，channel需要是4的倍数
    for (int i = 0; i < channels; i = i + 4) {
        float32x4_t v1_vec = vld1q_f32(v1 + i);
        float32x4_t v2_vec = vld1q_f32(v2 + i);
        float32x4_t v3_vec = vld1q_f32(v3 + i);
        float32x4_t v4_vec = vld1q_f32(v4 + i);
        float32x4_t v5_vec = vld1q_f32(v5 + i);
        float32x4_t v6_vec = vld1q_f32(v6 + i);
        float32x4_t v7_vec = vld1q_f32(v7 + i);
        float32x4_t v8_vec = vld1q_f32(v8 + i);

        float32x4_t res_v1 = vmulq_n_f32(v1_vec, w1);
        float32x4_t res_v2 = vmulq_n_f32(v2_vec, w2);
        float32x4_t res_v3 = vmulq_n_f32(v3_vec, w3);
        float32x4_t res_v4 = vmulq_n_f32(v4_vec, w4);
        float32x4_t res_v5 = vmulq_n_f32(v5_vec, w5);
        float32x4_t res_v6 = vmulq_n_f32(v6_vec, w6);
        float32x4_t res_v7 = vmulq_n_f32(v7_vec, w7);
        float32x4_t res_v8 = vmulq_n_f32(v8_vec, w8);

        float32x4_t res = vaddq_f32(
            res_v8,
            vaddq_f32(
                res_v7,
                vaddq_f32(res_v6, vaddq_f32(res_v5, vaddq_f32(res_v4, vaddq_f32(res_v3, vaddq_f32(res_v2, res_v1)))))));
        vst1q_f32(y + i, res);
    }
}
#endif

template <typename T>
void GridSampler3DCpuKernel::bilinear_compute(std::vector<T*> addr, std::vector<T> location, const int64_t y_c,
                                              int64_t x_ptr_NC, int64_t y_ptr_NCDHW)
{
    T* x_data_addr = addr[0];
    T* y_data_addr = addr[1];
    T x = location[0];
    T y = location[1];
    T z = location[kTwo];
    int64_t x_tnw = static_cast<int64_t>(std::floor(x));
    int64_t y_tnw = static_cast<int64_t>(std::floor(y));
    int64_t z_tnw = static_cast<int64_t>(std::floor(z));
    int64_t x_tne = x_tnw + 1;
    int64_t y_tne = y_tnw;
    int64_t z_tne = z_tnw;
    int64_t x_tsw = x_tnw;
    int64_t y_tsw = y_tnw + 1;
    int64_t z_tsw = z_tnw;
    int64_t x_tse = x_tnw + 1;
    int64_t y_tse = y_tnw + 1;
    int64_t z_tse = z_tnw;
    int64_t x_bnw = x_tnw;
    int64_t y_bnw = y_tnw;
    int64_t z_bnw = z_tnw + 1;
    int64_t x_bne = x_tnw + 1;
    int64_t y_bne = y_tnw;
    int64_t z_bne = z_tnw + 1;
    int64_t x_bsw = x_tnw;
    int64_t y_bsw = y_tnw + 1;
    int64_t z_bsw = z_tnw + 1;
    int64_t x_bse = x_tnw + 1;
    int64_t y_bse = y_tnw + 1;
    int64_t z_bse = z_tnw + 1;
    T tnw = (x_bse - x) * (y_bse - y) * (z_bse - z);
    T tne = (x - x_bsw) * (y_bsw - y) * (z_bsw - z);
    T tsw = (x_bne - x) * (y - y_bne) * (z_bne - z);
    T tse = (x - x_bnw) * (y - y_bnw) * (z_bnw - z);
    T bnw = (x_tse - x) * (y_tse - y) * (z - z_tse);
    T bne = (x - x_tsw) * (y_tsw - y) * (z - z_tsw);
    T bsw = (x_tne - x) * (y - y_tne) * (z - z_tne);
    T bse = (x - x_tnw) * (y - y_tnw) * (z - z_tnw);
    for (int64_t c = 0; c < y_c; c++, x_ptr_NC += x_stride[1], y_ptr_NCDHW += y_stride[1]) {
        y_data_addr[y_ptr_NCDHW] = static_cast<T>(0);
        if (within_bounds_3d(z_tnw, y_tnw, x_tnw, x_dims)) {
            auto x_index = x_ptr_NC + z_tnw * x_stride[kTwo] + y_tnw * x_stride[kThree] + x_tnw * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * tnw;
        }
        if (within_bounds_3d(z_tne, y_tne, x_tne, x_dims)) {
            auto x_index = x_ptr_NC + z_tne * x_stride[kTwo] + y_tne * x_stride[kThree] + x_tne * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * tne;
        }
        if (within_bounds_3d(z_tsw, y_tsw, x_tsw, x_dims)) {
            auto x_index = x_ptr_NC + z_tsw * x_stride[kTwo] + y_tsw * x_stride[kThree] + x_tsw * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * tsw;
        }
        if (within_bounds_3d(z_tse, y_tse, x_tse, x_dims)) {
            auto x_index = x_ptr_NC + z_tse * x_stride[kTwo] + y_tse * x_stride[kThree] + x_tse * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * tse;
        }
        if (within_bounds_3d(z_bnw, y_bnw, x_bnw, x_dims)) {
            auto x_index = x_ptr_NC + z_bnw * x_stride[kTwo] + y_bnw * x_stride[kThree] + x_bnw * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * bnw;
        }
        if (within_bounds_3d(z_bne, y_bne, x_bne, x_dims)) {
            auto x_index = x_ptr_NC + z_bne * x_stride[kTwo] + y_bne * x_stride[kThree] + x_bne * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * bne;
        }
        if (within_bounds_3d(z_bsw, y_bsw, x_bsw, x_dims)) {
            auto x_index = x_ptr_NC + z_bsw * x_stride[kTwo] + y_bsw * x_stride[kThree] + x_bsw * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * bsw;
        }
        if (within_bounds_3d(z_bse, y_bse, x_bse, x_dims)) {
            auto x_index = x_ptr_NC + z_bse * x_stride[kTwo] + y_bse * x_stride[kThree] + x_bse * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * bse;
        }
    }
}

void GridSampler3DCpuKernel::bilinear_compute_half(std::vector<Eigen::half*> addr, std::vector<float> location,
                                                   const int64_t y_c, int64_t x_ptr_NC, int64_t y_ptr_NCDHW)
{
    Eigen::half* x_data_addr = addr[0];
    Eigen::half* y_data_addr = addr[1];
    float x = location[0];
    float y = location[1];
    float z = location[kTwo];
    int64_t x_tnw = static_cast<int64_t>(std::floor(x));
    int64_t y_tnw = static_cast<int64_t>(std::floor(y));
    int64_t z_tnw = static_cast<int64_t>(std::floor(z));
    int64_t x_tne = x_tnw + 1;
    int64_t y_tne = y_tnw;
    int64_t z_tne = z_tnw;
    int64_t x_tsw = x_tnw;
    int64_t y_tsw = y_tnw + 1;
    int64_t z_tsw = z_tnw;
    int64_t x_tse = x_tnw + 1;
    int64_t y_tse = y_tnw + 1;
    int64_t z_tse = z_tnw;
    int64_t x_bnw = x_tnw;
    int64_t y_bnw = y_tnw;
    int64_t z_bnw = z_tnw + 1;
    int64_t x_bne = x_tnw + 1;
    int64_t y_bne = y_tnw;
    int64_t z_bne = z_tnw + 1;
    int64_t x_bsw = x_tnw;
    int64_t y_bsw = y_tnw + 1;
    int64_t z_bsw = z_tnw + 1;
    int64_t x_bse = x_tnw + 1;
    int64_t y_bse = y_tnw + 1;
    int64_t z_bse = z_tnw + 1;
    Eigen::half tnw = static_cast<Eigen::half>((x_bse - x) * (y_bse - y) * (z_bse - z));
    Eigen::half tne = static_cast<Eigen::half>((x - x_bsw) * (y_bsw - y) * (z_bsw - z));
    Eigen::half tsw = static_cast<Eigen::half>((x_bne - x) * (y - y_bne) * (z_bne - z));
    Eigen::half tse = static_cast<Eigen::half>((x - x_bnw) * (y - y_bnw) * (z_bnw - z));
    Eigen::half bnw = static_cast<Eigen::half>((x_tse - x) * (y_tse - y) * (z - z_tse));
    Eigen::half bne = static_cast<Eigen::half>((x - x_tsw) * (y_tsw - y) * (z - z_tsw));
    Eigen::half bsw = static_cast<Eigen::half>((x_tne - x) * (y - y_tne) * (z - z_tne));
    Eigen::half bse = static_cast<Eigen::half>((x - x_tnw) * (y - y_tnw) * (z - z_tnw));
    for (int64_t c = 0; c < y_c; c++, x_ptr_NC += x_stride[1], y_ptr_NCDHW += y_stride[1]) {
        y_data_addr[y_ptr_NCDHW] = static_cast<Eigen::half>(0);
        if (within_bounds_3d(z_tnw, y_tnw, x_tnw, x_dims)) {
            auto x_index = x_ptr_NC + z_tnw * x_stride[kTwo] + y_tnw * x_stride[kThree] + x_tnw * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * tnw;
        }
        if (within_bounds_3d(z_tne, y_tne, x_tne, x_dims)) {
            auto x_index = x_ptr_NC + z_tne * x_stride[kTwo] + y_tne * x_stride[kThree] + x_tne * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * tne;
        }
        if (within_bounds_3d(z_tsw, y_tsw, x_tsw, x_dims)) {
            auto x_index = x_ptr_NC + z_tsw * x_stride[kTwo] + y_tsw * x_stride[kThree] + x_tsw * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * tsw;
        }
        if (within_bounds_3d(z_tse, y_tse, x_tse, x_dims)) {
            auto x_index = x_ptr_NC + z_tse * x_stride[kTwo] + y_tse * x_stride[kThree] + x_tse * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * tse;
        }
        if (within_bounds_3d(z_bnw, y_bnw, x_bnw, x_dims)) {
            auto x_index = x_ptr_NC + z_bnw * x_stride[kTwo] + y_bnw * x_stride[kThree] + x_bnw * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * bnw;
        }
        if (within_bounds_3d(z_bne, y_bne, x_bne, x_dims)) {
            auto x_index = x_ptr_NC + z_bne * x_stride[kTwo] + y_bne * x_stride[kThree] + x_bne * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * bne;
        }
        if (within_bounds_3d(z_bsw, y_bsw, x_bsw, x_dims)) {
            auto x_index = x_ptr_NC + z_bsw * x_stride[kTwo] + y_bsw * x_stride[kThree] + x_bsw * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * bsw;
        }
        if (within_bounds_3d(z_bse, y_bse, x_bse, x_dims)) {
            auto x_index = x_ptr_NC + z_bse * x_stride[kTwo] + y_bse * x_stride[kThree] + x_bse * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] += x_data_addr[x_index] * bse;
        }
    }
}

template <typename T>
void GridSampler3DCpuKernel::nearest_compute(std::vector<T*> addr, std::vector<T> location, const int64_t y_c,
                                             int64_t x_ptr_NC, int64_t y_ptr_NCDHW)
{
    T* x_data_addr = addr[0];
    T* y_data_addr = addr[1];
    T x = location[0];
    T y = location[1];
    T z = location[kTwo];
    int64_t x_nearest = static_cast<int64_t>(std::nearbyint(x));
    int64_t y_nearest = static_cast<int64_t>(std::nearbyint(y));
    int64_t z_nearest = static_cast<int64_t>(std::nearbyint(z));
    for (int64_t c = 0; c < y_c; c++, x_ptr_NC += x_stride[1], y_ptr_NCDHW += y_stride[1]) {
        if (within_bounds_3d(z_nearest, y_nearest, x_nearest, x_dims)) {
            auto x_index = x_ptr_NC + z_nearest * x_stride[kTwo] + y_nearest * x_stride[kThree] +
                           x_nearest * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] = x_data_addr[x_index];
        } else {
            y_data_addr[y_ptr_NCDHW] = static_cast<T>(0);
        }
    }
}

void GridSampler3DCpuKernel::nearest_compute_half(std::vector<Eigen::half*> addr, std::vector<float> location,
                                                  const int64_t y_c, int64_t x_ptr_NC, int64_t y_ptr_NCDHW)
{
    Eigen::half* x_data_addr = addr[0];
    Eigen::half* y_data_addr = addr[1];
    float x = location[0];
    float y = location[1];
    float z = location[kTwo];
    int64_t x_nearest = static_cast<int64_t>(std::nearbyint(x));
    int64_t y_nearest = static_cast<int64_t>(std::nearbyint(y));
    int64_t z_nearest = static_cast<int64_t>(std::nearbyint(z));
    for (int64_t c = 0; c < y_c; c++, x_ptr_NC += x_stride[1], y_ptr_NCDHW += y_stride[1]) {
        if (within_bounds_3d(z_nearest, y_nearest, x_nearest, x_dims)) {
            auto x_index = x_ptr_NC + z_nearest * x_stride[kTwo] + y_nearest * x_stride[kThree] +
                           x_nearest * x_stride[kFour];
            y_data_addr[y_ptr_NCDHW] = x_data_addr[x_index];
        } else {
            y_data_addr[y_ptr_NCDHW] = static_cast<Eigen::half>(0);
        }
    }
}

template <typename T>
auto GridSampler3DCpuKernel::safe_downgrade_to_int_range(T x) -> T
{
    if (x > INT_MAX - 1 || x < INT_MIN || !::isfinite(static_cast<double>(x))) {
        return static_cast<T>(UINT100);
    }
    return x;
}

template <typename T>
auto GridSampler3DCpuKernel::safe_downgrade_to_int_range_set_zero(T x) -> T
{
    if (x > INT_MAX - 1 || x < INT_MIN || !::isfinite(static_cast<double>(x))) {
        return static_cast<T>(0);
    }
    return x;
}

template <typename T>
T GridSampler3DCpuKernel::grid_sampler_compute_source_index(T coordValue, int64_t size)
{
    if (align_corners) {
        coordValue = ((coordValue + 1.f) / kTwo) * (size - 1);
    } else {
        coordValue = ((coordValue + 1.f) * size - 1) / kTwo;
    }

    if (padding_mode == "border") {
        if (::isnan(coordValue)) {
            coordValue = static_cast<T>(0);
        }
        coordValue = std::min(static_cast<T>(size - 1), std::max(coordValue, static_cast<T>(0)));
    } else if (padding_mode == "reflection") {
        if (align_corners) {
            coordValue = reflect_coordinates(coordValue, 0, kTwo * (size - 1));
        } else {
            coordValue = reflect_coordinates(coordValue, -1, kTwo * size - 1);
        }
        if (::isnan(coordValue)) {
            coordValue = static_cast<T>(0);
        }
        coordValue = std::min(static_cast<T>(size - 1), std::max(coordValue, static_cast<T>(0)));
    }
    coordValue = safe_downgrade_to_int_range<T>(coordValue);
    return coordValue;
}

template <typename T>
T GridSampler3DCpuKernel::reflect_coordinates(T coord, int64_t twice_low, int64_t twice_high)
{
    if (twice_low == twice_high) {
        return static_cast<T>(0);
    }
    T min = static_cast<T>(twice_low) / kTwo;
    T span = static_cast<T>(twice_high - twice_low) / kTwo;
    coord = std::fabs(coord - min);
    T extra = std::fmod(coord, span);
    uint32_t flips = static_cast<uint32_t>(std::floor(coord / span));
    if (flips % kTwo == 0) {
        return extra + min;
    } else {
        return (span - extra) + min;
    }
}

bool GridSampler3DCpuKernel::within_bounds_3d(int64_t d, int64_t h, int64_t w, const std::vector<int64_t>& shape) const
{
    return d >= 0 && d < shape[kTwo] && h >= 0 && h < shape[kThree] && w >= 0 && w < shape[kFour];
}
REGISTER_CPU_KERNEL(kGridSampler3D, GridSampler3DCpuKernel);
} // namespace aicpu
