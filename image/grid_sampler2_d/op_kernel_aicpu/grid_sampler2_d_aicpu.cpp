/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "grid_sampler2_d_aicpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kGridSampler2D = "GridSampler2D";
const uint32_t kInputNum = 2;
const uint32_t kOutputNum = 1;
// canndev 源侧经验阈值：输出字节数小于该值走单线程 Call1，否则走 ParallelFor 的 Call2。
const uint64_t kMaxSizeSerial = 64 * 1024;
const uint64_t kMaxSizeSerialHalf = 8 * 1024;
const int64_t kOutOfRangeCoord = -100;
constexpr int64_t kDimN = 0;
constexpr int64_t kDimC = 1;
constexpr int64_t kDimH = 2;
constexpr int64_t kDimW = 3;
constexpr int64_t kGridLastDim = 2;
constexpr double kHalfRange = 2.0;

struct SamplerAttr {
    std::string interpolation_mode;
    std::string padding_mode;
    bool align_corners = false;
};

struct SamplerDims {
    std::vector<int64_t> x_dims;
    std::vector<int64_t> grid_dims;
    std::vector<int64_t> y_dims;
    int64_t x_stride[4] = {0, 0, 0, 0};
    int64_t grid_stride[4] = {0, 0, 0, 0};
    int64_t y_stride[4] = {0, 0, 0, 0};
};

uint32_t GetAttrValue(const aicpu::CpuKernelContext& ctx, SamplerAttr& attr)
{
    auto* interpolation_ptr = ctx.GetAttr("interpolation_mode");
    if (interpolation_ptr == nullptr) {
        attr.interpolation_mode = "bilinear";
    } else {
        attr.interpolation_mode = interpolation_ptr->GetString();
    }
    if (attr.interpolation_mode != "bilinear" && attr.interpolation_mode != "nearest") {
        KERNEL_LOG_ERROR("The value of interpolation_mode must be bilinear or nearest, but get [%s].",
                         attr.interpolation_mode.c_str());
        return aicpu::KERNEL_STATUS_PARAM_INVALID;
    }
    auto* padding_ptr = ctx.GetAttr("padding_mode");
    if (padding_ptr == nullptr) {
        attr.padding_mode = "zeros";
    } else {
        attr.padding_mode = padding_ptr->GetString();
    }
    if (attr.padding_mode != "zeros" && attr.padding_mode != "border" && attr.padding_mode != "reflection") {
        KERNEL_LOG_ERROR("The value of padding_mode must be one of border, reflection and zeros, but get [%s].",
                         attr.padding_mode.c_str());
        return aicpu::KERNEL_STATUS_PARAM_INVALID;
    }
    auto* align_corners_ptr = ctx.GetAttr("align_corners");
    if (align_corners_ptr == nullptr) {
        attr.align_corners = false;
    } else {
        attr.align_corners = align_corners_ptr->GetBool();
    }
    return aicpu::KERNEL_STATUS_OK;
}

// 倒序计算 4-D 各维 stride（与 canndev 源侧一致，形状信息来自 GetDimSizes）。
uint32_t FillDimsAndStrides(const aicpu::CpuKernelContext& ctx, SamplerDims& dims)
{
    auto* x_tensor = ctx.Input(0);
    auto* grid_tensor = ctx.Input(1);
    auto* y_tensor = ctx.Output(0);
    if (x_tensor == nullptr || grid_tensor == nullptr || y_tensor == nullptr) {
        KERNEL_LOG_ERROR("[%s] get input/output tensor failed.", kGridSampler2D);
        return aicpu::KERNEL_STATUS_PARAM_INVALID;
    }
    dims.x_dims = x_tensor->GetTensorShape()->GetDimSizes();
    dims.grid_dims = grid_tensor->GetTensorShape()->GetDimSizes();
    dims.y_dims = y_tensor->GetTensorShape()->GetDimSizes();
    if (dims.x_dims.size() != 4 || dims.grid_dims.size() != 4 || dims.y_dims.size() != 4) {
        KERNEL_LOG_ERROR("[%s] x/grid/y must be 4-D, but got rank %zu, %zu, %zu.", kGridSampler2D, dims.x_dims.size(),
                         dims.grid_dims.size(), dims.y_dims.size());
        return aicpu::KERNEL_STATUS_PARAM_INVALID;
    }
    if (dims.grid_dims[kDimN] != dims.x_dims[kDimN] || dims.grid_dims[kDimW] != kGridLastDim) {
        KERNEL_LOG_ERROR("The shape of grid [%ld, %ld, %ld, %ld] is invalid.", dims.grid_dims[kDimN],
                         dims.grid_dims[kDimC], dims.grid_dims[kDimH], dims.grid_dims[kDimW]);
        return aicpu::KERNEL_STATUS_PARAM_INVALID;
    }
    const std::vector<int64_t>* shape_list[3] = {&dims.x_dims, &dims.grid_dims, &dims.y_dims};
    int64_t* stride_list[3] = {dims.x_stride, dims.grid_stride, dims.y_stride};
    for (size_t t = 0; t < 3; ++t) {
        int64_t stride_tmp = 1;
        for (int32_t i = 3; i > -1; i--) {
            stride_list[t][i] = stride_tmp;
            stride_tmp *= (*shape_list[t])[i];
        }
    }
    return aicpu::KERNEL_STATUS_OK;
}
} // namespace

namespace aicpu {
uint32_t GridSampler2DCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "GridSampler2D check input and output number failed.");
    Tensor* x_data = ctx.Input(0);
    KERNEL_CHECK_NULLPTR(x_data->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get input[0] failed.")
    Tensor* grid_data = ctx.Input(1);
    KERNEL_CHECK_NULLPTR(grid_data->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get input[1] failed.")
    Tensor* y_data = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(y_data->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get input[0] failed.")
    DataType x_type = x_data->GetDataType();
    DataType grid_type = grid_data->GetDataType();
    if (x_type != grid_type) {
        KERNEL_LOG_ERROR("Input[0] and input[1] must have same dtype, but get [%s] and [%s].", DTypeStr(x_type).c_str(),
                         DTypeStr(grid_type).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    uint32_t ret;
    switch (x_type) {
        case (DT_FLOAT16):
            ret = GridSampler2DComputeHalf(ctx);
            break;
        case (DT_FLOAT):
            ret = GridSampler2DCompute<float>(ctx);
            break;
        case (DT_DOUBLE):
            ret = GridSampler2DCompute<double>(ctx);
            break;
        default:
            KERNEL_LOG_ERROR("Input data type[%s] not supported.", DTypeStr(x_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("GridSampler2D kernel compute failed.");
    }
    return ret;
}

template <typename T>
uint32_t GridSampler2DCpuKernel::GridSampler2DCompute(CpuKernelContext& ctx)
{
    SamplerDims dims;
    KERNEL_HANDLE_ERROR(FillDimsAndStrides(ctx, dims), "[%s] check dims and strides failed.", kGridSampler2D)
    auto* x_data_addr = reinterpret_cast<const T*>(ctx.Input(0)->GetData());
    auto* grid_data_addr = reinterpret_cast<const T*>(ctx.Input(1)->GetData());
    auto* y_data_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    uint64_t y_data_size = ctx.Output(0)->GetDataSize();
    SamplerAttr attr;
    KERNEL_HANDLE_ERROR(GetAttrValue(ctx, attr), "[%s] check attrs failed.", kGridSampler2D)
    if (y_data_size < kMaxSizeSerial) {
        Call1<T>(x_data_addr, y_data_addr, grid_data_addr, dims.x_dims, dims.y_dims, dims.y_stride, dims.x_stride,
                 dims.grid_stride, attr.interpolation_mode, attr.padding_mode, attr.align_corners);
    } else {
        KERNEL_HANDLE_ERROR(
            Call2<T>(ctx, x_data_addr, y_data_addr, grid_data_addr, dims.x_dims, dims.y_dims, dims.y_stride,
                     dims.x_stride, dims.grid_stride, attr.interpolation_mode, attr.padding_mode, attr.align_corners),
            "GridSampler2D Compute failed.")
    }
    return KERNEL_STATUS_OK;
}

uint32_t GridSampler2DCpuKernel::GridSampler2DComputeHalf(CpuKernelContext& ctx)
{
    SamplerDims dims;
    KERNEL_HANDLE_ERROR(FillDimsAndStrides(ctx, dims), "[%s] check dims and strides failed.", kGridSampler2D)
    auto* x_data_addr = reinterpret_cast<const Eigen::half*>(ctx.Input(0)->GetData());
    auto* grid_data_addr = reinterpret_cast<const Eigen::half*>(ctx.Input(1)->GetData());
    auto* y_data_addr = reinterpret_cast<Eigen::half*>(ctx.Output(0)->GetData());
    uint64_t y_data_size = ctx.Output(0)->GetDataSize();
    SamplerAttr attr;
    KERNEL_HANDLE_ERROR(GetAttrValue(ctx, attr), "[%s] check attrs failed.", kGridSampler2D)
    if (y_data_size < kMaxSizeSerialHalf) {
        Call1Half(x_data_addr, y_data_addr, grid_data_addr, dims.x_dims, dims.y_dims, dims.y_stride, dims.x_stride,
                  dims.grid_stride, attr.interpolation_mode, attr.padding_mode, attr.align_corners);
    } else {
        KERNEL_HANDLE_ERROR(
            Call2Half(ctx, x_data_addr, y_data_addr, grid_data_addr, dims.x_dims, dims.y_dims, dims.y_stride,
                      dims.x_stride, dims.grid_stride, attr.interpolation_mode, attr.padding_mode, attr.align_corners),
            "GridSampler2D Compute failed.")
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t GridSampler2DCpuKernel::Call2(const CpuKernelContext& ctx, const T* x_data_addr, T* y_data_addr,
                                       const T* grid_data_addr, const std::vector<int64_t>& x_dims,
                                       const std::vector<int64_t>& y_dims, const int64_t* y_stride,
                                       const int64_t* x_stride, const int64_t* grid_stride,
                                       const std::string& interpolation_mode, const std::string& padding_mode,
                                       bool align_corners)
{
    uint32_t data_num = y_dims[kDimN] * y_dims[kDimH] * y_dims[kDimW];
    uint32_t min_core_num = 1;
    uint32_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2);
    if (max_core_num > data_num) {
        max_core_num = data_num;
    }
    if (max_core_num == 0) {
        max_core_num = 1;
    }
    auto shard_compute = [&](size_t start, size_t end) {
        for (size_t i = start; i < end; i++) {
            int64_t y_iter[4] = {0};
            y_iter[kDimC] = static_cast<int64_t>(i);
            int64_t count = 3;
            while (y_iter[kDimC] > 0) {
                if (count == 1) {
                    count--;
                }
                y_iter[count] = y_iter[kDimC] % y_dims[count];
                y_iter[kDimC] /= y_dims[count--];
            }
            const int64_t y_c = y_dims[kDimC];
            int64_t grid_offset = y_iter[kDimN] * grid_stride[kDimN] + y_iter[kDimH] * grid_stride[kDimC] +
                                  y_iter[kDimW] * grid_stride[kDimH];
            T x = grid_data_addr[grid_offset];
            T y = grid_data_addr[grid_offset + grid_stride[kDimW]];
            x = GridSamplerComputeSourceIndex<T>(x, x_dims[kDimW], padding_mode, align_corners);
            y = GridSamplerComputeSourceIndex<T>(y, x_dims[kDimH], padding_mode, align_corners);
            auto x_ptr_NC = y_iter[kDimN] * x_stride[kDimN];
            auto y_ptr_NCHW = y_iter[kDimN] * y_stride[kDimN] + y_iter[kDimH] * y_stride[kDimH] +
                              y_iter[kDimW] * y_stride[kDimW];
            if (interpolation_mode == "bilinear") {
                Bilinear<T>(x, y, x_data_addr, y_data_addr, y_c, x_dims, y_stride, x_stride, x_ptr_NC, y_ptr_NCHW);
            } else if (interpolation_mode == "nearest") {
                Nearest<T>(x, y, x_data_addr, y_data_addr, y_c, x_dims, y_stride, x_stride, x_ptr_NC, y_ptr_NCHW);
            }
        }
    };
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shard_compute),
                        "GridSampler2D Compute failed.");
    return KERNEL_STATUS_OK;
}

template <typename T>
void GridSampler2DCpuKernel::Call1(const T* x_data_addr, T* y_data_addr, const T* grid_data_addr,
                                   const std::vector<int64_t>& x_dims, const std::vector<int64_t>& y_dims,
                                   const int64_t* y_stride, const int64_t* x_stride, const int64_t* grid_stride,
                                   const std::string& interpolation_mode, const std::string& padding_mode,
                                   bool align_corners)
{
    int64_t y_iter[4] = {0};
    const int64_t y_c = y_dims[kDimC];
    auto NextIndex = [&]() {
        int64_t carry = 1;
        for (int32_t id = 3; id > -1; id--) {
            if (id == 1) {
                continue;
            }
            int64_t iter_val = y_iter[id] + carry;
            if (iter_val == y_dims[id]) {
                y_iter[id] = 0;
            } else {
                y_iter[id] = iter_val;
                carry = 0;
                break;
            }
        }
        return carry == 0;
    };

    do {
        int64_t grid_offset = y_iter[kDimN] * grid_stride[kDimN] + y_iter[kDimH] * grid_stride[kDimC] +
                              y_iter[kDimW] * grid_stride[kDimH];
        T x = grid_data_addr[grid_offset];
        T y = grid_data_addr[grid_offset + grid_stride[kDimW]];
        x = GridSamplerComputeSourceIndex<T>(x, x_dims[kDimW], padding_mode, align_corners);
        y = GridSamplerComputeSourceIndex<T>(y, x_dims[kDimH], padding_mode, align_corners);
        auto x_ptr_NC = y_iter[kDimN] * x_stride[kDimN];
        auto y_ptr_NCHW = y_iter[kDimN] * y_stride[kDimN] + y_iter[kDimH] * y_stride[kDimH] +
                          y_iter[kDimW] * y_stride[kDimW];
        if (interpolation_mode == "bilinear") {
            Bilinear<T>(x, y, x_data_addr, y_data_addr, y_c, x_dims, y_stride, x_stride, x_ptr_NC, y_ptr_NCHW);
        } else if (interpolation_mode == "nearest") {
            Nearest<T>(x, y, x_data_addr, y_data_addr, y_c, x_dims, y_stride, x_stride, x_ptr_NC, y_ptr_NCHW);
        }
    } while (NextIndex());
}

uint32_t GridSampler2DCpuKernel::Call2Half(const CpuKernelContext& ctx, const Eigen::half* x_data_addr,
                                           Eigen::half* y_data_addr, const Eigen::half* grid_data_addr,
                                           const std::vector<int64_t>& x_dims, const std::vector<int64_t>& y_dims,
                                           const int64_t* y_stride, const int64_t* x_stride, const int64_t* grid_stride,
                                           const std::string& interpolation_mode, const std::string& padding_mode,
                                           bool align_corners)
{
    uint32_t data_num = y_dims[kDimN] * y_dims[kDimH] * y_dims[kDimW];
    uint32_t min_core_num = 1;
    size_t max_core_num = std::max<size_t>(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2);
    if (max_core_num > data_num) {
        max_core_num = data_num;
    }
    if (max_core_num == 0) {
        max_core_num = 1;
    }
    auto shard_compute = [&](size_t start, size_t end) {
        for (size_t i = start; i < end; i++) {
            int64_t y_iter[4] = {0};
            y_iter[kDimC] = static_cast<int64_t>(i);
            int64_t count = 3;
            while (y_iter[kDimC] > 0) {
                if (count == 1) {
                    count--;
                }
                y_iter[count] = y_iter[kDimC] % y_dims[count];
                y_iter[kDimC] /= y_dims[count--];
            }
            const int64_t y_c = y_dims[kDimC];
            int64_t grid_offset = y_iter[kDimN] * grid_stride[kDimN] + y_iter[kDimH] * grid_stride[kDimC] +
                                  y_iter[kDimW] * grid_stride[kDimH];
            float x = static_cast<float>(grid_data_addr[grid_offset]);
            float y = static_cast<float>(grid_data_addr[grid_offset + grid_stride[kDimW]]);
            x = GridSamplerComputeSourceIndex<float>(x, x_dims[kDimW], padding_mode, align_corners);
            y = GridSamplerComputeSourceIndex<float>(y, x_dims[kDimH], padding_mode, align_corners);
            auto x_ptr_NC = y_iter[kDimN] * x_stride[kDimN];
            auto y_ptr_NCHW = y_iter[kDimN] * y_stride[kDimN] + y_iter[kDimH] * y_stride[kDimH] +
                              y_iter[kDimW] * y_stride[kDimW];
            if (interpolation_mode == "bilinear") {
                BilinearHalf(x, y, x_data_addr, y_data_addr, y_c, x_dims, y_stride, x_stride, x_ptr_NC, y_ptr_NCHW);
            } else if (interpolation_mode == "nearest") {
                NearestHalf(x, y, x_data_addr, y_data_addr, y_c, x_dims, y_stride, x_stride, x_ptr_NC, y_ptr_NCHW);
            }
        }
    };
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shard_compute),
                        "GridSampler2D Compute failed.");
    return KERNEL_STATUS_OK;
}

void GridSampler2DCpuKernel::Call1Half(const Eigen::half* x_data_addr, Eigen::half* y_data_addr,
                                       const Eigen::half* grid_data_addr, const std::vector<int64_t>& x_dims,
                                       const std::vector<int64_t>& y_dims, const int64_t* y_stride,
                                       const int64_t* x_stride, const int64_t* grid_stride,
                                       const std::string& interpolation_mode, const std::string& padding_mode,
                                       bool align_corners)
{
    int64_t y_iter[4] = {0};
    const int64_t y_c = y_dims[kDimC];
    auto NextIndex = [&]() {
        int64_t carry = 1;
        for (int32_t id = 3; id > -1; id--) {
            if (id == 1) {
                continue;
            }
            int64_t iter_val = y_iter[id] + carry;
            if (iter_val == y_dims[id]) {
                y_iter[id] = 0;
            } else {
                y_iter[id] = iter_val;
                carry = 0;
                break;
            }
        }
        return carry == 0;
    };

    do {
        int64_t grid_offset = y_iter[kDimN] * grid_stride[kDimN] + y_iter[kDimH] * grid_stride[kDimC] +
                              y_iter[kDimW] * grid_stride[kDimH];
        float x = static_cast<float>(grid_data_addr[grid_offset]);
        float y = static_cast<float>(grid_data_addr[grid_offset + grid_stride[kDimW]]);
        x = GridSamplerComputeSourceIndex<float>(x, x_dims[kDimW], padding_mode, align_corners);
        y = GridSamplerComputeSourceIndex<float>(y, x_dims[kDimH], padding_mode, align_corners);
        auto x_ptr_NC = y_iter[kDimN] * x_stride[kDimN];
        auto y_ptr_NCHW = y_iter[kDimN] * y_stride[kDimN] + y_iter[kDimH] * y_stride[kDimH] +
                          y_iter[kDimW] * y_stride[kDimW];
        if (interpolation_mode == "bilinear") {
            BilinearHalf(x, y, x_data_addr, y_data_addr, y_c, x_dims, y_stride, x_stride, x_ptr_NC, y_ptr_NCHW);
        } else if (interpolation_mode == "nearest") {
            NearestHalf(x, y, x_data_addr, y_data_addr, y_c, x_dims, y_stride, x_stride, x_ptr_NC, y_ptr_NCHW);
        }
    } while (NextIndex());
}

void GridSampler2DCpuKernel::NearestHalf(float x, float y, const Eigen::half* x_data_addr, Eigen::half* y_data_addr,
                                         int64_t y_c, const std::vector<int64_t>& x_dims, const int64_t* y_stride,
                                         const int64_t* x_stride, int64_t x_ptr_NC, int64_t y_ptr_NCHW)
{
    int64_t x_nearest = static_cast<int64_t>(std::nearbyint(x));
    int64_t y_nearest = static_cast<int64_t>(std::nearbyint(y));
    for (int64_t c = 0; c < y_c; ++c, x_ptr_NC += x_stride[kDimC], y_ptr_NCHW += y_stride[kDimC]) {
        if (WithinBounds2d(y_nearest, x_nearest, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_nearest * x_stride[kDimH] + x_nearest * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] = x_data_addr[x_index];
        } else {
            y_data_addr[y_ptr_NCHW] = static_cast<Eigen::half>(0);
        }
    }
}

void GridSampler2DCpuKernel::BilinearHalf(float x, float y, const Eigen::half* x_data_addr, Eigen::half* y_data_addr,
                                          int64_t y_c, const std::vector<int64_t>& x_dims, const int64_t* y_stride,
                                          const int64_t* x_stride, int64_t x_ptr_NC, int64_t y_ptr_NCHW)
{
    int64_t x_tnw = static_cast<int64_t>(std::floor(x));
    int64_t y_tnw = static_cast<int64_t>(std::floor(y));

    int64_t x_tne = x_tnw + 1;
    int64_t y_tne = y_tnw;

    int64_t x_tsw = x_tnw;
    int64_t y_tsw = y_tnw + 1;

    int64_t x_tse = x_tnw + 1;
    int64_t y_tse = y_tnw + 1;

    Eigen::half tnw = static_cast<Eigen::half>((x_tse - x) * (y_tse - y));
    Eigen::half tne = static_cast<Eigen::half>((x - x_tsw) * (y_tsw - y));
    Eigen::half tsw = static_cast<Eigen::half>((x_tne - x) * (y - y_tne));
    Eigen::half tse = static_cast<Eigen::half>((x - x_tnw) * (y - y_tnw));

    for (int64_t c = 0; c < y_c; ++c, x_ptr_NC += x_stride[kDimC], y_ptr_NCHW += y_stride[kDimC]) {
        y_data_addr[y_ptr_NCHW] = static_cast<Eigen::half>(0);
        if (WithinBounds2d(y_tnw, x_tnw, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_tnw * x_stride[kDimH] + x_tnw * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] += x_data_addr[x_index] * tnw;
        }
        if (WithinBounds2d(y_tne, x_tne, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_tne * x_stride[kDimH] + x_tne * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] += x_data_addr[x_index] * tne;
        }
        if (WithinBounds2d(y_tsw, x_tsw, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_tsw * x_stride[kDimH] + x_tsw * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] += x_data_addr[x_index] * tsw;
        }
        if (WithinBounds2d(y_tse, x_tse, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_tse * x_stride[kDimH] + x_tse * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] += x_data_addr[x_index] * tse;
        }
    }
}

template <typename T>
void GridSampler2DCpuKernel::Nearest(T x, T y, const T* x_data_addr, T* y_data_addr, int64_t y_c,
                                     const std::vector<int64_t>& x_dims, const int64_t* y_stride,
                                     const int64_t* x_stride, int64_t x_ptr_NC, int64_t y_ptr_NCHW)
{
    int64_t x_nearest = static_cast<int64_t>(std::nearbyint(x));
    int64_t y_nearest = static_cast<int64_t>(std::nearbyint(y));
    for (int64_t c = 0; c < y_c; c++, x_ptr_NC += x_stride[kDimC], y_ptr_NCHW += y_stride[kDimC]) {
        if (WithinBounds2d(y_nearest, x_nearest, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_nearest * x_stride[kDimH] + x_nearest * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] = x_data_addr[x_index];
        } else {
            y_data_addr[y_ptr_NCHW] = static_cast<T>(0);
        }
    }
}

template <typename T>
void GridSampler2DCpuKernel::Bilinear(T x, T y, const T* x_data_addr, T* y_data_addr, int64_t y_c,
                                      const std::vector<int64_t>& x_dims, const int64_t* y_stride,
                                      const int64_t* x_stride, int64_t x_ptr_NC, int64_t y_ptr_NCHW)
{
    int64_t x_tnw = static_cast<int64_t>(std::floor(x));
    int64_t y_tnw = static_cast<int64_t>(std::floor(y));

    int64_t x_tne = x_tnw + 1;
    int64_t y_tne = y_tnw;

    int64_t x_tsw = x_tnw;
    int64_t y_tsw = y_tnw + 1;

    int64_t x_tse = x_tnw + 1;
    int64_t y_tse = y_tnw + 1;

    T tnw = (x_tse - x) * (y_tse - y);
    T tne = (x - x_tsw) * (y_tsw - y);
    T tsw = (x_tne - x) * (y - y_tne);
    T tse = (x - x_tnw) * (y - y_tnw);

    for (int64_t c = 0; c < y_c; ++c, x_ptr_NC += x_stride[kDimC], y_ptr_NCHW += y_stride[kDimC]) {
        y_data_addr[y_ptr_NCHW] = static_cast<T>(0);
        if (WithinBounds2d(y_tnw, x_tnw, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_tnw * x_stride[kDimH] + x_tnw * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] += x_data_addr[x_index] * tnw;
        }
        if (WithinBounds2d(y_tne, x_tne, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_tne * x_stride[kDimH] + x_tne * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] += x_data_addr[x_index] * tne;
        }
        if (WithinBounds2d(y_tsw, x_tsw, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_tsw * x_stride[kDimH] + x_tsw * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] += x_data_addr[x_index] * tsw;
        }
        if (WithinBounds2d(y_tse, x_tse, x_dims[kDimH], x_dims[kDimW])) {
            auto x_index = x_ptr_NC + y_tse * x_stride[kDimH] + x_tse * x_stride[kDimW];
            y_data_addr[y_ptr_NCHW] += x_data_addr[x_index] * tse;
        }
    }
}

template <typename T>
T GridSampler2DCpuKernel::GridSamplerComputeSourceIndex(T coordValue, int64_t size, const std::string& padding_mode,
                                                        bool align_corners)
{
    if (align_corners) {
        coordValue = static_cast<T>((coordValue + static_cast<T>(1.0)) / static_cast<T>(kHalfRange) *
                                    static_cast<T>(size - 1));
    } else {
        coordValue = static_cast<T>((coordValue + static_cast<T>(1.0)) * static_cast<T>(size) - static_cast<T>(1)) /
                     static_cast<T>(kHalfRange);
    }

    if (padding_mode == "border") {
        if (::isnan(coordValue)) {
            coordValue = static_cast<T>(0);
        }
        coordValue = std::min(static_cast<T>(size - 1), std::max(coordValue, static_cast<T>(0)));
    } else if (padding_mode == "reflection") {
        if (align_corners) {
            coordValue = ReflectCoordinates<T>(coordValue, 0, 2 * (size - 1));
        } else {
            coordValue = ReflectCoordinates<T>(coordValue, -1, 2 * size - 1);
        }
        if (::isnan(coordValue)) {
            coordValue = static_cast<T>(0);
        }
        coordValue = std::min(static_cast<T>(size - 1), std::max(coordValue, static_cast<T>(0)));
    }
    coordValue = SafeDowngradeToIntRange<T>(coordValue);
    return coordValue;
}

template <typename T>
T GridSampler2DCpuKernel::SafeDowngradeToIntRangeSetZero(T x)
{
    if (x > INT_MAX - 1 || x < INT_MIN || !::isfinite(static_cast<double>(x))) {
        return static_cast<T>(0);
    }
    return x;
}

template <typename T>
T GridSampler2DCpuKernel::SafeDowngradeToIntRange(T x)
{
    if (x > INT_MAX - 1 || x < INT_MIN || !::isfinite(static_cast<double>(x))) {
        return static_cast<T>(kOutOfRangeCoord);
    }
    return x;
}

template <typename T>
T GridSampler2DCpuKernel::ReflectCoordinates(T coord, int64_t twice_low, int64_t twice_high)
{
    if (twice_low == twice_high) {
        return static_cast<T>(0);
    }
    T min = static_cast<T>(twice_low) / 2;
    T span = static_cast<T>(twice_high - twice_low) / 2;
    coord = std::fabs(coord - min);
    T extra = std::fmod(coord, span);
    int64_t flips = static_cast<int64_t>(std::floor(coord / span));
    if (flips % 2 == 0) {
        return extra + min;
    } else {
        return (span - extra) + min;
    }
}

bool GridSampler2DCpuKernel::WithinBounds2d(int64_t h, int64_t w, int64_t h_max, int64_t w_max)
{
    return h >= 0 && h < h_max && w >= 0 && w < w_max;
}

REGISTER_CPU_KERNEL(kGridSampler2D, GridSampler2DCpuKernel);
} // namespace aicpu
