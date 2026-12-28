/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file upsample_nearest3d_aicpu.cpp
 * \brief UpsampleNearest3d aicpu kernel implementation
 */

#include "upsample_nearest3d_aicpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "securec.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
constexpr uint32_t kUpsampleNearest3dInputNum = 1;
constexpr uint32_t kUpsampleNearest3dOutputNum = 1;
constexpr uint32_t kValue3 = 3;
constexpr int32_t kDims5 = 5;
constexpr uint32_t kIndex0 = 0;
constexpr uint32_t kIndex1 = 1;
constexpr uint32_t kIndex2 = 2;
constexpr uint32_t kIndex3 = 3;
constexpr uint32_t kIndex4 = 4;
constexpr size_t kNumberTwo = 2;
const char* const kUpsampleNearest3d = "UpsampleNearest3d";

// NCDHW: dims 2/3/4 are depth/height/width, dims 0/1 (batch/channel) are merged.
constexpr size_t kDimDepth = 2;
constexpr size_t kDimHeight = 3;
constexpr size_t kDimWidth = 4;

using aicpu::CpuKernelContext;
using aicpu::KERNEL_STATUS_INNER_ERROR;
using aicpu::KERNEL_STATUS_OK;
using aicpu::KERNEL_STATUS_PARAM_INVALID;

template <typename T>
static inline T ComputeScales(const double& scale, const int64_t& input_size, const int64_t& output_size)
{
    if (scale > 0) {
        return static_cast<T>(1.0 / scale);
    } else if (output_size > 0) {
        return (static_cast<T>(input_size) / output_size);
    }
    return 0;
}

static inline int64_t NearestNeighborSourceIndex(const float& scale, const int64_t& dst_index,
                                                 const int64_t& input_size)
{
    const int64_t src_index = std::min(static_cast<int64_t>(floorf(static_cast<float>(dst_index) * scale)),
                                       input_size - 1);
    return src_index;
}

static inline int64_t NearestIndex(const int64_t& output_index, const int64_t& input_size, const int64_t& output_size,
                                   const double& scales)
{
    if (output_size == input_size) {
        return output_index;
    } else if (output_size == static_cast<int64_t>(kNumberTwo * static_cast<size_t>(input_size))) {
        return output_index >> 1;
    } else {
        float scale = ComputeScales<float>(scales, input_size, output_size);
        return NearestNeighborSourceIndex(scale, output_index, input_size);
    }
}

// Multi-dimensional odometer over N*(merged channels) x D x H x W, split across parallel shards.
template <typename T>
static inline T DataIndexInit(T offset)
{
    return offset;
}

template <typename T, typename... Args>
static inline T DataIndexInit(T offset, T* x, const T& x_size, Args&&... args)
{
    offset = DataIndexInit(offset, std::forward<Args>(args)...);
    if (x_size > 0) {
        *x = offset % x_size;
        return offset / x_size;
    }
    return 0;
}

static inline bool DataIndexStep() { return true; }

template <typename T, typename... Args>
static inline bool DataIndexStep(T* x, const T& x_size, Args&&... args)
{
    if (DataIndexStep(std::forward<Args>(args)...)) {
        *x = ((*x + 1) == x_size) ? 0 : (*x + 1);
        return *x == 0;
    }
    return false;
}

uint32_t UpsampleNearest3dParamCheck(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(aicpu::NormalCheck(ctx, kUpsampleNearest3dInputNum, kUpsampleNearest3dOutputNum),
                        "[%s] check params failed.", kUpsampleNearest3d);
    auto x_dims = ctx.Input(kIndex0)->GetTensorShape()->GetDims();
    KERNEL_CHECK_FALSE(x_dims == kDims5, KERNEL_STATUS_PARAM_INVALID,
                       "For UpsampleNearest3d input x should has 5 dims. but got %d dim(s).", x_dims);
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t UpsampleNearest3dCompute(const CpuKernelContext& ctx)
{
    aicpu::Tensor* input_x = ctx.Input(kIndex0);
    aicpu::Tensor* output_y = ctx.Output(kIndex0);
    std::vector<int64_t> x_shape = input_x->GetTensorShape()->GetDimSizes();
    std::vector<int64_t> y_shape = output_y->GetTensorShape()->GetDimSizes();
    auto scales_ptr = ctx.GetAttr("scales");
    std::vector<float> scales = {0, 0, 0};
    if (scales_ptr != nullptr) {
        auto tmp = scales_ptr->GetListFloat();
        if (tmp.size() == kValue3) {
            scales[kIndex0] = tmp[kIndex0];
            scales[kIndex1] = tmp[kIndex1];
            scales[kIndex2] = tmp[kIndex2];
        }
    }

    const int64_t batch_size = x_shape[kIndex0];
    const int64_t channels = x_shape[kIndex1] * batch_size;
    const int64_t input_depth = x_shape[kDimDepth];
    const int64_t input_height = x_shape[kDimHeight];
    const int64_t input_width = x_shape[kDimWidth];
    const int64_t output_depth = y_shape[kDimDepth];
    const int64_t output_height = y_shape[kDimHeight];
    const int64_t output_width = y_shape[kDimWidth];
    const int64_t input_slice_size = input_depth * input_height * input_width;

    KERNEL_CHECK_FALSE(input_depth > 0 && input_height > 0 && input_width > 0 && channels > 0,
                       KERNEL_STATUS_PARAM_INVALID,
                       "For UpsampleNearest3d, input shape can not be negative or zero, but get input shape = (%ld, "
                       "%ld, %ld, %ld, %ld).",
                       x_shape[kIndex0], x_shape[kIndex1], x_shape[kIndex2], x_shape[kIndex3], x_shape[kIndex4]);

    auto x_ptr = reinterpret_cast<T*>(input_x->GetData());
    auto y_ptr = reinterpret_cast<T*>(output_y->GetData());
    size_t y_size = output_y->GetDataSize();
    (void)std::fill_n(y_ptr, output_y->NumElements(), T(0));

    if (input_depth == output_depth && input_height == output_height && input_width == output_width) {
        const int64_t copy_size = channels * input_slice_size * static_cast<int64_t>(sizeof(T));
        auto ret = memcpy_s(y_ptr, y_size, x_ptr, static_cast<size_t>(copy_size));
        KERNEL_CHECK_FALSE((ret == EOK), KERNEL_STATUS_INNER_ERROR,
                           "For UpsampleNearest3d, memcpy failed, dst len is %zu, src size is %zu.", y_size,
                           static_cast<size_t>(copy_size));
        return KERNEL_STATUS_OK;
    }

    auto loop3d = [&](int64_t begin, int64_t end) {
        int64_t n = 0;
        int64_t od = 0;
        int64_t oh = 0;
        int64_t ow = 0;
        (void)DataIndexInit(begin, &n, channels, &od, output_depth, &oh, output_height, &ow, output_width);
        for (int64_t idx = begin; idx < end; ++idx) {
            int64_t id = NearestIndex(od, input_depth, output_depth, static_cast<double>(scales[kIndex0]));
            int64_t ih = NearestIndex(oh, input_height, output_height, static_cast<double>(scales[kIndex1]));
            int64_t iw = NearestIndex(ow, input_width, output_width, static_cast<double>(scales[kIndex2]));
            auto output_ptr = y_ptr + idx;
            auto input_ptr = x_ptr + n * input_slice_size + id * input_height * input_width + ih * input_width + iw;
            output_ptr[0] = input_ptr[0];
            (void)DataIndexStep(&n, channels, &od, output_depth, &oh, output_height, &ow, output_width);
        }
    };
    std::int64_t total{output_y->NumElements()};
    std::uint32_t cores{aicpu::CpuKernelUtils::GetCPUNum(ctx)};
    std::int64_t per_unit_size{total / std::min(std::max(1L, static_cast<long>(cores) - 2L), total)};
    KERNEL_HANDLE_ERROR(aicpu::CpuKernelUtils::ParallelFor(ctx, output_y->NumElements(), per_unit_size, loop3d),
                        "loop3d Compute failed.");
    return KERNEL_STATUS_OK;
}
} // namespace

namespace aicpu {
uint32_t UpsampleNearest3dCpuKernel::Compute(CpuKernelContext& ctx)
{
    if (UpsampleNearest3dParamCheck(ctx) != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    DataType data_type = ctx.Input(kIndex0)->GetDataType();
    uint32_t res = KERNEL_STATUS_OK;
    switch (data_type) {
        case DT_FLOAT16:
            res = UpsampleNearest3dCompute<Eigen::half>(ctx);
            break;
        case DT_FLOAT:
            res = UpsampleNearest3dCompute<float>(ctx);
            break;
        case DT_DOUBLE:
            res = UpsampleNearest3dCompute<double>(ctx);
            break;
        case DT_UINT8:
            res = UpsampleNearest3dCompute<uint8_t>(ctx);
            break;
        default:
            KERNEL_LOG_ERROR("For UpsampleNearest3d, input datatype support [float16, float32, float64, uint8], but "
                             "get invalid input type [%s].",
                             DTypeStr(data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (res != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Failed launching UpsampleNearest3d.");
        return KERNEL_STATUS_INNER_ERROR;
    }
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kUpsampleNearest3d, UpsampleNearest3dCpuKernel);
} // namespace aicpu
