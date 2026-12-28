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
 * \file upsample_nearest3d_grad_aicpu.cpp
 * \brief UpsampleNearest3dGrad aicpu kernel implementation
 */

#include "upsample_nearest3d_grad_aicpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
constexpr uint32_t kUpsampleNearest3dGradInputNum = 1;
constexpr uint32_t kUpsampleNearest3dGradOutputNum = 1;
constexpr size_t kSize2 = 2;
constexpr size_t kSize3 = 3;
constexpr size_t kSize5 = 5;
constexpr uint32_t kIndex0 = 0;
constexpr uint32_t kIndex1 = 1;
constexpr uint32_t kIndex2 = 2;
constexpr uint32_t kIndex3 = 3;
// when input data size is more than kParallelDataNum, use Parallel func
constexpr int64_t kParallelDataNum = 7 * 1024;
constexpr int64_t kParallelDataNumMid = 35 * 1024;
constexpr int64_t kReserveCpu = 4;
const char* const kUpsampleNearest3dGrad = "UpsampleNearest3dGrad";

// NCDHW: dims 2/3/4 are depth/height/width, dims 0/1 (batch/channel) are merged.
constexpr size_t kDimDepth = 2;
constexpr size_t kDimHeight = 3;
constexpr size_t kDimWidth = 4;
// batch(N)/channel(C) dims of input_size, must match grads_input(y) shape.
constexpr size_t kDimBatch = 0;
constexpr size_t kDimChannel = 1;

using aicpu::CpuKernelContext;
using aicpu::KERNEL_STATUS_INNER_ERROR;
using aicpu::KERNEL_STATUS_OK;
using aicpu::KERNEL_STATUS_PARAM_INVALID;

// Shape/scale/attr state, extracted from the canndev kernel's member-variable flow.
struct UpsampleNearest3dGradParams {
    int64_t input_depth;
    int64_t input_height;
    int64_t input_width;
    int64_t output_depth;
    int64_t output_height;
    int64_t output_width;
    int64_t output_slice_size;
    int64_t input_slice_size;
    std::vector<float> scales;
    std::vector<int64_t> output_size;
    std::vector<int64_t> input_size;
    std::vector<int64_t> grads_input_shape;
    std::vector<int64_t> grads_output_shape;
};

template <typename T>
static uint32_t CheckPositiveVectorWithSpecifiedSize(const std::vector<T>& args_value, const std::string& args_name,
                                                     size_t args_size, const std::string& op_name)
{
    KERNEL_CHECK_FALSE((args_value.size() == args_size), KERNEL_STATUS_PARAM_INVALID,
                       "For [%s], [%s] should have %lu positive number but only get %lu number.", op_name.c_str(),
                       args_name.c_str(), args_size, args_value.size());
    bool all_positive = true;
    for (auto const& num : args_value) {
        all_positive = (all_positive & (num > T(0)));
    }
    std::string args_str = aicpu::VectorToString(args_value);
    KERNEL_CHECK_FALSE(all_positive, KERNEL_STATUS_PARAM_INVALID,
                       "For [%s], [%s] should have %lu positive number. but get %s = (%s).", op_name.c_str(),
                       args_name.c_str(), args_size, args_name.c_str(), args_str.c_str());
    return KERNEL_STATUS_OK;
}

template <typename T>
static uint32_t IsSameVector(const std::vector<T>& args_value, const std::string& args_name,
                             const std::vector<T>& target_value, const std::string& target_name,
                             const std::string& op_name)
{
    KERNEL_CHECK_FALSE((args_value.size() == target_value.size()), KERNEL_STATUS_PARAM_INVALID,
                       "For [%s], [%s] should have the same size with [%s] but get size(%s) = %lu, size(%s) = %lu.",
                       op_name.c_str(), args_name.c_str(), target_name.c_str(), args_name.c_str(), args_value.size(),
                       target_name.c_str(), target_value.size());
    bool all_same = true;
    for (size_t idx = 0; idx < args_value.size(); ++idx) {
        all_same &= (args_value[idx] == target_value[idx]);
    }
    std::string args_str = aicpu::VectorToString(args_value);
    std::string target_str = aicpu::VectorToString(target_value);
    KERNEL_CHECK_FALSE(all_same, KERNEL_STATUS_PARAM_INVALID,
                       "For [%s], [%s] should be same with [%s], but get %s = %s, %s = %s.", op_name.c_str(),
                       args_name.c_str(), target_name.c_str(), args_name.c_str(), args_str.c_str(), target_name.c_str(),
                       target_str.c_str());
    return KERNEL_STATUS_OK;
}

template <typename scalar_t>
static inline scalar_t ComputeScalesValue(const double& scale, const int64_t& input_size, const int64_t& output_size)
{
    if (scale > 0) {
        return static_cast<scalar_t>(1.0 / scale);
    }
    if (output_size > 0) {
        return (static_cast<scalar_t>(input_size) / output_size);
    }
    return static_cast<scalar_t>(0);
}

static inline int64_t NearestNeighborComputeSourceIndex(const float& scale, const int64_t& dst_index,
                                                        const int64_t& input_size)
{
    const int64_t src_index = std::min(static_cast<int64_t>(floorf(static_cast<float>(dst_index) * scale)),
                                       input_size - 1);
    return src_index;
}

static inline int64_t NearestIdx(const int64_t& output_index, const int64_t& input_size, const int64_t& output_size,
                                 const double& scales)
{
    if (output_size == input_size) {
        return output_index;
    }
    if (output_size == kSize2 * static_cast<int64_t>(input_size)) {
        return output_index >> 1;
    }
    float scale = ComputeScalesValue<float>(scales, input_size, output_size);
    return NearestNeighborComputeSourceIndex(scale, output_index, input_size);
}

static uint32_t UpsampleNearest3dGradParamCheck(CpuKernelContext& ctx, UpsampleNearest3dGradParams& p)
{
    KERNEL_HANDLE_ERROR(aicpu::NormalCheck(ctx, kUpsampleNearest3dGradInputNum, kUpsampleNearest3dGradOutputNum),
                        "[%s] check params failed.", kUpsampleNearest3dGrad);
    p.grads_output_shape = ctx.Input(kIndex0)->GetTensorShape()->GetDimSizes();
    KERNEL_HANDLE_ERROR(CheckPositiveVectorWithSpecifiedSize(p.grads_output_shape, "grads_output_shape", kSize5,
                                                             kUpsampleNearest3dGrad),
                        "[%s] check grads_output_shape failed.", kUpsampleNearest3dGrad);
    p.grads_input_shape = ctx.Output(kIndex0)->GetTensorShape()->GetDimSizes();
    KERNEL_HANDLE_ERROR(
        CheckPositiveVectorWithSpecifiedSize(p.grads_input_shape, "grads_input_shape", kSize5, kUpsampleNearest3dGrad),
        "[%s] check grads_input_shape failed.", kUpsampleNearest3dGrad);
    auto input_size_ptr = ctx.GetAttr("input_size");
    KERNEL_CHECK_NULLPTR(input_size_ptr, KERNEL_STATUS_PARAM_INVALID, "Get input_size failed.")
    p.input_size = input_size_ptr->GetListInt();
    KERNEL_HANDLE_ERROR(
        CheckPositiveVectorWithSpecifiedSize(p.input_size, "input_size", kSize5, kUpsampleNearest3dGrad),
        "[%s] check attr::input_size failed.", kUpsampleNearest3dGrad);
    KERNEL_HANDLE_ERROR(
        IsSameVector(p.input_size, "input_size", p.grads_input_shape, "grads_input_shape", kUpsampleNearest3dGrad),
        "[%s] check input_size whether same with grads_input_shape failed.", kUpsampleNearest3dGrad);
    auto output_size_ptr = ctx.GetAttr("output_size");
    if (output_size_ptr != nullptr) {
        p.output_size = output_size_ptr->GetListInt();
    }
    auto scales_ptr = ctx.GetAttr("scales");
    if (scales_ptr != nullptr) {
        p.scales = scales_ptr->GetListFloat();
    }
    KERNEL_CHECK_FALSE((p.output_size.empty() != p.scales.empty()), KERNEL_STATUS_PARAM_INVALID,
                       "For [%s], only one of 'scales' and 'output_size' can be specified, but get output_size = (%s), "
                       "scales = (%s).",
                       kUpsampleNearest3dGrad, aicpu::VectorToString(p.output_size).c_str(),
                       aicpu::VectorToString(p.scales).c_str());
    if (p.output_size.empty()) {
        KERNEL_HANDLE_ERROR(CheckPositiveVectorWithSpecifiedSize(p.scales, "scales", kSize3, kUpsampleNearest3dGrad),
                            "[%s] check attr::scales failed.", kUpsampleNearest3dGrad);

        for (size_t idx = 0; idx < kSize3; ++idx) {
            int64_t idx_dim = int64_t(floor(p.input_size[idx + kDimDepth] * p.scales[idx]));
            KERNEL_CHECK_FALSE((idx_dim == p.grads_output_shape[idx + kDimDepth]), KERNEL_STATUS_PARAM_INVALID,
                               "For [%s], input_size[%lu]*scales[%lu]!= grads_output_shape[%lu].",
                               kUpsampleNearest3dGrad, idx + kDimDepth, idx, idx + kDimDepth);
        }
    }
    if (p.scales.empty()) {
        p.scales = {0, 0, 0};
        KERNEL_HANDLE_ERROR(
            CheckPositiveVectorWithSpecifiedSize(p.output_size, "output_size", kSize3, kUpsampleNearest3dGrad),
            "[%s] check attr::output_size failed.", kUpsampleNearest3dGrad);

        for (size_t idx = 0; idx < kSize3; ++idx) {
            KERNEL_CHECK_FALSE((p.output_size[idx] == p.grads_output_shape[idx + kDimDepth]),
                               KERNEL_STATUS_PARAM_INVALID,
                               "For [%s], attr::output_size[%lu](get %ld) != input::grads_output_shape[%lu](get %ld).",
                               kUpsampleNearest3dGrad, idx, p.output_size[idx], idx + kDimDepth,
                               p.grads_output_shape[idx + kDimDepth]);
        }
    }
    // batch(N)/channel(C) of input_size, grad_output and y must be pairwise consistent,
    // otherwise InnerCompute would index grad_output by y's N/C and read out of bounds.
    KERNEL_CHECK_FALSE((p.input_size[kDimBatch] == p.grads_output_shape[kDimBatch] &&
                        p.input_size[kDimChannel] == p.grads_output_shape[kDimChannel]),
                       KERNEL_STATUS_PARAM_INVALID,
                       "For [%s], the batch and channel of input_size(%ld, %ld) should be same with "
                       "grad_output(%ld, %ld).",
                       kUpsampleNearest3dGrad, p.input_size[kDimBatch], p.input_size[kDimChannel],
                       p.grads_output_shape[kDimBatch], p.grads_output_shape[kDimChannel]);
    return KERNEL_STATUS_OK;
}

template <typename T, typename S>
static void InnerCompute(const int64_t& c, const T* grad_output_data, S* grad_input_ptr,
                         const UpsampleNearest3dGradParams& p)
{
    for (int64_t od = 0; od < p.output_depth; ++od) {
        int64_t id = NearestIdx(od, p.input_depth, p.output_depth, static_cast<double>(p.scales[kIndex0]));
        for (int64_t oh = 0; oh < p.output_height; ++oh) {
            int64_t ih = NearestIdx(oh, p.input_height, p.output_height, static_cast<double>(p.scales[kIndex1]));
            for (int64_t ow = 0; ow < p.output_width; ++ow) {
                int64_t iw = NearestIdx(ow, p.input_width, p.output_width, static_cast<double>(p.scales[kIndex2]));
                int64_t output_offset = c * p.output_slice_size + od * p.output_height * p.output_width +
                                        oh * p.output_width + ow;
                int64_t input_offset = c * p.input_slice_size + id * p.input_height * p.input_width +
                                       ih * p.input_width + iw;
                grad_input_ptr[input_offset] += static_cast<S>(grad_output_data[output_offset]);
            }
        }
    }
}

template <typename T, typename S>
static uint32_t UpsampleNearest3dGradCompute(const CpuKernelContext& ctx, UpsampleNearest3dGradParams& p)
{
    // the input of backward process is output in forward process
    aicpu::Tensor* grads_out = ctx.Input(kIndex0);
    aicpu::Tensor* grads_in = ctx.Output(kIndex0);

    int64_t channels = p.grads_input_shape[kDimBatch] * p.grads_input_shape[kDimChannel];
    p.input_depth = p.grads_input_shape[kDimDepth];
    p.input_height = p.grads_input_shape[kDimHeight];
    p.input_width = p.grads_input_shape[kDimWidth];

    p.output_depth = p.grads_output_shape[kDimDepth];
    p.output_height = p.grads_output_shape[kDimHeight];
    p.output_width = p.grads_output_shape[kDimWidth];

    p.output_slice_size = p.output_depth * p.output_height * p.output_width;
    p.input_slice_size = p.input_depth * p.input_height * p.input_width;
    int64_t total = grads_in->NumElements();

    auto grad_output_data = reinterpret_cast<T*>(grads_out->GetData());
    KERNEL_CHECK_NULLPTR(grad_output_data, KERNEL_STATUS_PARAM_INVALID, "For [%s], grad_output data is null.",
                         kUpsampleNearest3dGrad);
    S* grad_input_ptr = nullptr;
    bool is_fp16 = std::is_same<T, Eigen::half>::value;
    // define for fp16
    std::vector<S> grad_input_copy(1);
    if (is_fp16) {
        grad_input_copy.resize(total, static_cast<S>(0));
        grad_input_ptr = grad_input_copy.data();
    } else {
        grad_input_ptr = reinterpret_cast<S*>(grads_in->GetData());
        KERNEL_CHECK_NULLPTR(grad_input_ptr, KERNEL_STATUS_PARAM_INVALID, "For [%s], grad_input data is null.",
                             kUpsampleNearest3dGrad);
        (void)std::fill_n(grad_input_ptr, total, S(0));
    }
    auto loop3d = [&](int64_t begin, int64_t end) {
        for (int64_t c = begin; c < end; ++c) {
            InnerCompute<T, S>(c, grad_output_data, grad_input_ptr, p);
        }
    };
    int64_t per_unit_size{total};
    if (total > kParallelDataNum) {
        uint32_t min_core_num = 1;
        int64_t max_core_num = std::max(static_cast<int64_t>(min_core_num),
                                        static_cast<int64_t>(aicpu::CpuKernelUtils::GetCPUNum(ctx)));
        if (total <= kParallelDataNumMid) {
            max_core_num = std::min(max_core_num, kReserveCpu);
        }
        per_unit_size = (total / max_core_num) / p.output_slice_size;
        per_unit_size = std::max(per_unit_size, 1L);
        per_unit_size = std::min(channels, per_unit_size);
    }
    KERNEL_HANDLE_ERROR(aicpu::CpuKernelUtils::ParallelFor(ctx, channels, per_unit_size, loop3d),
                        "loop3d Compute failed.");
    // memcopy and cast for fp16
    if (is_fp16) {
        T* real_input_ptr = reinterpret_cast<T*>(grads_in->GetData());
        KERNEL_CHECK_NULLPTR(real_input_ptr, KERNEL_STATUS_PARAM_INVALID, "For [%s], grad_input data is null.",
                             kUpsampleNearest3dGrad);
        for (int64_t idx = 0; idx < total; ++idx) {
            real_input_ptr[idx] = static_cast<T>(grad_input_ptr[idx]);
        }
    }
    return KERNEL_STATUS_OK;
}
} // namespace

namespace aicpu {
uint32_t UpsampleNearest3dGradCpuKernel::Compute(CpuKernelContext& ctx)
{
    UpsampleNearest3dGradParams p;
    if (UpsampleNearest3dGradParamCheck(ctx, p) != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    DataType data_type = ctx.Input(kIndex0)->GetDataType();
    uint32_t res = KERNEL_STATUS_OK;
    switch (data_type) {
        case DT_FLOAT16:
            res = UpsampleNearest3dGradCompute<Eigen::half, float>(ctx, p);
            break;
        case DT_FLOAT:
            res = UpsampleNearest3dGradCompute<float, float>(ctx, p);
            break;
        case DT_DOUBLE:
            res = UpsampleNearest3dGradCompute<double, double>(ctx, p);
            break;
        case DT_UINT8:
            res = UpsampleNearest3dGradCompute<uint8_t, uint8_t>(ctx, p);
            break;
        default:
            KERNEL_LOG_ERROR("For [%s], input datatype support [float16, float32, float64, uint8], but get invalid "
                             "input type [%s].",
                             kUpsampleNearest3dGrad, DTypeStr(data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (res != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Failed launching UpsampleNearest3dGrad.");
        return KERNEL_STATUS_INNER_ERROR;
    }
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kUpsampleNearest3dGrad, UpsampleNearest3dGradCpuKernel);
} // namespace aicpu
