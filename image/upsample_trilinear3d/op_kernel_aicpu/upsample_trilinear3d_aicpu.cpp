/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file upsample_trilinear3d_aicpu.cpp
 * \brief UpsampleTrilinear3d aicpu kernel implementation
 */

#include "upsample_trilinear3d_aicpu.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "securec.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
constexpr uint32_t kUpsampleTrilinear3dInputNum = 1;
constexpr uint32_t kUpsampleTrilinear3dOutputNum = 1;
constexpr uint32_t kValue3 = 3;
constexpr int32_t kDims5 = 5;
constexpr uint32_t kIndex0 = 0;
constexpr uint32_t kIndex1 = 1;
constexpr uint32_t kIndex2 = 2;
constexpr uint32_t kIndex3 = 3;
constexpr uint32_t kIndex4 = 4;
// when input data size is more than kParallelDataNum, use Parallel func
const int64_t kParallelDataNum = 7 * 1024;
const int64_t kParallelDataNumMid = 35 * 1024;
const int64_t kReserveCpu = 4;
const char* const kUpsampleTrilinear3d = "UpsampleTrilinear3d";

using aicpu::AttrValue;
using aicpu::CpuKernelContext;
using aicpu::KERNEL_STATUS_INNER_ERROR;
using aicpu::KERNEL_STATUS_OK;
using aicpu::KERNEL_STATUS_PARAM_INVALID;

template <typename T>
static inline T ComputeScales(float scale, int64_t input_size, int64_t output_size)
{
    auto zero = static_cast<T>(0.);
    if (scale > zero) {
        return static_cast<T>(1.0 / scale);
    } else if (output_size == 0) {
        return T(0);
    } else {
        return (static_cast<T>(input_size) / output_size);
    }
}

template <typename T>
static inline T AreaPixelComputeScale(int64_t input_size, int64_t output_size, bool align_corners, float scale)
{
    if (align_corners) {
        if (output_size > 1) {
            return static_cast<T>(input_size - 1) / (output_size - 1);
        } else {
            return static_cast<T>(0);
        }
    } else {
        return ComputeScales<T>(scale, input_size, output_size);
    }
}

template <typename T>
static inline T AreaPixelComputeSourceIndex(T scale, int64_t dst_index, bool align_corners)
{
    if (align_corners) {
        return static_cast<T>(scale * dst_index);
    } else {
        auto zero = static_cast<T>(0.);
        T src_idx = static_cast<T>(scale * (dst_index + 0.5) - 0.5);
        return (src_idx < zero) ? T(0) : src_idx;
    }
}

template <typename T>
static inline void ComputeSourceIndexAndLambda(int64_t& input_index0, int64_t& input_index1, T& lambda0, T& lambda1,
                                               T ratio, int64_t output_index, int64_t input_size, int64_t output_size,
                                               bool align_corners)
{
    if (output_size == input_size) {
        // scale_factor = 1
        input_index0 = output_index;
        input_index1 = output_index;
        lambda0 = static_cast<T>(1);
        lambda1 = static_cast<T>(0);
    } else {
        const T real_input_index = AreaPixelComputeSourceIndex<T>(ratio, output_index, align_corners);
        input_index0 = static_cast<int64_t>(real_input_index);
        int64_t offset = (input_index0 < input_size - 1) ? 1 : 0;
        input_index1 = input_index0 + offset;
        lambda1 = real_input_index - input_index0;
        lambda0 = static_cast<T>(1.0) - lambda1;
    }
}

// Shape/scale/attr validation, extracted from the canndev kernel's member-variable flow.
struct UpsampleTrilinear3dParams {
    bool align_corners = false;
    std::vector<float> scales;
    std::vector<int64_t> output_size;
};

uint32_t UpsampleTrilinear3dParamCheck(CpuKernelContext& ctx, UpsampleTrilinear3dParams& p)
{
    KERNEL_HANDLE_ERROR(aicpu::NormalCheck(ctx, kUpsampleTrilinear3dInputNum, kUpsampleTrilinear3dOutputNum),
                        "[%s] check params failed.", kUpsampleTrilinear3d);
    auto x_dims = ctx.Input(0)->GetTensorShape()->GetDims();
    KERNEL_CHECK_FALSE(x_dims == kDims5, KERNEL_STATUS_PARAM_INVALID,
                       "For UpsampleTrilinear3d input x should has 5 dims. but got %d dim(s).", x_dims);
    auto align_corners_ptr = ctx.GetAttr("align_corners");
    if (align_corners_ptr != nullptr) {
        p.align_corners = align_corners_ptr->GetBool();
    }
    auto scales_ptr = ctx.GetAttr("scales");
    if (scales_ptr != nullptr) {
        p.scales = scales_ptr->GetListFloat();
    }
    auto output_size_ptr = ctx.GetAttr("output_size");
    if (output_size_ptr != nullptr) {
        p.output_size = output_size_ptr->GetListInt();
    }
    if ((p.output_size.empty() && p.scales.empty()) || (!p.output_size.empty() && !p.scales.empty())) {
        KERNEL_LOG_ERROR("For UpsampleTrilinear3d, only one of 'scales' and 'output_size' can be specified.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (p.output_size.empty()) {
        KERNEL_CHECK_FALSE((p.scales.size() == kValue3), KERNEL_STATUS_INNER_ERROR,
                           "For UpsampleTrilinear3d, `scales` should have 3 positive integer when `output_size` is "
                           "empty.");
        bool all_positive = true;
        for (auto num : p.scales) {
            all_positive = (all_positive & (num > 0));
        }
        KERNEL_CHECK_FALSE(
            all_positive, KERNEL_STATUS_INNER_ERROR,
            "For UpsampleTrilinear3d, `scales` should have 3 positive integer when `output_size` is empty. but get "
            "`scales` = (%f, %f, %f)",
            p.scales[kIndex0], p.scales[kIndex1], p.scales[kIndex2]);
    }
    if (p.scales.empty()) {
        p.scales = {0, 0, 0};
        KERNEL_CHECK_FALSE((p.output_size.size() == kValue3), KERNEL_STATUS_INNER_ERROR,
                           "For UpsampleTrilinear3d, `output_size` should have 3 positive integer when `scales` is "
                           "empty.");
        bool all_positive = true;
        for (auto num : p.output_size) {
            all_positive = (all_positive & (num > 0));
        }
        KERNEL_CHECK_FALSE(
            all_positive, KERNEL_STATUS_INNER_ERROR,
            "For UpsampleTrilinear3d, `output_size` should have 3 positive integer when `scales` is empty. but get "
            "`output_size` = (%ld, %ld, %ld)",
            p.output_size[kIndex0], p.output_size[kIndex1], p.output_size[kIndex2]);
    }
    return KERNEL_STATUS_OK;
}

struct UpsampleTrilinear3dDims {
    int64_t input_depth;
    int64_t input_height;
    int64_t input_width;
    int64_t output_depth;
    int64_t output_height;
    int64_t output_width;
    int64_t output_slice_size;
    int64_t input_slice_size;
    int64_t channels;
};

template <typename T, typename S>
void InnerCompute(int64_t n, const T* x_ptr, T* y_ptr, const UpsampleTrilinear3dDims& d, const bool align_corners,
                  const std::vector<float>& scales)
{
    const S depth_scale = AreaPixelComputeScale<S>(d.input_depth, d.output_depth, align_corners, scales[kIndex0]);
    const S height_scale = AreaPixelComputeScale<S>(d.input_height, d.output_height, align_corners, scales[kIndex1]);
    const S width_scale = AreaPixelComputeScale<S>(d.input_width, d.output_width, align_corners, scales[kIndex2]);
    auto input_indexr_value = [=](int64_t n, int64_t dd, int64_t h, int64_t w) {
        return x_ptr[n * d.input_slice_size + dd * d.input_height * d.input_width + h * d.input_width + w];
    };
    int64_t id0, id1, ih0, ih1, iw0, iw1;
    S d0lambda, d1lambda, h0lambda, h1lambda, w0lambda, w1lambda;

    for (int64_t od = 0; od < d.output_depth; ++od) {
        ComputeSourceIndexAndLambda(id0, id1, d0lambda, d1lambda, depth_scale, od, d.input_depth, d.output_depth,
                                    align_corners);

        for (int64_t oh = 0; oh < d.output_height; ++oh) {
            ComputeSourceIndexAndLambda(ih0, ih1, h0lambda, h1lambda, height_scale, oh, d.input_height, d.output_height,
                                        align_corners);
            for (int64_t ow = 0; ow < d.output_width; ++ow) {
                ComputeSourceIndexAndLambda(iw0, iw1, w0lambda, w1lambda, width_scale, ow, d.input_width,
                                            d.output_width, align_corners);
                auto i000 = static_cast<S>(input_indexr_value(n, id0, ih0, iw0));
                auto i001 = static_cast<S>(input_indexr_value(n, id0, ih0, iw1));
                auto i010 = static_cast<S>(input_indexr_value(n, id0, ih1, iw0));
                auto i011 = static_cast<S>(input_indexr_value(n, id0, ih1, iw1));
                auto i100 = static_cast<S>(input_indexr_value(n, id1, ih0, iw0));
                auto i101 = static_cast<S>(input_indexr_value(n, id1, ih0, iw1));
                auto i110 = static_cast<S>(input_indexr_value(n, id1, ih1, iw0));
                auto i111 = static_cast<S>(input_indexr_value(n, id1, ih1, iw1));

                auto res000_001 = std::fma(w0lambda, i000, w1lambda * i001);
                auto res010_011 = std::fma(w0lambda, i010, w1lambda * i011);
                auto res100_101 = std::fma(w0lambda, i100, w1lambda * i101);
                auto res110_111 = std::fma(w0lambda, i110, w1lambda * i111);
                auto res_first_two_h0 = std::fma(h0lambda, res000_001, h1lambda * res010_011);
                auto res_last_two_h0 = std::fma(h0lambda, res100_101, h1lambda * res110_111);
                auto res = std::fma(d0lambda, res_first_two_h0, d1lambda * res_last_two_h0);
                auto output_offset = n * d.output_slice_size + od * d.output_height * d.output_width +
                                     oh * d.output_width + ow;
                y_ptr[output_offset] = static_cast<T>(res);
            }
        }
    }
}

template <typename T, typename S>
uint32_t UpsampleTrilinear3dCompute(const CpuKernelContext& ctx, const UpsampleTrilinear3dParams& p)
{
    aicpu::Tensor* input_x = ctx.Input(kIndex0);
    aicpu::Tensor* output_y = ctx.Output(kIndex0);

    std::vector<int64_t> input_shape = input_x->GetTensorShape()->GetDimSizes();
    std::vector<int64_t> output_shape = output_y->GetTensorShape()->GetDimSizes();

    UpsampleTrilinear3dDims d;
    d.channels = input_shape[kIndex0] * input_shape[kIndex1];
    d.input_depth = input_shape[kIndex2];
    d.input_height = input_shape[kIndex3];
    d.input_width = input_shape[kIndex4];

    d.output_depth = output_shape[kIndex2];
    d.output_height = output_shape[kIndex3];
    d.output_width = output_shape[kIndex4];

    d.output_slice_size = d.output_depth * d.output_height * d.output_width;
    d.input_slice_size = d.input_depth * d.input_height * d.input_width;
    if (d.channels <= 0 || d.output_depth <= 0 || d.output_height <= 0 || d.output_width <= 0 ||
        d.output_slice_size > INT64_MAX / d.channels) {
        KERNEL_LOG_ERROR(
            "For UpsampleTrilinear3d, output shape can not less than zero or greater than INT64_MAX, but get output "
            "shape = (%ld, %ld, %ld, %ld, %ld). ",
            output_shape[kIndex0], output_shape[kIndex1], output_shape[kIndex2], output_shape[kIndex3],
            output_shape[kIndex4]);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (d.output_slice_size <= 0) {
        KERNEL_LOG_ERROR("For UpsampleTrilinear3d, output_slice_size can not be negative or zero. Overflow may "
                         "happened");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    auto x_ptr = reinterpret_cast<T*>(input_x->GetData());
    auto y_ptr = reinterpret_cast<T*>(output_y->GetData());
    (void)std::fill_n(y_ptr, output_y->NumElements(), T(0));

    if (d.input_depth == d.output_depth && d.input_height == d.output_height && d.input_width == d.output_width) {
        auto cpret = memcpy_s(
            y_ptr, static_cast<size_t>(d.channels * d.input_slice_size * static_cast<int64_t>(sizeof(T))), x_ptr,
            static_cast<size_t>(d.channels * d.input_slice_size * static_cast<int64_t>(sizeof(T))));
        KERNEL_CHECK_FALSE((cpret == EOK), KERNEL_STATUS_INNER_ERROR,
                           "For UpsampleTrilinear3d, memcpy_s to output failed.");
        return KERNEL_STATUS_OK;
    }

    auto loop3d = [&](int64_t begin, int64_t end) {
        for (int64_t n = begin; n < end; ++n) {
            InnerCompute<T, S>(n, x_ptr, y_ptr, d, p.align_corners, p.scales);
        }
    };
    int64_t total = output_y->NumElements();
    int64_t per_unit_size{total};
    if (total > kParallelDataNum) {
        uint32_t min_core_num = 1;
        int64_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx));
        if (total <= kParallelDataNumMid) {
            max_core_num = std::min(max_core_num, kReserveCpu);
        }
        per_unit_size = (total / max_core_num) / d.output_slice_size;
        per_unit_size = std::max(per_unit_size, 1L);
        per_unit_size = std::min(d.channels, per_unit_size);
    }
    KERNEL_HANDLE_ERROR(aicpu::CpuKernelUtils::ParallelFor(ctx, d.channels, per_unit_size, loop3d),
                        "loop3d Compute failed.");
    return KERNEL_STATUS_OK;
}
} // namespace

namespace aicpu {
uint32_t UpsampleTrilinear3dCpuKernel::Compute(CpuKernelContext& ctx)
{
    UpsampleTrilinear3dParams p;
    if (UpsampleTrilinear3dParamCheck(ctx, p) != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    DataType data_type = ctx.Input(0)->GetDataType();
    uint32_t res = KERNEL_STATUS_OK;
    switch (data_type) {
        case DT_FLOAT16:
            res = UpsampleTrilinear3dCompute<Eigen::half, float>(ctx, p);
            break;
        case DT_FLOAT:
            res = UpsampleTrilinear3dCompute<float, float>(ctx, p);
            break;
        case DT_DOUBLE:
            res = UpsampleTrilinear3dCompute<double, double>(ctx, p);
            break;
        default:
            KERNEL_LOG_ERROR(
                "For UpsampleTrilinear3d, input datatype support [float16, float32, float64], but get invalid input "
                "type [%s].",
                DTypeStr(data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (res != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Failed launching UpsampleTrilinear3d.");
        return KERNEL_STATUS_INNER_ERROR;
    }
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kUpsampleTrilinear3d, UpsampleTrilinear3dCpuKernel);
} // namespace aicpu
