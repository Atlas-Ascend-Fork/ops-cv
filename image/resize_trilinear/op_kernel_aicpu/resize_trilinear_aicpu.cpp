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
 * \file resize_trilinear_aicpu.cpp
 * \brief ResizeTrilinear aicpu kernel implementation
 */

#include "resize_trilinear_aicpu.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
using aicpu::AttrValue;
using aicpu::CpuKernelContext;
using aicpu::DataType;
using aicpu::KERNEL_STATUS_INNER_ERROR;
using aicpu::KERNEL_STATUS_OK;
using aicpu::KERNEL_STATUS_PARAM_INVALID;

constexpr uint32_t kResizeTrilinearInputNum = 1;
constexpr uint32_t kResizeTrilinearOutputNum = 1;
constexpr uint32_t kInputDimNum = 5;
constexpr uint32_t kDepthDim = 2;
constexpr uint32_t kHeightDim = 3;
constexpr uint32_t kWidthDim = 4;
const char* const kResizeTrilinear = "ResizeTrilinear";

inline float Scale(size_t in_size, size_t out_size, bool align_corners)
{
    return (align_corners && out_size > 1) ? (in_size - 1) / static_cast<float>(out_size - 1) :
                                             in_size / static_cast<float>(out_size);
}

inline float ScaleGrid(int x, float scale, bool half_pixel_centers)
{
    return half_pixel_centers ? (static_cast<float>(x) + 0.5) * scale - 0.5 : static_cast<float>(x) * scale;
}

// Lower/upper source index and interpolation weight cached for every output coordinate of one axis.
struct CachedInterpolation {
    size_t lower;
    size_t upper;
    float lerp;
};

void ComputeInterpolationWeights(size_t out_size, size_t in_size, float scale, CachedInterpolation* interpolation,
                                 bool half_pixel_centers)
{
    interpolation[out_size].lower = 0;
    interpolation[out_size].upper = 0;
    for (size_t i = 0; i <= out_size - 1; ++i) {
        float in = ScaleGrid(static_cast<int>(i), scale, half_pixel_centers);
        if (in < 0) {
            in = 0;
        }
        const float in_f = std::floor(in);
        interpolation[i].lower = std::max(static_cast<size_t>(in_f), static_cast<size_t>(0));
        interpolation[i].upper = std::min(static_cast<size_t>(std::ceil(in)), in_size - 1);
        interpolation[i].lerp = in - in_f;
    }
}

struct ResizeTrilinearParams {
    size_t batch_size;
    size_t channel;
    size_t in_depth;
    size_t in_height;
    size_t in_width;
    size_t out_depth;
    size_t out_height;
    size_t out_width;
    size_t out_hw_size;
    int64_t output_num;
    float depth_scale;
    float height_scale;
    float width_scale;
};

uint32_t ParseResizeTrilinearParams(CpuKernelContext& ctx, ResizeTrilinearParams& p)
{
    const std::vector<int64_t> shape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const std::vector<int64_t> size = ctx.Output(0)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE((shape.size() == kInputDimNum), KERNEL_STATUS_PARAM_INVALID,
                       "Dim of input[0] must be 5, but got[%zu].", shape.size());
    KERNEL_CHECK_FALSE((size.size() == kInputDimNum), KERNEL_STATUS_PARAM_INVALID,
                       "Dim of output[0] must be 5, but got[%zu].", size.size());
    for (size_t i = 0; i < kInputDimNum; i++) {
        KERNEL_CHECK_FALSE((shape[i] > 0), KERNEL_STATUS_PARAM_INVALID, "Dim of input must > 0, but got[%zu].",
                           shape[i]);
        KERNEL_CHECK_FALSE((size[i] > 0), KERNEL_STATUS_PARAM_INVALID, "Dim of output must > 0, but got[%zu].",
                           size[i]);
    }
    const AttrValue* attr_align_corners = ctx.GetAttr("align_corners");
    KERNEL_CHECK_FALSE((attr_align_corners != nullptr), KERNEL_STATUS_PARAM_INVALID,
                       "Get attr [align_corners] failed.");
    const bool align_corners = attr_align_corners->GetBool();
    const AttrValue* attr_half_pixel_centers = ctx.GetAttr("half_pixel_centers");
    KERNEL_CHECK_FALSE((attr_half_pixel_centers != nullptr), KERNEL_STATUS_PARAM_INVALID,
                       "Get attr [half_pixel_centers] failed.");

    p.batch_size = static_cast<size_t>(shape[0]);
    p.channel = static_cast<size_t>(shape[1]);
    p.in_depth = static_cast<size_t>(shape[kDepthDim]);
    p.in_height = static_cast<size_t>(shape[kHeightDim]);
    p.in_width = static_cast<size_t>(shape[kWidthDim]);
    p.out_depth = static_cast<size_t>(size[kDepthDim]);
    p.out_height = static_cast<size_t>(size[kHeightDim]);
    p.out_width = static_cast<size_t>(size[kWidthDim]);
    p.out_hw_size = p.out_height * p.out_width;
    p.output_num = ctx.Output(0)->NumElements();

    p.depth_scale = Scale(p.in_depth, p.out_depth, align_corners);
    p.height_scale = Scale(p.in_height, p.out_height, align_corners);
    p.width_scale = Scale(p.in_width, p.out_width, align_corners);
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t DoHWCompute(const std::vector<const T*>& addr, T zs_lerp, size_t d, size_t in_width, size_t out_height,
                     size_t out_width, size_t out_hw_size, int64_t output_num,
                     const std::vector<CachedInterpolation>& ys, const std::vector<CachedInterpolation>& xs,
                     T* output_addr)
{
    for (size_t h = 0; h < out_height; ++h) {
        const T* zs_lower_ys_lower_ptr = addr[0] + ys[h].lower * in_width;
        const T* zs_lower_ys_upper_ptr = addr[0] + ys[h].upper * in_width;
        const T* zs_upper_ys_lower_ptr = addr[1] + ys[h].lower * in_width;
        const T* zs_upper_ys_upper_ptr = addr[1] + ys[h].upper * in_width;
        const T ys_lerp = T(ys[h].lerp);
        for (size_t w = 0; w < out_width; ++w) {
            const size_t xs_lower = xs[w].lower;
            const size_t xs_upper = xs[w].upper;
            const T xs_lerp = T(xs[w].lerp);
            const T top_zs_lower_left(zs_lower_ys_lower_ptr[xs_lower]);
            const T top_zs_lower_right(zs_lower_ys_lower_ptr[xs_upper]);
            const T top_zs_upper_left(zs_upper_ys_lower_ptr[xs_lower]);
            const T top_zs_upper_right(zs_upper_ys_lower_ptr[xs_upper]);
            const T bottom_zs_lower_left(zs_lower_ys_upper_ptr[xs_lower]);
            const T bottom_zs_lower_right(zs_lower_ys_upper_ptr[xs_upper]);
            const T bottom_zs_upper_left(zs_upper_ys_upper_ptr[xs_lower]);
            const T bottom_zs_upper_right(zs_upper_ys_upper_ptr[xs_upper]);
            const int64_t output_index = d * out_hw_size + h * out_width + w;
            KERNEL_CHECK_FALSE((output_index < output_num), KERNEL_STATUS_INNER_ERROR,
                               "The index of output[0]:[%ld] out of range:[%ld].", output_index, output_num);
            const T top_zs_lower = top_zs_lower_left + (top_zs_lower_right - top_zs_lower_left) * xs_lerp;
            const T top_zs_upper = top_zs_upper_left + (top_zs_upper_right - top_zs_upper_left) * xs_lerp;
            const T bottom_zs_lower = bottom_zs_lower_left + (bottom_zs_lower_right - bottom_zs_lower_left) * xs_lerp;
            const T bottom_zs_upper = bottom_zs_upper_left + (bottom_zs_upper_right - bottom_zs_upper_left) * xs_lerp;
            const T zs_lower = top_zs_lower + (bottom_zs_lower - top_zs_lower) * ys_lerp;
            const T zs_upper = top_zs_upper + (bottom_zs_upper - top_zs_upper) * ys_lerp;
            output_addr[output_index] = zs_lower + (zs_upper - zs_lower) * zs_lerp;
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t DoCompute(const CpuKernelContext& ctx, const ResizeTrilinearParams& p, bool half_pixel_centers)
{
    auto input_addr = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto output_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());

    const size_t in_hw_size = p.in_height * p.in_width;
    const size_t out_dhw_size = p.out_depth * p.out_hw_size;
    const size_t in_dhw_size = p.in_depth * in_hw_size;

    std::vector<CachedInterpolation> zs(p.out_depth + 1);
    std::vector<CachedInterpolation> ys(p.out_height + 1);
    std::vector<CachedInterpolation> xs(p.out_width + 1);

    ComputeInterpolationWeights(p.out_depth, p.in_depth, p.depth_scale, zs.data(), half_pixel_centers);
    ComputeInterpolationWeights(p.out_height, p.in_height, p.height_scale, ys.data(), half_pixel_centers);
    ComputeInterpolationWeights(p.out_width, p.in_width, p.width_scale, xs.data(), half_pixel_centers);

    for (size_t b = 0; b < p.batch_size; ++b) {
        for (size_t c = 0; c < p.channel; ++c) {
            for (size_t d = 0; d < p.out_depth; ++d) {
                const T* zs_lower_ptr = input_addr + zs[d].lower * in_hw_size;
                const T* zs_upper_ptr = input_addr + zs[d].upper * in_hw_size;
                const T zs_lerp = T(zs[d].lerp);
                const std::vector<const T*> addr = {zs_lower_ptr, zs_upper_ptr};
                uint32_t ret = DoHWCompute<T>(addr, zs_lerp, d, p.in_width, p.out_height, p.out_width, p.out_hw_size,
                                              p.output_num, ys, xs, output_addr);
                if (ret != KERNEL_STATUS_OK) {
                    return ret;
                }
            }
            output_addr += out_dhw_size;
            input_addr += in_dhw_size;
        }
    }
    return KERNEL_STATUS_OK;
}
} // namespace

namespace aicpu {
uint32_t ResizeTrilinearCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_LOG_DEBUG("ResizeTrilinear kernel Compute begin.");
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kResizeTrilinearInputNum, kResizeTrilinearOutputNum),
                        "ResizeTrilinear check params failed.");

    ResizeTrilinearParams p;
    uint32_t res = ParseResizeTrilinearParams(ctx, p);
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), res, "GetInputAndCheck failed.");

    const AttrValue* attr_half_pixel_centers = ctx.GetAttr("half_pixel_centers");
    KERNEL_CHECK_FALSE((attr_half_pixel_centers != nullptr), KERNEL_STATUS_PARAM_INVALID,
                       "Get attr [half_pixel_centers] failed.");
    const bool half_pixel_centers = attr_half_pixel_centers->GetBool();

    const DataType dtype = ctx.Input(0)->GetDataType();
    switch (dtype) {
        case DT_FLOAT16:
            res = DoCompute<Eigen::half>(ctx, p, half_pixel_centers);
            break;
        case DT_FLOAT:
            res = DoCompute<float>(ctx, p, half_pixel_centers);
            break;
        case DT_DOUBLE:
            res = DoCompute<double>(ctx, p, half_pixel_centers);
            break;
        default:
            KERNEL_LOG_ERROR("ResizeTrilinear op doesn't support input tensor types: [%s]", DTypeStr(dtype).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), res, "ResizeTrilinear Compute failed.");
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kResizeTrilinear, ResizeTrilinearCpuKernel);
} // namespace aicpu
