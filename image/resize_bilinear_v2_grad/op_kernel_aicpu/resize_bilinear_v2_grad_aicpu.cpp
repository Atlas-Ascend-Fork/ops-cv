/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "resize_bilinear_v2_grad_aicpu.h"

#include <securec.h>

#include "aicpu/cv_aicpu_register.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/kernel_util.h"

namespace {
constexpr uint32_t kInputNum = 2;
constexpr uint32_t kOutputNum = 1;
const char* const kResizeBilinearV2Grad = "ResizeBilinearV2Grad";
constexpr uint32_t kIndexBatch = 0;
constexpr uint32_t kIndexChannel = 1;
constexpr uint32_t kIndexHeight = 2;
constexpr uint32_t kIndexWidth = 3;
// original_image is the second (index 1) input of ResizeBilinearV2Grad; its H/W dims decide the output size.
constexpr int kOriginalImageInputIndex = 1;
} // namespace

namespace aicpu {
template <typename T>
static inline T AreaPixelComputeSourceIndex(T scale, int64_t dst_index, bool align_corners, bool cubic)
{
    if (align_corners) {
        return scale * dst_index;
    } else {
        T src_idx = scale * (dst_index + 0.5) - 0.5;
        return (!cubic && src_idx < 0) ? T(0) : src_idx;
    }
}

template <typename T>
static inline void ComputeSourceIndexAndLambda0(int64_t& input_index0, int64_t& input_index1, int64_t output_index,
                                                CachedInterpolation_gradv2* cached_inter)
{
    if (cached_inter->in_height == cached_inter->out_height) {
        input_index0 = output_index;
        input_index1 = output_index;
        cached_inter->h0lambda = static_cast<T>(1);
        cached_inter->h1lambda = static_cast<T>(0);
    } else {
        const T real_input_index = AreaPixelComputeSourceIndex<T>(cached_inter->height_scale_, output_index,
                                                                  cached_inter->align_corners, false);
        input_index0 = static_cast<int64_t>(real_input_index);
        int64_t offset = (input_index0 < cached_inter->out_height - 1) ? 1 : 0;
        input_index1 = input_index0 + offset;
        cached_inter->h1lambda = real_input_index - input_index0;
        constexpr float kOne = 1.0F;
        cached_inter->h0lambda = static_cast<T>(kOne) - cached_inter->h1lambda;
    }
}

template <typename T>
static inline void ComputeSourceIndexAndLambda1(int64_t& input_index0, int64_t& input_index1, int64_t output_index,
                                                CachedInterpolation_gradv2* cached_inter)
{
    if (cached_inter->in_width == cached_inter->out_width) {
        input_index0 = output_index;
        input_index1 = output_index;
        cached_inter->w0lambda = static_cast<T>(1);
        cached_inter->w1lambda = static_cast<T>(0);
    } else {
        const T real_input_index = AreaPixelComputeSourceIndex<T>(cached_inter->width_scale_, output_index,
                                                                  cached_inter->align_corners, false);
        input_index0 = static_cast<int64_t>(real_input_index);
        int64_t offset = (input_index0 < cached_inter->out_width - 1) ? 1 : 0;
        input_index1 = input_index0 + offset;
        cached_inter->w1lambda = real_input_index - input_index0;
        constexpr float kOne = 1.0F;
        cached_inter->w0lambda = static_cast<T>(kOne) - cached_inter->w1lambda;
    }
}

static float ScalingV2Grad(size_t in_size, size_t out_size, bool align_corners)
{
    return (align_corners && out_size > 1) ? (in_size - 1) / static_cast<float>(out_size - 1) :
                                             in_size / static_cast<float>(out_size);
}

uint32_t ResizeBilinearV2GradCpuKernel::GetInputAndCheck(CpuKernelContext& ctx)
{
    Tensor* input_tensor = ctx.Input(0);
    Tensor* size_tensor = ctx.Input(kOriginalImageInputIndex);
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "ResizeBilinearV2Grad check params failed.");
    uint32_t shape_size = 4;
    shape_ = input_tensor->GetTensorShape()->GetDimSizes();
    size_ = size_tensor->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE((shape_.size() == shape_size), KERNEL_STATUS_PARAM_INVALID,
                       "Dim of input[0] must be 4, but got[%zu].", shape_.size());
    KERNEL_CHECK_FALSE((size_.size() == shape_size), KERNEL_STATUS_PARAM_INVALID,
                       "Dim of input[1] must be 4, but got[%zu].", size_.size());
    AttrValue* pattr_align_corners = ctx.GetAttr("align_corners");
    KERNEL_CHECK_FALSE((pattr_align_corners != nullptr), KERNEL_STATUS_PARAM_INVALID,
                       "Get attr [align_corners] failed.");
    align_corners_ = pattr_align_corners->GetBool();
    dtype_ = input_tensor->GetDataType();
    DataType size_dtype = size_tensor->GetDataType();
    KERNEL_CHECK_FALSE((size_dtype == dtype_), KERNEL_STATUS_PARAM_INVALID,
                       "The type of input[0] and input[1] must be the same");

    const int64_t SIZE_BOUNDARY = 100000;
    int64_t in_batch = static_cast<int64_t>(shape_[kIndexBatch]);
    KERNEL_CHECK_FALSE((in_batch < SIZE_BOUNDARY && in_batch > 0), KERNEL_STATUS_PARAM_INVALID,
                       "batch is out of range[1, 100000)");
    int64_t in_channel = static_cast<int64_t>(shape_[kIndexChannel]);
    KERNEL_CHECK_FALSE((in_channel < SIZE_BOUNDARY && in_channel > 0), KERNEL_STATUS_PARAM_INVALID,
                       "channel is out of range[1, 100000)");
    int64_t in_height = static_cast<int64_t>(shape_[kIndexHeight]);
    KERNEL_CHECK_FALSE((in_height < SIZE_BOUNDARY && in_height > 0), KERNEL_STATUS_PARAM_INVALID,
                       "h of input is out of range[1, 100000)");
    int64_t in_width = static_cast<int64_t>(shape_[kIndexWidth]);
    KERNEL_CHECK_FALSE((in_width < SIZE_BOUNDARY && in_width > 0), KERNEL_STATUS_PARAM_INVALID,
                       "w of input is out of range[1, 100000)");
    int64_t out_height = static_cast<int64_t>(size_[kIndexHeight]);
    KERNEL_CHECK_FALSE((out_height < SIZE_BOUNDARY && out_height > 0), KERNEL_STATUS_PARAM_INVALID,
                       "h of output is out of range[1, 100000)");
    int64_t out_width = static_cast<int64_t>(size_[kIndexWidth]);
    KERNEL_CHECK_FALSE((out_width < SIZE_BOUNDARY && out_width > 0), KERNEL_STATUS_PARAM_INVALID,
                       "w of output is out of range[1, 100000)");
    height_scale_ = ScalingV2Grad(out_height, in_height, align_corners_);
    width_scale_ = ScalingV2Grad(out_width, in_width, align_corners_);
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeBilinearV2GradCpuKernel::DoCompute(const CpuKernelContext& ctx)
{
    auto output_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    auto ret = memset_s(output_addr, ctx.Output(0)->GetDataSize(), 0, ctx.Output(0)->GetDataSize());
    KERNEL_CHECK_FALSE((ret == EOK), ret, "Output buffer memset failed, ret: [%d].", ret);

    int64_t batch_size = static_cast<int64_t>(shape_[kIndexBatch]);
    int64_t channel = static_cast<int64_t>(shape_[kIndexChannel]);
    int64_t in_height = static_cast<int64_t>(shape_[kIndexHeight]);
    int64_t in_width = static_cast<int64_t>(shape_[kIndexWidth]);
    int64_t out_height = static_cast<int64_t>(size_[kIndexHeight]);
    int64_t out_width = static_cast<int64_t>(size_[kIndexWidth]);
    int64_t out_hw_size = out_height * out_width;
    int64_t bc_size = batch_size * channel;
    CachedInterpolation_gradv2 cached_inter_data;
    CachedInterpolation_gradv2* cached_inter = &cached_inter_data;
    cached_inter->in_height = in_height;
    cached_inter->out_height = out_height;
    cached_inter->in_width = in_width;
    cached_inter->out_width = out_width;
    cached_inter->height_scale_ = height_scale_;
    cached_inter->width_scale_ = width_scale_;
    cached_inter->align_corners = align_corners_;
    int64_t ih0;
    int64_t ih1;
    int64_t iw0;
    int64_t iw1;
    for (int64_t b = 0; b < bc_size; ++b) {
        for (int64_t oh = 0; oh < in_height; oh++) {
            ComputeSourceIndexAndLambda0<T>(ih0, ih1, oh, cached_inter);
            for (int64_t ow = 0; ow < in_width; ow++) {
                ComputeSourceIndexAndLambda1<T>(iw0, iw1, ow, cached_inter);
                *(output_addr + ih0 * out_width + iw0) += cached_inter->h0lambda * cached_inter->w0lambda; /* i00 */
                *(output_addr + ih0 * out_width + iw1) += cached_inter->h0lambda * cached_inter->w1lambda; /* i01 */
                *(output_addr + ih1 * out_width + iw0) += cached_inter->h1lambda * cached_inter->w0lambda; /* i10 */
                *(output_addr + ih1 * out_width + iw1) += cached_inter->h1lambda * cached_inter->w1lambda; /* i11 */
            }
        }
        output_addr += out_hw_size;
    }
    return KERNEL_STATUS_OK;
}

uint32_t ResizeBilinearV2GradCpuKernel::Compute(CpuKernelContext& ctx)
{
    uint32_t res = GetInputAndCheck(ctx);
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), res, "GetInputAndCheck failed.");

    if (dtype_ == DT_FLOAT16) {
        res = DoCompute<float>(ctx);
    } else if (dtype_ == DT_FLOAT) {
        res = DoCompute<float>(ctx);
    } else {
        KERNEL_LOG_ERROR("ResizeBilinearV2Grad op doesn't support input tensor types: [%s]", DTypeStr(dtype_).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), res, "ResizeBilinearV2Grad Compute failed.");
    return KERNEL_STATUS_OK;
}

OPS_CV_REGISTER_CPU_KERNELV2(kResizeBilinearV2Grad, ResizeBilinearV2GradCpuKernel);
} // namespace aicpu
