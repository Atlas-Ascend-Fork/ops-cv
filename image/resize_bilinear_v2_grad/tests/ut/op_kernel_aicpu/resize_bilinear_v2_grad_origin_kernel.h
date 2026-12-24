/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2022. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* 迁移前 canndev 原始实现（仅用于 UT 中与迁移后实现做精度/行为对拍，不参与交付编译） */

#ifndef AICPU_UT_RESIZE_BILINEAR_V2_GRAD_ORIGIN_KERNEL_H
#define AICPU_UT_RESIZE_BILINEAR_V2_GRAD_ORIGIN_KERNEL_H

#include <string>
#include "Eigen/Core"
#include "cpu_kernel.h"

namespace aicpu {
struct CachedInterpolation_gradv2 {
    int64_t in_height;
    int64_t out_height;
    int64_t in_width;
    int64_t out_width;
    float h0lambda;
    float h1lambda;
    float w0lambda;
    float w1lambda;
    float height_scale_;
    float width_scale_;
    bool align_corners;
};

class ResizeBilinearV2GradOriginCpuKernel : public CpuKernel {
public:
    ~ResizeBilinearV2GradOriginCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t GetInputAndCheck(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoCompute(const CpuKernelContext& ctx);

    std::vector<int64_t> size_;
    std::vector<int64_t> shape_;
    float height_scale_ = 0;
    float width_scale_ = 0;
    DataType dtype_ = DT_INT32;
    bool align_corners_ = false;
};
} // namespace aicpu
#endif

#include <vector>
#include <securec.h>
#include <iostream>
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/kernel_util.h"
using namespace std;

namespace {
constexpr uint32_t kInputNum = 2;
constexpr uint32_t kOutputNum = 1;
const char* const kResizeBilinearV2GradOrigin = "ResizeBilinearV2GradOrigin";
constexpr uint32_t kIndex_batch = 0;
constexpr uint32_t kIndex_channel = 1;
constexpr uint32_t kIndex_height = 2;
constexpr uint32_t kIndex_width = 3;
const int64_t kParallelDataNumSameShape = 4;
const int64_t kParallelDataNumSameShapeMid = 10;
} // namespace

namespace aicpu {
template <typename T>
static inline T area_pixel_compute_source_index(T scale, int64_t dst_index, bool align_corners, bool cubic)
{
    if (align_corners) {
        return scale * dst_index;
    } else {
        T src_idx = scale * (dst_index + 0.5) - 0.5;
        return (!cubic && src_idx < 0) ? T(0) : src_idx;
    }
}

template <typename T>
static inline void compute_source_index_and_lambda0(int64_t& input_index0, int64_t& input_index1, int64_t output_index,
                                                    CachedInterpolation_gradv2* CachedInter)
{
    if (CachedInter->in_height == CachedInter->out_height) {
        input_index0 = output_index;
        input_index1 = output_index;
        CachedInter->h0lambda = static_cast<T>(1);
        CachedInter->h1lambda = static_cast<T>(0);
    } else {
        const T real_input_index = area_pixel_compute_source_index<T>(CachedInter->height_scale_, output_index,
                                                                      CachedInter->align_corners, false);
        input_index0 = static_cast<int64_t>(real_input_index);
        int64_t offset = (input_index0 < CachedInter->out_height - 1) ? 1 : 0;
        input_index1 = input_index0 + offset;
        CachedInter->h1lambda = real_input_index - input_index0;
        float tmp_ = 1.0;
        CachedInter->h0lambda = static_cast<T>(tmp_) - CachedInter->h1lambda;
    }
}

template <typename T>
static inline void compute_source_index_and_lambda1(int64_t& input_index0, int64_t& input_index1, int64_t output_index,
                                                    CachedInterpolation_gradv2* CachedInter)
{
    if (CachedInter->in_width == CachedInter->out_width) {
        input_index0 = output_index;
        input_index1 = output_index;
        CachedInter->w0lambda = static_cast<T>(1);
        CachedInter->w1lambda = static_cast<T>(0);
    } else {
        const T real_input_index = area_pixel_compute_source_index<T>(CachedInter->width_scale_, output_index,
                                                                      CachedInter->align_corners, false);
        input_index0 = static_cast<int64_t>(real_input_index);
        int64_t offset = (input_index0 < CachedInter->out_width - 1) ? 1 : 0;
        input_index1 = input_index0 + offset;
        CachedInter->w1lambda = real_input_index - input_index0;
        float tmp_ = 1.0;
        CachedInter->w0lambda = static_cast<T>(tmp_) - CachedInter->w1lambda;
    }
}

static float ScalingV2Grad(size_t in_size, size_t out_size, bool align_corners)
{
    return (align_corners && out_size > 1) ? (in_size - 1) / static_cast<float>(out_size - 1) :
                                             in_size / static_cast<float>(out_size);
}

uint32_t ResizeBilinearV2GradOriginCpuKernel::GetInputAndCheck(CpuKernelContext& ctx)
{
    Tensor* input_tensor = ctx.Input(0);
    Tensor* size_tensor = ctx.Input(1);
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
    int64_t in_batch = static_cast<int64_t>(shape_[kIndex_batch]);
    KERNEL_CHECK_FALSE((in_batch < SIZE_BOUNDARY && in_batch > 0), KERNEL_STATUS_PARAM_INVALID,
                       "batch is out of range[1, 100000)");
    int64_t in_channel = static_cast<int64_t>(shape_[kIndex_channel]);
    KERNEL_CHECK_FALSE((in_channel < SIZE_BOUNDARY && in_channel > 0), KERNEL_STATUS_PARAM_INVALID,
                       "channel is out of range[1, 100000)");
    int64_t in_height = static_cast<int64_t>(shape_[kIndex_height]);
    KERNEL_CHECK_FALSE((in_height < SIZE_BOUNDARY && in_height > 0), KERNEL_STATUS_PARAM_INVALID,
                       "h of input is out of range[1, 100000)");
    int64_t in_width = static_cast<int64_t>(shape_[kIndex_width]);
    KERNEL_CHECK_FALSE((in_width < SIZE_BOUNDARY && in_width > 0), KERNEL_STATUS_PARAM_INVALID,
                       "w of input is out of range[1, 100000)");
    int64_t out_height = static_cast<int64_t>(size_[kIndex_height]);
    KERNEL_CHECK_FALSE((out_height < SIZE_BOUNDARY && out_height > 0), KERNEL_STATUS_PARAM_INVALID,
                       "h of output is out of range[1, 100000)");
    int64_t out_width = static_cast<int64_t>(size_[kIndex_width]);
    KERNEL_CHECK_FALSE((out_width < SIZE_BOUNDARY && out_width > 0), KERNEL_STATUS_PARAM_INVALID,
                       "w of output is out of range[1, 100000)");
    height_scale_ = ScalingV2Grad(out_height, in_height, align_corners_);
    width_scale_ = ScalingV2Grad(out_width, in_width, align_corners_);
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeBilinearV2GradOriginCpuKernel::DoCompute(const CpuKernelContext& ctx)
{
    auto output_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    auto ret = memset_s(output_addr, ctx.Output(0)->GetDataSize(), 0, ctx.Output(0)->GetDataSize());
    KERNEL_CHECK_FALSE((ret == EOK), ret, "Output buffer memsgrad_input_valueet failed, ret: [%d].", ret);

    int64_t batch_size = static_cast<int64_t>(shape_[kIndex_batch]);
    int64_t channel = static_cast<int64_t>(shape_[kIndex_channel]);
    int64_t in_height = static_cast<int64_t>(shape_[kIndex_height]);
    int64_t in_width = static_cast<int64_t>(shape_[kIndex_width]);
    int64_t out_height = static_cast<int64_t>(size_[kIndex_height]);
    int64_t out_width = static_cast<int64_t>(size_[kIndex_width]);
    int64_t out_hw_size = out_height * out_width;
    int64_t bc_size = batch_size * channel;
    CachedInterpolation_gradv2 CachedInter_;
    CachedInterpolation_gradv2* CachedInter = &CachedInter_;
    CachedInter->in_height = in_height;
    CachedInter->out_height = out_height;
    CachedInter->in_width = in_width;
    CachedInter->out_width = out_width;
    CachedInter->height_scale_ = height_scale_;
    CachedInter->width_scale_ = width_scale_;
    CachedInter->align_corners = align_corners_;
    int64_t ih0, ih1, iw0, iw1;
    for (int64_t b = 0; b < bc_size; ++b) {
        for (int64_t oh = 0; oh < in_height; oh++) {
            compute_source_index_and_lambda0<T>(ih0, ih1, oh, CachedInter);
            for (int64_t ow = 0; ow < in_width; ow++) {
                compute_source_index_and_lambda1<T>(iw0, iw1, ow, CachedInter);
                *(output_addr + ih0 * out_width + iw0) += CachedInter->h0lambda * CachedInter->w0lambda; /* i00 */
                *(output_addr + ih0 * out_width + iw1) += CachedInter->h0lambda * CachedInter->w1lambda; /* i01 */
                *(output_addr + ih1 * out_width + iw0) += CachedInter->h1lambda * CachedInter->w0lambda; /* i10 */
                *(output_addr + ih1 * out_width + iw1) += CachedInter->h1lambda * CachedInter->w1lambda; /* i11 */
            }
        }
        output_addr += out_hw_size;
    }
    return KERNEL_STATUS_OK;
}

uint32_t ResizeBilinearV2GradOriginCpuKernel::Compute(CpuKernelContext& ctx)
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
REGISTER_CPU_KERNEL(kResizeBilinearV2GradOrigin, ResizeBilinearV2GradOriginCpuKernel);
} // namespace aicpu
