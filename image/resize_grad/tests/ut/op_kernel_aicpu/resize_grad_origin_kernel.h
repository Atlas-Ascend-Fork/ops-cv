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

#ifndef AICPU_UT_RESIZE_GRAD_ORIGIN_KERNEL_H
#define AICPU_UT_RESIZE_GRAD_ORIGIN_KERNEL_H

#include "cpu_kernel.h"

namespace aicpu {
class ResizeGradOriginCpuKernel : public CpuKernel {
public:
    ResizeGradOriginCpuKernel() = default;
    ~ResizeGradOriginCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    uint32_t GetInputAndCheck(CpuKernelContext& ctx);

    uint32_t GetAttrAndCheck(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoLinearCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoNearestCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoBicubicCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoBicubicSameSizeCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoBicubicGeneralCompute(CpuKernelContext& ctx);

    std::vector<int64_t> original_size_;
    std::vector<int64_t> grads_shape_;
    std::string mode_ = "nearest";
    std::string nearest_mode_ = "round_prefer_floor";
    bool align_corners_ = false;
    int64_t batch_size_;
    int64_t channel_;
    int64_t channels_;
    int64_t in_height_;
    int64_t in_width_;
    int64_t out_height_;
    int64_t out_width_;
    int64_t out_hw_size_;
    int64_t in_hw_size_;
    size_t ndim_;
    size_t odim_;
    double scale_h_ = 0.;
    double scale_w_ = 0.;
    float cubic_coeff_a_ = -0.75;
};
} // namespace aicpu
#endif // AICPU_UT_RESIZE_GRAD_ORIGIN_KERNEL_H

#include <securec.h>
#include <vector>
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/kernel_util.h"

using namespace std;

namespace {
const char* kResizeGradOrigin = "ResizeGradOrigin";
const double kDoubleValue_one = 1.;
const double kDoubleValue_zero = 0.;
const int kIntValue_one = 1;
const int kIntValue_two = 2;
const int kIntValue_three = 3;
const int kIntValue_four = 4;
const int kIntValue_five = 5;
const int kIntValue_eight = 8;
const int kIndex_zero = 0;
const int kIndex_one = 1;
const int kIndex_two = 2;
const int kIndex_three = 3;
const int kIndex_four = 4;
const int kIndex_five = 5;
const int kIndex_six = 6;
const int kIndex_seven = 7;
const int kIndex_eight = 8;
const int kCoeffs_size = 4;
const float kCubic_Coeff_A_1 = -0.75;
const float kCubic_Coeff_A_2 = -0.5;

#define RESIZEGRAD_COMPUTE_CASE(DTYPE, TYPE, CTX)                  \
    case (DTYPE): {                                                \
        uint32_t result = DoCompute<TYPE>(CTX);                    \
        if (result != KERNEL_STATUS_OK) {                          \
            KERNEL_LOG_ERROR("ResizeGrad kernel compute failed."); \
            return result;                                         \
        }                                                          \
        break;                                                     \
    }

#define RESIZEGRAD_CHECK_CASE(DTYPE, TYPE, CTX)           \
    case (DTYPE): {                                       \
        uint32_t result = GetInputAndCheck<TYPE>(CTX);    \
        if (result != KERNEL_STATUS_OK) {                 \
            KERNEL_LOG_ERROR("GetInputAndCheck failed."); \
            return result;                                \
        }                                                 \
        break;                                            \
    }
} // namespace

namespace aicpu {
template <typename T>
static inline T area_pixel_compute_source_index(T scale, int64_t dst_index, bool align_corners, bool cubic)
{
    if (align_corners) {
        return scale * static_cast<T>(dst_index);
    } else {
        T src_idx = static_cast<T>(static_cast<double>(scale) * (static_cast<double>(dst_index) + 0.5) - 0.5);
        return (!cubic && src_idx < T(0)) ? T(0) : src_idx;
    }
}

// io_data include output_index, input_size, output_size
template <typename T>
static inline void compute_source_index_and_lambda(int64_t in_index[2], T lambda_data[2], T ratio,
                                                   std::vector<int64_t> io_data, bool align_corners)
{
    int64_t output_index = io_data[kIndex_zero];
    int64_t input_size = io_data[kIndex_one];
    int64_t output_size = io_data[kIndex_two];
    if (output_size == input_size) {
        // scale_factor = 1, simply copy
        in_index[0] = output_index;
        in_index[1] = output_index;
        lambda_data[0] = static_cast<T>(1);
        lambda_data[1] = static_cast<T>(0);
    } else {
        const T real_input_index = area_pixel_compute_source_index<T>(ratio, output_index, align_corners, false);
        in_index[0] = static_cast<int64_t>(real_input_index);
        int64_t offset = (in_index[0] < input_size - 1) ? 1 : 0;
        in_index[1] = in_index[0] + offset;
        lambda_data[1] = real_input_index - static_cast<T>(in_index[0]);
        lambda_data[0] = static_cast<T>(kDoubleValue_one) - lambda_data[1];
    }
}

template <typename T>
static inline T compute_scales_value(double scale, int64_t input_size, int64_t output_size)
{
    if (scale > kDoubleValue_zero) {
        if (scale == 0) {
            KERNEL_LOG_ERROR("scale could not be 0.");
        }
        return static_cast<T>(1.0 / scale);
    }
    if (output_size == 0) {
        KERNEL_LOG_ERROR("output_size could not be 0.");
    }
    return (static_cast<T>(input_size) / output_size);
}

template <typename T>
static inline T area_pixel_compute_scale(int64_t input_size, int64_t output_size, bool align_corners, double scale)
{
    if (align_corners) {
        if (output_size > 1) {
            return static_cast<T>(input_size - 1) / (output_size - 1);
        } else {
            return static_cast<T>(0);
        }
    } else {
        return compute_scales_value<T>(scale, input_size, output_size);
    }
}

static inline int64_t nearest_neighbor_compute_source_index(const float scale, int64_t dst_index, int64_t input_size,
                                                            const std::string& nearest_mode_t)
{
    if (nearest_mode_t == "round_prefer_ceil") {
        const int64_t src_index = std::min(static_cast<int64_t>(floorf(dst_index * scale + 0.5)), input_size - 1);
        return src_index;
    } else if (nearest_mode_t == "ceil") {
        const int64_t src_index = std::min(static_cast<int64_t>(ceilf(dst_index * scale)), input_size - 1);
        return src_index;
    } else if (nearest_mode_t == "floor") {
        const int64_t src_index = std::min(static_cast<int64_t>(floorf(dst_index * scale)), input_size - 1);
        return src_index;
    }
    const int64_t src_index = std::min(static_cast<int64_t>(ceilf(dst_index * scale - 0.5)), input_size - 1);
    return src_index;
}

static inline int64_t nearest_idx(int64_t output_index, int64_t input_size, int64_t output_size, double scales,
                                  const std::string& nearest_mode_t)
{
    if (output_size == input_size) {
        // scale_factor = 1, simply copy
        return output_index;
    } else if (output_size == kIntValue_two * input_size) {
        // scale_factor = 2, shift input index
        return output_index >> 1;
    } else {
        float scale = compute_scales_value<float>(scales, input_size, output_size);
        return nearest_neighbor_compute_source_index(scale, output_index, input_size, nearest_mode_t);
    }
}

template <typename T>
static inline T cubic_convolution1(T x, T A)
{
    return ((A + static_cast<T>(kIntValue_two)) * x - (A + static_cast<T>(kIntValue_three))) * x * x +
           static_cast<T>(kIntValue_one);
}

template <typename T>
static inline T cubic_convolution2(T x, T A)
{
    return ((A * x - static_cast<T>(kIntValue_five) * A) * x + static_cast<T>(kIntValue_eight) * A) * x -
           static_cast<T>(kIntValue_four) * A;
}

template <typename T>
static inline void get_cubic_upsample_coefficients(T coeffs[4], T t, float cubic_coeff_t)
{
    T A = static_cast<T>(cubic_coeff_t);

    T x1 = t;
    coeffs[kIndex_zero] = cubic_convolution2<T>(x1 + static_cast<T>(kDoubleValue_one), A);
    coeffs[kIndex_one] = cubic_convolution1<T>(x1, A);

    // opposite coefficients
    T x2 = static_cast<T>(kDoubleValue_one) - t;
    coeffs[kIndex_two] = cubic_convolution1<T>(x2, A);
    coeffs[kIndex_three] = cubic_convolution2<T>(x2 + static_cast<T>(kDoubleValue_one), A);
}

// data_temp include width, height, x, y
template <typename T>
static void upsample_increment_value_bounded(T* data, std::vector<int64_t> data_temp, T value)
{
    int64_t width = data_temp[kIndex_zero];
    int64_t height = data_temp[kIndex_one];
    int64_t x = data_temp[kIndex_two];
    int64_t y = data_temp[kIndex_three];
    int64_t access_x = std::max(std::min(x, width - 1), static_cast<int64_t>(0));
    int64_t access_y = std::max(std::min(y, height - 1), static_cast<int64_t>(0));
    data[access_y * width + access_x] += value;
}

uint32_t ResizeGradOriginCpuKernel::GetAttrAndCheck(CpuKernelContext& ctx)
{
    AttrValue* coordinate_transformation_mode_attr = ctx.GetAttr("coordinate_transformation_mode");
    KERNEL_CHECK_FALSE((coordinate_transformation_mode_attr != nullptr), KERNEL_STATUS_PARAM_INVALID,
                       "Get attr [coordinate_transformation_mode] failed.");
    std::string coordinate_transformation_mode = coordinate_transformation_mode_attr->GetString();
    if (coordinate_transformation_mode == "align_corners")
        align_corners_ = true;

    AttrValue* pattr_mode = ctx.GetAttr("mode");
    KERNEL_CHECK_FALSE((pattr_mode != nullptr), KERNEL_STATUS_PARAM_INVALID, "Get attr [mode] failed.");
    mode_ = pattr_mode->GetString();

    AttrValue* pattr_nearest_mode = ctx.GetAttr("nearest_mode");
    KERNEL_CHECK_FALSE((pattr_nearest_mode != nullptr), KERNEL_STATUS_PARAM_INVALID, "Get attr [nearest_mode] failed.");
    nearest_mode_ = pattr_nearest_mode->GetString();

    AttrValue* cubic_coeff_a_attr = ctx.GetAttr("cubic_coeff_a");
    KERNEL_CHECK_FALSE((cubic_coeff_a_attr != nullptr), KERNEL_STATUS_PARAM_INVALID,
                       "Get attr [cubic_coeff_a] failed.");
    cubic_coeff_a_ = cubic_coeff_a_attr->GetFloat();

    KERNEL_CHECK_FALSE((cubic_coeff_a_ == kCubic_Coeff_A_1 || cubic_coeff_a_ == kCubic_Coeff_A_2),
                       KERNEL_STATUS_PARAM_INVALID, "Value of cubic_coeff_a must be -0.75 or -0.5, but got[%f].",
                       cubic_coeff_a_);

    if (mode_ == "nearest" || mode_ == "linear") {
        KERNEL_CHECK_FALSE((ndim_ == kIntValue_four && grads_shape_[ndim_ - kIntValue_two] == 1),
                           KERNEL_STATUS_PARAM_INVALID, "Dim of grads must be 4, but got[%zu].And grads[2] must be 1.",
                           ndim_);
        KERNEL_CHECK_FALSE((odim_ == kIntValue_four && original_size_[ndim_ - kIntValue_two] == 1),
                           KERNEL_STATUS_PARAM_INVALID,
                           "Length of original_size must be 4, but got[%zu].And "
                           "original_size[2] must be 1.",
                           odim_);
        return KERNEL_STATUS_OK;
    } else if (mode_ == "cubic") {
        KERNEL_CHECK_FALSE((ndim_ == kIntValue_four), KERNEL_STATUS_PARAM_INVALID,
                           "Dim of grads must be 4, but got[%zu].", ndim_);
        KERNEL_CHECK_FALSE((odim_ == kIntValue_four), KERNEL_STATUS_PARAM_INVALID,
                           "Length of original_size must be 4, but got[%zu].", odim_);
        return KERNEL_STATUS_OK;
    }
    return KERNEL_STATUS_PARAM_INVALID;
}

template <typename T>
uint32_t ResizeGradOriginCpuKernel::GetInputAndCheck(CpuKernelContext& ctx)
{
    Tensor* grads_tensor = ctx.Input(0);
    Tensor* scales_tensor = ctx.Input(2);
    Tensor* original_size_tensor = ctx.Input(3);
    KERNEL_CHECK_NULLPTR((grads_tensor), KERNEL_STATUS_PARAM_INVALID, "Input grads is nullptr");
    KERNEL_CHECK_NULLPTR((scales_tensor), KERNEL_STATUS_PARAM_INVALID, "Input scales is nullptr");
    KERNEL_CHECK_NULLPTR((original_size_tensor), KERNEL_STATUS_PARAM_INVALID, "Input sizes is nullptr");
    KERNEL_CHECK_NULLPTR(grads_tensor->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get input [grads] data failed.")

    grads_shape_ = grads_tensor->GetTensorShape()->GetDimSizes();
    ndim_ = grads_shape_.size();

    if (original_size_tensor->GetData() != nullptr) {
        T* original_size_list = (T*)original_size_tensor->GetData();
        size_t original_size_dim = original_size_tensor->GetDataSize() / static_cast<size_t>(sizeof(T));
        for (size_t i = 0; i < original_size_dim; i++) {
            KERNEL_CHECK_FALSE((original_size_list[i] != 0), KERNEL_STATUS_PARAM_INVALID, "The size can not be 0.");
            original_size_.push_back(static_cast<int64_t>(original_size_list[i]));
        }
        if (scales_tensor->GetData() != nullptr) {
            float* scales = (float*)scales_tensor->GetData();
            scale_h_ = static_cast<double>(scales[ndim_ - kIntValue_two]);
            scale_w_ = static_cast<double>(scales[ndim_ - 1]);
        }
    } else if (scales_tensor->GetData() != nullptr) {
        auto scales_num = scales_tensor->GetDataSize() / sizeof(float);
        KERNEL_CHECK_FALSE((scales_num == ndim_), KERNEL_STATUS_PARAM_INVALID,
                           "The scale must array along each dimension.");
        float* scales = (float*)scales_tensor->GetData();
        for (size_t i = 0; i < ndim_; i++) {
            KERNEL_CHECK_FALSE((scales[i] != 0), KERNEL_STATUS_PARAM_INVALID, "The scale can not be 0.");
            auto size_temp = static_cast<int64_t>(static_cast<float>(grads_shape_[i]) / scales[i]);
            original_size_.push_back(size_temp);
        }
        scale_h_ = static_cast<double>(grads_shape_[ndim_ - kIntValue_two]) /
                   static_cast<double>(original_size_[ndim_ - kIntValue_two]);
        scale_w_ = static_cast<double>(grads_shape_[ndim_ - 1]) / static_cast<double>(original_size_[ndim_ - 1]);
    } else {
        KERNEL_LOG_ERROR("ResizeGrad op can not get size or scales.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    odim_ = original_size_.size();
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeGradOriginCpuKernel::DoLinearCompute(CpuKernelContext& ctx)
{
    auto grad_output = ctx.Output(0);
    auto grad_input = ctx.Input(0);
    KERNEL_CHECK_FALSE((grad_input->GetDataType() == grad_output->GetDataType()), KERNEL_STATUS_PARAM_INVALID,
                       "dtype of input and output must be same.");
    auto grad_input_data = reinterpret_cast<T*>(grad_input->GetData());
    auto grad_output_data = reinterpret_cast<T*>(grad_output->GetData());
    auto ret = BiggerMemSet(grad_output_data, grad_output->GetDataSize(), 0, grad_output->GetDataSize());
    KERNEL_CHECK_FALSE((ret == true), ret, "Output buffer memset failed, ret: [%d].", ret);

    auto loop1d = [&](int64_t start, int64_t end) {
        const T width_scale = area_pixel_compute_scale<T>(out_width_, in_width_, align_corners_, scale_w_);
        int64_t iw0, iw1;
        T w0lambda, w1lambda;
        int64_t in_index[2];
        T lambda_data[2];
        for (int64_t c = start; c < end; c++) {
            for (int64_t ow = 0; ow < in_width_; ow++) {
                std::vector<int64_t> io_data = {ow, out_width_, in_width_};
                compute_source_index_and_lambda(in_index, lambda_data, width_scale, io_data, align_corners_);
                iw0 = in_index[0];
                iw1 = in_index[1];
                w0lambda = lambda_data[0];
                w1lambda = lambda_data[1];
                T grad_input_value = grad_input_data[c * in_hw_size_ + ow];
                grad_output_data[c * out_width_ + iw0] += w0lambda * grad_input_value;
                grad_output_data[c * out_width_ + iw1] += w1lambda * grad_input_value;
            }
        }
    };
    int64_t kMaxCoreNum = std::max(static_cast<uint32_t>(1), aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
    kMaxCoreNum = kMaxCoreNum > channels_ ? channels_ : kMaxCoreNum;
    if (kMaxCoreNum == 0) {
        KERNEL_LOG_ERROR("kMaxCoreNum could not be 0.");
    }
    if (odim_ == kIntValue_four && original_size_[kFormatNCHWIndexH] == 1) {
        // upsample linear 1d
        KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, channels_, channels_ / kMaxCoreNum, loop1d),
                            "ResizeGrad Linear Compute failed.")
    } else {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeGradOriginCpuKernel::DoNearestCompute(CpuKernelContext& ctx)
{
    auto grad_output = ctx.Output(0);
    auto grad_input = ctx.Input(0);
    KERNEL_CHECK_FALSE((grad_input->GetDataType() == grad_output->GetDataType()), KERNEL_STATUS_PARAM_INVALID,
                       "dtype of input and output must be same.");

    auto grad_input_data = reinterpret_cast<T*>(grad_input->GetData());
    auto grad_output_data = reinterpret_cast<T*>(grad_output->GetData());

    auto ret = BiggerMemSet(grad_output_data, grad_output->GetDataSize(), 0, grad_output->GetDataSize());
    KERNEL_CHECK_FALSE((ret == true), ret, "Output buffer memset failed, ret: [%d].", ret);

    auto loop1d = [&](int64_t start, int64_t end) {
        for (int64_t c = start; c < end; c++) {
            for (int64_t iw = 0; iw < in_width_; iw++) {
                int64_t ow = nearest_idx(iw, out_width_, in_width_, scale_w_, nearest_mode_);
                int64_t output_offset = c * out_hw_size_ + ow;
                int64_t input_offset = c * in_hw_size_ + iw;
                grad_output_data[output_offset] += grad_input_data[input_offset];
            }
        }
    };

    int64_t kMaxCoreNum = std::max(static_cast<uint32_t>(1), aicpu::CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);
    kMaxCoreNum = kMaxCoreNum > channels_ ? channels_ : kMaxCoreNum;
    if (kMaxCoreNum == 0) {
        KERNEL_LOG_ERROR("kMaxCoreNum could not be 0.");
    }
    if (odim_ == kIntValue_four && original_size_[kFormatNCHWIndexH] == 1) {
        // upsample nearest 1d
        KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, channels_, channels_ / kMaxCoreNum, loop1d),
                            "ResizeGrad Nearest Compute failed.")
    } else {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeGradOriginCpuKernel::DoBicubicSameSizeCompute(CpuKernelContext& ctx)
{
    auto idata = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto odata = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    auto ret = BiggerMemSet(odata, ctx.Output(0)->GetDataSize(), 0, ctx.Output(0)->GetDataSize());
    KERNEL_CHECK_FALSE((ret == true), ret, "Output buffer memset failed, ret: [%d].", ret);
    for (int64_t input_y = 0; input_y < in_height_; input_y++) {
        for (int64_t input_x = 0; input_x < in_width_; input_x++) {
            T* in = &idata[input_y * in_width_ + input_x];
            T* out = &odata[input_y * out_width_ + input_x];
            for (int64_t c = 0; c < channels_; c++) {
                (void)c; // Suppress unused variable warning
                out[0] = in[0];
                in += in_hw_size_;
                out += out_hw_size_;
            }
        }
    }
    return KERNEL_STATUS_OK;
}

// xyhw_data include channels, in_width, out_width, in_height, out_height,
// output_x, output_y, input_x, input_y t_xy_data include t_x, t_y
template <typename T>
static void bicubic_general_compute_helper(T* in, T* out, std::vector<int64_t> xyhw_data, float cubic_coeff_a,
                                           std::vector<T> t_xy_data)
{
    T x_coeffs[4];
    T y_coeffs[4];

    int64_t channels = xyhw_data[kIndex_zero];
    int64_t in_width = xyhw_data[kIndex_one];
    int64_t out_width = xyhw_data[kIndex_two];
    int64_t in_height = xyhw_data[kIndex_three];
    int64_t out_height = xyhw_data[kIndex_four];
    int64_t output_x = xyhw_data[kIndex_five];
    int64_t output_y = xyhw_data[kIndex_six];
    int64_t input_x = xyhw_data[kIndex_seven];
    int64_t input_y = xyhw_data[kIndex_eight];

    get_cubic_upsample_coefficients<T>(x_coeffs, t_xy_data[0], cubic_coeff_a);
    get_cubic_upsample_coefficients<T>(y_coeffs, t_xy_data[1], cubic_coeff_a);

    for (int64_t c = 0; c < channels; c++) {
        (void)c; // Suppress unused variable warning
        T in_value = in[input_y * in_width + input_x];
        for (int64_t i = 0; i < kCoeffs_size; i++) {
            for (int64_t j = 0; j < kCoeffs_size; j++) {
                std::vector<int64_t> data_temp = {out_width, out_height, output_x - 1 + i, output_y - 1 + j};
                upsample_increment_value_bounded<T>(out, data_temp, in_value * y_coeffs[j] * x_coeffs[i]);
            }
        }
        in += in_width * in_height;
        out += out_width * out_height;
    }
}

template <typename T>
uint32_t ResizeGradOriginCpuKernel::DoBicubicGeneralCompute(CpuKernelContext& ctx)
{
    auto idata = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto odata = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    auto ret = BiggerMemSet(odata, ctx.Output(0)->GetDataSize(), 0, ctx.Output(0)->GetDataSize());
    KERNEL_CHECK_FALSE((ret == true), ret, "Output buffer memset failed, ret: [%d].", ret);
    const T height_scale = area_pixel_compute_scale<T>(out_height_, in_height_, align_corners_, scale_h_);
    const T width_scale = area_pixel_compute_scale<T>(out_width_, in_width_, align_corners_, scale_w_);
    for (int64_t input_y = 0; input_y < in_height_; input_y++) {
        for (int64_t input_x = 0; input_x < in_width_; input_x++) {
            T* in = idata;
            T* out = odata;

            const T real_x = area_pixel_compute_source_index(width_scale, input_x, align_corners_, true);
            int64_t output_x = static_cast<int64_t>(floorf(static_cast<float>(real_x)));
            T t_x = real_x - static_cast<T>(output_x);

            const T real_y = area_pixel_compute_source_index(height_scale, input_y, align_corners_, true);
            int64_t output_y = static_cast<int64_t>(floorf(static_cast<float>(real_y)));
            T t_y = real_y - static_cast<T>(output_y);

            std::vector<int64_t> xyhw_data = {channels_, in_width_, out_width_, in_height_, out_height_,
                                              output_x,  output_y,  input_x,    input_y};

            std::vector<T> t_xy_data = {t_x, t_y};

            bicubic_general_compute_helper(in, out, xyhw_data, cubic_coeff_a_, t_xy_data);
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeGradOriginCpuKernel::DoBicubicCompute(CpuKernelContext& ctx)
{
    KERNEL_CHECK_FALSE((ctx.Input(0)->GetDataType() == ctx.Output(0)->GetDataType()), KERNEL_STATUS_PARAM_INVALID,
                       "dtype of input and output must be same.");

    // Special case: input/output same size, just copy
    if (in_height_ == out_height_ && in_width_ == out_width_) {
        uint32_t res = DoBicubicSameSizeCompute<T>(ctx);
        KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), res, "DoBicubicSameSizeCompute failed.");
        return KERNEL_STATUS_OK;
    } else {
        uint32_t res = DoBicubicGeneralCompute<T>(ctx);
        KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), res, "DoBicubicGeneralCompute failed.");
        return KERNEL_STATUS_OK;
    }
    return KERNEL_STATUS_PARAM_INVALID;
}

template <typename T>
uint32_t ResizeGradOriginCpuKernel::DoCompute(CpuKernelContext& ctx)
{
    batch_size_ = original_size_[0];
    channel_ = original_size_[1];
    channels_ = batch_size_ * channel_;
    in_height_ = (ndim_ >= kIntValue_four) ? grads_shape_[ndim_ - kIntValue_two] : 1;
    in_width_ = grads_shape_[ndim_ - 1];
    out_height_ = (ndim_ >= kIntValue_four) ? original_size_[ndim_ - kIntValue_two] : 1;
    out_width_ = original_size_[ndim_ - 1];
    out_hw_size_ = out_height_ * out_width_;
    in_hw_size_ = in_height_ * in_width_;
    if (mode_ == "linear") {
        return DoLinearCompute<T>(ctx);
    } else if (mode_ == "nearest") {
        return DoNearestCompute<T>(ctx);
    } else if (mode_ == "cubic") {
        return DoBicubicCompute<T>(ctx);
    } else {
        KERNEL_LOG_ERROR("ResizeGrad op kernel mode [%s] not support.", mode_.c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_PARAM_INVALID;
}

uint32_t ResizeGradOriginCpuKernel::Compute(CpuKernelContext& ctx)
{
    Tensor* size_tensor = ctx.Input(3);
    KERNEL_CHECK_NULLPTR(size_tensor, KERNEL_STATUS_PARAM_INVALID, "Input size is nullptr");
    auto size_dtype = size_tensor->GetDataType();
    switch (size_dtype) {
        RESIZEGRAD_CHECK_CASE(DT_INT32, int32_t, ctx)
        RESIZEGRAD_CHECK_CASE(DT_INT64, int64_t, ctx)
        default:
            KERNEL_LOG_ERROR("original size data type [%s] not support.", DTypeStr(size_dtype).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    KERNEL_HANDLE_ERROR(GetAttrAndCheck(ctx), "ResizeGrad check attr failed.");
    auto data_type = ctx.Input(0)->GetDataType();
    if (mode_ == "nearest") {
        switch (data_type) {
            RESIZEGRAD_COMPUTE_CASE(DT_INT8, int8_t, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_INT16, int16_t, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_INT32, int32_t, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_INT64, int64_t, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_FLOAT, float, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_DOUBLE, double, ctx)
            default:
                KERNEL_LOG_ERROR("ResizeGrad Nearest op kernel data type [%s] not support.",
                                 DTypeStr(data_type).c_str());
                return KERNEL_STATUS_PARAM_INVALID;
        }
    } else {
        switch (data_type) {
            RESIZEGRAD_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_FLOAT, float, ctx)
            RESIZEGRAD_COMPUTE_CASE(DT_DOUBLE, double, ctx)
            default:
                KERNEL_LOG_ERROR("ResizeGrad op kernel data type [%s] not support.", DTypeStr(data_type).c_str());
                return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kResizeGradOrigin, ResizeGradOriginCpuKernel);
} // namespace aicpu
