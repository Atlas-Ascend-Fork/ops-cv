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

#ifndef AICPU_UT_RESIZE_ORIGIN_KERNEL_H
#define AICPU_UT_RESIZE_ORIGIN_KERNEL_H

#include <string>

#include "Eigen/Core"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/kernel_util.h"

namespace aicpu {
class ResizeOriginCpuKernel : public CpuKernel {
public:
    ResizeOriginCpuKernel() = default;
    ~ResizeOriginCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t GetInputAndCheckValid(CpuKernelContext& ctx);

    uint32_t GetAttrAndCheckValid(CpuKernelContext& ctx);

    uint32_t DoInit(CpuKernelContext& ctx);

    uint32_t CheckAndInit(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoComputeByNearest(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoComputeByLinear(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoComputeByBiCubic(CpuKernelContext& ctx);

    template <typename T>
    uint32_t BiCubicInnerCompute(CpuKernelContext& ctx);

    std::string mode;

    std::vector<int64_t> x_dim_sizes_;
    std::vector<int64_t> y_dim_sizes_;

    size_t batch_size_;
    size_t channel_;
    size_t bc_;
    size_t in_height_;
    size_t in_width_;
    size_t out_height_;
    size_t out_width_;

    int64_t input_num_;
    int64_t output_num_;
    size_t out_hw_size_;
    size_t in_hw_size_;
    size_t bhwc_size_;

    bool align_corners_ = false;
    float cubic_coeff_a_ = -0.75;
    float height_scale_ = 0;
    float width_scale_ = 0;

    float scales_h_ = 0;
    float scales_w_ = 0;
};
} // namespace aicpu
#endif // AICPU_UT_RESIZE_ORIGIN_KERNEL_H

#include <cmath>
#include <iostream>
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "math.h"

namespace {
const char* kResizeOrigin = "ResizeOrigin";
constexpr int64_t GRAIN_SIZE = 32768;
const float CUBIC_COEFF_A_1 = -0.75;
const float CUBIC_COEFF_A_2 = -0.5;
const float ROUND = 0.5;
const float CUBIC_TYPE_1 = 1.0;
const float CUBIC_TYPE_2 = 2.0;
const int CUBIC_PARAM_1 = 1.0;
const int CUBIC_PARAM_2 = 2;
const int CUBIC_PARAM_3 = 3.0;
const int CUBIC_POW_2 = 2;
const int CUBIC_POW_3 = 3;
const int CUBIC_PARAM_4 = 4;
const int CUBIC_PARAM_5 = 5;
const int CUBIC_PARAM_8 = 8;
const float CUBIC_DEFAULT_RESULT = 0.0;
const int ONE_LOOP = 1;
const int INPUT_OUTPUT_SIZE = 4;
const int NCHW_N = 0;
const int NCHW_C = 1;
const int NCHW_H = 2;
const int NCHW_W = 3;

struct CachedInterpolation {
    int64_t lower; // Lower source index used in the interpolation
    int64_t upper; // Upper source index used in the interpolation
    float lerp;
};

struct CachedInterpolationCubic {
    int64_t lowest; // Lowest source index used in the interpolation
    int64_t lower;  // Lower source index used in the interpolation
    int64_t upper;  // Upper source index used in the interpolation
    int64_t uppest; // Uppest source index used in the interpolation
    float lerp;
};

#define RESIZE_COMPUTE_CASE(DTYPE, TYPE, CTX) \
    case (DTYPE): {                           \
        res = DoComputeByNearest<TYPE>(ctx);  \
        break;                                \
    }
} // namespace

namespace aicpu {
static float compute_by_scales(float scale, size_t in_size, size_t out_size)
{
    if (scale > 0) {
        if (scale == 0) {
            KERNEL_LOG_ERROR("scale could not be 0.");
        }
        return static_cast<float>(1.0 / scale);
    }
    if (out_size == 0) {
        KERNEL_LOG_ERROR("output_size could not be 0.");
    }
    return (in_size / static_cast<float>(out_size));
}

static float ComputeScale(size_t in_size, size_t out_size, bool align_corners_, float scale)
{
    if (align_corners_) {
        if (out_size > 1) {
            return (in_size - 1) / static_cast<float>(out_size - 1);
        } else {
            return static_cast<float>(0);
        }
    } else {
        return compute_by_scales(scale, in_size, out_size);
    }
}

static float ScaleIndex(const int x, const float scale, bool align_corners_)
{
    if (align_corners_) {
        return static_cast<float>(x) * scale;
    } else {
        return (static_cast<float>(x) + ROUND) * scale - ROUND;
    }
}

static float ScaleIndexByNearest(const int x, const float scale) { return static_cast<float>(x) * scale; }

// Nearest ComputeInterpolationWeights
static void ComputeInterpolationWeightsByNearest(const size_t out_size, const size_t in_size, const float scale,
                                                 CachedInterpolation* interpolation)
{
    interpolation[out_size].lower = 0;
    interpolation[out_size].upper = 0;
    for (size_t i = 0; i <= out_size - 1; ++i) {
        const float in = ScaleIndexByNearest(i, scale);
        const float in_f = std::floor(in);
        interpolation[i].lower = (in_f > 0) ? static_cast<size_t>(in_f) : 0;
        interpolation[i].upper = std::min(static_cast<size_t>(std::ceil(in)), in_size - 1);
        interpolation[i].lerp = in - in_f;
    }
}

// Linear ComputeInterpolationWeights
static void ComputeInterpolationWeightsByLinear(const size_t out_size, const size_t in_size, const float scale,
                                                bool align_corners_, CachedInterpolation* interpolation)
{
    interpolation[out_size].lower = 0;
    interpolation[out_size].upper = 0;
    for (size_t i = 0; i <= out_size - 1; ++i) {
        const float in = ScaleIndex(i, scale, align_corners_);
        const float in_f = std::floor(in);
        interpolation[i].lower = (in_f > 0) ? static_cast<size_t>(in_f) : 0;
        interpolation[i].upper = std::min(static_cast<size_t>(std::ceil(in)), in_size - 1);
        interpolation[i].lerp = in - in_f;
    }
}

// Cubic ComputeInterpolationWeights
static void ComputeInterpolationWeightsByCubic(const size_t out_size, const size_t in_size, const float scale,
                                               bool align_corners_, CachedInterpolationCubic* interpolation)
{
    interpolation[out_size].lowest = 0;
    interpolation[out_size].lower = 0;
    interpolation[out_size].upper = 0;
    interpolation[out_size].uppest = 0;
    for (size_t i = 0; i <= out_size - 1; ++i) {
        const float in = ScaleIndex(i, scale, align_corners_);
        const float in_f = std::floor(in);
        const float in_c = std::ceil(in);
        interpolation[i].lowest = (in_f - 1 > 0) ? static_cast<size_t>(in_f - 1) : 0;
        interpolation[i].lower = (in_f > 0) ? static_cast<size_t>(in_f) : 0;
        interpolation[i].upper = (in_c < in_size - 1) ? static_cast<size_t>(in_c) : in_size - 1;
        interpolation[i].uppest = (in_c + 1 < in_size - 1) ? static_cast<size_t>(in_c + 1) : in_size - 1;
        interpolation[i].lerp = in - in_f;
    }
}

// data[4] = {top_left, top_right, bottom_left, bottom_right}
template <typename T>
static inline T ComputeLerpByNearest(T* data, float x_lerp, float y_lerp, const std::string& nearest_mode)
{
    T top_left = data[0];
    T top_right = data[1];
    T bottom_left = data[2];
    T bottom_right = data[3];
    T top;
    T bottom;
    if (nearest_mode == "round_prefer_floor") {
        top = (x_lerp > ROUND) ? top_right : top_left;
        bottom = (x_lerp > ROUND) ? bottom_right : bottom_left;
        return (y_lerp > ROUND) ? bottom : top;
    } else if (nearest_mode == "round_prefer_ceil") {
        top = (x_lerp >= ROUND) ? top_right : top_left;
        bottom = (x_lerp >= ROUND) ? bottom_right : bottom_left;
        return (y_lerp >= ROUND) ? bottom : top;
    } else if (nearest_mode == "ceil") {
        return bottom_right;
    } else {
        return top_left;
    }
}

// data[4] = {top_left, top_right, bottom_left, bottom_right}
template <typename T>
static inline T ComputeLerpByBiLinear(T* data, float x_lerp, float y_lerp)
{
    float top_left = static_cast<float>(data[0]);
    float top_right = static_cast<float>(data[1]);
    float bottom_left = static_cast<float>(data[2]);
    float bottom_right = static_cast<float>(data[3]);
    float top = top_left + (top_right - top_left) * x_lerp;
    float bottom = bottom_left + (bottom_right - bottom_left) * x_lerp;
    return static_cast<T>(top + (bottom - top) * y_lerp);
}

static float GetBiCubicWeight(float lerp, float a)
{
    if (lerp <= CUBIC_TYPE_1) {
        return ((a + CUBIC_PARAM_2) * lerp - (a + CUBIC_PARAM_3)) * lerp * lerp + CUBIC_PARAM_1;
    } else if (lerp < CUBIC_TYPE_2) {
        return ((a * lerp - CUBIC_PARAM_5 * a) * lerp + CUBIC_PARAM_8 * a) * lerp - CUBIC_PARAM_4 * a;
    } else {
        return CUBIC_DEFAULT_RESULT;
    }
}

// data[16]
template <typename T>
static inline T ComputeLerpByBiCubic(T* data, float x_lerp, float y_lerp, float a)
{
    float w_x_0 = GetBiCubicWeight(1 + x_lerp, a);
    float w_x_1 = GetBiCubicWeight(x_lerp, a);
    float w_x_2 = GetBiCubicWeight(1 - x_lerp, a);
    float w_x_3 = GetBiCubicWeight(2 - x_lerp, a);

    float w_y_0 = GetBiCubicWeight(1 + y_lerp, a);
    float w_y_1 = GetBiCubicWeight(y_lerp, a);
    float w_y_2 = GetBiCubicWeight(1 - y_lerp, a);
    float w_y_3 = GetBiCubicWeight(2 - y_lerp, a);

    float result = static_cast<float>(data[0]) * w_y_0 * w_x_0 + static_cast<float>(data[1]) * w_y_0 * w_x_1 +
                   static_cast<float>(data[2]) * w_y_0 * w_x_2 + static_cast<float>(data[3]) * w_y_0 * w_x_3 +
                   static_cast<float>(data[4]) * w_y_1 * w_x_0 + static_cast<float>(data[5]) * w_y_1 * w_x_1 +
                   static_cast<float>(data[6]) * w_y_1 * w_x_2 + static_cast<float>(data[7]) * w_y_1 * w_x_3 +
                   static_cast<float>(data[8]) * w_y_2 * w_x_0 + static_cast<float>(data[9]) * w_y_2 * w_x_1 +
                   static_cast<float>(data[10]) * w_y_2 * w_x_2 + static_cast<float>(data[11]) * w_y_2 * w_x_3 +
                   static_cast<float>(data[12]) * w_y_3 * w_x_0 + static_cast<float>(data[13]) * w_y_3 * w_x_1 +
                   static_cast<float>(data[14]) * w_y_3 * w_x_2 + static_cast<float>(data[15]) * w_y_3 * w_x_3;
    return static_cast<T>(result);
}

// GetInputAndCheckValid
uint32_t ResizeOriginCpuKernel::GetInputAndCheckValid(CpuKernelContext& ctx)
{
    Tensor* x = ctx.Input(0);
    Tensor* y = ctx.Output(0);
    Tensor* sizes = ctx.Input(3);

    KERNEL_CHECK_FALSE((x != nullptr), KERNEL_STATUS_PARAM_INVALID, "Input x is nullptr");
    KERNEL_CHECK_FALSE((y != nullptr), KERNEL_STATUS_PARAM_INVALID, "Output y is nullptr");
    KERNEL_CHECK_FALSE((sizes != nullptr), KERNEL_STATUS_PARAM_INVALID, "Input sizes is nullptr");

    x_dim_sizes_ = x->GetTensorShape()->GetDimSizes();
    y_dim_sizes_ = y->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE((x_dim_sizes_.size() == INPUT_OUTPUT_SIZE), KERNEL_STATUS_PARAM_INVALID,
                       "Dim of input[0] must be 4, but got[%zu].", x_dim_sizes_.size());
    KERNEL_CHECK_FALSE((y_dim_sizes_.size() == INPUT_OUTPUT_SIZE), KERNEL_STATUS_PARAM_INVALID,
                       "Dim of output[0] must be 4, but got[%zu].", y_dim_sizes_.size());

    auto input_data_type = static_cast<DataType>(x->GetDataType());
    auto output_data_type = static_cast<DataType>(y->GetDataType());
    auto sizes_data_type = static_cast<DataType>(sizes->GetDataType());
    KERNEL_CHECK_FALSE((input_data_type == output_data_type), KERNEL_STATUS_PARAM_INVALID,
                       "Input data type[%s] and output data type[%s] are not same.", DTypeStr(input_data_type).c_str(),
                       DTypeStr(output_data_type).c_str());

    KERNEL_CHECK_FALSE((sizes_data_type == DT_INT64 || sizes_data_type == DT_INT32), KERNEL_STATUS_PARAM_INVALID,
                       "sizes type must be DT_INT64 or DT_INT32");

    auto input_date_formate = x->GetTensorShape()->GetFormat();
    KERNEL_CHECK_FALSE((input_date_formate == FORMAT_NCHW), KERNEL_STATUS_PARAM_INVALID,
                       "Input data format must be NCHW, but got[%d].", input_date_formate);
    auto output_date_formate = y->GetTensorShape()->GetFormat();
    KERNEL_CHECK_FALSE((input_date_formate == output_date_formate), KERNEL_STATUS_PARAM_INVALID,
                       "Input data format[%d] and output data format[%d] are not same.", input_date_formate,
                       output_date_formate);

    return KERNEL_STATUS_OK;
}

// GetAttrAndCheckValid
uint32_t ResizeOriginCpuKernel::GetAttrAndCheckValid(CpuKernelContext& ctx)
{
    std::string coordinate_transformation_mode = (ctx.GetAttr("coordinate_transformation_mode") == nullptr) ?
                                                     "pytorch_half_pixel" :
                                                     ctx.GetAttr("coordinate_transformation_mode")->GetString();
    if (coordinate_transformation_mode == "pytorch_half_pixel") {
        align_corners_ = false;
    } else if (coordinate_transformation_mode == "align_corners") {
        align_corners_ = true;
    } else {
        KERNEL_LOG_ERROR("Error coordinate_transformation_mode");
        return KERNEL_STATUS_PARAM_INVALID;
    }

    mode = (ctx.GetAttr("mode") == nullptr) ? "nearest" : ctx.GetAttr("mode")->GetString();

    KERNEL_CHECK_FALSE((mode == "nearest" || mode == "linear" || mode == "cubic"), KERNEL_STATUS_PARAM_INVALID,
                       "Error mode.");

    if (mode == "cubic") {
        float a = (ctx.GetAttr("cubic_coeff_a") == nullptr) ? CUBIC_COEFF_A_1 :
                                                              ctx.GetAttr("cubic_coeff_a")->GetFloat();
        if (a == CUBIC_COEFF_A_1) {
            cubic_coeff_a_ = CUBIC_COEFF_A_1;
        } else if (a == CUBIC_COEFF_A_2) {
            cubic_coeff_a_ = CUBIC_COEFF_A_2;
        } else {
            KERNEL_LOG_ERROR("Error cubic_coeff_a");
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }

    return KERNEL_STATUS_OK;
}

// DoInit
uint32_t ResizeOriginCpuKernel::DoInit(CpuKernelContext& ctx)
{
    Tensor* x = ctx.Input(0);
    Tensor* y = ctx.Output(0);
    Tensor* sizes = ctx.Input(3);

    x_dim_sizes_ = x->GetTensorShape()->GetDimSizes();
    auto sizes_dtype = static_cast<DataType>(ctx.Input(3)->GetDataType());
    std::vector<int64_t> sizes_v;

    if (sizes_dtype == DT_INT64) {
        int64_t* sizes_list = reinterpret_cast<int64_t*>(sizes->GetData());
        size_t sizes_dim = sizes->GetDataSize() / static_cast<size_t>(sizeof(int64_t));
        for (size_t i = 0; i < sizes_dim; i++) {
            sizes_v.push_back(sizes_list[i]);
        }
    } else if (sizes_dtype == DT_INT32) {
        int32_t* sizes_list = reinterpret_cast<int32_t*>(sizes->GetData());
        size_t sizes_dim = sizes->GetDataSize() / static_cast<size_t>(sizeof(int32_t));
        for (size_t i = 0; i < sizes_dim; i++) {
            sizes_v.push_back(static_cast<int64_t>(sizes_list[i]));
        }
    }

    batch_size_ = x_dim_sizes_[NCHW_N];
    channel_ = x_dim_sizes_[NCHW_C];
    bc_ = batch_size_ * channel_;
    in_height_ = x_dim_sizes_[NCHW_H];
    in_width_ = x_dim_sizes_[NCHW_W];
    out_height_ = sizes_v[NCHW_H];
    out_width_ = sizes_v[NCHW_W];
    const int64_t SIZE_BOUNDARY = 100000;
    KERNEL_CHECK_FALSE((out_height_ > 0 && out_height_ < SIZE_BOUNDARY), KERNEL_STATUS_PARAM_INVALID,
                       "new height can not be 0, but got [%zu].", out_height_);

    KERNEL_CHECK_FALSE((out_width_ > 0 && out_width_ < SIZE_BOUNDARY), KERNEL_STATUS_PARAM_INVALID,
                       "new width can not be 0, but got [%zu].", out_width_);

    out_hw_size_ = out_height_ * out_width_;
    in_hw_size_ = in_height_ * in_width_;
    bhwc_size_ = in_hw_size_ * channel_ * batch_size_;

    height_scale_ = ComputeScale(in_height_, out_height_, align_corners_, 0);
    width_scale_ = ComputeScale(in_width_, out_width_, align_corners_, 0);

    input_num_ = x->NumElements();
    output_num_ = y->NumElements();

    return KERNEL_STATUS_OK;
}

// Check and Init
uint32_t ResizeOriginCpuKernel::CheckAndInit(CpuKernelContext& ctx)
{
    uint32_t res = GetInputAndCheckValid(ctx);
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "GetInputAndCheckValid process failed");

    res = GetAttrAndCheckValid(ctx);
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "GetAttrAndCheckValid process failed");

    res = DoInit(ctx);
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "DoInit process failed");

    return KERNEL_STATUS_OK;
}

// Compute
uint32_t ResizeOriginCpuKernel::Compute(CpuKernelContext& ctx)
{
    uint32_t res = CheckAndInit(ctx);
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "CheckAndInit process failed");

    DataType input_data_type = ctx.Input(0)->GetDataType();
    if (mode == "nearest") {
        switch (input_data_type) {
            RESIZE_COMPUTE_CASE(DT_INT8, int8_t, ctx);
            RESIZE_COMPUTE_CASE(DT_INT16, int16_t, ctx)
            RESIZE_COMPUTE_CASE(DT_INT32, int32_t, ctx)
            RESIZE_COMPUTE_CASE(DT_INT64, int64_t, ctx)
            RESIZE_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
            RESIZE_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
            RESIZE_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
            RESIZE_COMPUTE_CASE(DT_FLOAT, float, ctx)
            RESIZE_COMPUTE_CASE(DT_DOUBLE, double, ctx)
            default:
                KERNEL_LOG_ERROR("Resize op doesn't support this input tensor type");
                return KERNEL_STATUS_PARAM_INVALID;
        }
    } else if (mode == "linear") {
        if (input_data_type == DT_INT8 || input_data_type == DT_INT16 || input_data_type == DT_INT32 ||
            input_data_type == DT_INT64 || input_data_type == DT_UINT8) {
            KERNEL_LOG_ERROR("Linear mode doesn't support input tensor types: [%s]", DTypeStr(input_data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
        } else if (input_data_type == DT_FLOAT) {
            res = DoComputeByLinear<float>(ctx);
        } else if (input_data_type == DT_FLOAT16) {
            res = DoComputeByLinear<Eigen::half>(ctx);
        } else if (input_data_type == DT_DOUBLE) {
            res = DoComputeByLinear<double>(ctx);
        } else {
            KERNEL_LOG_ERROR("Resize by linear doesn't support this input type");
            return KERNEL_STATUS_PARAM_INVALID;
        }
    } else {
        if (input_data_type == DT_INT8 || input_data_type == DT_INT16 || input_data_type == DT_INT32 ||
            input_data_type == DT_INT64 || input_data_type == DT_UINT8) {
            KERNEL_LOG_ERROR("Cubic mode doesn't support input tensor types: [%s]", DTypeStr(input_data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
        } else if (input_data_type == DT_FLOAT) {
            res = DoComputeByBiCubic<float>(ctx);
        } else if (input_data_type == DT_FLOAT16) {
            res = DoComputeByBiCubic<Eigen::half>(ctx);
        } else if (input_data_type == DT_DOUBLE) {
            res = DoComputeByBiCubic<double>(ctx);
        } else {
            KERNEL_LOG_ERROR("Resize by cubic doesn't support this input type");
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }

    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), res, "Resize Compute failed");
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeOriginCpuKernel::DoComputeByNearest(CpuKernelContext& ctx)
{
    auto input_addr = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto output_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());

    if (out_height_ == in_height_ && out_width_ == in_width_) {
        for (size_t i = 0; i < bhwc_size_; ++i) {
            output_addr[i] = static_cast<T>(input_addr[i]);
        }
        return KERNEL_STATUS_OK;
    }

    std::string nearest_mode = (ctx.GetAttr("nearest_mode") == nullptr) ? "floor" :
                                                                          ctx.GetAttr("nearest_mode")->GetString();

    std::vector<CachedInterpolation> ys(out_height_ + 1);
    std::vector<CachedInterpolation> xs(out_width_ + 1);

    ComputeInterpolationWeightsByNearest(out_height_, in_height_, height_scale_, ys.data());
    ComputeInterpolationWeightsByNearest(out_width_, in_width_, width_scale_, xs.data());

    auto loop = [&](size_t start, size_t end) {
        for (size_t c = start; c < end; ++c) {
            auto c_input_addr = input_addr + c * in_hw_size_;
            auto c_output_addr = output_addr + c * out_hw_size_;
            for (size_t h = 0; h < out_height_; ++h) {
                const T* ys_input_lower_ptr = c_input_addr + ys[h].lower * in_width_;
                const T* ys_input_upper_ptr = c_input_addr + ys[h].upper * in_width_;
                const float ys_lerp = float(ys[h].lerp);
                for (size_t w = 0; w < out_width_; ++w) {
                    const size_t xs_lower = xs[w].lower;
                    const size_t xs_upper = xs[w].upper;
                    const float xs_lerp = float(xs[w].lerp);
                    const T top_left(ys_input_lower_ptr[xs_lower]);
                    const T top_right(ys_input_lower_ptr[xs_upper]);
                    const T bottom_left(ys_input_upper_ptr[xs_lower]);
                    const T bottom_right(ys_input_upper_ptr[xs_upper]);
                    int64_t output_index = h * out_width_ + w;
                    T data[4] = {top_left, top_right, bottom_left, bottom_right};
                    c_output_addr[output_index] = ComputeLerpByNearest(data, xs_lerp, ys_lerp, nearest_mode);
                }
            }
        }
    };
    CpuKernelUtils::ParallelFor(ctx, bc_, ONE_LOOP, loop);

    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeOriginCpuKernel::DoComputeByLinear(CpuKernelContext& ctx)
{
    auto input_addr = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto output_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());

    if (out_height_ == in_height_ && out_width_ == in_width_) {
        for (size_t i = 0; i < bhwc_size_; ++i) {
            output_addr[i] = static_cast<T>(input_addr[i]);
        }
        return KERNEL_STATUS_OK;
    }

    std::vector<CachedInterpolation> ys(out_height_ + 1);
    std::vector<CachedInterpolation> xs(out_width_ + 1);

    ComputeInterpolationWeightsByLinear(out_height_, in_height_, height_scale_, align_corners_, ys.data());
    ComputeInterpolationWeightsByLinear(out_width_, in_width_, width_scale_, align_corners_, xs.data());

    auto loop = [&](size_t start, size_t end) {
        for (size_t c = start; c < end; ++c) {
            auto c_input_addr = input_addr + c * in_hw_size_;
            auto c_output_addr = output_addr + c * out_hw_size_;
            for (size_t h = 0; h < out_height_; ++h) {
                const T* ys_input_lower_ptr = c_input_addr + ys[h].lower * in_width_;
                const T* ys_input_upper_ptr = c_input_addr + ys[h].upper * in_width_;
                const float ys_lerp = float(ys[h].lerp);
                for (size_t w = 0; w < out_width_; ++w) {
                    const size_t xs_lower = xs[w].lower;
                    const size_t xs_upper = xs[w].upper;
                    const float xs_lerp = float(xs[w].lerp);
                    const T top_left(ys_input_lower_ptr[xs_lower]);
                    const T top_right(ys_input_lower_ptr[xs_upper]);
                    const T bottom_left(ys_input_upper_ptr[xs_lower]);
                    const T bottom_right(ys_input_upper_ptr[xs_upper]);
                    int64_t output_index = h * out_width_ + w;
                    T data[4] = {top_left, top_right, bottom_left, bottom_right};
                    c_output_addr[output_index] = ComputeLerpByBiLinear(data, xs_lerp, ys_lerp);
                }
            }
        }
    };

    uint32_t ret = CpuKernelUtils::ParallelFor(ctx, bc_, ONE_LOOP, loop);
    if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("CpuKernelUtils::ParallelFor failed");
        return ret;
    }

    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeOriginCpuKernel::DoComputeByBiCubic(CpuKernelContext& ctx)
{
    auto input_addr = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto output_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());

    if (out_height_ == in_height_ && out_width_ == in_width_) {
        for (size_t i = 0; i < bhwc_size_; ++i) {
            output_addr[i] = static_cast<T>(input_addr[i]);
        }
        return KERNEL_STATUS_OK;
    }

    uint32_t res = BiCubicInnerCompute<T>(ctx);
    KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), KERNEL_STATUS_PARAM_INVALID, "BiCubicInnerCompute process failed");

    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t ResizeOriginCpuKernel::BiCubicInnerCompute(CpuKernelContext& ctx)
{
    auto input_addr = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto output_addr = reinterpret_cast<T*>(ctx.Output(0)->GetData());

    std::vector<CachedInterpolationCubic> ys(out_height_ + 1);
    std::vector<CachedInterpolationCubic> xs(out_width_ + 1);

    ComputeInterpolationWeightsByCubic(out_height_, in_height_, height_scale_, align_corners_, ys.data());
    ComputeInterpolationWeightsByCubic(out_width_, in_width_, width_scale_, align_corners_, xs.data());

    auto loop = [&](size_t start, size_t end) {
        for (size_t c = start; c < end; ++c) {
            auto c_input_addr = input_addr + c * in_hw_size_;
            auto c_output_addr = output_addr + c * out_hw_size_;
            for (size_t h = 0; h < out_height_; ++h) {
                const T* ys_input_lowest_ptr = c_input_addr + ys[h].lowest * in_width_;
                const T* ys_input_lower_ptr = c_input_addr + ys[h].lower * in_width_;
                const T* ys_input_upper_ptr = c_input_addr + ys[h].upper * in_width_;
                const T* ys_input_uppest_ptr = c_input_addr + ys[h].uppest * in_width_;
                const float ys_lerp = float(ys[h].lerp);
                for (size_t w = 0; w < out_width_; ++w) {
                    const size_t xs_lowest = xs[w].lowest;
                    const size_t xs_lower = xs[w].lower;
                    const size_t xs_upper = xs[w].upper;
                    const size_t xs_uppest = xs[w].uppest;
                    const float xs_lerp = float(xs[w].lerp);
                    const T i_0_0(ys_input_lowest_ptr[xs_lowest]);
                    const T i_0_1(ys_input_lowest_ptr[xs_lower]);
                    const T i_0_2(ys_input_lowest_ptr[xs_upper]);
                    const T i_0_3(ys_input_lowest_ptr[xs_uppest]);
                    const T i_1_0(ys_input_lower_ptr[xs_lowest]);
                    const T i_1_1(ys_input_lower_ptr[xs_lower]);
                    const T i_1_2(ys_input_lower_ptr[xs_upper]);
                    const T i_1_3(ys_input_lower_ptr[xs_uppest]);
                    const T i_2_0(ys_input_upper_ptr[xs_lowest]);
                    const T i_2_1(ys_input_upper_ptr[xs_lower]);
                    const T i_2_2(ys_input_upper_ptr[xs_upper]);
                    const T i_2_3(ys_input_upper_ptr[xs_uppest]);
                    const T i_3_0(ys_input_uppest_ptr[xs_lowest]);
                    const T i_3_1(ys_input_uppest_ptr[xs_lower]);
                    const T i_3_2(ys_input_uppest_ptr[xs_upper]);
                    const T i_3_3(ys_input_uppest_ptr[xs_uppest]);
                    T data[16] = {i_0_0, i_0_1, i_0_2, i_0_3, i_1_0, i_1_1, i_1_2, i_1_3,
                                  i_2_0, i_2_1, i_2_2, i_2_3, i_3_0, i_3_1, i_3_2, i_3_3};
                    c_output_addr[h * out_width_ + w] = ComputeLerpByBiCubic(data, xs_lerp, ys_lerp, cubic_coeff_a_);
                }
            }
        }
    };
    uint32_t res = CpuKernelUtils::ParallelFor(ctx, bc_, ONE_LOOP, loop);
    return res;
}

REGISTER_CPU_KERNEL(kResizeOrigin, ResizeOriginCpuKernel);
} // namespace aicpu
