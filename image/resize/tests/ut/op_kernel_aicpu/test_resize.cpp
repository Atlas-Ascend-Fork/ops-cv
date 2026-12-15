/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Core"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace std;
using namespace aicpu;

namespace {
constexpr int kDimNumFour = 4;
constexpr int kIndexN = 0;
constexpr int kIndexC = 1;
constexpr int kIndexH = 2;
constexpr int kIndexW = 3;
constexpr float kHalfPixel = 0.5F;
constexpr float kCubicCoeffA1 = -0.75F;
constexpr float kCubicCoeffA2 = -0.5F;

struct RefInterpolation {
    int64_t lower;
    int64_t upper;
    float lerp;
};

struct RefInterpolationCubic {
    int64_t lowest;
    int64_t lower;
    int64_t upper;
    int64_t uppest;
    float lerp;
};

float RefComputeScale(size_t in_size, size_t out_size, bool align_corners)
{
    if (align_corners) {
        if (out_size > 1) {
            return (in_size - 1) / static_cast<float>(out_size - 1);
        }
        return 0.0F;
    }
    return in_size / static_cast<float>(out_size);
}

float RefScaleIndex(int x, float scale, bool align_corners)
{
    if (align_corners) {
        return static_cast<float>(x) * scale;
    }
    return (static_cast<float>(x) + kHalfPixel) * scale - kHalfPixel;
}

void RefWeightsNearest(size_t out_size, size_t in_size, float scale, RefInterpolation* itp)
{
    for (size_t i = 0; i < out_size; ++i) {
        float in = static_cast<float>(i) * scale;
        float in_f = std::floor(in);
        itp[i].lower = (in_f > 0) ? static_cast<int64_t>(in_f) : 0;
        itp[i].upper = std::min(static_cast<size_t>(std::ceil(in)), in_size - 1);
        itp[i].lerp = in - in_f;
    }
}

void RefWeightsLinear(size_t out_size, size_t in_size, float scale, bool align_corners, RefInterpolation* itp)
{
    for (size_t i = 0; i < out_size; ++i) {
        float in = RefScaleIndex(static_cast<int>(i), scale, align_corners);
        float in_f = std::floor(in);
        itp[i].lower = (in_f > 0) ? static_cast<int64_t>(in_f) : 0;
        itp[i].upper = std::min(static_cast<size_t>(std::ceil(in)), in_size - 1);
        itp[i].lerp = in - in_f;
    }
}

void RefWeightsCubic(size_t out_size, size_t in_size, float scale, bool align_corners, RefInterpolationCubic* itp)
{
    for (size_t i = 0; i < out_size; ++i) {
        float in = RefScaleIndex(static_cast<int>(i), scale, align_corners);
        float in_f = std::floor(in);
        float in_c = std::ceil(in);
        itp[i].lowest = (in_f - 1 > 0) ? static_cast<int64_t>(in_f - 1) : 0;
        itp[i].lower = (in_f > 0) ? static_cast<int64_t>(in_f) : 0;
        itp[i].upper = (in_c < in_size - 1) ? static_cast<int64_t>(in_c) : in_size - 1;
        itp[i].uppest = (in_c + 1 < in_size - 1) ? static_cast<int64_t>(in_c + 1) : in_size - 1;
        itp[i].lerp = in - in_f;
    }
}

template <typename T>
T RefLerpNearest(T* data, float x_lerp, float y_lerp, const std::string& nearest_mode)
{
    T top_left = data[0];
    T top_right = data[1];
    T bottom_left = data[2];
    T bottom_right = data[3];
    T top;
    T bottom;
    if (nearest_mode == "round_prefer_floor") {
        top = (x_lerp > kHalfPixel) ? top_right : top_left;
        bottom = (x_lerp > kHalfPixel) ? bottom_right : bottom_left;
        return (y_lerp > kHalfPixel) ? bottom : top;
    } else if (nearest_mode == "round_prefer_ceil") {
        top = (x_lerp >= kHalfPixel) ? top_right : top_left;
        bottom = (x_lerp >= kHalfPixel) ? bottom_right : bottom_left;
        return (y_lerp >= kHalfPixel) ? bottom : top;
    } else if (nearest_mode == "ceil") {
        return bottom_right;
    }
    return top_left;
}

float RefBiCubicWeight(float lerp, float a)
{
    if (lerp <= 1.0F) {
        return ((a + 2.0F) * lerp - (a + 3.0F)) * lerp * lerp + 1.0F;
    } else if (lerp < 2.0F) {
        return ((a * lerp - 5.0F * a) * lerp + 8.0F * a) * lerp - 4.0F * a;
    }
    return 0.0F;
}

float RefLerpCubic(const float* data, float x_lerp, float y_lerp, float a)
{
    float w_x[4] = {RefBiCubicWeight(1 + x_lerp, a), RefBiCubicWeight(x_lerp, a), RefBiCubicWeight(1 - x_lerp, a),
                    RefBiCubicWeight(2 - x_lerp, a)};
    float w_y[4] = {RefBiCubicWeight(1 + y_lerp, a), RefBiCubicWeight(y_lerp, a), RefBiCubicWeight(1 - y_lerp, a),
                    RefBiCubicWeight(2 - y_lerp, a)};
    float result = 0.0F;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            result += data[j * 4 + i] * w_y[j] * w_x[i];
        }
    }
    return result;
}

// Independent reference for the Resize kernel: input is NCHW contiguous, mode/nearest_mode/align_corners follow the
// kernel semantics (the reference replicates the kernel formulas so tiny float rounding stays identical).
template <typename T>
std::vector<T> ResizeReference(const std::vector<T>& input, const vector<int64_t>& in_shape,
                               const vector<int64_t>& out_shape, const std::string& mode, const std::string& ctm_mode,
                               const std::string& nearest_mode, float cubic_coeff_a)
{
    bool align_corners = (ctm_mode == "align_corners");
    size_t batch = static_cast<size_t>(in_shape[kIndexN]);
    size_t channel = static_cast<size_t>(in_shape[kIndexC]);
    size_t in_h = static_cast<size_t>(in_shape[kIndexH]);
    size_t in_w = static_cast<size_t>(in_shape[kIndexW]);
    size_t out_h = static_cast<size_t>(out_shape[kIndexH]);
    size_t out_w = static_cast<size_t>(out_shape[kIndexW]);
    float h_scale = RefComputeScale(in_h, out_h, align_corners);
    float w_scale = RefComputeScale(in_w, out_w, align_corners);
    size_t in_hw = in_h * in_w;
    size_t out_hw = out_h * out_w;

    if (out_h == in_h && out_w == in_w) {
        return input;
    }

    std::vector<RefInterpolation> ys(out_h + 1);
    std::vector<RefInterpolation> xs(out_w + 1);
    std::vector<RefInterpolationCubic> ys_c(out_h + 1);
    std::vector<RefInterpolationCubic> xs_c(out_w + 1);
    if (mode == "nearest") {
        RefWeightsNearest(out_h, in_h, h_scale, ys.data());
        RefWeightsNearest(out_w, in_w, w_scale, xs.data());
    } else if (mode == "linear") {
        RefWeightsLinear(out_h, in_h, h_scale, align_corners, ys.data());
        RefWeightsLinear(out_w, in_w, w_scale, align_corners, xs.data());
    } else {
        RefWeightsCubic(out_h, in_h, h_scale, align_corners, ys_c.data());
        RefWeightsCubic(out_w, in_w, w_scale, align_corners, xs_c.data());
    }

    std::vector<T> output(batch * channel * out_hw);
    for (size_t b = 0; b < batch * channel; ++b) {
        const T* in_plane = input.data() + b * in_hw;
        T* out_plane = output.data() + b * out_hw;
        for (size_t h = 0; h < out_h; ++h) {
            for (size_t w = 0; w < out_w; ++w) {
                if (mode == "nearest") {
                    T data[4] = {in_plane[ys[h].lower * in_w + xs[w].lower], in_plane[ys[h].lower * in_w + xs[w].upper],
                                 in_plane[ys[h].upper * in_w + xs[w].lower],
                                 in_plane[ys[h].upper * in_w + xs[w].upper]};
                    out_plane[h * out_w + w] = RefLerpNearest(data, xs[w].lerp, ys[h].lerp, nearest_mode);
                } else if (mode == "linear") {
                    float data[4] = {static_cast<float>(in_plane[ys[h].lower * in_w + xs[w].lower]),
                                     static_cast<float>(in_plane[ys[h].lower * in_w + xs[w].upper]),
                                     static_cast<float>(in_plane[ys[h].upper * in_w + xs[w].lower]),
                                     static_cast<float>(in_plane[ys[h].upper * in_w + xs[w].upper])};
                    float top = data[0] + (data[1] - data[0]) * xs[w].lerp;
                    float bottom = data[2] + (data[3] - data[2]) * xs[w].lerp;
                    out_plane[h * out_w + w] = static_cast<T>(top + (bottom - top) * ys[h].lerp);
                } else {
                    float data[16];
                    for (int j = 0; j < 4; ++j) {
                        const int64_t y_idx[4] = {ys_c[h].lowest, ys_c[h].lower, ys_c[h].upper, ys_c[h].uppest};
                        const int64_t x_idx[4] = {xs_c[w].lowest, xs_c[w].lower, xs_c[w].upper, xs_c[w].uppest};
                        for (int i = 0; i < 4; ++i) {
                            data[j * 4 + i] = static_cast<float>(in_plane[y_idx[j] * in_w + x_idx[i]]);
                        }
                    }
                    out_plane[h * out_w + w] = static_cast<T>(
                        RefLerpCubic(data, xs_c[w].lerp, ys_c[h].lerp, cubic_coeff_a));
                }
            }
        }
    }
    return output;
}
} // namespace

class TEST_Resize_UT : public testing::Test {};

#define CREATE_RESIZE_NODEDEF(shapes, data_types, datas, mode_str, ctm_str, nearest_mode_str, cubic_a) \
    auto node_def = CpuKernelUtils::CreateNodeDef();                                                   \
    NodeDefBuilder(node_def.get(), "Resize", "Resize")                                                 \
        .Input({"x", (data_types)[0], (shapes)[0], (datas)[0]})                                        \
        .Input({"roi", (data_types)[1], (shapes)[1], (datas)[1]})                                      \
        .Input({"scales", (data_types)[2], (shapes)[2], (datas)[2]})                                   \
        .Input({"sizes", (data_types)[3], (shapes)[3], (datas)[3]})                                    \
        .Output({"y", (data_types)[4], (shapes)[4], (datas)[4]})                                       \
        .Attr("mode", std::string(mode_str))                                                           \
        .Attr("coordinate_transformation_mode", std::string(ctm_str))                                  \
        .Attr("cubic_coeff_a", (float)(cubic_a))                                                       \
        .Attr("nearest_mode", std::string(nearest_mode_str));

namespace {
template <typename T>
void RunResizeSuccess(const vector<int64_t>& in_shape, const vector<int64_t>& out_shape, DataType dtype,
                      const vector<T>& input, const std::string& mode, const std::string& ctm_mode,
                      const std::string& nearest_mode, float cubic_coeff_a)
{
    vector<vector<int64_t>> shapes = {in_shape, {1}, {kDimNumFour}, {kDimNumFour}, out_shape};
    vector<DataType> data_types = {dtype, DT_FLOAT, DT_INT64, DT_INT64, dtype};
    vector<T> expected = ResizeReference(input, in_shape, out_shape, mode, ctm_mode, nearest_mode, cubic_coeff_a);
    T roi_data[1] = {static_cast<T>(0.0F)};
    float scales_data[4] = {0};
    vector<int64_t> sizes_data = {out_shape[kIndexN], out_shape[kIndexC], out_shape[kIndexH], out_shape[kIndexW]};
    vector<T> output(input.size() / (in_shape[kIndexH] * in_shape[kIndexW]) * out_shape[kIndexH] * out_shape[kIndexW]);
    vector<void*> datas = {(void*)input.data(), (void*)roi_data, (void*)scales_data, (void*)sizes_data.data(),
                           (void*)output.data()};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, mode, ctm_mode, nearest_mode, cubic_coeff_a);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(CompareResult(output.data(), expected.data(), expected.size()), true);
}
} // namespace

TEST_F(TEST_Resize_UT, NearestFloatSuccess)
{
    vector<float> input = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    RunResizeSuccess<float>({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, input, "nearest", "pytorch_half_pixel", "floor",
                            kCubicCoeffA1);
}

TEST_F(TEST_Resize_UT, NearestFloat16Success)
{
    vector<Eigen::half> input;
    for (int i = 0; i < 10; ++i) {
        input.push_back(Eigen::half(static_cast<float>(i) + 1.0F));
    }
    RunResizeSuccess<Eigen::half>({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT16, input, "nearest", "pytorch_half_pixel",
                                  "round_prefer_floor", kCubicCoeffA1);
}

TEST_F(TEST_Resize_UT, NearestInt32Success)
{
    vector<int32_t> input = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    RunResizeSuccess<int32_t>({2, 1, 1, 5}, {2, 1, 1, 9}, DT_INT32, input, "nearest", "pytorch_half_pixel", "floor",
                              kCubicCoeffA1);
}

TEST_F(TEST_Resize_UT, LinearFloatSuccess)
{
    vector<float> input = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    RunResizeSuccess<float>({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, input, "linear", "pytorch_half_pixel", "floor",
                            kCubicCoeffA1);
}

TEST_F(TEST_Resize_UT, LinearFloat16Success)
{
    vector<Eigen::half> input;
    for (int i = 0; i < 10; ++i) {
        input.push_back(Eigen::half(static_cast<float>(i) + 1.0F));
    }
    RunResizeSuccess<Eigen::half>({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT16, input, "linear", "pytorch_half_pixel",
                                  "floor", kCubicCoeffA1);
}

TEST_F(TEST_Resize_UT, LinearAlignCornersSuccess)
{
    vector<float> input = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    RunResizeSuccess<float>({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, input, "linear", "align_corners", "floor",
                            kCubicCoeffA1);
}

TEST_F(TEST_Resize_UT, CubicFloatSuccess)
{
    vector<float> input = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    RunResizeSuccess<float>({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, input, "cubic", "pytorch_half_pixel", "floor",
                            kCubicCoeffA1);
}

TEST_F(TEST_Resize_UT, CubicFloatSuccessCoeffA2)
{
    vector<float> input = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    RunResizeSuccess<float>({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, input, "cubic", "align_corners", "floor",
                            kCubicCoeffA2);
}

TEST_F(TEST_Resize_UT, SameSizeCopySuccess)
{
    vector<float> input = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F};
    RunResizeSuccess<float>({1, 2, 1, 3}, {1, 2, 1, 3}, DT_FLOAT, input, "nearest", "pytorch_half_pixel", "floor",
                            kCubicCoeffA1);
}

TEST_F(TEST_Resize_UT, InputHeightZeroFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 0, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    vector<float> input_data;
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[16] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data.data(), (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "pytorch_half_pixel", "floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, SizesMissingFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[16] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "Resize", "Resize")
        .Input({"x", data_types[0], shapes[0], input_data})
        .Input({"roi", data_types[1], shapes[1], roi_data})
        .Input({"scales", data_types[2], shapes[2], scales_data})
        .Output({"y", data_types[4], shapes[4], output_data})
        .Attr("mode", std::string("nearest"))
        .Attr("coordinate_transformation_mode", std::string("pytorch_half_pixel"))
        .Attr("cubic_coeff_a", (float)(-0.75F))
        .Attr("nearest_mode", std::string("floor"));
    (void)sizes_data;
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, DimNotFourFail)
{
    vector<vector<int64_t>> shapes = {{1, 3}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    float input_data[3] = {0.1F, 0.2F, 0.3F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[3] = {0};
    int64_t sizes_data[4] = {1, 1, 1, 3};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, SizesZeroFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 0, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[1] = {0};
    int64_t sizes_data[4] = {1, 1, 0, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, SizesLengthNotFourFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {2}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[16] = {0};
    int64_t sizes_data[2] = {4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, OutputDimNotFourFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[4] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, DtypeMismatchFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT16};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    Eigen::half output_data[16] = {Eigen::half(0.0F)};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, SizesDtypeInvalidFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT16, DT_INT16, DT_FLOAT};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[16] = {0};
    int16_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, CoordinateTransformationModeInvalidFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[16] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, ModeInvalidFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[16] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "bilinear", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, CubicCoeffAInvalidFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT64, DT_FLOAT};
    float input_data[10] = {0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F, 0.7F, 0.8F, 0.9F, 1.0F};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    float output_data[16] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "cubic", "pytorch_half_pixel", "floor", -0.6F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, LinearUnsupportedIntDtypeFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_INT32, DT_FLOAT, DT_INT64, DT_INT64, DT_INT32};
    int32_t input_data[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    int32_t output_data[16] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "linear", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, CubicUnsupportedIntDtypeFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_INT8, DT_FLOAT, DT_INT64, DT_INT64, DT_INT8};
    int8_t input_data[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    int8_t output_data[16] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "cubic", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_Resize_UT, NearestUnsupportedDtypeFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 5}, {1}, {kDimNumFour}, {kDimNumFour}, {1, 1, 4, 4}};
    vector<DataType> data_types = {DT_UINT32, DT_FLOAT, DT_INT64, DT_INT64, DT_UINT32};
    uint32_t input_data[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    float roi_data[1] = {0};
    float scales_data[4] = {0};
    uint32_t output_data[16] = {0};
    int64_t sizes_data[4] = {1, 1, 4, 4};
    vector<void*> datas = {(void*)input_data, (void*)roi_data, (void*)scales_data, (void*)sizes_data,
                           (void*)output_data};
    CREATE_RESIZE_NODEDEF(shapes, data_types, datas, "nearest", "pytorch_half_pixel", "floor", kCubicCoeffA1);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
