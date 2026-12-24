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
// The reference helpers below replicate the kernel formulas one-to-one (serial loops instead of ParallelFor) so the
// per-type arithmetic and accumulation order stay identical.

template <typename T>
T RefAreaPixelComputeSourceIndex(T scale, int64_t dst_index, bool align_corners, bool cubic)
{
    if (align_corners) {
        return scale * static_cast<T>(dst_index);
    }
    T src_idx = static_cast<T>(static_cast<double>(scale) * (static_cast<double>(dst_index) + 0.5) - 0.5);
    return (!cubic && src_idx < T(0)) ? T(0) : src_idx;
}

template <typename T>
T RefComputeScalesValue(double scale, int64_t input_size, int64_t output_size)
{
    if (scale > 0.) {
        return static_cast<T>(1.0 / scale);
    }
    return (static_cast<T>(input_size) / output_size);
}

template <typename T>
T RefAreaPixelComputeScale(int64_t input_size, int64_t output_size, bool align_corners, double scale)
{
    if (align_corners) {
        if (output_size > 1) {
            return static_cast<T>(input_size - 1) / (output_size - 1);
        }
        return static_cast<T>(0);
    }
    return RefComputeScalesValue<T>(scale, input_size, output_size);
}

int64_t RefNearestNeighborSourceIndex(float scale, int64_t dst_index, int64_t input_size,
                                      const std::string& nearest_mode)
{
    if (nearest_mode == "round_prefer_ceil") {
        return std::min(static_cast<int64_t>(floorf(dst_index * scale + 0.5)), input_size - 1);
    } else if (nearest_mode == "ceil") {
        return std::min(static_cast<int64_t>(ceilf(dst_index * scale)), input_size - 1);
    } else if (nearest_mode == "floor") {
        return std::min(static_cast<int64_t>(floorf(dst_index * scale)), input_size - 1);
    }
    return std::min(static_cast<int64_t>(ceilf(dst_index * scale - 0.5)), input_size - 1);
}

int64_t RefNearestIdx(int64_t output_index, int64_t input_size, int64_t output_size, double scales,
                      const std::string& nearest_mode)
{
    if (output_size == input_size) {
        return output_index;
    } else if (output_size == 2 * input_size) {
        return output_index >> 1;
    }
    float scale = RefComputeScalesValue<float>(scales, input_size, output_size);
    return RefNearestNeighborSourceIndex(scale, output_index, input_size, nearest_mode);
}

template <typename T>
T RefCubicConvolution1(T x, T a)
{
    return ((a + static_cast<T>(2)) * x - (a + static_cast<T>(3))) * x * x + static_cast<T>(1);
}

template <typename T>
T RefCubicConvolution2(T x, T a)
{
    return ((a * x - static_cast<T>(5) * a) * x + static_cast<T>(8) * a) * x - static_cast<T>(4) * a;
}

template <typename T>
void RefGetCubicUpsampleCoefficients(T coeffs[4], T t, float cubic_coeff)
{
    T a = static_cast<T>(cubic_coeff);
    T x1 = t;
    coeffs[0] = RefCubicConvolution2<T>(x1 + static_cast<T>(1), a);
    coeffs[1] = RefCubicConvolution1<T>(x1, a);
    T x2 = static_cast<T>(1) - t;
    coeffs[2] = RefCubicConvolution1<T>(x2, a);
    coeffs[3] = RefCubicConvolution2<T>(x2 + static_cast<T>(1), a);
}

template <typename T>
void RefIncrementValueBounded(T* data, int64_t width, int64_t height, int64_t x, int64_t y, T value)
{
    int64_t access_x = std::max(std::min(x, width - 1), static_cast<int64_t>(0));
    int64_t access_y = std::max(std::min(y, height - 1), static_cast<int64_t>(0));
    data[access_y * width + access_x] += value;
}

// Nearest 1d reference: grads shape [bc, in_w] -> output shape [bc, out_w].
template <typename T>
std::vector<T> RefNearestGrad(const std::vector<T>& grads, int64_t bc_size, int64_t in_w, int64_t out_w, double scale_w,
                              const std::string& nearest_mode)
{
    std::vector<T> output(static_cast<size_t>(bc_size * out_w), static_cast<T>(0));
    for (int64_t c = 0; c < bc_size; c++) {
        for (int64_t iw = 0; iw < in_w; iw++) {
            int64_t ow = RefNearestIdx(iw, out_w, in_w, scale_w, nearest_mode);
            output[static_cast<size_t>(c * out_w + ow)] += grads[static_cast<size_t>(c * in_w + iw)];
        }
    }
    return output;
}

// Linear 1d reference.
template <typename T>
std::vector<T> RefLinearGrad(const std::vector<T>& grads, int64_t bc_size, int64_t in_w, int64_t out_w,
                             bool align_corners, double scale_w)
{
    std::vector<T> output(static_cast<size_t>(bc_size * out_w), static_cast<T>(0));
    const T width_scale = RefAreaPixelComputeScale<T>(out_w, in_w, align_corners, scale_w);
    for (int64_t c = 0; c < bc_size; c++) {
        for (int64_t ow = 0; ow < in_w; ow++) {
            const T real_input_index = RefAreaPixelComputeSourceIndex<T>(width_scale, ow, align_corners, false);
            int64_t iw0 = static_cast<int64_t>(real_input_index);
            int64_t offset = (iw0 < out_w - 1) ? 1 : 0;
            int64_t iw1 = iw0 + offset;
            T w1lambda = real_input_index - static_cast<T>(iw0);
            T w0lambda = static_cast<T>(1) - w1lambda;
            T grad_input_value = grads[static_cast<size_t>(c * in_w + ow)];
            output[static_cast<size_t>(c * out_w + iw0)] += w0lambda * grad_input_value;
            output[static_cast<size_t>(c * out_w + iw1)] += w1lambda * grad_input_value;
        }
    }
    return output;
}

// Bicubic reference (general case: grads HxW -> original image HxW per channel plane).
template <typename T>
std::vector<T> RefBicubicGrad(const std::vector<T>& grads, int64_t channels, int64_t in_h, int64_t in_w, int64_t out_h,
                              int64_t out_w, bool align_corners, float cubic_coeff, double scale_h, double scale_w)
{
    std::vector<T> output(static_cast<size_t>(channels * out_h * out_w), static_cast<T>(0));
    const T height_scale = RefAreaPixelComputeScale<T>(out_h, in_h, align_corners, scale_h);
    const T width_scale = RefAreaPixelComputeScale<T>(out_w, in_w, align_corners, scale_w);
    for (int64_t input_y = 0; input_y < in_h; input_y++) {
        for (int64_t input_x = 0; input_x < in_w; input_x++) {
            const T real_x = RefAreaPixelComputeSourceIndex<T>(width_scale, input_x, align_corners, true);
            int64_t output_x = static_cast<int64_t>(floorf(static_cast<float>(real_x)));
            T t_x = real_x - static_cast<T>(output_x);
            const T real_y = RefAreaPixelComputeSourceIndex<T>(height_scale, input_y, align_corners, true);
            int64_t output_y = static_cast<int64_t>(floorf(static_cast<float>(real_y)));
            T t_y = real_y - static_cast<T>(output_y);

            T x_coeffs[4];
            T y_coeffs[4];
            RefGetCubicUpsampleCoefficients<T>(x_coeffs, t_x, cubic_coeff);
            RefGetCubicUpsampleCoefficients<T>(y_coeffs, t_y, cubic_coeff);
            for (int64_t c = 0; c < channels; c++) {
                T in_value = grads[static_cast<size_t>(c * in_h * in_w + input_y * in_w + input_x)];
                for (int64_t i = 0; i < 4; i++) {
                    for (int64_t j = 0; j < 4; j++) {
                        T* out_plane = output.data() + static_cast<size_t>(c * out_h * out_w);
                        RefIncrementValueBounded<T>(out_plane, out_w, out_h, output_x - 1 + i, output_y - 1 + j,
                                                    in_value * y_coeffs[j] * x_coeffs[i]);
                    }
                }
            }
        }
    }
    return output;
}
} // namespace

class TEST_RESIZEGRAD_UT : public testing::Test {};

#define CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, mode_str, ctm_str, nearest_mode_str, cubic_a) \
    auto node_def = CpuKernelUtils::CreateNodeDef();                                                       \
    NodeDefBuilder(node_def.get(), "ResizeGrad", "ResizeGrad")                                             \
        .Input({"grads", (data_types)[0], (shapes)[0], (datas)[0]})                                        \
        .Input({"roi", (data_types)[1], (shapes)[1], (datas)[1]})                                          \
        .Input({"scales", (data_types)[2], (shapes)[2], (datas)[2]})                                       \
        .Input({"original_size", (data_types)[3], (shapes)[3], (datas)[3]})                                \
        .Output({"y", (data_types)[4], (shapes)[4], (datas)[4]})                                           \
        .Attr("coordinate_transformation_mode", std::string(ctm_str))                                      \
        .Attr("mode", std::string(mode_str))                                                               \
        .Attr("nearest_mode", std::string(nearest_mode_str))                                               \
        .Attr("cubic_coeff_a", (float)(cubic_a))                                                           \
        .Attr("data_format", std::string("NCHW"));

namespace {
void RunResizeGradNearestSuccess(const vector<int64_t>& grads_shape, const vector<int64_t>& orig_shape, DataType dtype,
                                 vector<int64_t> orig_size_data, const std::string& nearest_mode, double expect_scale_w)
{
    int64_t bc_size = orig_shape[0] * orig_shape[1];
    int64_t in_w = grads_shape[3];
    int64_t out_w = orig_shape[3];
    vector<vector<int64_t>> shapes = {grads_shape, {1}, {4}, {4}, orig_shape};
    vector<DataType> data_types = {dtype, DT_FLOAT, DT_FLOAT, DT_INT64, dtype};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    int64_t num = bc_size * in_w;
    vector<float> grads_f(static_cast<size_t>(num), 0.0F);
    vector<Eigen::half> grads_h(static_cast<size_t>(num), Eigen::half(0.0F));
    vector<int32_t> grads_i(static_cast<size_t>(num), 0);
    void* grads_ptr = nullptr;
    if (dtype == DT_FLOAT) {
        for (int64_t i = 0; i < num; ++i) {
            grads_f[static_cast<size_t>(i)] = static_cast<float>((i % 7) + 1);
        }
        grads_ptr = grads_f.data();
    } else if (dtype == DT_FLOAT16) {
        for (int64_t i = 0; i < num; ++i) {
            grads_h[static_cast<size_t>(i)] = Eigen::half(static_cast<float>((i % 7) + 1));
        }
        grads_ptr = grads_h.data();
    } else {
        for (int64_t i = 0; i < num; ++i) {
            grads_i[static_cast<size_t>(i)] = static_cast<int32_t>((i % 7) + 1);
        }
        grads_ptr = grads_i.data();
    }
    vector<float> output_f(static_cast<size_t>(bc_size * out_w), 0.0F);
    vector<Eigen::half> output_h(static_cast<size_t>(bc_size * out_w), Eigen::half(0.0F));
    vector<int32_t> output_i(static_cast<size_t>(bc_size * out_w), 0);
    void* output_ptr = (dtype == DT_FLOAT)   ? static_cast<void*>(output_f.data()) :
                       (dtype == DT_FLOAT16) ? static_cast<void*>(output_h.data()) :
                                               static_cast<void*>(output_i.data());
    vector<void*> datas = {grads_ptr, (void*)roi_data.data(), (void*)scales_data.data(), orig_size_data.data(),
                           output_ptr};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "nearest", "half_pixel", nearest_mode, -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);

    vector<float> grads_value(static_cast<size_t>(num));
    for (int64_t i = 0; i < num; ++i) {
        grads_value[static_cast<size_t>(i)] = static_cast<float>((i % 7) + 1);
    }
    vector<float> expected = RefNearestGrad<float>(grads_value, bc_size, in_w, out_w, expect_scale_w, nearest_mode);
    if (dtype == DT_FLOAT) {
        EXPECT_EQ(CompareResult(output_f.data(), expected.data(), expected.size()), true);
    } else if (dtype == DT_FLOAT16) {
        vector<Eigen::half> expected_half(expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            expected_half[i] = Eigen::half(expected[i]);
        }
        EXPECT_EQ(CompareResult(output_h.data(), expected_half.data(), expected_half.size()), true);
    } else {
        vector<int32_t> expected_int(expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            expected_int[i] = static_cast<int32_t>(expected[i]);
        }
        EXPECT_EQ(CompareResult(output_i.data(), expected_int.data(), expected_int.size()), true);
    }
}
} // namespace

TEST_F(TEST_RESIZEGRAD_UT, NearestFloatDownsampleSuccess)
{
    RunResizeGradNearestSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT, {1, 1, 1, 2}, "round_prefer_floor", 0.0);
}

TEST_F(TEST_RESIZEGRAD_UT, NearestFloatBatchSuccess)
{
    RunResizeGradNearestSuccess({2, 1, 1, 6}, {2, 1, 1, 3}, DT_FLOAT, {2, 1, 1, 3}, "round_prefer_floor", 0.0);
}

TEST_F(TEST_RESIZEGRAD_UT, NearestFloat16Success)
{
    RunResizeGradNearestSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT16, {1, 1, 1, 2}, "round_prefer_floor", 0.0);
}

TEST_F(TEST_RESIZEGRAD_UT, NearestInt32Success)
{
    RunResizeGradNearestSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_INT32, {1, 1, 1, 2}, "round_prefer_floor", 0.0);
}

TEST_F(TEST_RESIZEGRAD_UT, NearestScalesDerivedSizeSuccess)
{
    // original_size tensor carries no data; sizes are derived from grads shape and scales.
    int64_t bc_size = 1;
    int64_t in_w = 4;
    int64_t out_w = 2;
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data = {1.0F, 1.0F, 1.0F, 2.0F};
    vector<float> output(static_cast<size_t>(bc_size * out_w), 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(), nullptr,
                           (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "nearest", "half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    vector<float> expected = RefNearestGrad<float>(grads_data, bc_size, in_w, out_w, 0.0, "round_prefer_floor");
    EXPECT_EQ(CompareResult(output.data(), expected.data(), expected.size()), true);
}

TEST_F(TEST_RESIZEGRAD_UT, LinearFloatSuccess)
{
    int64_t bc_size = 1;
    int64_t in_w = 4;
    int64_t out_w = 2;
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 2};
    vector<float> output(static_cast<size_t>(bc_size * out_w), 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "linear", "pytorch_half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    vector<float> expected = RefLinearGrad<float>(grads_data, bc_size, in_w, out_w, false, 0.0);
    EXPECT_EQ(CompareResult(output.data(), expected.data(), expected.size()), true);
}

TEST_F(TEST_RESIZEGRAD_UT, LinearFloat16Success)
{
    int64_t bc_size = 1;
    int64_t in_w = 4;
    int64_t out_w = 2;
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT16};
    vector<Eigen::half> grads_data = {Eigen::half(1.0F), Eigen::half(2.0F), Eigen::half(3.0F), Eigen::half(4.0F)};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 2};
    vector<Eigen::half> output(static_cast<size_t>(bc_size * out_w), Eigen::half(0.0F));
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "linear", "pytorch_half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    // All lambda values of this case are dyadic rationals, so the half arithmetic stays exact; the float reference
    // matches the kernel bit-for-bit after casting.
    vector<float> grads_value = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> expected = RefLinearGrad<float>(grads_value, bc_size, in_w, out_w, false, 0.0);
    vector<Eigen::half> expected_half(expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        expected_half[i] = Eigen::half(expected[i]);
    }
    EXPECT_EQ(CompareResult(output.data(), expected_half.data(), expected_half.size()), true);
}

TEST_F(TEST_RESIZEGRAD_UT, LinearAlignCornersSuccess)
{
    int64_t bc_size = 1;
    int64_t in_w = 4;
    int64_t out_w = 2;
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 2};
    vector<float> output(static_cast<size_t>(bc_size * out_w), 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "linear", "align_corners", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    vector<float> expected = RefLinearGrad<float>(grads_data, bc_size, in_w, out_w, true, 0.0);
    EXPECT_EQ(CompareResult(output.data(), expected.data(), expected.size()), true);
}

TEST_F(TEST_RESIZEGRAD_UT, CubicFloatSuccess)
{
    int64_t in_h = 1;
    int64_t in_w = 4;
    int64_t out_h = 1;
    int64_t out_w = 3;
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 3};
    vector<float> output(static_cast<size_t>(out_h * out_w), 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "cubic", "pytorch_half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    vector<float> expected = RefBicubicGrad<float>(grads_data, 1, in_h, in_w, out_h, out_w, false, -0.75F, 0.0, 0.0);
    EXPECT_EQ(CompareResult(output.data(), expected.data(), expected.size()), true);
}

TEST_F(TEST_RESIZEGRAD_UT, CubicSameSizeCopySuccess)
{
    vector<float> grads_data = {1.0F, 2.0F, 3.0F};
    vector<vector<int64_t>> shapes = {{1, 1, 1, 3}, {1}, {4}, {4}, {1, 1, 1, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 3};
    vector<float> output(3, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "cubic", "pytorch_half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(CompareResult(output.data(), grads_data.data(), grads_data.size()), true);
}

TEST_F(TEST_RESIZEGRAD_UT, CubicMultiChannelHeightSuccess)
{
    // 覆盖 batch*channel>1 且 in_h>1/out_h>1：纵向 4x4 邻域累加与 output 边界裁剪、通道平面推进均被执行
    int64_t in_h = 4;
    int64_t in_w = 3;
    int64_t out_h = 3;
    int64_t out_w = 4;
    vector<vector<int64_t>> shapes = {{2, 2, 4, 3}, {1}, {4}, {4}, {2, 2, 3, 4}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data(static_cast<size_t>(2 * 2 * in_h * in_w), 0.0F);
    for (size_t i = 0; i < grads_data.size(); ++i) {
        grads_data[i] = static_cast<float>((i % 7) + 1);
    }
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {2, 2, 3, 4};
    vector<float> output(static_cast<size_t>(2 * 2 * out_h * out_w), 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "cubic", "pytorch_half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    vector<float> expected = RefBicubicGrad<float>(grads_data, 4, in_h, in_w, out_h, out_w, false, -0.75F, 0.0, 0.0);
    EXPECT_EQ(CompareResult(output.data(), expected.data(), expected.size()), true);
}

TEST_F(TEST_RESIZEGRAD_UT, CubicSameSizeMultiChannelSuccess)
{
    // 覆盖同尺寸拷贝路径的通道平面推进（batch*channel>1 且 H>1）
    vector<float> grads_data = {1.0F,  2.0F,  3.0F, 4.0F, -1.0F, -2.0F, 0.5F,  2.5F,  7.0F,  8.0F,  9.0F, 10.0F,
                                -3.0F, -4.0F, 1.5F, 3.5F, 11.0F, 12.0F, 13.0F, 14.0F, -5.0F, -6.0F, 2.5F, 4.5F};
    vector<vector<int64_t>> shapes = {{2, 2, 3, 2}, {1}, {4}, {4}, {2, 2, 3, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {2, 2, 3, 2};
    vector<float> output(static_cast<size_t>(grads_data.size()), 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "cubic", "pytorch_half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(CompareResult(output.data(), grads_data.data(), grads_data.size()), true);
}

TEST_F(TEST_RESIZEGRAD_UT, SizeDtypeUnsupportedFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT16, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int16_t> size_data = {1, 1, 1, 2};
    vector<float> output(2, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "nearest", "half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_UT, ModeInvalidFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 2};
    vector<float> output(2, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "bilinear", "half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_UT, AttrMissingFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 2};
    vector<float> output(2, 0.0F);
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ResizeGrad", "ResizeGrad")
        .Input({"grads", data_types[0], shapes[0], grads_data.data()})
        .Input({"roi", data_types[1], shapes[1], roi_data.data()})
        .Input({"scales", data_types[2], shapes[2], scales_data.data()})
        .Input({"original_size", data_types[3], shapes[3], size_data.data()})
        .Output({"y", data_types[4], shapes[4], output.data()});
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_UT, CubicCoeffAInvalidFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 3};
    vector<float> output(3, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "cubic", "half_pixel", "round_prefer_floor", -0.6F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_UT, SizeZeroFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 0, 2};
    vector<float> output(2, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "nearest", "half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_UT, NearestGradHeightNotOneFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 2, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 2};
    vector<float> output(2, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "nearest", "half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_UT, NearestDtypeUnsupportedFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_UINT32, DT_FLOAT, DT_FLOAT, DT_INT64, DT_UINT32};
    vector<uint32_t> grads_data = {1, 2, 3, 4};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 2};
    vector<uint32_t> output(2, 0);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "nearest", "half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_UT, LinearDtypeUnsupportedFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_INT32, DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT32};
    vector<int32_t> grads_data = {1, 2, 3, 4};
    vector<float> roi_data(1, 0.0F);
    vector<float> scales_data(4, 0.0F);
    vector<int64_t> size_data = {1, 1, 1, 2};
    vector<int32_t> output(2, 0);
    vector<void*> datas = {(void*)grads_data.data(), (void*)roi_data.data(), (void*)scales_data.data(),
                           (void*)size_data.data(), (void*)output.data()};
    CREATE_RESIZEGRAD_NODEDEF(shapes, data_types, datas, "linear", "half_pixel", "round_prefer_floor", -0.75F);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_UT, NoSizeNoScalesFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 1, 4}, {1}, {4}, {4}, {1, 1, 1, 2}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT};
    vector<float> grads_data = {1.0F, 2.0F, 3.0F, 4.0F};
    vector<float> roi_data(1, 0.0F);
    vector<float> output(2, 0.0F);
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ResizeGrad", "ResizeGrad")
        .Input({"grads", data_types[0], shapes[0], grads_data.data()})
        .Input({"roi", data_types[1], shapes[1], roi_data.data()})
        .Input({"scales", data_types[2], shapes[2], nullptr})
        .Input({"original_size", data_types[3], shapes[3], nullptr})
        .Output({"y", data_types[4], shapes[4], output.data()})
        .Attr("coordinate_transformation_mode", std::string("half_pixel"))
        .Attr("mode", std::string("nearest"))
        .Attr("nearest_mode", std::string("round_prefer_floor"))
        .Attr("cubic_coeff_a", (float)(-0.75F))
        .Attr("data_format", std::string("NCHW"));
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
