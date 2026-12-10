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

using namespace aicpu;

namespace {
constexpr int64_t kInvalidDim = 0;
} // namespace

class TEST_ResizeTrilinear_UT : public testing::Test {};

#define CREATE_NODEDEF(shapes, data_types, datas, align_corners, half_pixel_centers) \
    auto node_def = CpuKernelUtils::CreateNodeDef();                                 \
    NodeDefBuilder(node_def.get(), "ResizeTrilinear", "ResizeTrilinear")             \
        .Input({"x", (data_types)[0], (shapes)[0], (datas)[0]})                      \
        .Output({"y", (data_types)[1], (shapes)[1], (datas)[1]})                     \
        .Attr("align_corners", (bool)(align_corners))                                \
        .Attr("half_pixel_centers", (bool)(half_pixel_centers));

#define ADD_CASE(base_type, aicpu_type)                                                                           \
    TEST_F(TEST_ResizeTrilinear_UT, TestResizeTrilinear_##aicpu_type)                                             \
    {                                                                                                             \
        std::vector<DataType> data_types = {aicpu_type, aicpu_type};                                              \
        std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};                            \
        base_type input[1 * 1 * 2 * 2 * 2] = {base_type(0), base_type(1), base_type(2), base_type(3),             \
                                              base_type(4), base_type(5), base_type(6), base_type(7)};            \
        base_type output[1 * 1 * 4 * 4 * 4];                                                                      \
        base_type output_expect[1 * 1 * 4 * 4 * 4] = {                                                            \
            base_type(0),    base_type(0.25), base_type(0.75), base_type(1),    base_type(0.5),  base_type(0.75), \
            base_type(1.25), base_type(1.5),  base_type(1.5),  base_type(1.75), base_type(2.25), base_type(2.5),  \
            base_type(2),    base_type(2.25), base_type(2.75), base_type(3),    base_type(1),    base_type(1.25), \
            base_type(1.75), base_type(2),    base_type(1.5),  base_type(1.75), base_type(2.25), base_type(2.5),  \
            base_type(2.5),  base_type(2.75), base_type(3.25), base_type(3.5),  base_type(3),    base_type(3.25), \
            base_type(3.75), base_type(4),    base_type(3),    base_type(3.25), base_type(3.75), base_type(4),    \
            base_type(3.5),  base_type(3.75), base_type(4.25), base_type(4.5),  base_type(4.5),  base_type(4.75), \
            base_type(5.25), base_type(5.5),  base_type(5),    base_type(5.25), base_type(5.75), base_type(6),    \
            base_type(4),    base_type(4.25), base_type(4.75), base_type(5),    base_type(4.5),  base_type(4.75), \
            base_type(5.25), base_type(5.5),  base_type(5.5),  base_type(5.75), base_type(6.25), base_type(6.5),  \
            base_type(6),    base_type(6.25), base_type(6.75), base_type(7)};                                     \
        std::vector<void*> datas = {(void*)input, (void*)output};                                                 \
        CREATE_NODEDEF(shapes, data_types, datas, false, true);                                                   \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                                                             \
        EXPECT_EQ(0, std::memcmp(output, output_expect, sizeof(output)));                                         \
    }

// half_pixel_centers = true, upscale 2x2x2 -> 4x4x4 (from canndev source UT)
ADD_CASE(float, DT_FLOAT)

ADD_CASE(Eigen::half, DT_FLOAT16)

// double dtype: same input, expected values are exactly representable in binary floating point
TEST_F(TEST_ResizeTrilinear_UT, TestResizeTrilinear_DT_DOUBLE)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    double input[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    double output[64] = {0};
    double output_expect[64] = {0, 0.25, 0.75, 1, 0.5, 0.75, 1.25, 1.5, 1.5, 1.75, 2.25, 2.5, 2, 2.25, 2.75, 3,
                                1, 1.25, 1.75, 2, 1.5, 1.75, 2.25, 2.5, 2.5, 2.75, 3.25, 3.5, 3, 3.25, 3.75, 4,
                                3, 3.25, 3.75, 4, 3.5, 3.75, 4.25, 4.5, 4.5, 4.75, 5.25, 5.5, 5, 5.25, 5.75, 6,
                                4, 4.25, 4.75, 5, 4.5, 4.75, 5.25, 5.5, 5.5, 5.75, 6.25, 6.5, 6, 6.25, 6.75, 7};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(0, std::memcmp(output, output_expect, sizeof(output)));
}

// float, half_pixel_centers = false, align_corners = false: 2x2x2 -> 3x3x3
// scale = 2/3, source coord = i * 2/3; upper index clamped to in_size-1 so i=2 -> src 1 exactly,
// i=1 -> src 2/3. Effective per-axis coord in {0, 2/3, 1}; y = 4*zc + 2*yc + xc on the ramp input.
TEST_F(TEST_ResizeTrilinear_UT, TestResizeTrilinear_FLOAT_NOCORNERS)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 3, 3, 3}};
    float input[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float output[27] = {0};
    float output_expect[27] = {0.0f,      2.0f / 3,  1.0f,      4.0f / 3,  2.0f,      7.0f / 3,  2.0f,
                               8.0f / 3,  3.0f,      8.0f / 3,  10.0f / 3, 11.0f / 3, 4.0f,      14.0f / 3,
                               5.0f,      14.0f / 3, 16.0f / 3, 17.0f / 3, 4.0f,      14.0f / 3, 5.0f,
                               16.0f / 3, 6.0f,      19.0f / 3, 6.0f,      20.0f / 3, 7.0f};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    // 2/3-family values involve nested float lerps; compare with tolerance instead of exact ==.
    for (size_t i = 0; i < 27; ++i) {
        EXPECT_NEAR(output[i], output_expect[i], 1e-5f);
    }
}

// align_corners = true: 2x2x2 -> 3x3x3, scale = (2-1)/(3-1) = 0.5, source coord = i*0.5
TEST_F(TEST_ResizeTrilinear_UT, TestResizeTrilinear_FLOAT_ALIGN_CORNERS)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 3, 3, 3}};
    float input[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float output[27] = {0};
    // per axis: i=0 -> src 0; i=1 -> src 0.5; i=2 -> src 1. y = 4*zc + 2*yc + xc
    float output_expect[27] = {0, 0.5f, 1,    1, 1.5f, 2,    2, 2.5f, 3,    2, 2.5f, 3,    3, 3.5f,
                               4, 4,    4.5f, 5, 4,    4.5f, 5, 5,    5.5f, 6, 6,    6.5f, 7};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, true, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    // 0.5 is exactly representable, but keep the tolerant compare consistent with the lerp chain.
    for (size_t i = 0; i < 27; ++i) {
        EXPECT_NEAR(output[i], output_expect[i], 1e-5f);
    }
}

// 5D with batch=2, channel=2: input/output batch/channel dims differ from canndev 1x1 case
TEST_F(TEST_ResizeTrilinear_UT, TestResizeTrilinear_FLOAT_BATCH_CHANNEL)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{2, 2, 2, 2, 2}, {2, 2, 3, 3, 3}};
    float input[32] = {0};
    float output[2 * 2 * 27] = {0};
    float output_expect[2 * 2 * 27] = {0};
    // Each (b, c) block is an independent 2x2x2 -> 3x3x3 resize of a ramp 0..7, offset by multiples of
    // 80 so all values and interpolation results are exactly representable in float32.
    for (size_t block = 0; block < 4; ++block) {
        float block_input[8];
        for (size_t k = 0; k < 8; ++k) {
            block_input[k] = static_cast<float>(k) + static_cast<float>(block) * 80.0f;
        }
        for (size_t i = 0; i < 8; ++i) {
            input[block * 8 + i] = block_input[i];
        }
        // expected: same interpolation as 2x2x2 -> 3x3x3; per output index i the source index
        // pair is {0,0}, {0,1}, {1,1} (upper clamped to in_size-1), lerp frac {0, 2/3, 0}
        const size_t lerp[3][2] = {{0, 0}, {0, 1}, {1, 1}};
        const float frac[3] = {0.0f, 2.0f / 3, 0.0f};
        for (size_t dz = 0; dz < 3; ++dz) {
            for (size_t dy = 0; dy < 3; ++dy) {
                for (size_t dx = 0; dx < 3; ++dx) {
                    const size_t zd = lerp[dz][0];
                    const size_t zu = lerp[dz][1];
                    const size_t yd = lerp[dy][0];
                    const size_t yu = lerp[dy][1];
                    const size_t xd = lerp[dx][0];
                    const size_t xu = lerp[dx][1];
                    const float v_zdl_ydl = block_input[zd * 4 + yd * 2 + xd];
                    const float v_zdl_ydu = block_input[zd * 4 + yu * 2 + xd];
                    const float v_zdl_ydl_xu = block_input[zd * 4 + yd * 2 + xu];
                    const float v_zdl_ydu_xu = block_input[zd * 4 + yu * 2 + xu];
                    const float v_zul_ydl = block_input[zu * 4 + yd * 2 + xd];
                    const float v_zul_ydu = block_input[zu * 4 + yu * 2 + xd];
                    const float v_zul_ydl_xu = block_input[zu * 4 + yd * 2 + xu];
                    const float v_zul_ydu_xu = block_input[zu * 4 + yu * 2 + xu];
                    const float top_zdl = v_zdl_ydl + (v_zdl_ydl_xu - v_zdl_ydl) * frac[dx];
                    const float top_zul = v_zul_ydl + (v_zul_ydl_xu - v_zul_ydl) * frac[dx];
                    const float bottom_zdl = v_zdl_ydu + (v_zdl_ydu_xu - v_zdl_ydu) * frac[dx];
                    const float bottom_zul = v_zul_ydu + (v_zul_ydu_xu - v_zul_ydu) * frac[dx];
                    const float zs_dl = top_zdl + (bottom_zdl - top_zdl) * frac[dy];
                    const float zs_ul = top_zul + (bottom_zul - top_zul) * frac[dy];
                    output_expect[block * 27 + dz * 9 + dy * 3 + dx] = zs_dl + (zs_ul - zs_dl) * frac[dz];
                }
            }
        }
    }
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    bool compare = CompareResult(output, output_expect, 2 * 2 * 27);
    EXPECT_EQ(compare, true);
}

// out dims == in dims: identity copy path (2x2x2 -> 2x2x2)
TEST_F(TEST_ResizeTrilinear_UT, TestResizeTrilinear_FLOAT_IDENTITY)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}};
    float input[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float output[8] = {0};
    float output_expect[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(0, std::memcmp(output, output_expect, sizeof(output)));
}

// ===== Exception test cases =====

// input rank != 5
TEST_F(TEST_ResizeTrilinear_UT, INPUT_RANK_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{2, 2, 2}, {1, 1, 4, 4, 4}};
    float input[8] = {0};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// output rank != 5
TEST_F(TEST_ResizeTrilinear_UT, OUTPUT_RANK_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4}};
    float input[8] = {0};
    float output[16] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// zero dim in input
TEST_F(TEST_ResizeTrilinear_UT, INPUT_ZERO_DIM_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, kInvalidDim, 2, 2, 2}, {1, 1, 4, 4, 4}};
    float input[8] = {0};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// zero dim in output
TEST_F(TEST_ResizeTrilinear_UT, OUTPUT_ZERO_DIM_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, kInvalidDim, 4, 4}};
    float input[8] = {0};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// unsupported input dtype (int32)
TEST_F(TEST_ResizeTrilinear_UT, INPUT_DTYPE_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    int32_t input[8] = {0};
    int32_t output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, false, true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// missing output
TEST_F(TEST_ResizeTrilinear_UT, NO_OUTPUT_EXCEPTION)
{
    float input[8] = {0};
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ResizeTrilinear", "ResizeTrilinear")
        .Input({"x", DT_FLOAT, {1, 1, 2, 2, 2}, input})
        .Attr("align_corners", false)
        .Attr("half_pixel_centers", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
