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
#include <cstring>
#include <vector>

using namespace aicpu;

namespace {
const std::vector<int64_t> kEmptyOutputSize = {};
const std::vector<float> kEmptyScales = {};

#define CREATE_NODEDEF(shapes, data_types, datas, output_size, scales, align_corners) \
    auto node_def = CpuKernelUtils::CreateNodeDef();                                  \
    NodeDefBuilder(node_def.get(), "UpsampleTrilinear3d", "UpsampleTrilinear3d")      \
        .Input({"x", (data_types)[0], (shapes)[0], (datas)[0]})                       \
        .Output({"y", (data_types)[1], (shapes)[1], (datas)[1]})                      \
        .Attr("output_size", std::vector<int64_t>(output_size))                       \
        .Attr("scales", std::vector<float>(scales))                                   \
        .Attr("align_corners", (bool)(align_corners));

// x: [1, 1, 2, 2, 2] ramp 0..7, output_size={4,4,4}, align_corners=false, scales={}
// Per-axis: scale=in/out=0.5, src=0.5*(i+0.5)-0.5 -> i=0:0, i=1:0.25, i=2:0.75, i=3:1.25->clamped 1.
// All interpolation results are exact quarters (float32-exact).
const float kQuarterExpect[64] = {
    0, 0.25f, 0.75f, 1, 0.5f, 0.75f, 1.25f, 1.5f, 1.5f, 1.75f, 2.25f, 2.5f, 2, 2.25f, 2.75f, 3,
    1, 1.25f, 1.75f, 2, 1.5f, 1.75f, 2.25f, 2.5f, 2.5f, 2.75f, 3.25f, 3.5f, 3, 3.25f, 3.75f, 4,
    3, 3.25f, 3.75f, 4, 3.5f, 3.75f, 4.25f, 4.5f, 4.5f, 4.75f, 5.25f, 5.5f, 5, 5.25f, 5.75f, 6,
    4, 4.25f, 4.75f, 5, 4.5f, 4.75f, 5.25f, 5.5f, 5.5f, 5.75f, 6.25f, 6.5f, 6, 6.25f, 6.75f, 7};

// align_corners=true: scale=(in-1)/(out-1)=1/3, src=i/3 -> thirds (NOT float32-exact, use EXPECT_NEAR)
const float kThirdExpect[64] = {0 / 3.0f,  1 / 3.0f,  2 / 3.0f,  3 / 3.0f,  2 / 3.0f,  3 / 3.0f,  4 / 3.0f,  5 / 3.0f,
                                4 / 3.0f,  5 / 3.0f,  6 / 3.0f,  7 / 3.0f,  6 / 3.0f,  7 / 3.0f,  8 / 3.0f,  9 / 3.0f,
                                4 / 3.0f,  5 / 3.0f,  6 / 3.0f,  7 / 3.0f,  6 / 3.0f,  7 / 3.0f,  8 / 3.0f,  9 / 3.0f,
                                8 / 3.0f,  9 / 3.0f,  10 / 3.0f, 11 / 3.0f, 10 / 3.0f, 11 / 3.0f, 12 / 3.0f, 13 / 3.0f,
                                8 / 3.0f,  9 / 3.0f,  10 / 3.0f, 11 / 3.0f, 10 / 3.0f, 11 / 3.0f, 12 / 3.0f, 13 / 3.0f,
                                12 / 3.0f, 13 / 3.0f, 14 / 3.0f, 15 / 3.0f, 14 / 3.0f, 15 / 3.0f, 16 / 3.0f, 17 / 3.0f,
                                12 / 3.0f, 13 / 3.0f, 14 / 3.0f, 15 / 3.0f, 14 / 3.0f, 15 / 3.0f, 16 / 3.0f, 17 / 3.0f,
                                16 / 3.0f, 17 / 3.0f, 18 / 3.0f, 19 / 3.0f, 18 / 3.0f, 19 / 3.0f, 20 / 3.0f, 21 / 3.0f};

// [2,2,2]->[3,3,3] batch=2 channel=2: scale=2/3, src=2/3*(i+0.5)-0.5 -> 0, 0.5, 7/6(clamped 1)
// results are exact halves
const float kHalfExpect[27] = {0, 0.5f, 1,    1, 1.5f, 2,    2, 2.5f, 3,    2, 2.5f, 3,    3, 3.5f,
                               4, 4,    4.5f, 5, 4,    4.5f, 5, 5,    5.5f, 6, 6,    6.5f, 7};
} // namespace

class TEST_UPSAMPLE_TRILINEAR3D_UT : public testing::Test {};

// ===== output_size mode, align_corners=false (exact quarters) =====
#define ADD_QUARTER_CASE(base_type, aicpu_type)                                                          \
    TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, TestUpsampleTrilinear3d_##aicpu_type)                           \
    {                                                                                                    \
        std::vector<DataType> data_types = {aicpu_type, aicpu_type};                                     \
        std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};                   \
        base_type input[8] = {base_type(0), base_type(1), base_type(2), base_type(3),                    \
                              base_type(4), base_type(5), base_type(6), base_type(7)};                   \
        base_type output[64] = {base_type(0)};                                                           \
        std::vector<void*> datas = {(void*)input, (void*)output};                                        \
        CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales, false); \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                                                    \
        for (size_t i = 0; i < 64; ++i) {                                                                \
            EXPECT_NEAR(static_cast<double>(output[i]), static_cast<double>(kQuarterExpect[i]), 1e-6);   \
        }                                                                                                \
    }

ADD_QUARTER_CASE(float, DT_FLOAT)

ADD_QUARTER_CASE(double, DT_DOUBLE)

// float16: values 0..7 and their quarters are representable in half precision
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, TestUpsampleTrilinear3d_DT_FLOAT16)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    Eigen::half input[8];
    for (int i = 0; i < 8; ++i) {
        input[i] = Eigen::half(static_cast<float>(i));
    }
    Eigen::half output[64];
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 64; ++i) {
        EXPECT_NEAR(static_cast<float>(output[i]), kQuarterExpect[i], 1e-3f);
    }
}

// ===== output_size mode, align_corners=true (thirds, tolerant) =====
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, TestUpsampleTrilinear3d_FLOAT_ALIGN_CORNERS)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    float input[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales, true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 64; ++i) {
        EXPECT_NEAR(output[i], kThirdExpect[i], 1e-6);
    }
}

// ===== scales mode: scales={2,2,2} equals output_size={4,4,4} values =====
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, TestUpsampleTrilinear3d_FLOAT_SCALES)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    float input[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, kEmptyOutputSize, std::vector<float>({2.0f, 2.0f, 2.0f}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 64; ++i) {
        EXPECT_NEAR(output[i], kQuarterExpect[i], 1e-6);
    }
}

// ===== batch=2 channel=2, downscale 2->3 (exact halves) =====
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, TestUpsampleTrilinear3d_FLOAT_BATCH_CHANNEL)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{2, 2, 2, 2, 2}, {2, 2, 3, 3, 3}};
    float input[32] = {0};
    for (size_t block = 0; block < 4; ++block) {
        for (size_t k = 0; k < 8; ++k) {
            input[block * 8 + k] = static_cast<float>(k) + static_cast<float>(block) * 80.0f;
        }
    }
    float output[2 * 2 * 27] = {0};
    float output_expect[2 * 2 * 27] = {0};
    for (size_t block = 0; block < 4; ++block) {
        for (size_t i = 0; i < 27; ++i) {
            output_expect[block * 27 + i] = kHalfExpect[i] + static_cast<float>(block) * 80.0f;
        }
    }
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({3, 3, 3}), kEmptyScales, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 2 * 2 * 27; ++i) {
        EXPECT_NEAR(output[i], output_expect[i], 1e-6);
    }
}

// ===== identity dims: memcpy fast path =====
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, TestUpsampleTrilinear3d_FLOAT_IDENTITY)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}};
    float input[16];
    for (int i = 0; i < 16; ++i) {
        input[i] = static_cast<float>(i);
    }
    float output[16] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({2, 2, 2}), kEmptyScales, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(0, std::memcmp(output, input, sizeof(input)));
}

// ===== Exception cases =====

// both output_size and scales empty -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, BOTH_EMPTY_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    float input[8] = {0};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, kEmptyOutputSize, kEmptyScales, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// both output_size and scales non-empty -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, BOTH_SET_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    float input[8] = {0};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), std::vector<float>({2.0f, 2.0f, 2.0f}),
                   false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// input rank != 5 -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, INPUT_RANK_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 2, 2, 2}, {1, 4, 4, 4}};
    float input[8] = {0};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// unsupported dtype (int32) -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_UT, INPUT_DTYPE_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    int32_t input[8] = {0};
    int32_t output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
