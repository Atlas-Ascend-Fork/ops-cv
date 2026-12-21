/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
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
// Upsampled grad_output 2x2x2 -> grad_input 4x4x4 (output_size mode, align_corners=false):
// per-axis ratio = in/out = 0.5; src = 0.5*(i+0.5)-0.5. Weights of every output sum to 1,
// so an all-ones grad_output scatters 64 evenly onto 8 inputs -> every grad_input = 8.
const float kUpscaleAll8[8] = {8, 8, 8, 8, 8, 8, 8, 8};
} // namespace

class TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT : public testing::Test {};

#define CREATE_NODEDEF(shapes, data_types, datas, input_size, output_size, scales, align_corners) \
    auto node_def = CpuKernelUtils::CreateNodeDef();                                              \
    NodeDefBuilder(node_def.get(), "UpsampleTrilinear3dGrad", "UpsampleTrilinear3dGrad")          \
        .Input({"grad_output", (data_types)[0], (shapes)[0], (datas)[0]})                         \
        .Output({"y", (data_types)[1], (shapes)[1], (datas)[1]})                                  \
        .Attr("input_size", std::vector<int64_t>(input_size))                                     \
        .Attr("output_size", std::vector<int64_t>(output_size))                                   \
        .Attr("scales", std::vector<float>(scales))                                               \
        .Attr("align_corners", (bool)(align_corners));

// float: 2->4 upscale, output_size mode, align=false, all-ones grad -> all 8s
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, TestUpsampleTrilinear3dGrad_DT_FLOAT)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64];
    for (int i = 0; i < 64; ++i) {
        grad_output[i] = 1.0f;
    }
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(output[i], kUpscaleAll8[i]);
    }
}

// double: same upscale case
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, TestUpsampleTrilinear3dGrad_DT_DOUBLE)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    double grad_output[64];
    for (int i = 0; i < 64; ++i) {
        grad_output[i] = 1.0;
    }
    double output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(output[i], 8.0);
    }
}

// float16: fp16 accumulation happens in a float scratch buffer then casts back; all-ones
// grad keeps every accumulation exact in half too (8 is representable)
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, TestUpsampleTrilinear3dGrad_DT_FLOAT16)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    Eigen::half grad_output[64];
    for (int i = 0; i < 64; ++i) {
        grad_output[i] = Eigen::half(1.0f);
    }
    Eigen::half output[8];
    for (int i = 0; i < 8; ++i) {
        output[i] = Eigen::half(0.0f);
    }
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(static_cast<float>(output[i]), 8.0f);
    }
}

// float: 4->2 downscale, grad_output = 1..8 (ramp), align=false
// ratio = 2; src = 2*(i+0.5)-0.5 -> i=0: 0.5 (l1=0.5), i=1: 2.5 (i0=2, l1=0.5)
// expected values are exact eighths derived from the upstream scatter formula
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, TestUpsampleTrilinear3dGrad_FLOAT_DOWNSCALE)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    float grad_output[8];
    for (int i = 0; i < 8; ++i) {
        grad_output[i] = static_cast<float>(i + 1);
    }
    float output[64] = {0};
    // ratio = 2; src = 2*(i+0.5)-0.5 -> i=0: 0.5, i=1: 2.5; both give l0 = l1 = 0.5 on
    // every axis, so all 8 scatter weights are 1/8 and grad_input[d,h,w] receives only
    // from the single output (d/2, h/2, w/2): expect[d,h,w] = g[d/2,h/2,w/2] / 8.
    float output_expect[64];
    for (int d = 0; d < 4; ++d) {
        for (int h = 0; h < 4; ++h) {
            for (int w = 0; w < 4; ++w) {
                output_expect[d * 16 + h * 4 + w] = grad_output[(d / 2) * 4 + (h / 2) * 2 + (w / 2)] / 8.0f;
            }
        }
    }
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 4, 4, 4}), std::vector<int64_t>({2, 2, 2}),
                   std::vector<float>({}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 64; ++i) {
        EXPECT_NEAR(output[i], output_expect[i], 1e-6);
    }
}

// float: 2->4 upscale, output_size mode, align_corners=true, all-ones grad
// scale = (in-1)/(out-1) = 1/3; src = i/3 -> i=1,2 land strictly between inputs
// (l1 = 1/3 or 2/3), i=0 and i=3 hit exact corners. Corner weights:
//   out 0 -> (i0=0, l0=1); out 3 -> (i1=1, l1=1); outs 1,2 split 2/3+1/3 and 1/3+2/3.
// Three-axis product sum over the 4 outputs mapping near each input gives 8 for
// every input (weights of all outputs sum to 1 per axis, all-ones grad). The
// thirds are not float32-exact, so compare with EXPECT_NEAR like the forward UT.
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, TestUpsampleTrilinear3dGrad_FLOAT_ALIGN_CORNERS)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64];
    for (int i = 0; i < 64; ++i) {
        grad_output[i] = 1.0f;
    }
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({}), true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_NEAR(output[i], kUpscaleAll8[i], 1e-5);
    }
}

// float: scales mode {2,2,2} equals the output_size={4,4,4} upscale case
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, TestUpsampleTrilinear3dGrad_FLOAT_SCALES)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64];
    for (int i = 0; i < 64; ++i) {
        grad_output[i] = 1.0f;
    }
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({}),
                   std::vector<float>({2.0f, 2.0f, 2.0f}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(output[i], 8.0f);
    }
}

// ===== Exception cases =====

// both output_size and scales set -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, BOTH_SCALES_OUTPUT_SIZE_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64] = {1.0f};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({2.0f, 2.0f, 2.0f}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// both output_size and scales empty -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, BOTH_EMPTY_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64] = {1.0f};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({}),
                   std::vector<float>({}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// input_size mismatch with grad_input shape -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, INPUT_SIZE_NOT_MATCH_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64] = {1.0f};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 3, 3, 3}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// input rank != 5 -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, INPUT_RANK_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 4, 4, 4}, {1, 2, 2, 2}};
    float grad_output[64] = {1.0f};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// unsupported dtype (int32) -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_TRILINEAR3D_GRAD_UT, UNSUPPORTED_TYPE_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    int32_t grad_output[64] = {1};
    int32_t output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({}), false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
