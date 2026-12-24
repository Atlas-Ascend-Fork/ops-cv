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

class TEST_GRID_SAMPLER_2_D_UT : public testing::Test {};

#define CREATE_NODEDEF(shapes, data_types, datas, interpolation_mode, padding_mode, align_corners) \
    auto node_def = CpuKernelUtils::CreateNodeDef();                                               \
    NodeDefBuilder(node_def.get(), "GridSampler2D", "GridSampler2D")                               \
        .Input({"x", (data_types)[0], (shapes)[0], (datas)[0]})                                    \
        .Input({"grid", (data_types)[1], (shapes)[1], (datas)[1]})                                 \
        .Output({"y", (data_types)[2], (shapes)[2], (datas)[2]})                                   \
        .Attr("interpolation_mode", std::string(interpolation_mode))                               \
        .Attr("padding_mode", std::string(padding_mode))                                           \
        .Attr("align_corners", (bool)(align_corners));

namespace {
// x: [1, 1, 2, 2] = {{1, 2}, {3, 4}}, grid: [1, 1, 1, 2] = {(-1, -1)}, y: [1, 1, 1, 1].
// align_corners=true maps (-1,-1) to source corner (0,0) -> y = x[0,0] = 1 (exact bilinear corner).
// align_corners=false maps (-1,-1) to ((-1+1)*2-1)/2 = -0.5 -> out of bounds, zeros padding -> y = 0.
const float kX4[4] = {1, 2, 3, 4};
const float kGridCorner[2] = {-1.0f, -1.0f};
} // namespace

// float, bilinear, align_corners=true: grid (-1,-1) samples exact corner x[0][0]=1
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_BILINEAR_ALIGN)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kX4[i];
    }
    float grid[2] = {kGridCorner[0], kGridCorner[1]};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(output[0], 1.0f);
}

// float, bilinear, align_corners=false, zeros: grid (-1,-1) maps to -0.5 (out of bounds) -> 0
// float, bilinear, align_corners=false, zeros: grid (-1,-1) maps to src -0.5.
// floor(-0.5)=-1: 3 of 4 corners out of bounds; in-bounds corner (0,0) keeps
// weight (x_tse-x)*(y_tse-y) = 0.25 -> y = x[0][0]*0.25 = 0.25.
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_BILINEAR_ZEROS)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kX4[i];
    }
    float grid[2] = {kGridCorner[0], kGridCorner[1]};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(output[0], 0.25f);
}

// float, bilinear, center sample (0,0) with align_corners=false:
// (0,0) maps to ((0+1)*2-1)/2 = 0.5 -> average of x[0][0..1] and x[1][0..1] = (1+2+3+4)/4 = 2.5
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_BILINEAR_CENTER)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kX4[i];
    }
    float grid[2] = {0.0f, 0.0f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(output[0], 2.5f, 1e-6);
}

// float, nearest, align_corners=true: grid (0,0) maps to 0.5 -> nearbyint rounds to 0 (banker's) -> x[0][0]=1
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_NEAREST)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kX4[i];
    }
    float grid[2] = {0.0f, 0.0f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(output[0], 1.0f);
}

// float, bilinear, border padding: grid (5, 5) clamps to source corner (1,1) -> x[1][1]=4
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_BORDER)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kX4[i];
    }
    float grid[2] = {5.0f, 5.0f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "border", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(output[0], 4.0f);
}

// float, bilinear, reflection padding: grid (-1.5, -1.5), align_corners=false.
// src = ((-1.5+1)*2-1)/2 = -1.0; reflect(coord=-1, twice_low=-1, twice_high=3):
// min=-0.5, span=2, coord=|-1-(-0.5)|=0.5, extra=0.5, flips=0 -> 0.5-0.5 = 0.
// src=0 is an exact grid point -> y = x[0][0] = 1.
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_REFLECTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kX4[i];
    }
    float grid[2] = {-1.5f, -1.5f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "reflection", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(output[0], 1.0f, 1e-6);
}

// double: same corner case as FLOAT_BILINEAR_ALIGN
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_DOUBLE)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    double x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = static_cast<double>(kX4[i]);
    }
    double grid[2] = {-1.0, -1.0};
    double output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_DOUBLE_EQ(output[0], 1.0);
}

// float16: corner sample exact (1.0 representable in half)
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT16)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    Eigen::half x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = Eigen::half(kX4[i]);
    }
    Eigen::half grid[2];
    grid[0] = Eigen::half(-1.0f);
    grid[1] = Eigen::half(-1.0f);
    Eigen::half output[1];
    output[0] = Eigen::half(0.0f);
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(static_cast<float>(output[0]), 1.0f);
}

// large y (> kMaxSizeSerial 64KB) exercises the ParallelFor Call2 path:
// N=1, C=4, H=W=64 -> y = 4*64*64*4B = 64KB, grid all center coords -> every output = 2.5 (ramp x per channel)
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_PARALLEL_PATH)
{
    const int64_t c_dim = 4;
    const int64_t hw = 64;
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, c_dim, 2, 2}, {1, hw, hw, 2}, {1, c_dim, hw, hw}};
    std::vector<float> x(c_dim * 4);
    for (int64_t c = 0; c < c_dim; ++c) {
        for (int i = 0; i < 4; ++i) {
            x[c * 4 + i] = kX4[i];
        }
    }
    std::vector<float> grid(hw * hw * 2, 0.0f);
    std::vector<float> output(c_dim * hw * hw, 0.0f);
    std::vector<void*> datas = {(void*)x.data(), (void*)grid.data(), (void*)output.data()};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_NEAR(output[i], 2.5f, 1e-6);
    }
}

// double, border padding: same clamping as FLOAT_BORDER -> x[1][1] = 4
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_DOUBLE_BORDER)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    double x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = static_cast<double>(kX4[i]);
    }
    double grid[2] = {5.0, 5.0};
    double output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "border", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_DOUBLE_EQ(output[0], 4.0);
}

// double, reflection padding: same mapping as FLOAT_REFLECTION -> x[0][0] = 1
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_DOUBLE_REFLECTION)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    double x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = static_cast<double>(kX4[i]);
    }
    double grid[2] = {-1.5, -1.5};
    double output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "reflection", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(output[0], 1.0, 1e-9);
}

// double, nearest: same corner-rounding as FLOAT_NEAREST -> x[0][0] = 1
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_DOUBLE_NEAREST)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    double x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = static_cast<double>(kX4[i]);
    }
    double grid[2] = {0.0, 0.0};
    double output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_DOUBLE_EQ(output[0], 1.0);
}

// float, nearest, border padding: grid (5, 5) clamps to (1, 1) -> x[1][1] = 4
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_NEAREST_BORDER)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kX4[i];
    }
    float grid[2] = {5.0f, 5.0f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "border", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(output[0], 4.0f);
}

// float, nearest, reflection padding: grid (-1.5, -1.5) reflects to src 0 -> x[0][0] = 1
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_NEAREST_REFLECTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kX4[i];
    }
    float grid[2] = {-1.5f, -1.5f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "reflection", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(output[0], 1.0f);
}

// float16, border padding: grid (5, 5) clamps to (1, 1) -> x[1][1] = 4
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT16_BORDER)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    Eigen::half x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = Eigen::half(kX4[i]);
    }
    Eigen::half grid[2];
    grid[0] = Eigen::half(5.0f);
    grid[1] = Eigen::half(5.0f);
    Eigen::half output[1];
    output[0] = Eigen::half(0.0f);
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "border", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(static_cast<float>(output[0]), 4.0f);
}

// float16, nearest: grid (0, 0) with align=true rounds to 0 -> x[0][0] = 1
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT16_NEAREST)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    Eigen::half x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = Eigen::half(kX4[i]);
    }
    Eigen::half grid[2];
    grid[0] = Eigen::half(0.0f);
    grid[1] = Eigen::half(0.0f);
    Eigen::half output[1];
    output[0] = Eigen::half(0.0f);
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(static_cast<float>(output[0]), 1.0f);
}

// float16, nearest, reflection: grid (-1.5, -1.5) reflects to src 0 -> x[0][0] = 1
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT16_NEAREST_REFLECTION)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    Eigen::half x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = Eigen::half(kX4[i]);
    }
    Eigen::half grid[2];
    grid[0] = Eigen::half(-1.5f);
    grid[1] = Eigen::half(-1.5f);
    Eigen::half output[1];
    output[0] = Eigen::half(0.0f);
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "reflection", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(static_cast<float>(output[0]), 1.0f);
}

// float16 parallel path (> kMaxSizeSerialHalf 8KB): all-center grid -> every output = 2.5
// (weights 0.25 each over 1,2,3,4; half path computes coordinates in float domain)
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT16_PARALLEL_PATH)
{
    const int64_t c_dim = 4;
    const int64_t hw = 64;
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, c_dim, 2, 2}, {1, hw, hw, 2}, {1, c_dim, hw, hw}};
    std::vector<Eigen::half> x(c_dim * 4);
    for (int64_t c = 0; c < c_dim; ++c) {
        for (int i = 0; i < 4; ++i) {
            x[c * 4 + i] = Eigen::half(kX4[i]);
        }
    }
    std::vector<Eigen::half> grid(hw * hw * 2, Eigen::half(0.0f));
    std::vector<Eigen::half> output(c_dim * hw * hw, Eigen::half(0.0f));
    std::vector<void*> datas = {(void*)x.data(), (void*)grid.data(), (void*)output.data()};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_NEAR(static_cast<float>(output[i]), 2.5f, 1e-2);
    }
}

// double parallel path (> kMaxSizeSerial 64KB): N=1, C=4, H=W=48, double 8B
// -> 4*48*48*8 = 72KB; grid all center -> every output = 2.5
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_DOUBLE_PARALLEL_PATH)
{
    const int64_t c_dim = 4;
    const int64_t hw = 48;
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, c_dim, 2, 2}, {1, hw, hw, 2}, {1, c_dim, hw, hw}};
    std::vector<double> x(c_dim * 4);
    for (int64_t c = 0; c < c_dim; ++c) {
        for (int i = 0; i < 4; ++i) {
            x[c * 4 + i] = kX4[i];
        }
    }
    std::vector<double> grid(hw * hw * 2, 0.0);
    std::vector<double> output(c_dim * hw * hw, 0.0);
    std::vector<void*> datas = {(void*)x.data(), (void*)grid.data(), (void*)output.data()};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_NEAR(output[i], 2.5, 1e-9);
    }
}

// multi-batch float: N=2 exercises the batch stride path (Call1 loop over n)
TEST_F(TEST_GRID_SAMPLER_2_D_UT, TestGridSampler2D_FLOAT_MULTI_BATCH)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{2, 1, 2, 2}, {2, 1, 1, 2}, {2, 1, 1, 1}};
    float x[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float grid[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
    float output[2] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(output[0], 1.0f);
    EXPECT_FLOAT_EQ(output[1], 5.0f);
}

// ===== Exception cases =====

// x and grid dtype mismatch -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_UT, DTYPE_MISMATCH_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT16, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4] = {1, 2, 3, 4};
    Eigen::half grid[2];
    grid[0] = Eigen::half(-1.0f);
    grid[1] = Eigen::half(-1.0f);
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// unsupported dtype (int32 x) -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_UT, UNSUPPORTED_TYPE_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_INT32, DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    int32_t x[4] = {1, 2, 3, 4};
    int32_t grid[2] = {-1, -1};
    int32_t output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// invalid interpolation_mode -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_UT, INVALID_INTERPOLATION_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4] = {1, 2, 3, 4};
    float grid[2] = {-1.0f, -1.0f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bicubic", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// invalid padding_mode -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_UT, INVALID_PADDING_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4] = {1, 2, 3, 4};
    float grid[2] = {-1.0f, -1.0f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "replicate", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// grid last dim != 2 -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_UT, GRID_LAST_DIM_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 1, 3}, {1, 1, 1, 1}};
    float x[4] = {1, 2, 3, 4};
    float grid[3] = {-1.0f, -1.0f, 0.0f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// x rank != 4 -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_UT, X_RANK_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 2, 2}, {1, 1, 1, 2}, {1, 1, 1, 1}};
    float x[4] = {1, 2, 3, 4};
    float grid[2] = {-1.0f, -1.0f};
    float output[1] = {0};
    std::vector<void*> datas = {(void*)x, (void*)grid, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
