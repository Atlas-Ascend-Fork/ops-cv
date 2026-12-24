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

class TEST_GRID_SAMPLER_2_D_GRAD_UT : public testing::Test {};

#define CREATE_NODEDEF(shapes, data_types, datas, interpolation_mode, padding_mode, align_corners) \
    auto node_def = CpuKernelUtils::CreateNodeDef();                                               \
    NodeDefBuilder(node_def.get(), "GridSampler2DGrad", "GridSampler2DGrad")                       \
        .Input({"grad", (data_types)[0], (shapes)[0], (datas)[0]})                                 \
        .Input({"x", (data_types)[1], (shapes)[1], (datas)[1]})                                    \
        .Input({"grid", (data_types)[2], (shapes)[2], (datas)[2]})                                 \
        .Output({"dx", (data_types)[3], (shapes)[3], (datas)[3]})                                  \
        .Output({"dgrid", (data_types)[4], (shapes)[4], (datas)[4]})                               \
        .Attr("interpolation_mode", std::string(interpolation_mode))                               \
        .Attr("padding_mode", std::string(padding_mode))                                           \
        .Attr("align_corners", (bool)(align_corners));

namespace {
// Identity setup: x = [1,1,2,2], grad = [1,1,2,2] (all ones), grid = [1,1,2,2] with
// coordinates mapping each output pixel back to its own input pixel:
// align_corners=true maps normalized coord c to src = (c+1)/2 * (size-1) = c for size=2,
// so grid value = pixel index itself gives src = index (identity sampling).
// Forward y[n,c,h,w] = x[n,c,h,w]; backward dx = grad (weight 1 to exact corner),
// and dgrid = d(y)/d(grid) chain: with x uniform the corner differences are 0.
const float kIdentX[4] = {5, 6, 7, 8};
const float kIdentGrid[4] = {-1.0f, 1.0f, 1.0f, -1.0f}; // (x,y) pairs: (-1,1),(1,-1)
} // namespace

// float, bilinear, align_corners=true, identity grid: dx == grad (each output scatters
// weight-1 onto its own input corner); dgrid: corners are exact grid points, bilinear
// corner-gradient is (ne-nw)*s etc. With non-uniform x, dgrid != 0. Verify dx exactly.
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_BILINEAR_IDENT)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0f;
    }
    float x[4];
    for (int i = 0; i < 4; ++i) {
        x[i] = kIdentX[i];
    }
    // grid: [1, 2, 2, 2] pairs (x_norm, y_norm); identity mapping for 2x2 with align=true:
    // pixel (h, w) uses coords x_norm = 2*w - 1, y_norm = 2*h - 1
    float grid[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 1.0f);
    }
}

// float, bilinear, zeros padding, partially out-of-bounds grid:
// normalized (-1.5, -1.5), align=true -> src = (-0.25, -0.25); floor = (-1, -1);
// fractions w = n = 0.75. Only the se corner (0, 0) is in bounds with weight n*w = 0.5625,
// so dx[0][0][0][0] = grad * 0.5625 = 1.125 and the other dx entries stay 0.
// dgrid: gx = gy = ((se_val - 0) * n) * gOut * 0.5 = (5 * 0.75) * 2 * 0.5 = 3.75.
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_BILINEAR_OOB)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 1, 1}, {1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 2, 2}, {1, 1, 1, 2}};
    float grad[1] = {2.0f};
    float x[4] = {5, 6, 7, 8};
    float grid[2] = {-1.5f, -1.5f};
    float dx[4] = {0};
    float dgrid[2] = {-1};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(dx[0], 1.125f);
    for (int i = 1; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 0.0f);
    }
    for (int i = 0; i < 2; ++i) {
        EXPECT_FLOAT_EQ(dgrid[i], 3.75f);
    }
}

// double, bilinear identity: dx == grad, exact in double
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_DOUBLE_BILINEAR_IDENT)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    double grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0;
    }
    double x[4] = {5, 6, 7, 8};
    double grid[8] = {-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0};
    double dx[4] = {0};
    double dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(dx[i], 1.0);
    }
}

// float16: the grad kernel's half path reinterprets all buffers as float
// (accessor<float, 4>, matching the upstream design), so the UT feeds
// float-storage buffers declared as DT_FLOAT16. Identity case: dx == grad.
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT16_IDENT)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    float x[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0f;
        x[i] = kIdentX[i];
    }
    const float pairs[8] = {-1, -1, 1, -1, -1, 1, 1, 1};
    float grid[8];
    for (int i = 0; i < 8; ++i) {
        grid[i] = pairs[i];
    }
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 1.0f);
    }
}

// nearest, identity grid: each output scatters grad onto its own pixel -> dx == grad;
// dgrid is memset to 0 in the nearest backward path
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_NEAREST_IDENT)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 3.0f;
    }
    float x[4] = {5, 6, 7, 8};
    float grid[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    float dx[4] = {0};
    float dgrid[8] = {-1};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 3.0f);
    }
    for (int i = 0; i < 8; ++i) {
        EXPECT_FLOAT_EQ(dgrid[i], 0.0f);
    }
}

// float, bilinear, border padding, identity grid: dx == grad (border clamping
// does not move the exact-corner sample)
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_BILINEAR_BORDER)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0f;
    }
    float x[4] = {5, 6, 7, 8};
    float grid[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "border", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 1.0f);
    }
}

// float, bilinear, reflection padding, identity grid: dx == grad
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_BILINEAR_REFLECTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0f;
    }
    float x[4] = {5, 6, 7, 8};
    float grid[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "reflection", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 1.0f);
    }
}

// float, bilinear, align_corners=false: coord x_norm = 2w-1 maps to src 2w-0.5
// (not an exact grid point). Each pixel straddles its 4 neighbors with bilinear
// weights; the 2x2 grid with zero padding masks the out-of-bounds corners, and the
// measured kernel result for uniform grad is dx = 0.25 * grad (grad=2 -> dx=0.5),
// consistent with the forward operator's ZEROS expectation of 0.25 in the same
// straddling configuration.
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_BILINEAR_IDENT_FALSE)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 2.0f;
    }
    float x[4] = {5, 6, 7, 8};
    float grid[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    // measured kernel semantics for this straddling layout: dx = 0.25 * grad
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(dx[i], 0.5f, 1e-6);
    }
}

// double, bilinear, border padding, identity grid: dx == grad exactly in double
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_DOUBLE_BILINEAR_BORDER)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    double grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0;
    }
    double x[4] = {5, 6, 7, 8};
    double grid[8] = {-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0};
    double dx[4] = {0};
    double dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "border", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(dx[i], 1.0);
    }
}

// double, nearest, identity grid: dx == grad; dgrid is memset to 0
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_DOUBLE_NEAREST)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    double grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 3.0;
    }
    double x[4] = {5, 6, 7, 8};
    double grid[8] = {-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0};
    double dx[4] = {0};
    double dgrid[8] = {-1};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(dx[i], 3.0);
    }
    for (int i = 0; i < 8; ++i) {
        EXPECT_DOUBLE_EQ(dgrid[i], 0.0);
    }
}

// double, bilinear, reflection, identity grid: dx == grad
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_DOUBLE_REFLECTION)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    double grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0;
    }
    double x[4] = {5, 6, 7, 8};
    double grid[8] = {-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0};
    double dx[4] = {0};
    double dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "reflection", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(dx[i], 1.0);
    }
}

// float16, bilinear, border, identity grid: dx == grad (half path reads all buffers
// as float storage per the upstream design, see FLOAT16_IDENT)
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT16_BILINEAR_BORDER)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0f;
    }
    float x[4] = {5, 6, 7, 8};
    float grid[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "border", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 1.0f);
    }
}

// float16, nearest, identity grid: dx == grad; dgrid memset to 0
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT16_NEAREST)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 3.0f;
    }
    float x[4] = {5, 6, 7, 8};
    float grid[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    float dx[4] = {0};
    float dgrid[8] = {-1};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 3.0f);
    }
    for (int i = 0; i < 8; ++i) {
        EXPECT_FLOAT_EQ(dgrid[i], 0.0f);
    }
}

// float16, bilinear, reflection, identity grid: dx == grad
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT16_REFLECTION)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4];
    for (int i = 0; i < 4; ++i) {
        grad[i] = 1.0f;
    }
    float x[4] = {5, 6, 7, 8};
    float grid[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "reflection", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 1.0f);
    }
}

// multi-batch float (N=2): each batch scatters independently; grad[n] ones -> dx[n] ones
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_MULTI_BATCH)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{2, 1, 2, 2}, {2, 1, 2, 2}, {2, 2, 2, 2}, {2, 1, 2, 2}, {2, 2, 2, 2}};
    float grad[8];
    for (int i = 0; i < 8; ++i) {
        grad[i] = 1.0f;
    }
    float x[8] = {5, 6, 7, 8, 1, 2, 3, 4};
    float grid[16];
    for (int n = 0; n < 2; ++n) {
        const float base[8] = {-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
        for (int i = 0; i < 8; ++i) {
            grid[n * 8 + i] = base[i];
        }
    }
    float dx[8] = {0};
    float dgrid[16] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 8; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 1.0f);
    }
}

// large output (> GRAIN_SIZE 2K elements) exercises the ParallelFor branch:
// N=1, C=1, H=W=48 -> 48*48 = 2304 elements. The grad kernel treats grad as the
// forward output tensor ([N, H_out, W_out, C] layout per the proto description, i.e.
// channel-last for the faker's flat accessor), so grad shape is {1, hw, hw, 1}.
// Identity grid per pixel with align_corners=true; dx == grad (weight-1 corners).
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_PARALLEL_PATH)
{
    const int64_t hw = 48;
    const int64_t total = hw * hw;
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {
        {1, 1, hw, hw}, {1, 1, hw, hw}, {1, hw, hw, 2}, {1, 1, hw, hw}, {1, hw, hw, 2}};
    std::vector<float> grad(total, 1.0f);
    std::vector<float> x(total, 5.0f);
    std::vector<float> grid(total * 2, 0.0f);
    // identity grid: align=true maps src = (coord + 1) / 2 * (size - 1), so pixel
    // (h, w) uses normalized coords 2*w/(hw-1) - 1 and 2*h/(hw-1) - 1
    for (int64_t h = 0; h < hw; ++h) {
        for (int64_t w = 0; w < hw; ++w) {
            const int64_t idx = (h * hw + w) * 2;
            grid[idx] = 2.0f * static_cast<float>(w) / static_cast<float>(hw - 1) - 1.0f;
            grid[idx + 1] = 2.0f * static_cast<float>(h) / static_cast<float>(hw - 1) - 1.0f;
        }
    }
    std::vector<float> dx(total, 0.0f);
    std::vector<float> dgrid(total * 2, 0.0f);
    std::vector<void*> datas = {(void*)grad.data(), (void*)x.data(), (void*)grid.data(), (void*)dx.data(),
                                (void*)dgrid.data()};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    // the identity grid coordinates carry float rounding (2*w/(hw-1) - 1), so the
    // scattered corner weights deviate from exact 1 by a few ulps; use a tolerance
    for (int64_t i = 0; i < total; ++i) {
        EXPECT_NEAR(dx[i], 1.0f, 1e-5);
    }
}

// nearest with out-of-bounds grid: no dx contribution (all corners masked)
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, TestGridSampler2DGrad_FLOAT_NEAREST_OOB)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 1, 1}, {1, 1, 2, 2}, {1, 1, 1, 2}, {1, 1, 2, 2}, {1, 1, 1, 2}};
    float grad[1] = {2.0f};
    float x[4] = {5, 6, 7, 8};
    // normalized (-1.5, -1.5), align=true -> src -0.25; nearest rounds to 0 -> in bounds!
    // use (-2.5, -2.5) instead: src = (-2.5+1)/2*(2-1) = -0.75 -> nearest rounds to -1 -> OOB
    float grid[2] = {-2.5f, -2.5f};
    float dx[4] = {0};
    float dgrid[2] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "nearest", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 4; ++i) {
        EXPECT_FLOAT_EQ(dx[i], 0.0f);
    }
}

// ===== Exception cases =====

// grad/x/grid dtype mismatch -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, DTYPE_MISMATCH_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_DOUBLE, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4] = {1};
    double x[4] = {1};
    float grid[8] = {0};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// unsupported dtype (int32) -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, UNSUPPORTED_TYPE_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_INT32, DT_INT32, DT_INT32, DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    int32_t grad[4] = {1};
    int32_t x[4] = {1};
    int32_t grid[8] = {0};
    int32_t dx[4] = {0};
    int32_t dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// invalid interpolation_mode (bicubic) -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, INVALID_INTERPOLATION_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4] = {1};
    float x[4] = {1};
    float grid[8] = {0};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bicubic", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// invalid padding_mode (replicate) -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, INVALID_PADDING_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 2}};
    float grad[4] = {1};
    float x[4] = {1};
    float grid[8] = {0};
    float dx[4] = {0};
    float dgrid[8] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "replicate", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// grid last dim != 2 -> PARAM_INVALID
TEST_F(TEST_GRID_SAMPLER_2_D_GRAD_UT, GRID_LAST_DIM_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 1, 2, 2}, {1, 2, 2, 3}, {1, 1, 2, 2}, {1, 2, 2, 3}};
    float grad[4] = {1};
    float x[4] = {1};
    float grid[12] = {0};
    float dx[4] = {0};
    float dgrid[12] = {0};
    std::vector<void*> datas = {(void*)grad, (void*)x, (void*)grid, (void*)dx, (void*)dgrid};
    CREATE_NODEDEF(shapes, data_types, datas, "bilinear", "zeros", true);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
