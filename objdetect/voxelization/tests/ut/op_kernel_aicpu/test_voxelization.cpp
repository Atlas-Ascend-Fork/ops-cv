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
#include <vector>

using namespace std;
using namespace aicpu;
using float16 = Eigen::half;

namespace {
constexpr uint64_t kCase1VoxelShape = 16;
constexpr uint64_t kCase1CoorShape = 6;
constexpr uint64_t kCase1PointShape = 2;
constexpr uint64_t kCase1VoxelNumShape = 1;
constexpr double kAtol = 0.0001;
constexpr double kDoubleAtol = 0.001;

// canndev voxelization 源侧用例数据：points 为 [2, 4]，两个点落在同一个体素内
const float kPoints[8] = {18.324F, 0.049F, 0.829F, 5.069F, 18.344F, 0.106F, 0.829F, 5.069F};
const float kVoxelSize[3] = {0.5F, 0.5F, 0.5F};
const float kCoorsRange[6] = {0.F, -40.F, -3.F, 70.4F, 40.F, 1.F};
const float kExpectVoxels[kCase1VoxelShape] = {18.324F, 0.049F, 0.829F, 5.069F, 18.344F, 0.106F, 0.829F, 5.069F,
                                               0.F,     0.F,    0.F,    0.F,    0.F,     0.F,    0.F,    0.F};
const int32_t kExpectCoors[kCase1CoorShape] = {7, 80, 36, 0, 0, 0};
const int32_t kExpectPointNum[kCase1PointShape] = {2, 0};
} // namespace

class TEST_VOXELIZATION_UT : public testing::Test {};

TEST_F(TEST_VOXELIZATION_UT, float_basic)
{
    float points[8];
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kPoints, kPoints + 8, points);
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    float voxels[kCase1VoxelShape] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT, {2, 4}, (void*)points})
        .Input({"voxel_size", DT_FLOAT, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT, {6}, (void*)coorsRange})
        .Output({"voxels", DT_FLOAT, {2, 2, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (uint64_t i = 0; i < kCase1VoxelShape; i++) {
        EXPECT_NEAR(voxels[i], kExpectVoxels[i], kAtol);
    }
    for (uint64_t i = 0; i < kCase1CoorShape; i++) {
        EXPECT_EQ(coors[i], kExpectCoors[i]);
    }
    for (uint64_t i = 0; i < kCase1PointShape; i++) {
        EXPECT_EQ(pointNum[i], kExpectPointNum[i]);
    }
    EXPECT_EQ(voxelNum[0], 1);
}

TEST_F(TEST_VOXELIZATION_UT, double_basic)
{
    double points[8];
    double voxelSize[3];
    double coorsRange[6];
    for (int i = 0; i < 8; i++) {
        points[i] = static_cast<double>(kPoints[i]);
    }
    for (int i = 0; i < 3; i++) {
        voxelSize[i] = static_cast<double>(kVoxelSize[i]);
    }
    for (int i = 0; i < 6; i++) {
        coorsRange[i] = static_cast<double>(kCoorsRange[i]);
    }
    double voxels[kCase1VoxelShape] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_DOUBLE, {2, 4}, (void*)points})
        .Input({"voxel_size", DT_DOUBLE, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_DOUBLE, {6}, (void*)coorsRange})
        .Output({"voxels", DT_DOUBLE, {2, 2, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (uint64_t i = 0; i < kCase1VoxelShape; i++) {
        EXPECT_NEAR(voxels[i], static_cast<double>(kExpectVoxels[i]), kDoubleAtol);
    }
    for (uint64_t i = 0; i < kCase1CoorShape; i++) {
        EXPECT_EQ(coors[i], kExpectCoors[i]);
    }
    for (uint64_t i = 0; i < kCase1PointShape; i++) {
        EXPECT_EQ(pointNum[i], kExpectPointNum[i]);
    }
    EXPECT_EQ(voxelNum[0], 1);
}

TEST_F(TEST_VOXELIZATION_UT, float16_basic)
{
    float16 points[8];
    float16 voxelSize[3];
    float16 coorsRange[6];
    for (int i = 0; i < 8; i++) {
        points[i] = float16(kPoints[i]);
    }
    for (int i = 0; i < 3; i++) {
        voxelSize[i] = float16(kVoxelSize[i]);
    }
    for (int i = 0; i < 6; i++) {
        coorsRange[i] = float16(kCoorsRange[i]);
    }
    float16 voxels[kCase1VoxelShape] = {float16(0.F)};
    float16 expectVoxels[kCase1VoxelShape];
    for (uint64_t i = 0; i < kCase1VoxelShape; i++) {
        expectVoxels[i] = float16(kExpectVoxels[i]);
    }
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT16, {2, 4}, (void*)points})
        .Input({"voxel_size", DT_FLOAT16, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT16, {6}, (void*)coorsRange})
        .Output({"voxels", DT_FLOAT16, {2, 2, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(CompareResult(voxels, expectVoxels, kCase1VoxelShape), true);
    for (uint64_t i = 0; i < kCase1CoorShape; i++) {
        EXPECT_EQ(coors[i], kExpectCoors[i]);
    }
    for (uint64_t i = 0; i < kCase1PointShape; i++) {
        EXPECT_EQ(pointNum[i], kExpectPointNum[i]);
    }
    EXPECT_EQ(voxelNum[0], 1);
}

TEST_F(TEST_VOXELIZATION_UT, float_out_of_range_point_skipped)
{
    // 第三个点 x=100 超出 coors_range 的 x 上界 70.4，应被丢弃
    float points[12] = {18.324F, 0.049F, 0.829F, 5.069F, 18.344F, 0.106F, 0.829F, 5.069F, 100.F, 0.F, 0.F, 0.F};
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    float voxels[24] = {0};
    int32_t coors[9] = {0};
    int32_t pointNum[3] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT, {3, 4}, (void*)points})
        .Input({"voxel_size", DT_FLOAT, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT, {6}, (void*)coorsRange})
        .Output({"voxels", DT_FLOAT, {3, 2, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {3, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {3}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (uint64_t i = 0; i < kCase1VoxelShape; i++) {
        EXPECT_NEAR(voxels[i], kExpectVoxels[i], kAtol);
    }
    EXPECT_EQ(pointNum[0], 2);
    EXPECT_EQ(pointNum[1], 0);
    EXPECT_EQ(pointNum[2], 0);
    EXPECT_EQ(voxelNum[0], 1);
}

TEST_F(TEST_VOXELIZATION_UT, float_unlimited_max_voxels)
{
    // max_voxels=-1 表示不限制体素个数，两个点分属不同体素
    float points[8] = {18.324F, 0.049F, 0.829F, 5.069F, 19.0F, 0.106F, 0.829F, 5.069F};
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    float voxels[8] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};
    const int32_t expectCoors[kCase1CoorShape] = {7, 80, 36, 7, 80, 38};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT, {2, 4}, (void*)points})
        .Input({"voxel_size", DT_FLOAT, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT, {6}, (void*)coorsRange})
        .Output({"voxels", DT_FLOAT, {2, 1, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 1)
        .Attr("max_voxels", -1)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    EXPECT_NEAR(voxels[0], 18.324F, kAtol);
    EXPECT_NEAR(voxels[4], 19.0F, kAtol);
    for (uint64_t i = 0; i < kCase1CoorShape; i++) {
        EXPECT_EQ(coors[i], expectCoors[i]);
    }
    EXPECT_EQ(pointNum[0], 1);
    EXPECT_EQ(pointNum[1], 1);
    EXPECT_EQ(voxelNum[0], 2);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_rank)
{
    float points[8] = {0.F};
    float voxelSize[3] = {0.5F, 0.5F, 0.5F};
    float coorsRange[6] = {0.F, -40.F, -3.F, 70.4F, 40.F, 1.F};
    float voxels[kCase1VoxelShape] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT, {2, 2, 2}, (void*)points})
        .Input({"voxel_size", DT_FLOAT, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT, {6}, (void*)coorsRange})
        .Output({"voxels", DT_FLOAT, {2, 2, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_dtype)
{
    int32_t points[8] = {0};
    int32_t voxelSize[3] = {0};
    int32_t coorsRange[6] = {0};
    int32_t voxels[kCase1VoxelShape] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_INT32, {2, 4}, (void*)points})
        .Input({"voxel_size", DT_INT32, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_INT32, {6}, (void*)coorsRange})
        .Output({"voxels", DT_INT32, {2, 2, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_mixed_dtype)
{
    float points[8] = {0.F};
    double voxelSize[3] = {0.5, 0.5, 0.5};
    float coorsRange[6] = {0.F, -40.F, -3.F, 70.4F, 40.F, 1.F};
    float voxels[kCase1VoxelShape] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT, {2, 4}, (void*)points})
        .Input({"voxel_size", DT_DOUBLE, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT, {6}, (void*)coorsRange})
        .Output({"voxels", DT_FLOAT, {2, 2, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_VOXELIZATION_UT, float_unlimited_max_points)
{
    // max_points=-1 表示不限制单个体素内的点数，三个点落在同一个体素内
    float points[12] = {18.324F, 0.049F, 0.829F, 5.069F, 18.344F, 0.106F, 0.829F, 5.069F, 18.4F, 0.06F, 0.829F, 5.069F};
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    float voxels[12] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT, {3, 4}, (void*)points})
        .Input({"voxel_size", DT_FLOAT, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT, {6}, (void*)coorsRange})
        .Output({"voxels", DT_FLOAT, {1, 3, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", -1)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 12; i++) {
        EXPECT_NEAR(voxels[i], points[i], kAtol);
    }
    for (uint64_t i = 0; i < 3; i++) {
        EXPECT_EQ(coors[i], kExpectCoors[i]);
    }
    EXPECT_EQ(pointNum[0], 3);
    EXPECT_EQ(voxelNum[0], 1);
}

TEST_F(TEST_VOXELIZATION_UT, float_dirty_output_buffer)
{
    // num_points_per_voxel 的缓冲区残留非零值，kernel 应先清零再累加
    float points[8];
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kPoints, kPoints + 8, points);
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    float voxels[kCase1VoxelShape] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {9, 9};
    int32_t voxelNum[kCase1VoxelNumShape] = {9};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT, {2, 4}, (void*)points})
        .Input({"voxel_size", DT_FLOAT, {3}, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT, {6}, (void*)coorsRange})
        .Output({"voxels", DT_FLOAT, {2, 2, 4}, (void*)voxels})
        .Output({"coors", DT_INT32, {2, 3}, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, {2}, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (uint64_t i = 0; i < kCase1VoxelShape; i++) {
        EXPECT_NEAR(voxels[i], kExpectVoxels[i], kAtol);
    }
    for (uint64_t i = 0; i < kCase1PointShape; i++) {
        EXPECT_EQ(pointNum[i], kExpectPointNum[i]);
    }
    EXPECT_EQ(voxelNum[0], 1);
}

// 参数不合法的用例，期望返回 KERNEL_STATUS_PARAM_INVALID
static void RunInvalidCase(const std::vector<int64_t>& pointsShape, const std::vector<int64_t>& voxelSizeShape,
                           const std::vector<int64_t>& coorsRangeShape, DataType voxelsType, DataType coorsType,
                           const std::vector<int64_t>& coorsShape, const std::vector<int64_t>& pointNumShape,
                           const float* voxelSize, const float* coorsRange)
{
    float points[8];
    std::copy(kPoints, kPoints + 8, points);
    float voxels[kCase1VoxelShape] = {0};
    int32_t coors[kCase1CoorShape] = {0};
    int32_t pointNum[kCase1PointShape] = {0};
    int32_t voxelNum[kCase1VoxelNumShape] = {0};

    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "Voxelization", "Voxelization")
        .Input({"points", DT_FLOAT, pointsShape, (void*)points})
        .Input({"voxel_size", DT_FLOAT, voxelSizeShape, (void*)voxelSize})
        .Input({"coors_range", DT_FLOAT, coorsRangeShape, (void*)coorsRange})
        .Output({"voxels", voxelsType, {2, 2, 4}, (void*)voxels})
        .Output({"coors", coorsType, coorsShape, (void*)coors})
        .Output({"num_points_per_voxel", DT_INT32, pointNumShape, (void*)pointNum})
        .Output({"voxel_num", DT_INT32, {1}, (void*)voxelNum})
        .Attr("max_points", 2)
        .Attr("max_voxels", 2)
        .Attr("deterministic", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_voxel_size_elements)
{
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 4}, {1}, {6}, DT_FLOAT, DT_INT32, {2, 3}, {2}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_coors_range_elements)
{
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 4}, {3}, {5}, DT_FLOAT, DT_INT32, {2, 3}, {2}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_feature_num)
{
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 2}, {3}, {6}, DT_FLOAT, DT_INT32, {2, 3}, {2}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_voxels_dtype)
{
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 4}, {3}, {6}, DT_DOUBLE, DT_INT32, {2, 3}, {2}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_coors_dtype)
{
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 4}, {3}, {6}, DT_FLOAT, DT_INT64, {2, 3}, {2}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_output_capacity)
{
    // max_voxels 为 2，coors 与 num_points_per_voxel 至少要容纳 2 个体素
    float voxelSize[3];
    float coorsRange[6];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 4}, {3}, {6}, DT_FLOAT, DT_INT32, {1, 3}, {1}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_zero_voxel_size)
{
    float voxelSize[3] = {0.F, 0.5F, 0.5F};
    float coorsRange[6];
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 4}, {3}, {6}, DT_FLOAT, DT_INT32, {2, 3}, {2}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_reversed_coors_range)
{
    float voxelSize[3];
    std::copy(kVoxelSize, kVoxelSize + 3, voxelSize);
    float coorsRange[6];
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    coorsRange[3] = -1.F;
    RunInvalidCase({2, 4}, {3}, {6}, DT_FLOAT, DT_INT32, {2, 3}, {2}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_huge_grid_size)
{
    // 单个维度的网格数超过 INT32_MAX
    float voxelSize[3] = {1e-9F, 1e-9F, 1e-9F};
    float coorsRange[6];
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 4}, {3}, {6}, DT_FLOAT, DT_INT32, {2, 3}, {2}, voxelSize, coorsRange);
}

TEST_F(TEST_VOXELIZATION_UT, invalid_grid_size_product_overflow)
{
    // 每个维度的网格数都在 int32 范围内，但乘积超过 INT32_MAX
    float voxelSize[3] = {0.001F, 0.001F, 0.001F};
    float coorsRange[6];
    std::copy(kCoorsRange, kCoorsRange + 6, coorsRange);
    RunInvalidCase({2, 4}, {3}, {6}, DT_FLOAT, DT_INT32, {2, 3}, {2}, voxelSize, coorsRange);
}
