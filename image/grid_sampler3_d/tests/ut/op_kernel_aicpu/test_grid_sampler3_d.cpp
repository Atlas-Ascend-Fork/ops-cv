/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <string>
#include <vector>

#include "Eigen/Core"
#include "gtest/gtest.h"
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

namespace aicpu {
namespace {
template <typename T>
void ExpectSamples(DataType dtype, const char* mode, const char* padding, const char* layout,
                   const std::vector<int64_t>& xShape, const std::vector<int64_t>& yShape, std::vector<T> x,
                   std::vector<T> grid, const std::vector<T>& expected, uint32_t status = KERNEL_STATUS_OK,
                   bool alignCorners = true, const std::vector<int64_t>& gridShapeOverride = {},
                   DataType gridDtype = DT_UNDEFINED)
{
    std::vector<T> y(expected.size(), static_cast<T>(-1));
    const auto gridShape = gridShapeOverride.empty() ?
                               std::vector<int64_t>{1, 1, 1, static_cast<int64_t>(grid.size() / 3), 3} :
                               gridShapeOverride;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "GridSampler3D", "GridSampler3D")
        .Input({"x", dtype, xShape, x.data()})
        .Input({"grid", gridDtype == DT_UNDEFINED ? dtype : gridDtype, gridShape, grid.data()})
        .Output({"y", dtype, yShape, y.data()})
        .Attr("interpolation_mode", std::string(mode))
        .Attr("padding_mode", std::string(padding))
        .Attr("data_format", std::string(layout))
        .Attr("align_corners", alignCorners);
    CpuKernelContext ctx(DEVICE);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), status);
    if (status == KERNEL_STATUS_OK) {
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_DOUBLE_EQ(static_cast<double>(y[i]), static_cast<double>(expected[i])) << "output[" << i << "]";
        }
    }
}

TEST(GridSampler3DAicpu, TrilinearCenterDouble)
{
    ExpectSamples<double>(DT_DOUBLE, "bilinear", "zeros", "NCDHW", {1, 1, 2, 2, 2}, {1, 1, 1, 1, 1},
                          {0, 1, 2, 3, 4, 5, 6, 7}, {0, 0, 0}, {3.5});
}

#if (defined __ARM_ARCH) || (defined PLATFORM_AARCH64)
TEST(GridSampler3DAicpu, ChannelLastNearestMatchesSourceArm)
{
    ExpectSamples<float>(DT_FLOAT, "nearest", "border", "NDHWC", {1, 1, 1, 2, 4}, {1, 1, 1, 1, 4},
                         {1, 2, 3, 4, 5, 6, 7, 8}, {0, 0, 0}, {3, 4, 5, 6});
}
#endif

TEST(GridSampler3DAicpu, ReflectionHalf)
{
    using Half = Eigen::half;
    ExpectSamples<Half>(DT_FLOAT16, "nearest", "reflection", "NCDHW", {1, 1, 1, 1, 2}, {1, 1, 1, 1, 1},
                        {Half(2), Half(8)}, {Half(3), Half(0), Half(0)}, {Half(2)});
}

TEST(GridSampler3DAicpu, TrilinearHalfWithZeroPadding)
{
    using Half = Eigen::half;
    // Voxel value = 1 + w + 2*h + 4*d. The first point samples (w, h, d) = (0.75, 0.25, 0.5).
    // The second point is half a voxel beyond the last column, so only half of 8 contributes.
    ExpectSamples<Half>(DT_FLOAT16, "bilinear", "zeros", "NCDHW", {1, 1, 2, 2, 2}, {1, 1, 1, 1, 2},
                        {Half(1), Half(2), Half(3), Half(4), Half(5), Half(6), Half(7), Half(8)},
                        {Half(0.5F), Half(-0.5F), Half(0), Half(2), Half(1), Half(1)}, {Half(4.25F), Half(4)});
}

TEST(GridSampler3DAicpu, RejectsMissingGridInput)
{
    const std::vector<int64_t> shape{1, 1, 1, 1, 1};
    float value = 1.0F;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "GridSampler3D", "GridSampler3D")
        .Input({"x", DT_FLOAT, shape, &value})
        .Output({"y", DT_FLOAT, shape, &value});
    CpuKernelContext ctx(DEVICE);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
}

TEST(GridSampler3DAicpu, RejectsExplicitNdAttribute)
{
    ExpectSamples<float>(DT_FLOAT, "nearest", "zeros", "ND", {1, 1, 1, 1, 2}, {1, 1, 1, 1, 1}, {1, 2}, {0, 0, 0}, {0},
                         KERNEL_STATUS_PARAM_INVALID);
}

TEST(GridSampler3DAicpu, PaddingAndAlignCorners)
{
    struct Case {
        const char* padding;
        bool alignCorners;
        double linear;
        double nearest;
    };
    const Case cases[] = {
        {"zeros", true, 3, 0},  {"border", true, 8, 8},  {"reflection", true, 4.25, 2},
        {"zeros", false, 0, 0}, {"border", false, 8, 8}, {"reflection", false, 3.5, 2},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << test.padding << " alignCorners=" << test.alignCorners);
        const std::vector<int64_t> xShape{1, 1, 1, 1, 2};
        const std::vector<int64_t> yShape{1, 1, 1, 1, 1};
        ExpectSamples<double>(DT_DOUBLE, "bilinear", test.padding, "NCDHW", xShape, yShape, {2, 8}, {2.25, 0, 0},
                              {test.linear}, KERNEL_STATUS_OK, test.alignCorners);
        ExpectSamples<double>(DT_DOUBLE, "nearest", test.padding, "NCDHW", xShape, yShape, {2, 8}, {2.25, 0, 0},
                              {test.nearest}, KERNEL_STATUS_OK, test.alignCorners);
    }
}

TEST(GridSampler3DAicpu, DistinctSpatialAxesAcrossBatchesAndChannels)
{
    // D=2, H=3, W=4. Each plane value encodes its batch, channel and spatial coordinates.
    std::vector<double> x;
    for (int n = 0; n < 2; ++n) {
        for (int c = 0; c < 2; ++c) {
            for (int d = 0; d < 2; ++d) {
                for (int h = 0; h < 3; ++h) {
                    for (int w = 0; w < 4; ++w) {
                        x.push_back(1000 * n + 100 * c + 10 * d + 4 * h + w);
                    }
                }
            }
        }
    }
    const std::vector<double> grid = {
        1, 0,  -1, -1, 1, 1, // Batch 0 samples values 7 and 18 in channel 0.
        1, -1, 1,  -1, 0, -1 // Batch 1 samples values 1013 and 1004 in channel 0.
    };
    ExpectSamples<double>(DT_DOUBLE, "nearest", "zeros", "NCDHW", {2, 2, 2, 3, 4}, {2, 2, 1, 1, 2}, x, grid,
                          {7, 18, 107, 118, 1013, 1004, 1113, 1104}, KERNEL_STATUS_OK, true, {2, 1, 1, 2, 3});
}

TEST(GridSampler3DAicpu, NearestTiesToEvenAtHalfPixel)
{
    ExpectSamples<double>(DT_DOUBLE, "nearest", "zeros", "NCDHW", {1, 1, 1, 1, 4}, {1, 1, 1, 1, 3}, {2, 4, 6, 8},
                          {-0.5, 0, 0, 0, 0, 0, 0.5, 0, 0}, {2, 6, 6}, KERNEL_STATUS_OK, false);
}

TEST(GridSampler3DAicpu, AtAndBelowParallelThreshold)
{
    constexpr int64_t threshold = 64 * 1024 / sizeof(float);
    for (int64_t samples : {threshold - 1, threshold, threshold + 1}) {
        SCOPED_TRACE(samples);
        std::vector<float> grid(samples * 3, 0);
        std::vector<float> expected(samples, 3);
        for (int64_t i = 0; i < samples; ++i) {
            const bool lastVoxel = i % 2 != 0;
            grid[i * 3] = lastVoxel ? 1 : -1;
            expected[i] = lastVoxel ? 9 : 3;
        }
        ExpectSamples<float>(DT_FLOAT, "nearest", "zeros", "NCDHW", {1, 1, 1, 1, 2}, {1, 1, 1, 1, samples}, {3, 9},
                             grid, expected);
    }
}

TEST(GridSampler3DAicpu, RejectsBadGridBatchAndDtype)
{
    const std::vector<int64_t> xShape{1, 1, 1, 1, 2};
    const std::vector<int64_t> yShape{1, 1, 1, 1, 1};
    ExpectSamples<float>(DT_FLOAT, "nearest", "zeros", "NCDHW", xShape, yShape, {1, 2}, {0, 0, 0, 0, 0, 0}, {0},
                         KERNEL_STATUS_PARAM_INVALID, true, {2, 1, 1, 1, 3});
    ExpectSamples<float>(DT_FLOAT, "nearest", "zeros", "NCDHW", xShape, yShape, {1, 2}, {0, 0, 0}, {0},
                         KERNEL_STATUS_PARAM_INVALID, true, {}, DT_INT32);
}

TEST(GridSampler3DAicpu, ZerosPaddingHandlesNonfiniteCoordinates)
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    ExpectSamples<double>(DT_DOUBLE, "bilinear", "zeros", "NCDHW", {1, 1, 1, 1, 2}, {1, 1, 1, 1, 4}, {2, 8},
                          {inf, 0, 0, -inf, 0, 0, nan, 0, 0, 1e100, 0, 0}, {0, 0, 0, 0});
}
} // namespace
} // namespace aicpu
