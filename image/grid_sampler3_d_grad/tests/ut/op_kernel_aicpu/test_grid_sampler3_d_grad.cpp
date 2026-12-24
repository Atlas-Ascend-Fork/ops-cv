/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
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
void ExpectGradients(DataType dtype, const char* mode, const char* padding, std::vector<T> grid,
                     const std::vector<T>& expectedDx, const std::vector<T>& expectedDgrid,
                     const std::vector<int64_t>& gradShape = {1, 1, 1, 1, 1}, uint32_t status = KERNEL_STATUS_OK,
                     bool alignCorners = true, DataType gridDtype = DT_UNDEFINED)
{
    const std::vector<int64_t> xShape{1, 1, 2, 2, 2};
    const std::vector<int64_t> gridShape{1, 1, 1, 1, 3};
    std::vector<T> grad{static_cast<T>(2), static_cast<T>(2)};
    std::vector<T> x{static_cast<T>(0), static_cast<T>(1), static_cast<T>(2), static_cast<T>(3),
                     static_cast<T>(4), static_cast<T>(5), static_cast<T>(6), static_cast<T>(7)};
    std::vector<T> dx(x.size(), static_cast<T>(-1));
    std::vector<T> dgrid(grid.size(), static_cast<T>(-1));
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "GridSampler3DGrad", "GridSampler3DGrad")
        .Input({"grad", dtype, gradShape, grad.data()})
        .Input({"x", dtype, xShape, x.data()})
        .Input({"grid", gridDtype == DT_UNDEFINED ? dtype : gridDtype, gridShape, grid.data()})
        .Output({"dx", dtype, xShape, dx.data()})
        .Output({"dgrid", dtype, gridShape, dgrid.data()})
        .Attr("interpolation_mode", std::string(mode))
        .Attr("padding_mode", std::string(padding))
        .Attr("align_corners", alignCorners);
    CpuKernelContext ctx(DEVICE);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), status);
    if (status == KERNEL_STATUS_OK) {
        for (size_t i = 0; i < dx.size(); ++i) {
            if (std::isnan(static_cast<double>(expectedDx[i]))) {
                EXPECT_TRUE(std::isnan(static_cast<double>(dx[i])));
                continue;
            }
            EXPECT_DOUBLE_EQ(static_cast<double>(dx[i]), static_cast<double>(expectedDx[i])) << "dx[" << i << "]";
        }
        for (size_t i = 0; i < dgrid.size(); ++i) {
            if (std::isnan(static_cast<double>(expectedDgrid[i]))) {
                EXPECT_TRUE(std::isnan(static_cast<double>(dgrid[i])));
                continue;
            }
            EXPECT_DOUBLE_EQ(static_cast<double>(dgrid[i]), static_cast<double>(expectedDgrid[i]))
                << "dgrid[" << i << "]";
        }
    }
}

TEST(GridSampler3DGradAicpu, TrilinearCenterDouble)
{
    ExpectGradients<double>(DT_DOUBLE, "bilinear", "zeros", {0, 0, 0}, std::vector<double>(8, 0.25), {1, 2, 4});
}

TEST(GridSampler3DGradAicpu, TrilinearCenterHalf)
{
    using Half = Eigen::half;
    ExpectGradients<Half>(DT_FLOAT16, "bilinear", "zeros", {Half(0), Half(0), Half(0)},
                          std::vector<Half>(8, Half(0.25F)), {Half(1), Half(2), Half(4)});
}

TEST(GridSampler3DGradAicpu, NearestBorder)
{
    ExpectGradients<float>(DT_FLOAT, "nearest", "border", {2, -1, -1}, {0, 2, 0, 0, 0, 0, 0, 0}, {0, 0, 0});
}

TEST(GridSampler3DGradAicpu, NearestHalfAccumulatesOverlappingSamples)
{
    using Half = Eigen::half;
    const std::vector<int64_t> xShape{1, 1, 1, 1, 2};
    const std::vector<int64_t> gradShape{1, 1, 1, 1, 2};
    const std::vector<int64_t> gridShape{1, 1, 1, 2, 3};
    std::vector<Half> x{Half(3), Half(5)};
    std::vector<Half> grad{Half(2), Half(3)};
    std::vector<Half> grid{Half(-1), Half(0), Half(0), Half(-1), Half(0), Half(0)};
    std::vector<Half> dx(2, Half(-1));
    std::vector<Half> dgrid(6, Half(-1));
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "GridSampler3DGrad", "GridSampler3DGrad")
        .Input({"grad", DT_FLOAT16, gradShape, grad.data()})
        .Input({"x", DT_FLOAT16, xShape, x.data()})
        .Input({"grid", DT_FLOAT16, gridShape, grid.data()})
        .Output({"dx", DT_FLOAT16, xShape, dx.data()})
        .Output({"dgrid", DT_FLOAT16, gridShape, dgrid.data()})
        .Attr("interpolation_mode", std::string("nearest"))
        .Attr("padding_mode", std::string("zeros"))
        .Attr("align_corners", true);
    CpuKernelContext ctx(DEVICE);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    ASSERT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_OK);
    EXPECT_EQ(static_cast<float>(dx[0]), 5.0F);
    EXPECT_EQ(static_cast<float>(dx[1]), 0.0F);
    for (Half value : dgrid) {
        EXPECT_EQ(static_cast<float>(value), 0.0F);
    }
}

TEST(GridSampler3DGradAicpu, RejectsMissingGridInput)
{
    const std::vector<int64_t> shape{1, 1, 1, 1, 1};
    float value = 1.0F;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "GridSampler3DGrad", "GridSampler3DGrad")
        .Input({"grad", DT_FLOAT, shape, &value})
        .Input({"x", DT_FLOAT, shape, &value})
        .Output({"dx", DT_FLOAT, shape, &value})
        .Output({"dgrid", DT_FLOAT, shape, &value});
    CpuKernelContext ctx(DEVICE);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
}

TEST(GridSampler3DGradAicpu, RejectsMixedDtype)
{
    ExpectGradients<float>(DT_FLOAT, "nearest", "zeros", {0, 0, 0}, {}, {}, {1, 1, 1, 1, 1},
                           KERNEL_STATUS_PARAM_INVALID, true, DT_INT32);
}

TEST(GridSampler3DGradAicpu, RejectsUnsupportedDtype)
{
    ExpectGradients<int>(DT_INT32, "bilinear", "zeros", {0, 0, 0}, {}, {}, {1, 1, 1, 1, 1},
                         KERNEL_STATUS_PARAM_INVALID);
}
TEST(GridSampler3DGradAicpu, PaddingAndAlignCorners)
{
    // In x, only the first row ([0, 1]) contributes at y=z=-1 for alignCorners=true.
    // y=z=0 with alignCorners=false lands between four rows; there is no spatial clipping on those axes.
    const std::vector<double> zeroDx(8, 0);
    ExpectGradients<double>(DT_DOUBLE, "bilinear", "zeros", {2.25, -1, -1}, {0, 0.75, 0, 0, 0, 0, 0, 0},
                            {-1, 0.75, 1.5});
    ExpectGradients<double>(DT_DOUBLE, "bilinear", "border", {2.25, -1, -1}, {0, 2, 0, 0, 0, 0, 0, 0}, {0, 0, 0});
    ExpectGradients<double>(DT_DOUBLE, "bilinear", "reflection", {2.25, 0, 0},
                            {0.3125, 0.1875, 0.3125, 0.1875, 0.3125, 0.1875, 0.3125, 0.1875}, {-1, 2, 4});
    ExpectGradients<double>(DT_DOUBLE, "bilinear", "zeros", {2.25, 0, 0}, zeroDx, {0, 0, 0}, {1, 1, 1, 1, 1},
                            KERNEL_STATUS_OK, false);
    ExpectGradients<double>(DT_DOUBLE, "bilinear", "border", {2.25, 0, 0}, {0, 0.5, 0, 0.5, 0, 0.5, 0, 0.5}, {0, 4, 8},
                            {1, 1, 1, 1, 1}, KERNEL_STATUS_OK, false);
    ExpectGradients<double>(DT_DOUBLE, "bilinear", "reflection", {2.25, 0, 0},
                            {0.375, 0.125, 0.375, 0.125, 0.375, 0.125, 0.375, 0.125}, {-2, 4, 8}, {1, 1, 1, 1, 1},
                            KERNEL_STATUS_OK, false);
    ExpectGradients<double>(DT_DOUBLE, "nearest", "zeros", {2.25, 0, 0}, zeroDx, {0, 0, 0});
    ExpectGradients<double>(DT_DOUBLE, "nearest", "reflection", {2.25, 0, 0}, {2, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0},
                            {1, 1, 1, 1, 1}, KERNEL_STATUS_OK, false);
}

TEST(GridSampler3DGradAicpu, AccumulatesOverlappingSamplesPerBatchAcrossParallelThreshold)
{
    constexpr int64_t batches = 2;
    constexpr int64_t channels = 2;
    // The dispatch threshold is 1024 bytes per coordinate.
    for (int64_t points : {127, 128, 129}) {
        SCOPED_TRACE(points);
        const std::vector<int64_t> xShape{batches, channels, 1, 1, 2};
        const std::vector<int64_t> gradShape{batches, channels, 1, 1, points};
        const std::vector<int64_t> gridShape{batches, 1, 1, points, 3};
        std::vector<float> x(8, 1);
        std::vector<float> grid(batches * points * 3, 0);
        std::vector<float> grad(batches * channels * points);
        std::vector<float> dx(x.size(), -1);
        std::vector<float> dgrid(grid.size(), -1);
        for (int64_t n = 0; n < batches; ++n) {
            for (int64_t i = 0; i < points; ++i) {
                grid[(n * points + i) * 3] = n == 0 ? -1.F : 1.F;
            }
            for (int64_t c = 0; c < channels; ++c) {
                std::fill_n(grad.begin() + (n * channels + c) * points, points, 1 + n * channels + c);
            }
        }
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(node.get(), "GridSampler3DGrad", "GridSampler3DGrad")
            .Input({"grad", DT_FLOAT, gradShape, grad.data()})
            .Input({"x", DT_FLOAT, xShape, x.data()})
            .Input({"grid", DT_FLOAT, gridShape, grid.data()})
            .Output({"dx", DT_FLOAT, xShape, dx.data()})
            .Output({"dgrid", DT_FLOAT, gridShape, dgrid.data()})
            .Attr("interpolation_mode", std::string("nearest"))
            .Attr("align_corners", true);
        CpuKernelContext ctx(DEVICE);
        ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
        for (int repeat = 0; repeat < 2; ++repeat) {
            ASSERT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_OK);
            const auto count = static_cast<float>(points);
            EXPECT_EQ(dx, (std::vector<float>{count, 0, 2 * count, 0, 0, 3 * count, 0, 4 * count}));
            EXPECT_EQ(dgrid, std::vector<float>(grid.size(), 0));
        }
    }
}

TEST(GridSampler3DGradAicpu, RejectsIncorrectGradSpatialDimensions)
{
    ExpectGradients<float>(DT_FLOAT, "bilinear", "zeros", {0, 0, 0}, {}, {}, {1, 1, 1, 1, 2},
                           KERNEL_STATUS_PARAM_INVALID);
}

} // namespace
} // namespace aicpu
