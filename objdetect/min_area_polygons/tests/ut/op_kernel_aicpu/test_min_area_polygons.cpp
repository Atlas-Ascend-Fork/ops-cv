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

#include <vector>

using namespace std;
using namespace aicpu;
using float16 = Eigen::half;

namespace {
constexpr uint64_t kOutputShape = 32;
constexpr uint64_t kSmallOutputShape = 8;
constexpr double kAtol = 0.0001;
constexpr double kDoubleAtol = 0.001;

void RunInvalidShapeCase(const std::vector<int64_t>& shape)
{
    float input[36] = {1.0f};
    float output[kSmallOutputShape] = {0};
    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "MinAreaPolygons", "MinAreaPolygons")
        .Input({"pointsets", DT_FLOAT, shape, (void*)input})
        .Output({"polygons", DT_FLOAT, {2, 8}, (void*)output});
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace

class TEST_MIN_AREA_POLYGONS_UT : public testing::Test {};

TEST_F(TEST_MIN_AREA_POLYGONS_UT, float_batch4)
{
    float x[72] = {
        1.0,        1.0,        2.0,        2.0,        1.0,        2.0,        2.0,        1.0,        1.0,
        3.0,        3.0,        1.0,        2.0,        3.0,        3.0,        2.0,        1.5,        1.5,
        1.0,        1.0,        8.0,        8.0,        1.0,        2.0,        2.0,        1.0,        1.0,
        3.0,        3.0,        1.0,        2.0,        3.0,        3.0,        2.0,        1.5,        1.5,
        0.3469529,  0.6735269,  0.23044688, 0.9215972,  0.54272586, 0.89568275, 0.7835447,  0.5171106,  0.14013052,
        0.6594079,  0.32202694, 0.26006168, 0.02849864, 0.22608376, 0.15502024, 0.2440195,  0.5030968,  0.02142275,
        0.28560567, 0.61931825, 0.8127807,  0.7442538,  0.7190007,  0.4638492,  0.8866786,  0.3816643,  0.8345027,
        0.93600816, 0.5437755,  0.7421679,  0.5717698,  0.38039595, 0.6384982,  0.76977545, 0.56413347, 0.8741483,
    };
    float y[kOutputShape] = {0};
    float expectY[kOutputShape] = {
        3.0000,     1.0000,     1.0000,     1.0000,      1.0000,      3.0000,     3.0000,     3.0000,
        8.0,        8.0,        2.3243,     0.0541,      0.0541,      1.6757,     5.7297,     9.6216,
        0.8834378,  0.7487574,  0.55933166, -0.00282751, -0.05411646, 0.26170987, 0.26998967, 1.0132948,
        0.88667864, 0.38166434, 0.3130558,  0.32767382,  0.2608799,   0.8820177,  0.83450276, 0.93600816,
    };
    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "MinAreaPolygons", "MinAreaPolygons")
        .Input({"pointsets", DT_FLOAT, {4, 18}, (void*)x})
        .Output({"polygons", DT_FLOAT, {4, 8}, (void*)y});
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (uint64_t i = 0; i < kOutputShape; i++) {
        EXPECT_NEAR(y[i], expectY[i], kAtol);
    }
}

TEST_F(TEST_MIN_AREA_POLYGONS_UT, float_batch5)
{
    constexpr int64_t batch = 5;
    float x[batch * 18] = {8., 5., 6., 2., 1., 2., 1., 1., 4., 4., 9., 2., 3., 1., 3., 9., 5., 9., 3., 1., 2., 5., 6.,
                           6., 3., 2., 5., 5., 5., 7., 8., 9., 8., 6., 8., 1., 3., 1., 4., 1., 5., 4., 1., 1., 9., 7.,
                           2., 4., 6., 6., 2., 5., 2., 3., 7., 6., 6., 3., 9., 4., 7., 7., 5., 5., 6., 3., 8., 5., 3.,
                           6., 5., 8., 4., 9., 9., 4., 1., 4., 4., 2., 9., 7., 1., 1., 5., 6., 1., 5., 9., 2.};
    float y[batch * 8] = {0};
    float expectY[batch * 8] = {
        9.,       2.,        1.0540541, 0.6756757,   -0.24324308, 8.459459, 7.702703,  9.783784,
        8.,       1.,        2.,        1.,          2.,          9.,       8.,        9.,
        9.000001, 7.0000005, 2.7704923, -0.47540998, -0.37704915, 2.147541, 5.852459,  9.6229515,
        9.5,      4.5,       6.9999995, 2.0000002,   3.,          6.000001, 5.5000005, 8.500001,
        9.000001, 1.000001,  1.,        1.,          0.99999905,  9.,       9.,        9.000001,
    };
    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "MinAreaPolygons", "MinAreaPolygons")
        .Input({"pointsets", DT_FLOAT, {batch, 18}, (void*)x})
        .Output({"polygons", DT_FLOAT, {batch, 8}, (void*)y});
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (uint64_t i = 0; i < static_cast<uint64_t>(batch) * 8; i++) {
        EXPECT_NEAR(y[i], expectY[i], kAtol);
    }
}

TEST_F(TEST_MIN_AREA_POLYGONS_UT, float16_batch1)
{
    float16 x[18] = {
        static_cast<float16>(0.347),  static_cast<float16>(0.6733), static_cast<float16>(0.2305),
        static_cast<float16>(0.9214), static_cast<float16>(0.543),  static_cast<float16>(0.8955),
        static_cast<float16>(0.7837), static_cast<float16>(0.517),  static_cast<float16>(0.1401),
        static_cast<float16>(0.659),  static_cast<float16>(0.322),  static_cast<float16>(0.26),
        static_cast<float16>(0.0285), static_cast<float16>(0.2261), static_cast<float16>(0.155),
        static_cast<float16>(0.244),  static_cast<float16>(0.503),  static_cast<float16>(0.02142),
    };
    float16 y[kSmallOutputShape] = {static_cast<float16>(0)};
    float16 expectY[kSmallOutputShape] = {
        static_cast<float16>(0.884),     static_cast<float16>(0.7485),  static_cast<float16>(0.5596),
        static_cast<float16>(-0.002926), static_cast<float16>(-0.0541), static_cast<float16>(0.2617),
        static_cast<float16>(0.27),      static_cast<float16>(1.014),
    };
    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "MinAreaPolygons", "MinAreaPolygons")
        .Input({"pointsets", DT_FLOAT16, {1, 18}, (void*)x})
        .Output({"polygons", DT_FLOAT16, {1, 8}, (void*)y});
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(CompareResult(y, expectY, kSmallOutputShape), true);
}

TEST_F(TEST_MIN_AREA_POLYGONS_UT, double_batch1)
{
    double x[18] = {0.347, 0.6733, 0.2305, 0.9214, 0.543,  0.8955, 0.7837, 0.517, 0.1401,
                    0.659, 0.322,  0.26,   0.0285, 0.2261, 0.155,  0.244,  0.503, 0.02142};
    double y[kSmallOutputShape] = {0};
    double expectY[kSmallOutputShape] = {0.8834378,   0.7487574,  0.55933166, -0.00282751,
                                         -0.05411646, 0.26170987, 0.26998967, 1.0132948};
    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "MinAreaPolygons", "MinAreaPolygons")
        .Input({"pointsets", DT_DOUBLE, {1, 18}, (void*)x})
        .Output({"polygons", DT_DOUBLE, {1, 8}, (void*)y});
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (uint64_t i = 0; i < kSmallOutputShape; i++) {
        EXPECT_NEAR(y[i], expectY[i], kDoubleAtol);
    }
}

TEST_F(TEST_MIN_AREA_POLYGONS_UT, invalid_second_dim) { RunInvalidShapeCase({2, 17}); }

TEST_F(TEST_MIN_AREA_POLYGONS_UT, invalid_rank) { RunInvalidShapeCase({2, 9, 2}); }

TEST_F(TEST_MIN_AREA_POLYGONS_UT, invalid_dtype)
{
    int32_t x[36] = {0};
    int32_t y[16] = {0};
    auto nodeDef = CpuKernelUtils::CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "MinAreaPolygons", "MinAreaPolygons")
        .Input({"pointsets", DT_INT32, {2, 18}, (void*)x})
        .Output({"polygons", DT_INT32, {2, 8}, (void*)y});
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}
