/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_three_interpolate_backward_tiling_matrix.cpp
 * \brief arch22 tiling 形状矩阵与看护用例。
 *        移植自原 tests/ut/op_host/test_three_interpolate_backward_tiling.cpp（旧 UT 框架头
 *        op_api/utils/ut_op_util.h 等已不存在、且无任何收集路径，从未被编译执行）。
 *        本文件将其全部用例移植到现行 tiling_case_executor 框架并按 arch22 收集：
 *        原 5 维 NC1HWC0 形状约定、根 tiling 结构（24 个 uint32 字段）与期望串均沿用；
 *        现行 tiling 实现要求显式下发 m 属性（取自用例的 m 维），移植时已补充。
 */

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "../../../../op_host/three_interpolate_backward_tiling.h"

namespace {
constexpr int64_t kC0 = 16;

optiling::ThreeInterpolateBackwardCompileInfo g_compileInfo{48, 262144};

// 沿用原用例的 uint32 逐字段序列化，期望串与原文件逐一对应（24 个字段）
std::string TilingDataToU32String(const void* buf, size_t size)
{
    const auto* data = static_cast<const uint32_t*>(buf);
    std::string result;
    for (size_t i = 0; i < size / sizeof(uint32_t); i++) {
        result += std::to_string(data[i]) + " ";
    }
    return result;
}

gert::TilingContextPara MakeContext(int64_t bs, int64_t c, int64_t ms, int64_t ns, bool isFp16)
{
    const int64_t c1 = (c + kC0 - 1) / kC0;
    const auto dtype = isFp16 ? ge::DT_FLOAT16 : ge::DT_FLOAT;
    gert::StorageShape gradX({bs, c1, ns, 1, kC0}, {bs, c1, ns, 1, kC0});
    gert::StorageShape idx({bs, ns, 3}, {bs, ns, 3});
    gert::StorageShape weight({bs, ns, 3}, {bs, ns, 3});
    gert::StorageShape gradY({bs, c1, ms, 1, kC0}, {bs, c1, ms, 1, kC0});
    return gert::TilingContextPara("ThreeInterpolateBackward",
                                   {
                                       {gradX, dtype, ge::FORMAT_NC1HWC0},
                                       {idx, ge::DT_INT32, ge::FORMAT_ND},
                                       {weight, dtype, ge::FORMAT_ND},
                                   },
                                   {
                                       {gradY, dtype, ge::FORMAT_NC1HWC0},
                                   },
                                   {
                                       gert::TilingContextPara::OpAttr("m", Ops::Cv::AnyValue::CreateFrom<int64_t>(ms)),
                                   },
                                   &g_compileInfo, "Ascend910B", 48, 262144);
}

// shape_info {b, c, m, n}
void RunMatrixCase(int64_t b, int64_t c, int64_t m, int64_t n, bool isFp16, const std::string& expectTiling)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(MakeContext(b, c, m, n, isFp16), info));
    EXPECT_EQ(TilingDataToU32String(info.tilingData.get(), info.tilingDataSize), expectTiling);
}

// 独立指定各张量形状，期望 tiling 校验失败（issue #1407 / #1436 负例）
void RunExpectFail(const std::initializer_list<int64_t>& gradX, const std::initializer_list<int64_t>& idx,
                   const std::initializer_list<int64_t>& weight, const std::initializer_list<int64_t>& gradY)
{
    gert::StorageShape gradXShape(gradX, gradX);
    gert::StorageShape idxShape(idx, idx);
    gert::StorageShape weightShape(weight, weight);
    gert::StorageShape gradYShape(gradY, gradY);
    gert::TilingContextPara para("ThreeInterpolateBackward",
                                 {
                                     {gradXShape, ge::DT_FLOAT, ge::FORMAT_NC1HWC0},
                                     {idxShape, ge::DT_INT32, ge::FORMAT_ND},
                                     {weightShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {gradYShape, ge::DT_FLOAT, ge::FORMAT_NC1HWC0},
                                 },
                                 {
                                     gert::TilingContextPara::OpAttr("m", Ops::Cv::AnyValue::CreateFrom<int64_t>(6)),
                                 },
                                 &g_compileInfo, "Ascend910B", 48, 262144);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
} // namespace

class TestThreeInterpolateBackwardTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "test ThreeInterpolateBackwardTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "test ThreeInterpolateBackwardTiling TearDown" << std::endl; }
};

TEST_F(TestThreeInterpolateBackwardTiling, test_case_1_5_6_1_fp32)
{
    RunMatrixCase(1, 5, 6, 1, false, "1 1 1 6 1 1 1 16 1 1 1 16 1 6 6 32 96 1 1 1 0 0 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_10_50_600_10_fp32)
{
    RunMatrixCase(10, 50, 600, 10, false, "10 10 4 600 10 1 1 16 1 1 1 16 1 6 6 128 384 4 4 1 0 0 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_40_600_100_12_fp32)
{
    RunMatrixCase(40, 600, 100, 12, false, "12 40 38 100 12 1 1 16 1 1 1 16 1 6 6 1216 3648 38 38 1 0 0 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_100_20_20_11_fp32)
{
    RunMatrixCase(100, 20, 20, 11, false, "48 100 2 20 11 11 1 16 11 11 1 16 11 6 6 64 192 2 2 1 1 2 4 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_10_200_30_30_fp32)
{
    RunMatrixCase(10, 200, 30, 30, false, "30 10 13 30 30 1 1 16 1 1 1 16 1 6 6 416 1248 13 13 1 0 0 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_40_200_30_30_fp32)
{
    RunMatrixCase(40, 200, 30, 30, false, "30 40 13 30 30 1 1 16 1 1 1 16 1 6 6 416 1248 13 13 1 0 0 0 0 ");
}

// issue #1436：ns ≈ 2.74e8 时各核基址偏移 core_offset * C0 已超出 uint32 承载
// （47 * 5711418 * 16 ≈ 4.3e9 > 2^32），tiling 各字段须完整下发不回绕（kernel 侧偏移已 uint64 化）
TEST_F(TestThreeInterpolateBackwardTiling, test_case_1_1_2_274148085_fp32)
{
    RunMatrixCase(1, 1, 2, 274148085, false,
                  "48 1 1 2 274148085 5711418 356964 16 10 5711439 356965 16 15 6 6 32 96 1 1 1 0 0 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_4_20_30_30_fp32)
{
    RunMatrixCase(4, 20, 30, 30, false, "30 4 2 30 30 1 1 16 1 1 1 16 1 6 6 64 192 2 2 1 0 0 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_2_5_6_6_fp16)
{
    RunMatrixCase(2, 5, 6, 6, true, "2 2 1 6 6 6 1 16 6 6 1 16 6 3 6 16 48 1 1 1 1 1 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_3_20_20_3_fp16)
{
    RunMatrixCase(3, 20, 20, 3, true, "3 3 2 20 3 3 1 16 3 3 1 16 3 3 6 32 96 2 2 1 1 1 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_10_400_200_30_fp16)
{
    RunMatrixCase(10, 400, 200, 30, true, "10 10 25 200 30 30 2 16 14 30 2 16 14 3 6 400 1200 25 25 1 1 1 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_100_10_30_30_fp16)
{
    RunMatrixCase(100, 10, 30, 30, true, "48 100 1 30 30 30 2 16 14 30 2 16 14 3 6 16 48 1 1 1 1 2 4 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_1_10_600_60_fp16)
{
    RunMatrixCase(1, 10, 600, 60, true, "1 1 1 600 60 60 4 16 12 60 4 16 12 3 6 16 48 1 1 1 1 1 0 0 ");
}

TEST_F(TestThreeInterpolateBackwardTiling, test_case_1000_100_100_10_fp16)
{
    RunMatrixCase(1000, 100, 100, 10, true, "48 1000 7 100 10 10 1 16 10 10 1 16 10 3 6 112 336 7 7 1 1 20 40 0 ");
}

// issue #1407：idx/weight 的 n 维与 grad_x 的 ns 维不一致，须拒绝
TEST_F(TestThreeInterpolateBackwardTiling, shape_check_idx_n_mismatch_rejected)
{
    RunExpectFail({2, 1, 4, 1, kC0}, {2, 5, 3}, {2, 5, 3}, {2, 1, 6, 1, kC0});
}

// issue #1407：idx/weight 的 batch 维与 grad_x 的 bs 维不一致，须拒绝
TEST_F(TestThreeInterpolateBackwardTiling, shape_check_idx_batch_mismatch_rejected)
{
    RunExpectFail({2, 1, 4, 1, kC0}, {3, 4, 3}, {3, 4, 3}, {2, 1, 6, 1, kC0});
}

// issue #1407：idx/weight 末维不为 3，须拒绝
TEST_F(TestThreeInterpolateBackwardTiling, shape_check_idx_last_dim_not_3_rejected)
{
    RunExpectFail({2, 1, 4, 1, kC0}, {2, 4, 2}, {2, 4, 2}, {2, 1, 6, 1, kC0});
}

// issue #1407：weight 与 idx 形状不一致，须拒绝
TEST_F(TestThreeInterpolateBackwardTiling, shape_check_weight_diff_idx_rejected)
{
    RunExpectFail({2, 1, 4, 1, kC0}, {2, 4, 3}, {2, 5, 3}, {2, 1, 6, 1, kC0});
}

// issue #1407：idx/weight rank 不为 3，须拒绝
TEST_F(TestThreeInterpolateBackwardTiling, shape_check_idx_rank_2_rejected)
{
    RunExpectFail({2, 1, 4, 1, kC0}, {2, 4}, {2, 4}, {2, 1, 6, 1, kC0});
}

// issue #1407：grad_y 的 bs 维与 grad_x 不一致，须拒绝
TEST_F(TestThreeInterpolateBackwardTiling, shape_check_grad_y_bs_mismatch_rejected)
{
    RunExpectFail({2, 1, 4, 1, kC0}, {2, 4, 3}, {2, 4, 3}, {1, 1, 6, 1, kC0});
}

// issue #1436：维度值超出 int32 承载范围（ns = 2^31），写入 uint32 tiling 字段会隐式截断，须拒绝
TEST_F(TestThreeInterpolateBackwardTiling, shape_check_ns_over_int32_max_rejected)
{
    RunExpectFail({1, 1, 2147483648, 1, kC0}, {1, 2147483648, 3}, {1, 2147483648, 3}, {1, 1, 2, 1, kC0});
}
