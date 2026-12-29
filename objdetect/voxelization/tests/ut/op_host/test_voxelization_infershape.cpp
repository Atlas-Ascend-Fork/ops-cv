/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <vector>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {
std::vector<gert::InfershapeContextPara::OpAttr> MakeAttrs(int64_t maxPoints)
{
    return {{"max_points", Ops::Cv::AnyValue::CreateFrom<int64_t>(maxPoints)},
            {"max_voxels", Ops::Cv::AnyValue::CreateFrom<int64_t>(20000)},
            {"deterministic", Ops::Cv::AnyValue::CreateFrom<bool>(true)}};
}
} // namespace

TEST(VoxelizationInfershape, infers_output_shapes)
{
    gert::InfershapeContextPara context("Voxelization",
                                        {{{{100, 4}, {100, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{6}, {6}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}},
                                        MakeAttrs(4));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{100, 4, 4}, {100, 3}, {100}, {1}});
}

TEST(VoxelizationInfershape, preserves_dynamic_points)
{
    gert::InfershapeContextPara context("Voxelization",
                                        {{{{-1, 4}, {-1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{6}, {6}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}},
                                        MakeAttrs(35));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, 35, 4}, {-1, 3}, {-1}, {1}});
}

TEST(VoxelizationInfershape, infers_empty_points)
{
    gert::InfershapeContextPara context("Voxelization",
                                        {{{{0, 4}, {0, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{6}, {6}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}},
                                        MakeAttrs(35));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{0, 35, 4}, {0, 3}, {0}, {1}});
}

TEST(VoxelizationInfershape, inferdatatype_sets_output_dtypes)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl("Voxelization");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    for (const ge::DataType pointsDtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_DOUBLE}) {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("Voxelization").OpName("Voxelization").IONum(3, 4);
        builder.InputTensorDesc(0, pointsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(1, pointsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(2, pointsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        for (int32_t i = 0; i < 4; ++i) {
            builder.OutputTensorDesc(i, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        for (int32_t i = 0; i < 4; ++i) {
            context->SetOutputDataType(i, ge::DT_UNDEFINED);
        }

        EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), pointsDtype);
        EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
        EXPECT_EQ(context->GetOutputDataType(2), ge::DT_INT32);
        EXPECT_EQ(context->GetOutputDataType(3), ge::DT_INT32);
    }
}

TEST(VoxelizationInfershape, rejects_points_rank_not_2)
{
    gert::InfershapeContextPara context("Voxelization",
                                        {{{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{6}, {6}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}},
                                        MakeAttrs(4));
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(VoxelizationInfershape, rejects_max_points_less_than_minus_one)
{
    gert::InfershapeContextPara context("Voxelization",
                                        {{{{100, 4}, {100, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{6}, {6}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}},
                                        MakeAttrs(-2));
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(VoxelizationInfershape, accepts_unlimited_max_points)
{
    // max_points 为 -1 时 voxels 的第二维为未知
    gert::InfershapeContextPara context("Voxelization",
                                        {{{{100, 4}, {100, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{6}, {6}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}},
                                        MakeAttrs(-1));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{100, -1, 4}, {100, 3}, {100}, {1}});
}
