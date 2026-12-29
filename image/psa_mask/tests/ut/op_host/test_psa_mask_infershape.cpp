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
std::vector<gert::InfershapeContextPara::OpAttr> MakeAttrs(int64_t psaType)
{
    return {{"psa_type", Ops::Cv::AnyValue::CreateFrom<int64_t>(psaType)},
            {"num", Ops::Cv::AnyValue::CreateFrom<int64_t>(2)},
            {"h_feature", Ops::Cv::AnyValue::CreateFrom<int64_t>(3)},
            {"w_feature", Ops::Cv::AnyValue::CreateFrom<int64_t>(3)},
            {"h_mask", Ops::Cv::AnyValue::CreateFrom<int64_t>(5)},
            {"w_mask", Ops::Cv::AnyValue::CreateFrom<int64_t>(5)},
            {"half_h_mask", Ops::Cv::AnyValue::CreateFrom<int64_t>(2)},
            {"half_w_mask", Ops::Cv::AnyValue::CreateFrom<int64_t>(2)}};
}
} // namespace

TEST(PSAMaskInfershape, infers_output_shape)
{
    gert::InfershapeContextPara context("PSAMask", {{{{2, 25, 3, 3}, {2, 25, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}}, MakeAttrs(0));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{2, 9, 3, 3}});
}

TEST(PSAMaskInfershape, preserves_dynamic_batch)
{
    gert::InfershapeContextPara context("PSAMask", {{{{-1, 25, 3, 3}, {-1, 25, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}}, MakeAttrs(1));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, 9, 3, 3}});
}

TEST(PSAMaskInfershape, unknown_feature_dim_makes_channel_unknown)
{
    gert::InfershapeContextPara context("PSAMask", {{{{2, 25, -1, 3}, {2, 25, -1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}}, MakeAttrs(0));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{2, -1, -1, 3}});
}

TEST(PSAMaskInfershape, rejects_invalid_rank)
{
    gert::InfershapeContextPara context("PSAMask", {{{{25, 3, 3}, {25, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}}, MakeAttrs(0));
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(PSAMaskInfershape, unknown_rank_passes_through)
{
    gert::InfershapeContextPara context("PSAMask",
                                        {{{{ge::UNKNOWN_RANK[0]}, {ge::UNKNOWN_RANK[0]}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}}, MakeAttrs(0));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{ge::UNKNOWN_RANK[0]}});
}

TEST(PSAMaskInfershape, inferdatatype_sets_output_dtype)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl("PSAMask");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    for (const ge::DataType xDtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32}) {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("PSAMask").OpName("PSAMask").IONum(1, 1);
        builder.InputTensorDesc(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        context->SetOutputDataType(0, ge::DT_UNDEFINED);

        EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), xDtype);
    }
}
