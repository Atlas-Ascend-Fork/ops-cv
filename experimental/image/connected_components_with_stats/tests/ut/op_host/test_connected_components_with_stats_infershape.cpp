/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "infershape_case_executor.h"
namespace {
gert::InfershapeContextPara MakeCase(int64_t h, int64_t w, int64_t conn = 8)
{
    return gert::InfershapeContextPara(
        "ConnectedComponentsWithStats", {{{{h, w}, {h, w}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("connectivity", Ops::Cv::AnyValue::CreateFrom<int64_t>(conn))});
}
} // namespace
TEST(CcStatsShape, OddDimensions)
{
    auto c = MakeCase(3, 5);
    ExecuteTestCase(c, ge::GRAPH_SUCCESS, {{1}, {3, 5}, {7, 5}, {7, 2}});
}
TEST(CcStatsShape, UnknownHeight)
{
    auto c = MakeCase(-1, 5);
    ExecuteTestCase(c, ge::GRAPH_SUCCESS, {{1}, {-1, 5}, {-1, 5}, {-1, 2}});
}
TEST(CcStatsShape, UnknownWidth)
{
    auto c = MakeCase(5, -1);
    ExecuteTestCase(c, ge::GRAPH_SUCCESS, {{1}, {5, -1}, {-1, 5}, {-1, 2}});
}
TEST(CcStatsShape, UnknownBoth)
{
    auto c = MakeCase(-1, -1);
    ExecuteTestCase(c, ge::GRAPH_SUCCESS, {{1}, {-1, -1}, {-1, 5}, {-1, 2}});
}
TEST(CcStatsShape, RejectEmpty)
{
    auto c = MakeCase(0, 5);
    ExecuteTestCase(c, ge::GRAPH_FAILED, {});
}
TEST(CcStatsShape, RejectOversized)
{
    auto c = MakeCase(4097, 5);
    ExecuteTestCase(c, ge::GRAPH_FAILED, {});
}

TEST(CcStatsShape, FourOddCapacity)
{
    auto c = MakeCase(3, 5, 4);
    ExecuteTestCase(c, ge::GRAPH_SUCCESS, {{1}, {3, 5}, {9, 5}, {9, 2}});
}
TEST(CcStatsShape, RejectConnectivity)
{
    auto c = MakeCase(3, 5, 6);
    ExecuteTestCase(c, ge::GRAPH_FAILED, {});
}

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
TEST(CcStatsShape, RejectRankThree)
{
    auto c = MakeCase(3, 5);
    c.inputTensorDesc_[0].shape_ = gert::StorageShape({{1, 3, 5}, {1, 3, 5}});
    ExecuteTestCase(c, ge::GRAPH_FAILED, {});
}
namespace {
void CheckType(ge::DataType dtype, ge::graphStatus expected)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("ConnectedComponentsWithStats");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);
    auto holder = gert::OpInferDataTypeContextBuilder()
                      .OpType("ConnectedComponentsWithStats")
                      .OpName("ccstats")
                      .IONum(1, 4)
                      .InputTensorDesc(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(2, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(3, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(impl->infer_datatype(context), expected);
    if (expected == ge::GRAPH_SUCCESS) {
        for (size_t i = 0; i < 3; ++i)
            EXPECT_EQ(context->GetOutputDataType(i), ge::DT_INT32);
        EXPECT_EQ(context->GetOutputDataType(3), ge::DT_FLOAT);
    }
}
} // namespace
TEST(CcStatsType, Uint8) { CheckType(ge::DT_UINT8, ge::GRAPH_SUCCESS); }
TEST(CcStatsType, RejectOtherTypes)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT32})
        CheckType(dtype, ge::GRAPH_FAILED);
}
