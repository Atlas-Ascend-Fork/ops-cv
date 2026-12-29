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
void ExpectShape(const gert::StorageShape& pointsetsShape, ge::graphStatus expectedStatus,
                 const std::vector<std::vector<int64_t>>& expectedShapes = {})
{
    gert::InfershapeContextPara context("MinAreaPolygons", {{pointsetsShape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(context, expectedStatus, expectedShapes);
}
} // namespace

TEST(MinAreaPolygonsInfershape, infers_batch) { ExpectShape({{4, 18}, {4, 18}}, ge::GRAPH_SUCCESS, {{4, 8}}); }

TEST(MinAreaPolygonsInfershape, preserves_dynamic_batch)
{
    ExpectShape({{-1, 18}, {-1, 18}}, ge::GRAPH_SUCCESS, {{-1, 8}});
}

TEST(MinAreaPolygonsInfershape, preserves_dynamic_point_dim)
{
    ExpectShape({{2, -1}, {2, -1}}, ge::GRAPH_SUCCESS, {{2, 8}});
}

TEST(MinAreaPolygonsInfershape, rejects_rank_not_2) { ExpectShape({{18}, {18}}, ge::GRAPH_FAILED); }

TEST(MinAreaPolygonsInfershape, rejects_point_dim_not_18) { ExpectShape({{2, 17}, {2, 17}}, ge::GRAPH_FAILED); }

TEST(MinAreaPolygonsInfershape, inferdatatype_preserves_input_dtype)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl("MinAreaPolygons");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    for (const ge::DataType pointsetsDtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_DOUBLE}) {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("MinAreaPolygons").OpName("MinAreaPolygons").IONum(1, 1);
        builder.InputTensorDesc(0, pointsetsDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        context->SetOutputDataType(0, ge::DT_UNDEFINED);

        EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), pointsetsDtype);
    }
}
