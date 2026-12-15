/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_rotated_iou_infershape.cpp
 * \brief RotatedIou InferShape / InferDataType UT.
 *
 * Covers cross/aligned output layouts, dynamic dims, the rank/count validation
 * failures and the float32-only dtype contract.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <string>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {
constexpr const char* kOpName = "RotatedIou";

gert::InfershapeContextPara MakeRotatedIouPara(const gert::StorageShape& boxes, const gert::StorageShape& queryBoxes,
                                               bool isCross, ge::DataType dtype = ge::DT_FLOAT)
{
    return gert::InfershapeContextPara(
        kOpName, {{boxes, dtype, ge::FORMAT_ND}, {queryBoxes, dtype, ge::FORMAT_ND}},
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("trans", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Cv::AnyValue::CreateFrom<std::string>("iof")),
         gert::InfershapeContextPara::OpAttr("is_cross", Ops::Cv::AnyValue::CreateFrom<bool>(isCross)),
         gert::InfershapeContextPara::OpAttr("v_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
         gert::InfershapeContextPara::OpAttr("e_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.0F))});
}

class RotatedIouInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RotatedIouInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "RotatedIouInfershape TearDown" << std::endl; }
};
} // namespace

TEST_F(RotatedIouInfershape, infershape_cross_success)
{
    auto para = MakeRotatedIouPara({{2, 5, 8}, {2, 5, 8}}, {{2, 5, 6}, {2, 5, 6}}, true);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 8, 6}});
}

TEST_F(RotatedIouInfershape, infershape_aligned_success)
{
    auto para = MakeRotatedIouPara({{2, 5, 8}, {2, 5, 8}}, {{2, 5, 8}, {2, 5, 8}}, false);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 8, 1}});
}

TEST_F(RotatedIouInfershape, infershape_dynamic_dims_success)
{
    auto para = MakeRotatedIouPara({{-1, 5, -1}, {-1, 5, -1}}, {{-1, 5, -1}, {-1, 5, -1}}, true);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{-1, -1, -1}});
}

TEST_F(RotatedIouInfershape, infershape_rejects_aligned_count_mismatch)
{
    auto para = MakeRotatedIouPara({{2, 5, 8}, {2, 5, 8}}, {{2, 5, 7}, {2, 5, 7}}, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(RotatedIouInfershape, infershape_rejects_invalid_rank)
{
    auto para = MakeRotatedIouPara({{2, 5}, {2, 5}}, {{2, 5}, {2, 5}}, true);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(RotatedIouInfershape, infershape_rejects_invalid_coord_dim)
{
    auto para = MakeRotatedIouPara({{2, 4, 8}, {2, 4, 8}}, {{2, 4, 8}, {2, 4, 8}}, true);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(RotatedIouInfershape, infershape_rejects_batch_mismatch)
{
    auto para = MakeRotatedIouPara({{2, 5, 8}, {2, 5, 8}}, {{3, 5, 8}, {3, 5, 8}}, true);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(RotatedIouInfershape, inferdatatype_success)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl(kOpName);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(2, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST_F(RotatedIouInfershape, inferdatatype_fp16_failed)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl(kOpName);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(2, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_FAILED);
}
