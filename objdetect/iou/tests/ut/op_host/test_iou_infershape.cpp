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
 * \file test_iou_infershape.cpp
 * \brief Iou InferShape / InferDataType UT.
 *
 * Covers the aligned (4xN) and general (Nx4) layouts, dynamic dims, the
 * per-branch validation failures and the float16/float32 dtype contract.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <string>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {
constexpr const char* kOpName = "Iou";

gert::InfershapeContextPara MakeIouPara(const gert::StorageShape& bboxes, const gert::StorageShape& gtboxes,
                                        bool aligned, ge::DataType dtype = ge::DT_FLOAT)
{
    return gert::InfershapeContextPara(
        kOpName, {{bboxes, dtype, ge::FORMAT_ND}, {gtboxes, dtype, ge::FORMAT_ND}},
        {
            {{{}, {}}, dtype, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("mode", Ops::Cv::AnyValue::CreateFrom<std::string>("iou")),
         gert::InfershapeContextPara::OpAttr("eps", Ops::Cv::AnyValue::CreateFrom<float>(1.0F)),
         gert::InfershapeContextPara::OpAttr("aligned", Ops::Cv::AnyValue::CreateFrom<bool>(aligned))});
}

class IouInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "IouInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "IouInfershape TearDown" << std::endl; }
};
} // namespace

TEST_F(IouInfershape, infershape_general_success)
{
    auto para = MakeIouPara({{1024, 4}, {1024, 4}}, {{512, 4}, {512, 4}}, false);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{512, 1024}});
}

TEST_F(IouInfershape, infershape_aligned_success)
{
    auto para = MakeIouPara({{4, 1024}, {4, 1024}}, {{4, 1024}, {4, 1024}}, true);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1024, 1}});
}

TEST_F(IouInfershape, infershape_aligned_dynamic_count_success)
{
    auto para = MakeIouPara({{4, -1}, {4, -1}}, {{4, -1}, {4, -1}}, true);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{-1, 1}});
}

TEST_F(IouInfershape, infershape_general_dynamic_count_success)
{
    auto para = MakeIouPara({{-1, 4}, {-1, 4}}, {{2, 4}, {2, 4}}, false);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, -1}});
}

TEST_F(IouInfershape, infershape_rejects_invalid_bbox_coord_dim)
{
    auto para = MakeIouPara({{2, 3}, {2, 3}}, {{1, 3}, {1, 3}}, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(IouInfershape, infershape_rejects_aligned_box_dim)
{
    auto para = MakeIouPara({{3, 8}, {3, 8}}, {{4, 8}, {4, 8}}, true);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(IouInfershape, infershape_rejects_aligned_count_mismatch)
{
    auto para = MakeIouPara({{4, 8}, {4, 8}}, {{4, 4}, {4, 4}}, true);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(IouInfershape, infershape_rejects_invalid_rank)
{
    auto para = MakeIouPara({{2}, {2}}, {{2}, {2}}, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(IouInfershape, infershape_rejects_general_gtboxes_coord_dim)
{
    auto para = MakeIouPara({{2, 4}, {2, 4}}, {{2, 3}, {2, 3}}, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(IouInfershape, infershape_rejects_aligned_gtboxes_box_dim)
{
    auto para = MakeIouPara({{4, 8}, {4, 8}}, {{3, 8}, {3, 8}}, true);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(IouInfershape, infershape_rejects_negative_count)
{
    auto para = MakeIouPara({{-2, 4}, {-2, 4}}, {{2, 4}, {2, 4}}, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(IouInfershape, inferdatatype_fp16_success)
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

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST_F(IouInfershape, inferdatatype_fp32_success)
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

TEST_F(IouInfershape, inferdatatype_mismatch_failed)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl(kOpName);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(2, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_FAILED);
}

TEST_F(IouInfershape, inferdatatype_invalid_dtype_failed)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl(kOpName);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(2, 1);
    builder.InputTensorDesc(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_FAILED);
}
