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
 * \file test_blend_face_bg_part_one_infershape.cpp
 * \brief BlendFaceBgPartOne InferShape / InferDataType UT.
 *
 * Covers the fp32/uint8 image path, unknown rank, dynamic dims, the rank /
 * channel / empty / shape-consistency validation failures, the input dtype
 * contract and the float32 in-place output contract.
 */

#include <gtest/gtest.h>
#include <iostream>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {
constexpr const char* kOpName = "BlendFaceBgPartOne";

gert::InfershapeContextPara MakeBlendPara(const gert::StorageShape& img, const gert::StorageShape& rect,
                                          const gert::StorageShape& mask, const gert::StorageShape& accFace,
                                          const gert::StorageShape& accMask, const gert::StorageShape& maxMask,
                                          ge::DataType imgDtype = ge::DT_FLOAT, ge::DataType rectDtype = ge::DT_INT32,
                                          ge::DataType maskDtype = ge::DT_FLOAT, ge::DataType accDtype = ge::DT_FLOAT)
{
    return gert::InfershapeContextPara(kOpName,
                                       {{img, imgDtype, ge::FORMAT_ND},
                                        {rect, rectDtype, ge::FORMAT_ND},
                                        {mask, maskDtype, ge::FORMAT_ND},
                                        {accFace, accDtype, ge::FORMAT_ND},
                                        {accMask, accDtype, ge::FORMAT_ND},
                                        {maxMask, accDtype, ge::FORMAT_ND}},
                                       {
                                           {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                       });
}

class BlendFaceBgPartOneInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BlendFaceBgPartOneInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "BlendFaceBgPartOneInfershape TearDown" << std::endl; }
};
} // namespace

TEST_F(BlendFaceBgPartOneInfershape, infershape_fp32_success)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{5, 4, 3}, {5, 4, 3}, {5, 4, 3}});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_uint8_img_success)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}}, ge::DT_UINT8);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{5, 4, 3}, {5, 4, 3}, {5, 4, 3}});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_unknown_rank_success)
{
    auto para = MakeBlendPara({{-2}, {-2}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{5, 4, 3}, {5, 4, 3}, {5, 4, 3}});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_dynamic_dims_success)
{
    auto para = MakeBlendPara({{-1, 128, 3}, {-1, 128, 3}}, {{4}, {4}}, {{-1, 128, 1}, {-1, 128, 1}},
                              {{-1, 128, 3}, {-1, 128, 3}}, {{-1, 128, 3}, {-1, 128, 3}}, {{-1, 128, 3}, {-1, 128, 3}});
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{-1, 128, 3}, {-1, 128, 3}, {-1, 128, 3}});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_img_rank)
{
    auto para = MakeBlendPara({{8, 6}, {8, 6}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_img_channel)
{
    auto para = MakeBlendPara({{8, 6, 4}, {8, 6, 4}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_img_empty_dim)
{
    auto para = MakeBlendPara({{0, 6, 3}, {0, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_mask_shape)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 5, 1}, {8, 5, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_rect_rank)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4, 1}, {4, 1}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_rect_size)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{2}, {2}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_acc_rank)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4}, {5, 4}},
                              {{5, 4}, {5, 4}}, {{5, 4}, {5, 4}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_acc_channel)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 4}, {5, 4, 4}},
                              {{5, 4, 4}, {5, 4, 4}}, {{5, 4, 4}, {5, 4, 4}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_acc_empty_dim)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{0, 4, 3}, {0, 4, 3}},
                              {{0, 4, 3}, {0, 4, 3}}, {{0, 4, 3}, {0, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_acc_mask_shape)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 3, 3}, {5, 3, 3}}, {{5, 4, 3}, {5, 4, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_max_mask_shape)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 3, 3}, {5, 3, 3}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_img_dtype)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}}, ge::DT_INT32);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_rect_dtype)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}}, ge::DT_FLOAT, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_mask_dtype)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}}, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, infershape_rejects_acc_dtype)
{
    auto para = MakeBlendPara({{8, 6, 3}, {8, 6, 3}}, {{4}, {4}}, {{8, 6, 1}, {8, 6, 1}}, {{5, 4, 3}, {5, 4, 3}},
                              {{5, 4, 3}, {5, 4, 3}}, {{5, 4, 3}, {5, 4, 3}}, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                              ge::DT_INT32);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(BlendFaceBgPartOneInfershape, inferdatatype_success)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl(kOpName);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(6, 3);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(2, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), ge::DT_FLOAT);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(1), ge::DT_FLOAT);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(2), ge::DT_FLOAT);
}
