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
 * \file test_yolo_boxes_encode_infershape.cpp
 * \brief YoloBoxesEncode InferShape / InferDataType UT.
 *
 * Covers both performance modes, dynamic/boundary counts, the rank/dim/count
 * validation failures and the float16/float32 + int32-stride dtype contract.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <string>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {
constexpr const char* kOpName = "YoloBoxesEncode";

gert::InfershapeContextPara MakeYoloPara(const gert::StorageShape& anchor, const gert::StorageShape& gt,
                                         const gert::StorageShape& stride, const char* mode,
                                         ge::DataType dtype = ge::DT_FLOAT)
{
    return gert::InfershapeContextPara(
        kOpName, {{anchor, dtype, ge::FORMAT_ND}, {gt, dtype, ge::FORMAT_ND}, {stride, ge::DT_INT32, ge::FORMAT_ND}},
        {
            {{{}, {}}, dtype, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("performance_mode", Ops::Cv::AnyValue::CreateFrom<std::string>(mode))});
}

class YoloBoxesEncodeInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "YoloBoxesEncodeInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "YoloBoxesEncodeInfershape TearDown" << std::endl; }
};
} // namespace

TEST_F(YoloBoxesEncodeInfershape, infershape_high_precision_success)
{
    auto para = MakeYoloPara({{8, 4}, {8, 4}}, {{8, 4}, {8, 4}}, {{8}, {8}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{8, 4}});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_high_performance_success)
{
    auto para = MakeYoloPara({{16, 4}, {16, 4}}, {{16, 4}, {16, 4}}, {{16}, {16}}, "high_performance");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{16, 4}});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_dynamic_count_success)
{
    auto para = MakeYoloPara({{-1, 4}, {-1, 4}}, {{-1, 4}, {-1, 4}}, {{-1}, {-1}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{-1, 4}});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_max_count_success)
{
    auto para = MakeYoloPara({{20480, 4}, {20480, 4}}, {{20480, 4}, {20480, 4}}, {{20480}, {20480}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{20480, 4}});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_invalid_mode)
{
    auto para = MakeYoloPara({{8, 4}, {8, 4}}, {{8, 4}, {8, 4}}, {{8}, {8}}, "fast");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_anchor_rank)
{
    auto para = MakeYoloPara({{8}, {8}}, {{8, 4}, {8, 4}}, {{8}, {8}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_anchor_coord_dim)
{
    auto para = MakeYoloPara({{8, 3}, {8, 3}}, {{8, 4}, {8, 4}}, {{8}, {8}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_zero_count)
{
    auto para = MakeYoloPara({{0, 4}, {0, 4}}, {{0, 4}, {0, 4}}, {{0}, {0}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_negative_count)
{
    auto para = MakeYoloPara({{-2, 4}, {-2, 4}}, {{-2, 4}, {-2, 4}}, {{-2}, {-2}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_count_over_limit)
{
    auto para = MakeYoloPara({{20481, 4}, {20481, 4}}, {{20481, 4}, {20481, 4}}, {{20481}, {20481}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_gt_coord_dim)
{
    auto para = MakeYoloPara({{8, 4}, {8, 4}}, {{8, 3}, {8, 3}}, {{8}, {8}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_gt_count_mismatch)
{
    auto para = MakeYoloPara({{8, 4}, {8, 4}}, {{7, 4}, {7, 4}}, {{8}, {8}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_stride_count_mismatch)
{
    auto para = MakeYoloPara({{8, 4}, {8, 4}}, {{8, 4}, {8, 4}}, {{7}, {7}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_gt_negative_count)
{
    auto para = MakeYoloPara({{8, 4}, {8, 4}}, {{-2, 4}, {-2, 4}}, {{8}, {8}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_stride_negative_count)
{
    auto para = MakeYoloPara({{8, 4}, {8, 4}}, {{8, 4}, {8, 4}}, {{-2}, {-2}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, infershape_rejects_stride_rank)
{
    auto para = MakeYoloPara({{8, 4}, {8, 4}}, {{8, 4}, {8, 4}}, {{8, 1}, {8, 1}}, "high_precision");
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(YoloBoxesEncodeInfershape, inferdatatype_fp16_success)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl(kOpName);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST_F(YoloBoxesEncodeInfershape, inferdatatype_input_mismatch_failed)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl(kOpName);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_FAILED);
}

TEST_F(YoloBoxesEncodeInfershape, inferdatatype_stride_not_int32_failed)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl(kOpName);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    EXPECT_EQ(opImpl->infer_datatype(holder.GetContext()), ge::GRAPH_FAILED);
}
