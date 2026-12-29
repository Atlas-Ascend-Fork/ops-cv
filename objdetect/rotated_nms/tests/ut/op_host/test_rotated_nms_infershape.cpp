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
#include "op_infer_shape_range_context_builder.h"

namespace {
std::vector<gert::InfershapeContextPara::OpAttr> MakeAttrs(float iouThreshold, bool isAngle)
{
    return {{"iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(iouThreshold)},
            {"is_angle", Ops::Cv::AnyValue::CreateFrom<bool>(isAngle)}};
}

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}
} // namespace

TEST(RotatedNMSInfershape, infers_dynamic_output_shapes)
{
    gert::InfershapeContextPara context(
        "RotatedNMS",
        {{{{100, 5}, {100, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, MakeAttrs(0.5F, true));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, 5}, {-1}});
}

TEST(RotatedNMSInfershape, accepts_unknown_first_dimension)
{
    gert::InfershapeContextPara context(
        "RotatedNMS",
        {{{{-1, 5}, {-1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, MakeAttrs(0.5F, false));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, 5}, {-1}});
}

TEST(RotatedNMSInfershape, rejects_unknown_boxes_coordinate_dim)
{
    gert::InfershapeContextPara context(
        "RotatedNMS",
        {{{{100, -1}, {100, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, MakeAttrs(0.5F, true));
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, 5}, {-1}});
}

TEST(RotatedNMSInfershape, rejects_invalid_boxes_coordinate_dim)
{
    gert::InfershapeContextPara context(
        "RotatedNMS",
        {{{{100, 4}, {100, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, MakeAttrs(0.5F, true));
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(RotatedNMSInfershape, rejects_mismatched_boxes_and_scores_num)
{
    gert::InfershapeContextPara context(
        "RotatedNMS",
        {{{{100, 5}, {100, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{90}, {90}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{90}, {90}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, MakeAttrs(0.5F, true));
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(RotatedNMSInfershape, rejects_invalid_boxes_rank)
{
    gert::InfershapeContextPara context(
        "RotatedNMS",
        {{{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, MakeAttrs(0.5F, true));
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(RotatedNMSInfershape, inferdatatype_sets_output_dtypes)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl("RotatedNMS");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    for (const ge::DataType boxesDtype : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("RotatedNMS").OpName("RotatedNMS").IONum(3, 2);
        builder.InputTensorDesc(0, boxesDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(1, boxesDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
        for (int32_t i = 0; i < 2; ++i) {
            builder.OutputTensorDesc(i, ge::FORMAT_ND, ge::FORMAT_ND);
        }
        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        for (int32_t i = 0; i < 2; ++i) {
            context->SetOutputDataType(i, ge::DT_UNDEFINED);
        }

        EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), boxesDtype);
        EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
    }
}

TEST(RotatedNMSInfershape, sets_output_shape_range)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl("RotatedNMS");
    ASSERT_NE(opImpl, nullptr);
    const auto inferShapeRange = opImpl->infer_shape_range;
    ASSERT_NE(inferShapeRange, nullptr);

    const gert::StorageShape minBoxes = MakeStorageShape({0, 5});
    const gert::StorageShape maxBoxes = MakeStorageShape({16, 5});
    gert::Tensor minTensor(minBoxes, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                           gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    gert::Tensor maxTensor(maxBoxes, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                           gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    gert::Range<gert::Tensor> boxesRange(&minTensor, &maxTensor);
    const std::vector<gert::Range<gert::Tensor>*> inputRanges = {&boxesRange};

    gert::OpInferShapeRangeContextBuilder builder;
    builder.OpType("RotatedNMS").OpName("RotatedNMS");
    builder.IONum(1, 2);
    builder.InputTensorsRange(inputRanges);
    builder.OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(inferShapeRange(context), ge::GRAPH_SUCCESS);

    const auto* detectionsRange = context->GetOutputShapeRange(0);
    ASSERT_NE(detectionsRange, nullptr);
    ASSERT_NE(detectionsRange->GetMin(), nullptr);
    ASSERT_NE(detectionsRange->GetMax(), nullptr);
    EXPECT_EQ(detectionsRange->GetMin()->GetDimNum(), 2U);
    EXPECT_EQ(detectionsRange->GetMin()->GetDim(0U), 0);
    EXPECT_EQ(detectionsRange->GetMin()->GetDim(1U), 5);
    EXPECT_EQ(detectionsRange->GetMax()->GetDimNum(), 2U);
    EXPECT_EQ(detectionsRange->GetMax()->GetDim(0U), 16);
    EXPECT_EQ(detectionsRange->GetMax()->GetDim(1U), 5);

    const auto* indicesRange = context->GetOutputShapeRange(1);
    ASSERT_NE(indicesRange, nullptr);
    ASSERT_NE(indicesRange->GetMin(), nullptr);
    ASSERT_NE(indicesRange->GetMax(), nullptr);
    EXPECT_EQ(indicesRange->GetMin()->GetDimNum(), 1U);
    EXPECT_EQ(indicesRange->GetMin()->GetDim(0U), 0);
    EXPECT_EQ(indicesRange->GetMax()->GetDimNum(), 1U);
    EXPECT_EQ(indicesRange->GetMax()->GetDim(0U), 16);
}
