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

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"

namespace {
constexpr const char* kOpType = "AdjustSaturation";

class AdjustSaturationInferTest : public testing::Test {
protected:
    void SetUp() override
    {
        const auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
        ASSERT_NE(registry, nullptr);
        impl = registry->GetOpImpl(kOpType);
        ASSERT_NE(impl, nullptr);
    }

    void CheckShape(const gert::Shape& input, ge::graphStatus expectedStatus)
    {
        ASSERT_NE(impl->infer_shape, nullptr);
        gert::Tensor images;
        images.MutableOriginShape() = input;
        images.MutableStorageShape() = input;
        gert::Tensor scale;
        auto holder = gert::OpInferShapeContextBuilder()
                          .OpType(kOpType)
                          .OpName(kOpType)
                          .IONum(2, 1)
                          .InputTensors({&images, &scale})
                          .OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(impl->infer_shape(context), expectedStatus);
        if (expectedStatus == ge::GRAPH_SUCCESS) {
            ASSERT_NE(context->GetOutputShape(0), nullptr);
            EXPECT_EQ(*context->GetOutputShape(0), input);
        }
    }

    const gert::OpImplKernelRegistry::OpImplFunctions* impl = nullptr;
};

TEST_F(AdjustSaturationInferTest, PreservesStaticShape)
{
    CheckShape({8, 12, 3}, ge::GRAPH_SUCCESS);
    CheckShape({2, 8, 12, 3}, ge::GRAPH_SUCCESS);
}

TEST_F(AdjustSaturationInferTest, PreservesDynamicShape)
{
    CheckShape({2, -1, 12, 3}, ge::GRAPH_SUCCESS);
    CheckShape({-2}, ge::GRAPH_SUCCESS);
}

TEST_F(AdjustSaturationInferTest, RejectsRankBelowThree) { CheckShape({8, 3}, ge::GRAPH_FAILED); }

TEST_F(AdjustSaturationInferTest, PreservesImagesDataType)
{
    ASSERT_NE(impl->infer_datatype, nullptr);
    for (const auto dtype : {ge::DT_FLOAT16, ge::DT_FLOAT}) {
        auto holder = gert::OpInferDataTypeContextBuilder()
                          .OpType(kOpType)
                          .OpName(kOpType)
                          .IONum(2, 1)
                          .InputTensorDesc(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(impl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), dtype);
    }
}
} // namespace
