/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {

using OpAttr = gert::InfershapeContextPara::OpAttr;
using TensorDesc = gert::InfershapeContextPara::TensorDescription;

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

gert::InfershapeContextPara MakeContext(const std::vector<int64_t>& bboxes, const std::vector<int64_t>& gtboxes,
                                        ge::DataType bboxesDtype = ge::DT_FLOAT,
                                        ge::DataType gtboxesDtype = ge::DT_FLOAT)
{
    const std::vector<TensorDesc> inputs = {
        TensorDesc(MakeStorageShape(bboxes), bboxesDtype, ge::FORMAT_ND),
        TensorDesc(MakeStorageShape(gtboxes), gtboxesDtype, ge::FORMAT_ND),
    };
    const std::vector<TensorDesc> outputs = {
        TensorDesc(MakeStorageShape({}), bboxesDtype, ge::FORMAT_ND),
        TensorDesc(MakeStorageShape({}), bboxesDtype, ge::FORMAT_ND),
    };
    return gert::InfershapeContextPara("CIoU", inputs, outputs, std::vector<OpAttr>{});
}

void ExpectFailure(const std::vector<int64_t>& bboxes, const std::vector<int64_t>& gtboxes,
                   ge::DataType bboxesDtype = ge::DT_FLOAT, ge::DataType gtboxesDtype = ge::DT_FLOAT)
{
    auto context = MakeContext(bboxes, gtboxes, bboxesDtype, gtboxesDtype);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

ge::graphStatus RunInferDtype(ge::DataType bboxesDtype, ge::DataType gtboxesDtype, ge::DataType& out0,
                              ge::DataType& out1)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    if (registry == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto impl = registry->GetOpImpl("CIoU");
    if (impl == nullptr || impl->infer_datatype == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto holder = gert::OpInferDataTypeContextBuilder()
                      .OpType("CIoU")
                      .OpName("CIoU")
                      .IONum(2, 2)
                      .InputTensorDesc(0, bboxesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(1, gtboxesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* ctx = holder.GetContext();
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto ret = impl->infer_datatype(ctx);
    out0 = ctx->GetOutputDataType(0);
    out1 = ctx->GetOutputDataType(1);
    return ret;
}

} // namespace

class CIoUInfershapeTest : public testing::Test {};

TEST_F(CIoUInfershapeTest, infers_static_and_dynamic_shapes)
{
    auto staticCtx = MakeContext({4, 16}, {4, 16});
    ExecuteTestCase(staticCtx, ge::GRAPH_SUCCESS, {{1, 16}, {1, 16}});

    auto emptyCtx = MakeContext({4, 0}, {4, 0});
    ExecuteTestCase(emptyCtx, ge::GRAPH_SUCCESS, {{1, 0}, {1, 0}});

    auto dynamicCtx = MakeContext({4, ge::UNKNOWN_DIM}, {4, 16});
    ExecuteTestCase(dynamicCtx, ge::GRAPH_SUCCESS, {{1, 16}, {1, 16}});

    auto bothDynamicCtx = MakeContext({4, ge::UNKNOWN_DIM}, {4, ge::UNKNOWN_DIM});
    ExecuteTestCase(bothDynamicCtx, ge::GRAPH_SUCCESS, {{1, ge::UNKNOWN_DIM}, {1, ge::UNKNOWN_DIM}});

    auto unknownRankCtx = MakeContext({ge::UNKNOWN_RANK[0]}, {4, 8});
    ExecuteTestCase(unknownRankCtx, ge::GRAPH_SUCCESS, {{ge::UNKNOWN_RANK[0]}, {ge::UNKNOWN_RANK[0]}});
}

TEST_F(CIoUInfershapeTest, rejects_invalid_shapes)
{
    ExpectFailure({4}, {4, 8});
    ExpectFailure({4, 8}, {4});
    ExpectFailure({2, 8}, {4, 8});
    ExpectFailure({4, 8}, {3, 8});
    ExpectFailure({4, 8}, {4, 4});
    ExpectFailure({4, -3}, {4, -3});
}

TEST_F(CIoUInfershapeTest, validates_dtypes_in_infer_dtype)
{
    ge::DataType out0 = ge::DT_UNDEFINED;
    ge::DataType out1 = ge::DT_UNDEFINED;
    EXPECT_EQ(RunInferDtype(ge::DT_FLOAT, ge::DT_FLOAT, out0, out1), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out0, ge::DT_FLOAT);
    EXPECT_EQ(out1, ge::DT_FLOAT);

    EXPECT_EQ(RunInferDtype(ge::DT_FLOAT16, ge::DT_FLOAT16, out0, out1), ge::GRAPH_SUCCESS);
    EXPECT_EQ(out0, ge::DT_FLOAT16);
    EXPECT_EQ(out1, ge::DT_FLOAT16);

    EXPECT_EQ(RunInferDtype(ge::DT_FLOAT, ge::DT_FLOAT16, out0, out1), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferDtype(ge::DT_INT32, ge::DT_INT32, out0, out1), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferDtype(ge::DT_BF16, ge::DT_BF16, out0, out1), ge::GRAPH_FAILED);

    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("CIoU");
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->infer_shape(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(impl->infer_datatype(nullptr), ge::GRAPH_FAILED);
}
