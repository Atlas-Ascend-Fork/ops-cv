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
#include <iostream>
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

gert::InfershapeContextPara MakeContext(const std::vector<int64_t>& bkg, const std::vector<int64_t>& src,
                                        const std::vector<int64_t>& mask, ge::DataType imgDtype = ge::DT_FLOAT16)
{
    const std::vector<TensorDesc> inputs = {
        TensorDesc(MakeStorageShape(bkg), imgDtype, ge::FORMAT_ND),
        TensorDesc(MakeStorageShape(src), imgDtype, ge::FORMAT_ND),
        TensorDesc(MakeStorageShape(mask), ge::DT_FLOAT16, ge::FORMAT_ND),
    };
    const std::vector<TensorDesc> outputs = {
        TensorDesc(MakeStorageShape({}), imgDtype, ge::FORMAT_ND),
    };
    return gert::InfershapeContextPara("BackgroundReplace", inputs, outputs, std::vector<OpAttr>{});
}

void ExpectFailure(const std::vector<int64_t>& bkg, const std::vector<int64_t>& src, const std::vector<int64_t>& mask)
{
    auto context = MakeContext(bkg, src, mask);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

ge::graphStatus RunInferDtype(ge::DataType bkgDtype, ge::DataType srcDtype, ge::DataType maskDtype,
                              ge::DataType& outDtype)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    if (registry == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto impl = registry->GetOpImpl("BackgroundReplace");
    if (impl == nullptr || impl->infer_datatype == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto holder = gert::OpInferDataTypeContextBuilder()
                      .OpType("BackgroundReplace")
                      .OpName("BackgroundReplace")
                      .IONum(3, 1)
                      .InputTensorDesc(0, bkgDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(1, srcDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputTensorDesc(2, maskDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* ctx = holder.GetContext();
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto ret = impl->infer_datatype(ctx);
    outDtype = ctx->GetOutputDataType(0);
    return ret;
}

} // namespace

class BackgroundReplace : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BackgroundReplace Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BackgroundReplace Proto Test TearDown" << std::endl; }
};

TEST_F(BackgroundReplace, BackgroundReplace_infershape_case_0)
{
    gert::InfershapeContextPara infershapeContextPara("BackgroundReplace",
                                                      {{{{20, 20, 1}, {20, 20, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                       {{{20, 20, 1}, {20, 20, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                       {{{20, 20, 1}, {20, 20, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {20, 20, 1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BackgroundReplace, BackgroundReplace_infershape_valid_variants)
{
    auto c3Ctx = MakeContext({20, 20, 3}, {20, 20, 3}, {20, 20, 1}, ge::DT_UINT8);
    ExecuteTestCase(c3Ctx, ge::GRAPH_SUCCESS, {{20, 20, 3}});

    auto rank2Ctx = MakeContext({16, 24}, {16, 24}, {16, 24});
    ExecuteTestCase(rank2Ctx, ge::GRAPH_SUCCESS, {{16, 24}});

    auto dynamicCtx = MakeContext({ge::UNKNOWN_DIM, 20, 3}, {16, 20, 3}, {ge::UNKNOWN_DIM, 20, 1});
    ExecuteTestCase(dynamicCtx, ge::GRAPH_SUCCESS, {{ge::UNKNOWN_DIM, 20, 3}});

    auto unknownRankCtx = MakeContext({ge::UNKNOWN_RANK[0]}, {20, 20, 3}, {20, 20, 1});
    ExecuteTestCase(unknownRankCtx, ge::GRAPH_SUCCESS, {{ge::UNKNOWN_RANK[0]}});
}

TEST_F(BackgroundReplace, BackgroundReplace_infershape_rejects_invalid_shapes)
{
    ExpectFailure({20}, {20}, {20});
    ExpectFailure({20, 20, 3, 1}, {20, 20, 3, 1}, {20, 20, 1, 1});
    ExpectFailure({20, 20, 3}, {20, 19, 3}, {20, 20, 1});
    ExpectFailure({20, 20, 3}, {20, 20, 3}, {19, 20, 1});
    ExpectFailure({20, 20, 2}, {20, 20, 2}, {20, 20, 1});
    ExpectFailure({20, 20, 3}, {20, 20, 1}, {20, 20, 1});
    ExpectFailure({20, 20, 3}, {20, 20, 3}, {20, 20, 3});
    ExpectFailure({20, -3, 3}, {20, -3, 3}, {20, -3, 1});
}

TEST_F(BackgroundReplace, BackgroundReplace_infer_datatype_and_null_context)
{
    ge::DataType outDtype = ge::DT_UNDEFINED;
    EXPECT_EQ(RunInferDtype(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, outDtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtype, ge::DT_FLOAT16);

    EXPECT_EQ(RunInferDtype(ge::DT_UINT8, ge::DT_UINT8, ge::DT_FLOAT16, outDtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtype, ge::DT_UINT8);

    EXPECT_EQ(RunInferDtype(ge::DT_FLOAT16, ge::DT_UINT8, ge::DT_FLOAT16, outDtype), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferDtype(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, outDtype), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferDtype(ge::DT_UINT8, ge::DT_UINT8, ge::DT_UINT8, outDtype), ge::GRAPH_FAILED);
    EXPECT_EQ(RunInferDtype(ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, outDtype), ge::GRAPH_FAILED);

    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("BackgroundReplace");
    ASSERT_NE(impl, nullptr);
    EXPECT_EQ(impl->infer_shape(nullptr), ge::GRAPH_FAILED);
    EXPECT_EQ(impl->infer_datatype(nullptr), ge::GRAPH_FAILED);
}
