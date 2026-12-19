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
 * \file test_grid_assign_positive_graph_infer_pass.cpp
 * \brief GridAssignPositive InferDataType UT (op_graph)
 */

#include <gtest/gtest.h>
#include <array>
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeForGridAssignPositive(gert::InferDataTypeContext* context);
}

namespace {
constexpr const char* kOpName = "GridAssignPositive";
constexpr size_t kInputNum = 8;
constexpr size_t kOutputNum = 1;

using DtypeArray = std::array<ge::DataType, kInputNum>;

gert::ContextHolder<gert::InferDataTypeContext> BuildDtypeContext(const DtypeArray& dtypes)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType(kOpName).OpName(kOpName).IONum(kInputNum, kOutputNum);
    for (size_t i = 0; i < kInputNum; ++i) {
        builder.InputTensorDesc(i, dtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    return builder.Build();
}

const DtypeArray kFp16Dtypes = {
    ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UINT8, ge::DT_FLOAT16,
    ge::DT_INT32,   ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT32,
};

const DtypeArray kFp32Dtypes = {
    ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UINT8, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
};
} // namespace

TEST(GridAssignPositiveGraphInfer, infers_output_dtype_from_main_input_fp16)
{
    auto holder = BuildDtypeContext(kFp16Dtypes);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForGridAssignPositive(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}

TEST(GridAssignPositiveGraphInfer, infers_output_dtype_from_main_input_fp32)
{
    auto holder = BuildDtypeContext(kFp32Dtypes);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForGridAssignPositive(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

TEST(GridAssignPositiveGraphInfer, rejects_mixed_main_dtype)
{
    DtypeArray dtypes = kFp16Dtypes;
    dtypes[1] = ge::DT_FLOAT;
    auto holder = BuildDtypeContext(dtypes);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForGridAssignPositive(context), ge::GRAPH_FAILED);
}

TEST(GridAssignPositiveGraphInfer, rejects_unsupported_flags_dtype)
{
    DtypeArray dtypes = kFp32Dtypes;
    dtypes[2] = ge::DT_INT32;
    auto holder = BuildDtypeContext(dtypes);
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferDataTypeForGridAssignPositive(context), ge::GRAPH_FAILED);
}

TEST(GridAssignPositiveGraphInfer, rejects_null_context)
{
    EXPECT_EQ(ops::InferDataTypeForGridAssignPositive(nullptr), ge::GRAPH_FAILED);
}
