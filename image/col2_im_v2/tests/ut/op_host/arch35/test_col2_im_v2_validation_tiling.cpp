/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "tiling_case_executor.h"

namespace {

constexpr int64_t kInt32Max = 2147483647LL;
constexpr int64_t kInt64Max = 9223372036854775807LL;

using ExpectErrorArgs = std::vector<std::pair<std::string, std::string>>;

struct Col2ImV2TilingCase {
    std::vector<int64_t> x = {2, 16, 64};
    ge::DataType xDtype = ge::DT_FLOAT;
    ge::DataType yDtype = ge::DT_FLOAT;
    std::vector<int64_t> outputSizeShape = {2};
    std::vector<int64_t> kernelSizeShape = {2};
    ge::DataType outputSizeDtype = ge::DT_INT32;
    ge::DataType kernelSizeDtype = ge::DT_INT32;
    int32_t outputSize[2] = {16, 16};
    int32_t kernelSize[2] = {2, 2};
    std::vector<int64_t> dilation = {1, 1};
    std::vector<int64_t> padding = {0, 0};
    std::vector<int64_t> stride = {2, 2};
};

struct Col2ImV2UtCompileInfo {};

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

gert::TilingContextPara MakeTilingContextPara(Col2ImV2TilingCase& c)
{
    static Col2ImV2UtCompileInfo compileInfo;
    return gert::TilingContextPara(
        "Col2ImV2",
        {
            {MakeStorageShape(c.x), c.xDtype, ge::FORMAT_ND},
            {MakeStorageShape(c.outputSizeShape), c.outputSizeDtype, ge::FORMAT_ND, true, c.outputSize},
            {MakeStorageShape(c.kernelSizeShape), c.kernelSizeDtype, ge::FORMAT_ND, true, c.kernelSize},
        },
        {
            {MakeStorageShape({1, 1, 1, 1}), c.yDtype, ge::FORMAT_ND},
        },
        {
            {"dilation", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(c.dilation)},
            {"padding", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(c.padding)},
            {"stride", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(c.stride)},
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
}

void ExpectTilingAccepted(Col2ImV2TilingCase& c, const std::string& expectTilingData)
{
    auto tilingContextPara = MakeTilingContextPara(c);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, expectTilingData, {16777216});
}

void ExpectTilingRejected(Col2ImV2TilingCase& c, const char* expectErrId, const ExpectErrorArgs& expectArgs,
                          size_t expectErrorCount = 0)
{
    auto tilingContextPara = MakeTilingContextPara(c);
    auto& errorManager = ErrorManager::GetInstance();
    ASSERT_EQ(errorManager.Init(), 0);
    errorManager.GenWorkStreamIdDefault();
    (void)errorManager.GetRawErrorMessages();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    const auto errors = errorManager.GetRawErrorMessages();
    ASSERT_FALSE(errors.empty());
    if (expectErrorCount > 0) {
        EXPECT_EQ(errors.size(), expectErrorCount);
    }
    EXPECT_EQ(errors[0].error_id, expectErrId);
    for (const auto& expectArg : expectArgs) {
        ASSERT_EQ(errors[0].args_map.count(expectArg.first), 1U);
        EXPECT_EQ(errors[0].args_map.at(expectArg.first), expectArg.second);
    }
}

} // namespace

TEST(Col2ImV2TilingValidation, allow_zero_batch_dim)
{
    Col2ImV2TilingCase c;
    c.x = {0, 16, 64};
    ExpectTilingAccepted(c, "0 1 16 16 2 2 1 1 0 0 2 2 8 8 ");
}

TEST(Col2ImV2TilingValidation, allow_multi_core_split_when_total_exceeds_per_core_min)
{
    Col2ImV2TilingCase c;
    c.x = {300, 16, 64};
    ExpectTilingAccepted(c, "307200 64 16 16 2 2 1 1 0 0 2 2 8 8 ");
}

TEST(Col2ImV2TilingValidation, reject_col_hw_exceeds_int64)
{
    Col2ImV2TilingCase c;
    c.x = {1, 1, 1};
    c.outputSize[0] = 1;
    c.outputSize[1] = 1;
    c.kernelSize[0] = 1;
    c.kernelSize[1] = 1;
    c.padding = {2147483646, 2147483646};
    c.stride = {1, 1};
    ExpectTilingRejected(c, "EZ0027",
                         {{"param_names", "output_size, kernel_size, dilation, padding, stride"},
                          {"incorrect_values", "colH=4294967293, colW=4294967293"},
                          {"reason", "ho*wo must be <= INT64_MAX"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, allow_col_hw_equal_int32_max)
{
    Col2ImV2TilingCase c;
    c.x = {1, 1, kInt32Max};
    c.outputSize[0] = 1;
    c.outputSize[1] = 1;
    c.kernelSize[0] = 1;
    c.kernelSize[1] = 1;
    c.padding = {kInt32Max / 2, 0};
    c.stride = {1, 1};
    ExpectTilingAccepted(c, "1 1 1 1 1 1 1 1 1073741823 0 1 1 2147483647 1 ");
}

TEST(Col2ImV2TilingValidation, allow_col_hw_int32_max_plus_one)
{
    Col2ImV2TilingCase c;
    c.x = {1, 1, kInt32Max + 1};
    c.outputSize[0] = 2;
    c.outputSize[1] = 2;
    c.kernelSize[0] = 1;
    c.kernelSize[1] = 1;
    c.padding = {(kInt32Max / 2 + 1 - 2) / 2, 0};
    c.stride = {1, 1};
    ExpectTilingAccepted(c, "4 1 2 2 1 1 1 1 536870911 0 1 1 1073741824 2 ");
}

TEST(Col2ImV2TilingValidation, allow_col_hw_equal_int64_max)
{
    Col2ImV2TilingCase c;
    c.x = {1, 1, kInt64Max};
    c.outputSize[0] = 1;
    c.outputSize[1] = 1;
    c.kernelSize[0] = 1;
    c.kernelSize[1] = 1;
    c.padding = {(3969050863 - 1) / 2, (2323823089 - 1) / 2};
    c.stride = {1, 1};
    ExpectTilingAccepted(c, "1 1 1 1 1 1 1 1 1984525431 1161911544 1 1 3969050863 2323823089 ");
}

TEST(Col2ImV2TilingValidation, reject_col_hw_int64_max_plus_one)
{
    Col2ImV2TilingCase c;
    c.x = {1, 1, 1};
    c.outputSize[0] = 2;
    c.outputSize[1] = 2;
    c.kernelSize[0] = 1;
    c.kernelSize[1] = 1;
    c.padding = {kInt32Max, kInt32Max / 2};
    c.stride = {1, 1};
    ExpectTilingRejected(c, "EZ0027",
                         {{"param_names", "output_size, kernel_size, dilation, padding, stride"},
                          {"incorrect_values", "colH=4294967296, colW=2147483648"},
                          {"reason", "ho*wo must be <= INT64_MAX"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_x_dtype_unsupported)
{
    Col2ImV2TilingCase c;
    c.xDtype = ge::DT_INT32;
    ExpectTilingRejected(
        c, "EZ0019", {{"param_name", "x"}, {"incorrect_dtype", "DT_INT32"}, {"correct_dtype", "FLOAT/FLOAT16"}}, 1U);
}

TEST(Col2ImV2TilingValidation, reject_output_size_value_non_positive)
{
    Col2ImV2TilingCase c;
    c.outputSize[0] = 0;
    ExpectTilingRejected(
        c, "EZ0026",
        {{"param_name", "output_size"}, {"incorrect_value", "(0, 16)"}, {"reason", "elements must be > 0"}}, 1U);
}

TEST(Col2ImV2TilingValidation, reject_kernel_size_value_non_positive)
{
    Col2ImV2TilingCase c;
    c.kernelSize[1] = 0;
    ExpectTilingRejected(
        c, "EZ0026", {{"param_name", "kernel_size"}, {"incorrect_value", "(2, 0)"}, {"reason", "elements must be > 0"}},
        1U);
}

TEST(Col2ImV2TilingValidation, reject_x_dim1_not_divisible_by_kernel_area)
{
    Col2ImV2TilingCase c;
    c.x = {2, 15, 64};
    ExpectTilingRejected(c, "EZ0010",
                         {{"param_names", "x, kernel_size"},
                          {"incorrect_shapes", "x.dim(1)=15, kH*kW=4"},
                          {"reason", "x.dim(1) must be divisible by kH*kW"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_x_rank_not_3d)
{
    Col2ImV2TilingCase c;
    c.x = {2, 16};
    ExpectTilingRejected(c, "EZ0011", {{"param_name", "x"}, {"incorrect_dim", "2D"}, {"correct_dim", "3D"}}, 1U);
}

TEST(Col2ImV2TilingValidation, reject_x_dim1_zero)
{
    Col2ImV2TilingCase c;
    c.x = {2, 0, 64};
    ExpectTilingRejected(c, "EZ0026",
                         {{"param_name", "x"},
                          {"incorrect_value", "dim(1)=0, dim(2)=64"},
                          {"reason", "non-batch dims must be positive"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_x_dim2_zero)
{
    Col2ImV2TilingCase c;
    c.x = {2, 16, 0};
    ExpectTilingRejected(c, "EZ0026",
                         {{"param_name", "x"},
                          {"incorrect_value", "dim(1)=16, dim(2)=0"},
                          {"reason", "non-batch dims must be positive"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_output_size_shape_not_1d2)
{
    Col2ImV2TilingCase c;
    c.outputSizeShape = {2, 1};
    ExpectTilingRejected(
        c, "EZ0014", {{"param_name", "output_size"}, {"incorrect_size", "2D"}, {"correct_size", "1D with 2 elements"}},
        1U);
}

TEST(Col2ImV2TilingValidation, reject_kernel_size_shape_not_1d2)
{
    Col2ImV2TilingCase c;
    c.kernelSizeShape = {3};
    ExpectTilingRejected(
        c, "EZ0014", {{"param_name", "kernel_size"}, {"incorrect_size", "1D"}, {"correct_size", "1D with 2 elements"}},
        1U);
}

TEST(Col2ImV2TilingValidation, reject_output_size_dtype_not_int32)
{
    Col2ImV2TilingCase c;
    c.outputSizeDtype = ge::DT_INT64;
    ExpectTilingRejected(
        c, "EZ0019", {{"param_name", "output_size"}, {"incorrect_dtype", "DT_INT64"}, {"correct_dtype", "INT32"}}, 1U);
}

TEST(Col2ImV2TilingValidation, reject_kernel_size_dtype_not_int32)
{
    Col2ImV2TilingCase c;
    c.kernelSizeDtype = ge::DT_INT64;
    ExpectTilingRejected(
        c, "EZ0019", {{"param_name", "kernel_size"}, {"incorrect_dtype", "DT_INT64"}, {"correct_dtype", "INT32"}}, 1U);
}

TEST(Col2ImV2TilingValidation, reject_y_dtype_mismatch)
{
    Col2ImV2TilingCase c;
    c.yDtype = ge::DT_FLOAT16;
    ExpectTilingRejected(c, "EZ0021",
                         {{"param_names", "x, y"},
                          {"incorrect_dtypes", "DT_FLOAT, DT_FLOAT16"},
                          {"reason", "y.dtype must equal x.dtype"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_dilation_size_not_2)
{
    Col2ImV2TilingCase c;
    c.dilation = {1, 1, 1};
    ExpectTilingRejected(c, "EZ0024",
                         {{"param_name", "dilation"}, {"incorrect_value", "3"}, {"correct_value", "2 elements"}}, 1U);
}

TEST(Col2ImV2TilingValidation, reject_dilation_below_one)
{
    Col2ImV2TilingCase c;
    c.dilation = {0, 1};
    ExpectTilingRejected(
        c, "EZ0026", {{"param_name", "dilation"}, {"incorrect_value", "(0, 1)"}, {"reason", "elements must be >= 1"}},
        1U);
}

TEST(Col2ImV2TilingValidation, reject_padding_negative)
{
    Col2ImV2TilingCase c;
    c.padding = {-1, 0};
    ExpectTilingRejected(
        c, "EZ0026", {{"param_name", "padding"}, {"incorrect_value", "(-1, 0)"}, {"reason", "elements must be >= 0"}},
        1U);
}

TEST(Col2ImV2TilingValidation, reject_stride_below_one)
{
    Col2ImV2TilingCase c;
    c.stride = {2, 0};
    ExpectTilingRejected(c, "EZ0026",
                         {{"param_name", "stride"}, {"incorrect_value", "(2, 0)"}, {"reason", "elements must be >= 1"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_window_larger_than_output)
{
    Col2ImV2TilingCase c;
    c.x = {1, 9, 4};
    c.outputSize[0] = 2;
    c.outputSize[1] = 2;
    c.kernelSize[0] = 3;
    c.kernelSize[1] = 3;
    c.stride = {1, 1};
    ExpectTilingRejected(c, "EZ0010",
                         {{"param_names", "output_size, kernel_size, dilation, padding, stride"},
                          {"incorrect_shapes", "numeratorH=-1, numeratorW=-1"},
                          {"reason", "ho/wo must be >= 1"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_x_dim2_not_equal_col_hw)
{
    Col2ImV2TilingCase c;
    c.x = {2, 16, 12};
    ExpectTilingRejected(
        c, "EZ0010",
        {{"param_names", "x"}, {"incorrect_shapes", "x.dim(2)=12, ho*wo=64"}, {"reason", "x.dim(2) must equal ho*wo"}},
        1U);
}

TEST(Col2ImV2TilingValidation, reject_padding_term_int64_overflow)
{
    Col2ImV2TilingCase c;
    const int64_t paddingH = (kInt64Max - 16) / 2 + 1;
    c.padding = {paddingH, 0};
    ExpectTilingRejected(c, "EZ0027",
                         {{"param_names", "output_size, kernel_size, dilation, padding"},
                          {"incorrect_values", "output_size=(16, 16), kernel_size=(2, 2), dilation=(1, 1), padding=(" +
                                                   std::to_string(paddingH) + ", 0)"},
                          {"reason", "2*padding + output_size and dilation*(kernel_size-1) must be <= INT64_MAX"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_dilation_term_int64_overflow)
{
    Col2ImV2TilingCase c;
    c.x = {1, 9, 4};
    c.kernelSize[0] = 3;
    c.kernelSize[1] = 3;
    const int64_t dilationH = kInt64Max / 2 + 1;
    c.dilation = {dilationH, 1};
    ExpectTilingRejected(c, "EZ0027",
                         {{"param_names", "output_size, kernel_size, dilation, padding"},
                          {"incorrect_values", "output_size=(16, 16), kernel_size=(3, 3), dilation=(" +
                                                   std::to_string(dilationH) + ", 1), padding=(0, 0)"},
                          {"reason", "2*padding + output_size and dilation*(kernel_size-1) must be <= INT64_MAX"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_out_hw_exceeds_int32)
{
    Col2ImV2TilingCase c;
    c.x = {1, 1, 536895241};
    c.outputSize[0] = 46341;
    c.outputSize[1] = 46341;
    c.kernelSize[0] = 1;
    c.kernelSize[1] = 1;
    ExpectTilingRejected(c, "EZ0026",
                         {{"param_name", "output_size, padding"},
                          {"incorrect_value", "outH*outW=2147488281"},
                          {"reason", "outH*outW/outW+padW/outH+padH must be <= INT32_MAX"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_total_length_exceeds_int32)
{
    Col2ImV2TilingCase c;
    c.x = {2097152, 16, 64};
    ExpectTilingRejected(c, "EZ0026",
                         {{"param_name", "x, output_size"},
                          {"incorrect_value", "totalLength exceeds INT32_MAX"},
                          {"reason", "totalLength must be <= INT32_MAX"}},
                         1U);
}

TEST(Col2ImV2TilingValidation, reject_total_length_int64_overflow_batch)
{
    Col2ImV2TilingCase c;
    c.x = {kInt64Max, 1, 4};
    c.outputSize[0] = 2;
    c.outputSize[1] = 2;
    c.kernelSize[0] = 1;
    c.kernelSize[1] = 1;
    c.padding = {0, 0};
    c.stride = {1, 1};
    ExpectTilingRejected(c, "EZ0026",
                         {{"param_name", "x, output_size"},
                          {"incorrect_value", "totalLength exceeds INT32_MAX"},
                          {"reason", "totalLength must be <= INT32_MAX"}},
                         1U);
}
