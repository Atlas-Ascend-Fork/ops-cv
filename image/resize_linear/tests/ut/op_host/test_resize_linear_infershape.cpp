/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <numeric>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"

class ResizeLinearInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ResizeLinearInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ResizeLinearInfershapeTest TearDown" << std::endl; }
};

TEST_F(ResizeLinearInfershapeTest, resize_linear_infershape_test_01)
{
    gert::StorageShape inputXShape = {{1, 3, 32}, {1, 3, 32}};
    gert::StorageShape inputSizeShape = {{
                                             1,
                                         },
                                         {
                                             1,
                                         }};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {-2}};
    int size_value[1] = {32};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinear",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 32},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeLinearInfershapeTest, resize_linear_infershape_test_02_size_dtype_failed)
{
    gert::StorageShape inputXShape = {{1, 3, 32}, {1, 3, 32}};
    gert::StorageShape inputSizeShape = {{
                                             1,
                                         },
                                         {
                                             1,
                                         }};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {-2}};
    int size_value[1] = {32};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinear",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputSizeShape, ge::DT_INT64, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(ResizeLinearInfershapeTest, resize_linear_infershape_test_03_x_dim_failed)
{
    gert::StorageShape inputXShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputSizeShape = {{
                                             1,
                                         },
                                         {
                                             1,
                                         }};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {-2}};
    int size_value[1] = {32};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinear",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(ResizeLinearInfershapeTest, resize_linear_infershape_test_04_size_num_failed)
{
    gert::StorageShape inputXShape = {{1, 3, 32}, {1, 3, 32}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {-2}};
    int size_value[2] = {32, 32};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinear",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(ResizeLinearInfershapeTest, resize_linear_infershape_test_05_size_value_failed)
{
    gert::StorageShape inputXShape = {{1, 3, 32}, {1, 3, 32}};
    gert::StorageShape inputSizeShape = {{
                                             1,
                                         },
                                         {
                                             1,
                                         }};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {-2}};
    int size_value[1] = {0};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinear",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(ResizeLinearInfershapeTest, resize_linear_infershape_test_06_x_l_dim_zero_failed)
{
    gert::StorageShape inputXShape = {{1, 3, 0}, {1, 3, 0}};
    gert::StorageShape inputSizeShape = {{
                                             1,
                                         },
                                         {
                                             1,
                                         }};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {-2}};
    int size_value[1] = {32};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinear",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}
