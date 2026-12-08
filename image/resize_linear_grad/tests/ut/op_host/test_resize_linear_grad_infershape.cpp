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

class ResizeLinearGradInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ResizeLinearGradInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ResizeLinearGradInfershapeTest TearDown" << std::endl; }
};

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_infershape_test_01)
{
    gert::StorageShape inputGradsShape = {{1, 3, 32}, {1, 3, 32}};
    gert::StorageShape inputOriImageShape = {{1, 3, 32}, {1, 3, 32}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 32},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_infershape_test_02_image_dim_failed)
{
    gert::StorageShape inputGradsShape = {{1, 3, 32}, {1, 3, 32}};
    gert::StorageShape inputOriImageShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_infershape_test_03_image_l_dim_zero_failed)
{
    gert::StorageShape inputGradsShape = {{1, 3, 32}, {1, 3, 32}};
    gert::StorageShape inputOriImageShape = {{1, 3, 0}, {1, 3, 0}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}
TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_success)
{
    // input_size为3维（N、C、L）时表示输出shape信息，此时忽略original_image（shape为0的tensor），
    // 使用input_size推导输出shape
    gert::StorageShape inputGradsShape = {{1, 3, 64}, {1, 3, 64}};
    gert::StorageShape inputOriImageShape = {{0}, {0}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, 16})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_default_value_success)
{
    // input_size为默认值{-1}时，从original_image推导输出shape并校验original_image合法性
    gert::StorageShape inputGradsShape = {{1, 3, 64}, {1, 3, 64}};
    gert::StorageShape inputOriImageShape = {{1, 3, 16}, {1, 3, 16}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({-1})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_invalid_size_fallback_success)
{
    // input_size不为3维时表示input_size输入非法，需要使用original_image输入，从original_image推导输出shape
    gert::StorageShape inputGradsShape = {{1, 3, 64}, {1, 3, 64}};
    gert::StorageShape inputOriImageShape = {{1, 3, 16}, {1, 3, 16}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_gt3_fallback_success)
{
    // input_size大于3维时同样表示input_size输入非法，需要使用original_image输入，从original_image推导输出shape
    gert::StorageShape inputGradsShape = {{1, 3, 64}, {1, 3, 64}};
    gert::StorageShape inputOriImageShape = {{1, 3, 16}, {1, 3, 16}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, 16, 2})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_invalid_l_rejected)
{
    // input_size的L维度为0时报错
    gert::StorageShape inputGradsShape = {{1, 3, 64}, {1, 3, 64}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, 0})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_negative_n_rejected)
{
    // input_size的N维度小于0时报错(N需大于等于0)
    gert::StorageShape inputGradsShape = {{1, 3, 64}, {1, 3, 64}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({-1, 3, 16})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_zero_c_rejected)
{
    // input_size的C维度为0时报错(C/L均需大于0)
    gert::StorageShape inputGradsShape = {{1, 3, 64}, {1, 3, 64}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 16})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_negative_l_rejected)
{
    // input_size的L维度小于0时报错(C/L均需大于0)
    gert::StorageShape inputGradsShape = {{1, 3, 64}, {1, 3, 64}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, -1})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeLinearGradInfershapeTest, resize_linear_grad_input_size_zero_n_success)
{
    // input_size的N维度等于0为合法边界(N需大于等于0), 此时输出y的N为0
    gert::StorageShape inputGradsShape = {{0, 3, 64}, {0, 3, 64}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeLinearGrad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scale", Ops::Cv::AnyValue::CreateFrom<float>(0.0f)},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({0, 3, 16})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {0, 3, 16},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
