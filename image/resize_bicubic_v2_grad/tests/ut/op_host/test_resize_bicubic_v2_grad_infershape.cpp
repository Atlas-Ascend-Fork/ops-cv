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

class ResizeBicubicV2GradInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ResizeBicubicV2GradInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ResizeBicubicV2GradInfershapeTest TearDown" << std::endl; }
};

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_infershape_test_01)
{
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 32, 32},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_success)
{
    // input_size为4维时表示输出shape信息，此时忽略original_image（shape为0的tensor），使用input_size推导输出shape
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{0}, {0}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, 113, 64})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 113, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_default_value_success)
{
    // input_size为默认值{-1}时，从original_image推导输出shape并校验original_image合法性
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{1, 3, 113, 64}, {1, 3, 113, 64}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({-1})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 113, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_invalid_size_fallback_success)
{
    // input_size不为4维时表示input_size输入非法，需要使用original_image输入，从original_image推导输出shape
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{1, 3, 113, 64}, {1, 3, 113, 64}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, 113})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 113, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_gt4_fallback_success)
{
    // input_size大于4维时同样表示input_size输入非法，需要使用original_image输入，从original_image推导输出shape
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{1, 3, 113, 64}, {1, 3, 113, 64}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, 113, 64, 2})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3, 113, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_invalid_hw_rejected)
{
    // input_size的H/W维度为0时报错
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, 0, 64})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_negative_n_rejected)
{
    // input_size的N维度小于0时报错(N需大于等于0)
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({-1, 3, 113, 64})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_zero_c_rejected)
{
    // input_size的C维度为0时报错(C/H/W均需大于0)
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0, 113, 64})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_negative_h_rejected)
{
    // input_size的H维度小于0时报错(C/H/W均需大于0)
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, -2, 64})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_negative_w_rejected)
{
    // input_size的W维度小于0时报错(C/H/W均需大于0)
    gert::StorageShape inputGradsShape = {{1, 3, 32, 32}, {1, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 3, 113, -1})}});

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBicubicV2GradInfershapeTest, resize_bicubic_v2_grad_input_size_zero_n_success)
{
    // input_size的N维度等于0为合法边界(N需大于等于0), 此时输出y的N为0
    gert::StorageShape inputGradsShape = {{0, 3, 32, 32}, {0, 3, 32, 32}};
    gert::StorageShape inputOriImageShape = {{}, {}};
    gert::StorageShape outputShape = {{
                                          -2,
                                      },
                                      {
                                          -2,
                                      }};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBicubicV2Grad",
        {{inputGradsShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputOriImageShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
         {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
         {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({0, 3, 113, 64})}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {0, 3, 113, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
