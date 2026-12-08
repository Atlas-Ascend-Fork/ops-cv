/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_resize_bilinear_v2_grad_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class ResizeBilinearV2GradInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ResizeBilinearV2GradInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ResizeBilinearV2GradInfershape TearDown" << std::endl; }
};

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_infer_test_1)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, -1, -1, 5}, {3, -1, -1, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3, 9, 9, 5}, {3, 9, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 9, 9, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_infer_test_2)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, -1, -1, 5}, {3, -1, -1, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3, -1, -1, 5}, {3, -1, -1, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, -1, -1, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_infer_test_3)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{3, 5, 16, 12}, {3, 5, 16, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 16, 12},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_rank_three_rejected)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 9, 5}, {3, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3, 9, 5}, {3, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_rank_three_grad_with_unknown_rank_image_rejected)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 9, 5}, {3, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_unknown_rank_grad_with_rank_three_image_rejected)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3, 9, 5}, {3, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_unknown_rank_success)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-2},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_success)
{
    // input_size为4维时表示输出shape信息，此时忽略original_image（shape为0的tensor），使用input_size推导输出shape
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({3, 5, 16, 12})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 16, 12},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_default_value_success)
{
    // input_size为默认值{-1}时，从original_image推导输出shape并校验original_image合法性
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{3, 5, 16, 12}, {3, 5, 16, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({-1})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 16, 12},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_invalid_size_fallback_success)
{
    // input_size不为4维时表示input_size输入非法，需要使用original_image输入，从original_image推导输出shape
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{3, 5, 16, 12}, {3, 5, 16, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({3, 5})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 16, 12},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_gt4_fallback_success)
{
    // input_size大于4维时同样表示input_size输入非法，需要使用original_image输入，从original_image推导输出shape
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{3, 5, 16, 12}, {3, 5, 16, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({3, 5, 16, 12, 1})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 5, 16, 12},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_invalid_image_rejected)
{
    // input_size不为4维时表示input_size输入非法，需要使用original_image输入，此时original_image必须为合法的4维输入
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{3, 9, 5}, {3, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({3, 5})},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_negative_n_rejected)
{
    // input_size的N维度小于0时报错(N需大于等于0)
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({-1, 3, 8, 6})},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_zero_c_rejected)
{
    // input_size的C维度为0时报错(C/H/W均需大于0)
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({3, 0, 8, 6})},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_zero_h_rejected)
{
    // input_size的H维度为0时报错(C/H/W均需大于0)
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({3, 5, 0, 6})},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_negative_w_rejected)
{
    // input_size的W维度小于0时报错(C/H/W均需大于0)
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{3, 5, 8, 6}, {3, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({3, 5, 8, -1})},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ResizeBilinearV2GradInfershape, resize_bilinear_v2_grad_input_size_zero_n_success)
{
    // input_size的N维度等于0为合法边界(N需大于等于0), 此时输出y的N为0
    gert::InfershapeContextPara infershapeContextPara(
        "ResizeBilinearV2Grad",
        {
            {{{0, 5, 8, 6}, {0, 5, 8, 6}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0f, 0.0f})},
            {"input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({0, 5, 16, 12})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {0, 5, 16, 12},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
