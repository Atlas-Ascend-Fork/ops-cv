/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_sync_resize_bilinear_v2_grad_infershape.cpp
 * \brief SyncResizeBilinearV2Grad算子infershape的UT
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"

class SyncResizeBilinearV2GradInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SyncResizeBilinearV2GradInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SyncResizeBilinearV2GradInfershape TearDown" << std::endl; }
};

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_1)
{
    // 动态shape：输出跟随original_image（含-1维度）
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{3, -1, -1, 5}, {3, -1, -1, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3, 9, 9, 5}, {3, 9, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 9, 9, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_2)
{
    // 静态shape NCHW
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 10})},
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({4, 5})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_3)
{
    // NC维不一致：应失败
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 4, 4, 5}, {2, 4, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 10})},
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({4, 5})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_4)
{
    // 非法format：应失败
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 10})},
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({4, 5})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2GradInfershape, sync_resize_bilinear_v2_grad_infer_test_5)
{
    // 动态shape混合已知/未知：grads的N为-1（unknown dim）、original_image的N已知时，
    // N/C一致性校验跳过unknown维（容忍-1），推导成功且输出跟随original_image
    gert::InfershapeContextPara infershapeContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{-1, -1, -1, 5}, {-1, -1, -1, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{3, 9, 9, 5}, {3, 9, 9, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({})},
            {"src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)},
            {"align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
            {"half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 9, 9, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SyncResizeBilinearV2GradInfershape, rejects_mixed_input_ranks)
{
    gert::InfershapeContextPara context("SyncResizeBilinearV2Grad",
                                        {
                                            {{{2, 3, 8}, {2, 3, 8}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                        },
                                        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradInfershape, registered_graph_dtype_follows_original_image)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl("SyncResizeBilinearV2Grad");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_shape, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("SyncResizeBilinearV2Grad").OpName("SyncResizeBilinearV2Grad").IONum(2, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    builder.InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    builder.OutputTensorDesc(0, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}
