/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "base/err_msg.h"
#include <cstring>
#include "base/registry/op_impl_space_registry_v2.h"

class ResizeNearestNeighborV2GradInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ResizeNearestNeighborV2GradInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ResizeNearestNeighborV2GradInfershapeTest TearDown" << std::endl; }
};

TEST_F(ResizeNearestNeighborV2GradInfershapeTest, resize_nearest_neighbor_v2_grad_infershape_test_01)
{
    gert::StorageShape inputXShape = {{1, 2, 3, 32}, {1, 2, 3, 32}};
    gert::StorageShape inputSizeShape = {{
                                             2,
                                         },
                                         {
                                             2,
                                         }};
    gert::StorageShape outputShape = {{1, 2, 6, 64}, {1, 2, 6, 64}};
    int size_value[2] = {6, 64};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeNearestNeighborV2Grad",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 2, 6, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeNearestNeighborV2GradInfershapeTest, resize_nearest_neighbor_v2_grad_infershape_test_02)
{
    gert::StorageShape inputXShape = {{1, 8, 10, 16}, {1, 8, 10, 16}};
    gert::StorageShape inputSizeShape = {{
                                             2,
                                         },
                                         {
                                             2,
                                         }};
    gert::StorageShape outputShape = {{1, 8, 5, 8}, {1, 8, 5, 8}};
    int size_value[2] = {5, 8};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeNearestNeighborV2Grad",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 8, 5, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeNearestNeighborV2GradInfershapeTest, resize_nearest_neighbor_v2_grad_infershape_test_03_nhwc)
{
    gert::StorageShape inputXShape = {{1, 10, 16, 8}, {1, 10, 16, 8}};
    gert::StorageShape inputSizeShape = {{
                                             2,
                                         },
                                         {
                                             2,
                                         }};
    gert::StorageShape outputShape = {{1, 5, 8, 8}, {1, 5, 8, 8}};
    int size_value[2] = {5, 8};

    gert::InfershapeContextPara infershapeContextPara("ResizeNearestNeighborV2Grad",
                                                      {{inputXShape, ge::DT_FLOAT16, ge::FORMAT_NHWC},
                                                       {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
                                                      {{outputShape, ge::DT_FLOAT16, ge::FORMAT_NHWC}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 5, 8, 8},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeNearestNeighborV2GradInfershapeTest, resize_nearest_neighbor_v2_grad_infershape_test_04_same_size)
{
    gert::StorageShape inputXShape = {{2, 3, 4, 4}, {2, 3, 4, 4}};
    gert::StorageShape inputSizeShape = {{
                                             2,
                                         },
                                         {
                                             2,
                                         }};
    gert::StorageShape outputShape = {{2, 3, 4, 4}, {2, 3, 4, 4}};
    int size_value[2] = {4, 4};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeNearestNeighborV2Grad",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ResizeNearestNeighborV2GradInfershapeTest, resize_nearest_neighbor_v2_grad_infershape_test_05_bf16)
{
    gert::StorageShape inputXShape = {{1, 4, 64, 64}, {1, 4, 64, 64}};
    gert::StorageShape inputSizeShape = {{
                                             2,
                                         },
                                         {
                                             2,
                                         }};
    gert::StorageShape outputShape = {{1, 4, 32, 32}, {1, 4, 32, 32}};
    int size_value[2] = {32, 32};

    gert::InfershapeContextPara infershapeContextPara(
        "ResizeNearestNeighborV2Grad",
        {{inputXShape, ge::DT_BF16, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_BF16, ge::FORMAT_NCHW}});

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 4, 32, 32},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

namespace {
// EZ1014 的预定义码注册表位于目标版本 libnnopbase（库内嵌 json，Arglist: opName, reason）。
// UT 进程不执行 nnopbase 的注册初始化，这里按目标版本原文注入同一注册项。
static const char* kEz1014Registry = R"({"error_info_list":[{
  "errClass": "Nnopbase Errors",
  "errTitle": "Execution_Error",
  "ErrCode": "EZ1014",
  "ErrMessage": "Failed to execute operator %s. Reason: %s.",
  "Arglist": "opName, reason",
  "suggestion": {"Possible Cause": "N/A", "Solution": "1.If the inferShape function does not exist, check whether the inferShape function is registered successfully. 2.If the inferShape function fails to be executed, check the implementation logic of the inferShape function."}
}]})";
REG_FORMAT_ERROR_MSG(kEz1014Registry, strlen(kEz1014Registry));
} // namespace

// ---- 错误码负向用例：首错必须由根因层以正式码上报，且一次故障只产生一个 ErrorManager 首错 ----
static void PrepareErrorManager()
{
    auto& errorManager = ErrorManager::GetInstance();
    ASSERT_EQ(errorManager.Init(), 0);
    errorManager.GenWorkStreamIdDefault();
    (void)errorManager.GetRawErrorMessages();
}

// size 元素数 != 2：EZ0025（OP_LOGE_FOR_INVALID_LISTSIZE），首报位于 GetSizeValueFor2D
TEST_F(ResizeNearestNeighborV2GradInfershapeTest, infershape_error_size_num_not_two_reports_ez0025_once)
{
    gert::StorageShape inputXShape = {{1, 2, 3, 32}, {1, 2, 3, 32}};
    gert::StorageShape inputSizeShape = {{3}, {3}};
    gert::StorageShape outputShape = {{1, 2, 6, 64}, {1, 2, 6, 64}};
    int size_value[3] = {6, 64, 1};
    gert::InfershapeContextPara para(
        "ResizeNearestNeighborV2Grad",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}});
    PrepareErrorManager();
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0025");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "size");
    EXPECT_EQ(errors[0].args_map.at("incorrect_size"), "3");
    EXPECT_EQ(errors[0].args_map.at("correct_size"), "2");
}

// size 秩 != 1（元素数仍为 2）：EZ0012（OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON），首报位于 GetSizeValueFor2D
TEST_F(ResizeNearestNeighborV2GradInfershapeTest, infershape_error_size_rank_not_one_reports_ez0012_once)
{
    gert::StorageShape inputXShape = {{1, 2, 3, 32}, {1, 2, 3, 32}};
    gert::StorageShape inputSizeShape = {{1, 2}, {1, 2}};
    gert::StorageShape outputShape = {{1, 2, 6, 64}, {1, 2, 6, 64}};
    int size_value[2] = {6, 64};
    gert::InfershapeContextPara para(
        "ResizeNearestNeighborV2Grad",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}});
    PrepareErrorManager();
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0012");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "size");
    EXPECT_EQ(errors[0].args_map.at("incorrect_dim"), "2");
    EXPECT_NE(errors[0].args_map.at("reason").find("rank must be 1"), std::string::npos);
}

// grads format 不支持（ND）：EZ0035（OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON）
TEST_F(ResizeNearestNeighborV2GradInfershapeTest, infershape_error_unsupported_format_reports_ez0035_once)
{
    gert::StorageShape inputXShape = {{1, 2, 3, 32}, {1, 2, 3, 32}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 2, 6, 64}, {1, 2, 6, 64}};
    int size_value[2] = {6, 64};
    gert::InfershapeContextPara para(
        "ResizeNearestNeighborV2Grad",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_ND}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_ND}});
    PrepareErrorManager();
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0035");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "grads");
    EXPECT_EQ(errors[0].args_map.at("incorrect_format"), "ND");
    EXPECT_NE(errors[0].args_map.at("reason").find("NHWC"), std::string::npos);
}

// grads rank != 4：EZ0012（OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON，目标版本 log.h 中该宏对应 EZ0012）
TEST_F(ResizeNearestNeighborV2GradInfershapeTest, infershape_error_rank_not_four_reports_ez0012_once)
{
    gert::StorageShape inputXShape = {{1, 2, 3}, {1, 2, 3}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 2, 6}, {1, 2, 6}};
    int size_value[2] = {6, 64};
    gert::InfershapeContextPara para(
        "ResizeNearestNeighborV2Grad",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}});
    PrepareErrorManager();
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0012");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "grads");
    EXPECT_EQ(errors[0].args_map.at("incorrect_dim"), "3");
    EXPECT_NE(errors[0].args_map.at("reason").find("rank must be 4"), std::string::npos);
}

// InferShapeContext 缺少 size 输入：框架契约失败，应上报 EZ1014 且仅一次
TEST_F(ResizeNearestNeighborV2GradInfershapeTest, infershape_error_missing_size_input_reports_ez1014_once)
{
    gert::StorageShape inputXShape = {{1, 2, 3, 32}, {1, 2, 3, 32}};
    gert::StorageShape outputShape = {{1, 2, 6, 64}, {1, 2, 6, 64}};
    gert::InfershapeContextPara para("ResizeNearestNeighborV2Grad", {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
                                     {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}});
    PrepareErrorManager();
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
    EXPECT_NE(errors[0].args_map.at("reason").find("the size input tensor is missing"), std::string::npos);
}

// ---- InferShapeContext 输入/输出槽位缺失：输入槽位置空按必选输入为空上报 EZ0004，输出槽位置空属于框架契约失败上报
// EZ1014，且均仅一次 ----

// 构造合法的 2 输入 1 输出 InferShapeContext；grads/size 需在 context 使用期间存活
static gert::ContextHolder<gert::InferShapeContext> BuildInfershapeContext(gert::Tensor* grads, gert::Tensor* size)
{
    gert::OpInferShapeContextBuilder builder;
    builder.OpType("ResizeNearestNeighborV2Grad").OpName("ResizeNearestNeighborV2Grad").IONum(2, 1);
    builder.InputTensors({grads, size}).OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    return builder.Build();
}

static ge::graphStatus RunInfershape(gert::InferShapeContext* context)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    return spaceRegistry->GetOpImpl("ResizeNearestNeighborV2Grad")->infer_shape(context);
}

// grads 输入槽位置空（shape 为空）：必选输入为空，应上报 EZ0004（OP_LOGE_WITH_INVALID_INPUT）
TEST_F(ResizeNearestNeighborV2GradInfershapeTest, infershape_error_missing_grads_input_reports_ez0004_once)
{
    gert::StorageShape gradsShape = {{1, 2, 3, 32}, {1, 2, 3, 32}};
    gert::StorageShape sizeShape = {{2}, {2}};
    int size_value[2] = {6, 64};
    gert::Tensor grads(gradsShape, gert::StorageFormat(ge::FORMAT_NCHW, ge::FORMAT_NCHW, gert::ExpandDimsType()),
                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    gert::Tensor size(sizeShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                      gert::TensorPlacement::kOnHost, ge::DT_INT32, size_value);
    auto contextHolder = BuildInfershapeContext(&grads, &size);
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    const_cast<gert::Chain*>(reinterpret_cast<gert::KernelContext*>(context)->GetInput(0))->Set(nullptr, nullptr);
    PrepareErrorManager();
    EXPECT_EQ(RunInfershape(context), ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0004");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "grads");
    EXPECT_NE(errors[0].args_map.at("op_name").find("ResizeNearestNeighborV2Grad"), std::string::npos);
}

// 输出 y 槽位置空（shape 为空）：首报位于 InferShape4Resize2DWithConstSize 的 y_shape 判空
TEST_F(ResizeNearestNeighborV2GradInfershapeTest, infershape_error_missing_output_y_reports_ez1014_once)
{
    gert::StorageShape gradsShape = {{1, 2, 3, 32}, {1, 2, 3, 32}};
    gert::StorageShape sizeShape = {{2}, {2}};
    int size_value[2] = {6, 64};
    gert::Tensor grads(gradsShape, gert::StorageFormat(ge::FORMAT_NCHW, ge::FORMAT_NCHW, gert::ExpandDimsType()),
                       gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
    gert::Tensor size(sizeShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                      gert::TensorPlacement::kOnHost, ge::DT_INT32, size_value);
    auto contextHolder = BuildInfershapeContext(&grads, &size);
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);
    reinterpret_cast<gert::KernelContext*>(context)->GetOutput(0)->Set(nullptr, nullptr);
    PrepareErrorManager();
    EXPECT_EQ(RunInfershape(context), ge::GRAPH_FAILED);
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1014");
    EXPECT_NE(errors[0].args_map.at("reason").find("the shape of output y is missing"), std::string::npos);
}

// 注：grads 输入 desc 缺失（shape 存在而 desc 为空）场景 UT faker 无法构造：
//     经 InputTensors 构造的输入 shape 与 desc 同时存在，置空输入槽位则 shape 先为空、命中上面的首报；
//     NodeIoNum(0, n) 时 Build() 失败（GetContext() 为空）。
