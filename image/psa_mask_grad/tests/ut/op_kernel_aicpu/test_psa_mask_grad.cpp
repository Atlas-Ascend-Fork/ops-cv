/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Core"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace aicpu;

namespace {
constexpr int64_t kBatchNum = 1;
constexpr int64_t kFeatureH = 2;
constexpr int64_t kFeatureW = 2;
constexpr int64_t kMaskH = 4;
constexpr int64_t kMaskW = 4;
constexpr int64_t kHalfMask = 2;
constexpr int64_t kInputSize = kFeatureH * kFeatureW * kFeatureH * kFeatureW;
constexpr int64_t kOutputSize = kMaskH * kMaskW * kFeatureH * kFeatureW;
constexpr int64_t kCollectMode = 0;
constexpr int64_t kDistributeMode = 1;

// y_grad 按 1..16 顺序填充，期望值由 canndev 侧反传公式计算得到（未覆盖的 mask 位置保持 0）
const float kExpectCollect[kOutputSize] = {0, 0, 0,  0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0,  0,  0, 0, 0,  0,
                                           0, 4, 0,  0, 3, 8, 0, 0, 7, 0,  0, 0, 0, 0,  0, 2, 0,  12, 1, 6, 11, 16,
                                           5, 0, 15, 0, 0, 0, 0, 0, 0, 10, 0, 0, 9, 14, 0, 0, 13, 0,  0, 0};
const float kExpectDistribute[kOutputSize] = {0, 0,  0,  0, 0, 0,  0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0,  0,
                                              0, 13, 0,  0, 9, 14, 0, 0, 10, 0, 0, 0, 0, 0, 0, 5, 0, 15, 1, 6, 11, 16,
                                              2, 0,  12, 0, 0, 0,  0, 0, 0,  7, 0, 0, 3, 8, 0, 0, 4, 0,  0, 0};

void FillInput(float* yGrad)
{
    for (int64_t i = 0; i < kInputSize; ++i) {
        yGrad[i] = static_cast<float>(i + 1);
    }
}
} // namespace

class TEST_PSA_MASK_GRAD_UT : public testing::Test {};

TEST_F(TEST_PSA_MASK_GRAD_UT, collect_float_success)
{
    float yGrad[kInputSize];
    FillInput(yGrad);
    float xGrad[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    EXPECT_TRUE(CompareResult(xGrad, const_cast<float*>(kExpectCollect), kOutputSize));
}

TEST_F(TEST_PSA_MASK_GRAD_UT, distribute_int32_success)
{
    int32_t yGrad[kInputSize];
    for (int64_t i = 0; i < kInputSize; ++i) {
        yGrad[i] = static_cast<int32_t>(i + 1);
    }
    int32_t xGrad[kOutputSize] = {0};
    int32_t expect[kOutputSize];
    for (int64_t i = 0; i < kOutputSize; ++i) {
        expect[i] = static_cast<int32_t>(kExpectDistribute[i]);
    }

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_INT32, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_INT32, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kDistributeMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    EXPECT_TRUE(CompareResult(xGrad, expect, kOutputSize));
}

TEST_F(TEST_PSA_MASK_GRAD_UT, collect_float16_success)
{
    Eigen::half yGrad[kInputSize];
    Eigen::half xGrad[kOutputSize];
    Eigen::half expect[kOutputSize];
    for (int64_t i = 0; i < kInputSize; ++i) {
        yGrad[i] = static_cast<Eigen::half>(static_cast<float>(i + 1));
    }
    for (int64_t i = 0; i < kOutputSize; ++i) {
        xGrad[i] = static_cast<Eigen::half>(0.0F);
        expect[i] = static_cast<Eigen::half>(kExpectCollect[i]);
    }

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_FLOAT16, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_FLOAT16, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    EXPECT_TRUE(CompareResult(xGrad, expect, kOutputSize));
}

TEST_F(TEST_PSA_MASK_GRAD_UT, input_dtype_mismatch_failed)
{
    float yGrad[kInputSize];
    FillInput(yGrad);
    double xGrad[kOutputSize] = {0.0};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_DOUBLE, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_PSA_MASK_GRAD_UT, unsupported_dtype_failed)
{
    float yGrad[kInputSize];
    FillInput(yGrad);
    float xGrad[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_STRING, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_STRING, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_PSA_MASK_GRAD_UT, invalid_feature_attr_failed)
{
    float yGrad[kInputSize];
    FillInput(yGrad);
    float xGrad[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", 0)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_PSA_MASK_GRAD_UT, input_num_mismatch_failed)
{
    // 缺少必选输入 y_grad，NormalCheck 应返回参数非法
    float xGrad[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Output({"x_grad", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

namespace {
// 对指定数据类型分别执行 collect 与 distribute，并校验结果
template <typename T>
void RunBothModes(DataType dtype, const char* typeName)
{
    SCOPED_TRACE(typeName);
    T yGrad[kInputSize];
    T xGrad[kOutputSize];
    T expectCollect[kOutputSize];
    T expectDistribute[kOutputSize];
    for (int64_t i = 0; i < kInputSize; ++i) {
        yGrad[i] = static_cast<T>(i + 1);
    }
    for (int64_t i = 0; i < kOutputSize; ++i) {
        expectCollect[i] = static_cast<T>(kExpectCollect[i]);
        expectDistribute[i] = static_cast<T>(kExpectDistribute[i]);
    }

    for (int64_t psaType : {kCollectMode, kDistributeMode}) {
        std::memset(static_cast<void*>(xGrad), 0, sizeof(xGrad));
        auto nodeDef = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
            .Input({"y_grad", dtype, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
            .Output({"x_grad", dtype, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
            .Attr("psa_type", psaType)
            .Attr("num", kBatchNum)
            .Attr("h_feature", kFeatureH)
            .Attr("w_feature", kFeatureW)
            .Attr("h_mask", kMaskH)
            .Attr("w_mask", kMaskW)
            .Attr("half_h_mask", kHalfMask)
            .Attr("half_w_mask", kHalfMask);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        EXPECT_TRUE(CompareResult(xGrad, psaType == kCollectMode ? expectCollect : expectDistribute, kOutputSize));
    }
}

// 缺少指定属性时应返回参数非法
void RunWithMissingAttr(const std::string& missing)
{
    SCOPED_TRACE("missing attr: " + missing);
    float yGrad[kInputSize];
    FillInput(yGrad);
    float xGrad[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad");
    builder.Input({"y_grad", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad});
    if (missing != "psa_type") {
        builder.Attr("psa_type", kCollectMode);
    }
    if (missing != "num") {
        builder.Attr("num", kBatchNum);
    }
    if (missing != "h_feature") {
        builder.Attr("h_feature", kFeatureH);
    }
    if (missing != "w_feature") {
        builder.Attr("w_feature", kFeatureW);
    }
    if (missing != "h_mask") {
        builder.Attr("h_mask", kMaskH);
    }
    if (missing != "w_mask") {
        builder.Attr("w_mask", kMaskW);
    }
    if (missing != "half_h_mask") {
        builder.Attr("half_h_mask", kHalfMask);
    }
    if (missing != "half_w_mask") {
        builder.Attr("half_w_mask", kHalfMask);
    }
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace

TEST_F(TEST_PSA_MASK_GRAD_UT, all_supported_dtypes_success)
{
    RunBothModes<Eigen::half>(DT_FLOAT16, "DT_FLOAT16");
    RunBothModes<float>(DT_FLOAT, "DT_FLOAT");
    RunBothModes<double>(DT_DOUBLE, "DT_DOUBLE");
    RunBothModes<int8_t>(DT_INT8, "DT_INT8");
    RunBothModes<int16_t>(DT_INT16, "DT_INT16");
    RunBothModes<int32_t>(DT_INT32, "DT_INT32");
    RunBothModes<int64_t>(DT_INT64, "DT_INT64");
    RunBothModes<uint8_t>(DT_UINT8, "DT_UINT8");
    RunBothModes<uint16_t>(DT_UINT16, "DT_UINT16");
    RunBothModes<uint32_t>(DT_UINT32, "DT_UINT32");
    RunBothModes<uint64_t>(DT_UINT64, "DT_UINT64");
}

TEST_F(TEST_PSA_MASK_GRAD_UT, missing_attr_failed)
{
    for (const char* name :
         {"psa_type", "num", "h_feature", "w_feature", "h_mask", "w_mask", "half_h_mask", "half_w_mask"}) {
        RunWithMissingAttr(name);
    }
}

TEST_F(TEST_PSA_MASK_GRAD_UT, zero_num_attr_failed)
{
    float yGrad[kInputSize];
    FillInput(yGrad);
    float xGrad[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", 0)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_PSA_MASK_GRAD_UT, input_elements_too_small_failed)
{
    float yGrad[kInputSize];
    FillInput(yGrad);
    float xGrad[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_FLOAT, {kBatchNum, kFeatureH, kFeatureW / 2, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_PSA_MASK_GRAD_UT, output_elements_too_small_failed)
{
    float yGrad[kInputSize];
    FillInput(yGrad);
    float xGrad[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
        .Input({"y_grad", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)yGrad})
        .Output({"x_grad", DT_FLOAT, {kBatchNum, kMaskH * kMaskW / 2, kFeatureH, kFeatureW}, (void*)xGrad})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_PSA_MASK_GRAD_UT, large_shape_parallel_success)
{
    // totalNum 超过并行阈值，覆盖 ParallelFor 分支
    constexpr int64_t kNum = 40;
    constexpr int64_t kFeat = 8;
    constexpr int64_t kMask = 16;
    constexpr int64_t kHalf = 8;
    constexpr int64_t inputSize = kNum * kFeat * kFeat * kFeat * kFeat;
    constexpr int64_t outputSize = kNum * kMask * kMask * kFeat * kFeat;
    std::vector<float> yGrad(inputSize);
    std::vector<float> xGrad(outputSize);
    for (int64_t i = 0; i < inputSize; ++i) {
        yGrad[i] = static_cast<float>(i + 1);
    }

    for (int64_t psaType : {kCollectMode, kDistributeMode}) {
        for (int64_t i = 0; i < outputSize; ++i) {
            xGrad[i] = 0.0F;
        }
        auto nodeDef = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(nodeDef.get(), "PSAMaskGrad", "PSAMaskGrad")
            .Input({"y_grad", DT_FLOAT, {kNum, kFeat * kFeat, kFeat, kFeat}, (void*)yGrad.data()})
            .Output({"x_grad", DT_FLOAT, {kNum, kMask * kMask, kFeat, kFeat}, (void*)xGrad.data()})
            .Attr("psa_type", psaType)
            .Attr("num", kNum)
            .Attr("h_feature", kFeat)
            .Attr("w_feature", kFeat)
            .Attr("h_mask", kMask)
            .Attr("w_mask", kMask)
            .Attr("half_h_mask", kHalf)
            .Attr("half_w_mask", kHalf);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

        float sum = 0.0F;
        for (int64_t i = 0; i < outputSize; ++i) {
            sum += xGrad[i];
        }
        EXPECT_GT(sum, 0.0F);
    }
}
