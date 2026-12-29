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
constexpr int64_t kInputSize = kMaskH * kMaskW * kFeatureH * kFeatureW;
constexpr int64_t kOutputSize = kFeatureH * kFeatureW * kFeatureH * kFeatureW;
constexpr int64_t kCollectMode = 0;
constexpr int64_t kDistributeMode = 1;

// 输入按 1..64 顺序填充，期望值由 canndev 侧 golden 公式计算得到
const float kExpectCollect[kOutputSize] = {41, 38, 27, 24, 45, 42, 31, 28, 57, 54, 43, 40, 61, 58, 47, 44};
const float kExpectDistribute[kOutputSize] = {41, 45, 57, 61, 38, 42, 54, 58, 27, 31, 43, 47, 24, 28, 40, 44};

void FillInput(float* x)
{
    for (int64_t i = 0; i < kInputSize; ++i) {
        x[i] = static_cast<float>(i + 1);
    }
}
} // namespace

class TEST_PSA_MASK_UT : public testing::Test {};

TEST_F(TEST_PSA_MASK_UT, collect_float_success)
{
    float x[kInputSize];
    FillInput(x);
    float y[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    EXPECT_TRUE(CompareResult(y, const_cast<float*>(kExpectCollect), kOutputSize));
}

TEST_F(TEST_PSA_MASK_UT, distribute_int32_success)
{
    int32_t x[kInputSize];
    for (int64_t i = 0; i < kInputSize; ++i) {
        x[i] = static_cast<int32_t>(i + 1);
    }
    int32_t y[kOutputSize] = {0};
    int32_t expect[kOutputSize];
    for (int64_t i = 0; i < kOutputSize; ++i) {
        expect[i] = static_cast<int32_t>(kExpectDistribute[i]);
    }

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_INT32, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_INT32, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
        .Attr("psa_type", kDistributeMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    EXPECT_TRUE(CompareResult(y, expect, kOutputSize));
}

TEST_F(TEST_PSA_MASK_UT, collect_float16_success)
{
    Eigen::half x[kInputSize];
    Eigen::half y[kOutputSize];
    Eigen::half expect[kOutputSize];
    for (int64_t i = 0; i < kInputSize; ++i) {
        x[i] = static_cast<Eigen::half>(static_cast<float>(i + 1));
    }
    for (int64_t i = 0; i < kOutputSize; ++i) {
        y[i] = static_cast<Eigen::half>(0.0F);
        expect[i] = static_cast<Eigen::half>(kExpectCollect[i]);
    }

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_FLOAT16, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_FLOAT16, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
        .Attr("psa_type", kCollectMode)
        .Attr("num", kBatchNum)
        .Attr("h_feature", kFeatureH)
        .Attr("w_feature", kFeatureW)
        .Attr("h_mask", kMaskH)
        .Attr("w_mask", kMaskW)
        .Attr("half_h_mask", kHalfMask)
        .Attr("half_w_mask", kHalfMask);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    EXPECT_TRUE(CompareResult(y, expect, kOutputSize));
}

TEST_F(TEST_PSA_MASK_UT, input_dtype_mismatch_failed)
{
    float x[kInputSize];
    FillInput(x);
    double y[kOutputSize] = {0.0};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_DOUBLE, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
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

TEST_F(TEST_PSA_MASK_UT, unsupported_dtype_failed)
{
    float x[kInputSize];
    FillInput(x);
    float y[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_STRING, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_STRING, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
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

TEST_F(TEST_PSA_MASK_UT, invalid_feature_attr_failed)
{
    float x[kInputSize];
    FillInput(x);
    float y[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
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

namespace {
// 对指定数据类型分别执行 collect 与 distribute，并校验结果
template <typename T>
void RunBothModes(DataType dtype, const char* typeName)
{
    SCOPED_TRACE(typeName);
    T x[kInputSize];
    T y[kOutputSize];
    T expectCollect[kOutputSize];
    T expectDistribute[kOutputSize];
    for (int64_t i = 0; i < kInputSize; ++i) {
        x[i] = static_cast<T>(i + 1);
    }
    for (int64_t i = 0; i < kOutputSize; ++i) {
        expectCollect[i] = static_cast<T>(kExpectCollect[i]);
        expectDistribute[i] = static_cast<T>(kExpectDistribute[i]);
    }

    for (int64_t psaType : {kCollectMode, kDistributeMode}) {
        std::memset(static_cast<void*>(y), 0, sizeof(y));
        auto nodeDef = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
            .Input({"x", dtype, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
            .Output({"y", dtype, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
            .Attr("psa_type", psaType)
            .Attr("num", kBatchNum)
            .Attr("h_feature", kFeatureH)
            .Attr("w_feature", kFeatureW)
            .Attr("h_mask", kMaskH)
            .Attr("w_mask", kMaskW)
            .Attr("half_h_mask", kHalfMask)
            .Attr("half_w_mask", kHalfMask);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        EXPECT_TRUE(CompareResult(y, psaType == kCollectMode ? expectCollect : expectDistribute, kOutputSize));
    }
}

// 缺少指定属性时应返回参数非法
void RunWithMissingAttr(const std::string& missing)
{
    SCOPED_TRACE("missing attr: " + missing);
    float x[kInputSize];
    FillInput(x);
    float y[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "PSAMask", "PSAMask");
    builder.Input({"x", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y});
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

TEST_F(TEST_PSA_MASK_UT, all_supported_dtypes_success)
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

TEST_F(TEST_PSA_MASK_UT, missing_attr_failed)
{
    for (const char* name :
         {"psa_type", "num", "h_feature", "w_feature", "h_mask", "w_mask", "half_h_mask", "half_w_mask"}) {
        RunWithMissingAttr(name);
    }
}

TEST_F(TEST_PSA_MASK_UT, zero_num_attr_failed)
{
    float x[kInputSize];
    FillInput(x);
    float y[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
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

TEST_F(TEST_PSA_MASK_UT, input_elements_too_small_failed)
{
    float x[kInputSize];
    FillInput(x);
    float y[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_FLOAT, {kBatchNum, kMaskH * kMaskW / 2, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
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

TEST_F(TEST_PSA_MASK_UT, output_elements_too_small_failed)
{
    float x[kInputSize];
    FillInput(x);
    float y[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Input({"x", DT_FLOAT, {kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}, (void*)x})
        .Output({"y", DT_FLOAT, {kBatchNum, kFeatureH, kFeatureW / 2, kFeatureW}, (void*)y})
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

TEST_F(TEST_PSA_MASK_UT, large_shape_parallel_success)
{
    // totalNum 超过并行阈值，覆盖 ParallelFor 分支
    constexpr int64_t kNum = 40;
    constexpr int64_t kFeat = 8;
    constexpr int64_t kMask = 16;
    constexpr int64_t kHalf = 8;
    constexpr int64_t inputSize = kNum * kMask * kMask * kFeat * kFeat;
    constexpr int64_t outputSize = kNum * kFeat * kFeat * kFeat * kFeat;
    std::vector<float> x(inputSize);
    std::vector<float> y(outputSize);
    for (int64_t i = 0; i < inputSize; ++i) {
        x[i] = static_cast<float>(i + 1);
    }

    for (int64_t psaType : {kCollectMode, kDistributeMode}) {
        for (int64_t i = 0; i < outputSize; ++i) {
            y[i] = 0.0F;
        }
        auto nodeDef = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
            .Input({"x", DT_FLOAT, {kNum, kMask * kMask, kFeat, kFeat}, (void*)x.data()})
            .Output({"y", DT_FLOAT, {kNum, kFeat * kFeat, kFeat, kFeat}, (void*)y.data()})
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
            sum += y[i];
        }
        EXPECT_GT(sum, 0.0F);
    }
}

TEST_F(TEST_PSA_MASK_UT, input_num_mismatch_failed)
{
    // 缺少必选输入 x，NormalCheck 应返回参数非法
    float y[kOutputSize] = {0.0F};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "PSAMask", "PSAMask")
        .Output({"y", DT_FLOAT, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, (void*)y})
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
