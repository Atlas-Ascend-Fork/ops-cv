/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "../../../../op_kernel/arch35/gaussian_blur_tiling_data.h"

namespace {

using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

struct GaussianBlurCompileInfo {};
GaussianBlurCompileInfo g_compileInfo;

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

gert::TilingContextPara MakeContext(float sigmaX, float sigmaY, const std::vector<int64_t>& kernelSize = {3, 3})
{
    const auto storageShape = MakeStorageShape({64, 64, 3});
    std::vector<TensorDesc> inputs = {TensorDesc(storageShape, ge::DT_FLOAT, ge::FORMAT_ND)};
    std::vector<TensorDesc> outputs = {TensorDesc(storageShape, ge::DT_FLOAT, ge::FORMAT_ND)};
    std::vector<OpAttr> attrs = {
        OpAttr("ksize", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(kernelSize)),
        OpAttr("sigma_x", Ops::Cv::AnyValue::CreateFrom<float>(sigmaX)),
        OpAttr("sigma_y", Ops::Cv::AnyValue::CreateFrom<float>(sigmaY)),
        OpAttr("border_type", Ops::Cv::AnyValue::CreateFrom<int64_t>(1)),
    };
    return gert::TilingContextPara("GaussianBlur", inputs, outputs, attrs, &g_compileInfo, "Ascend950", 64, 262144,
                                   4096);
}

void ProbeRejected(const char* label, float sigmaX, float sigmaY, const std::vector<int64_t>& kernelSize = {3, 3})
{
    TilingInfo info;
    const bool accepted = ExecuteTiling(MakeContext(sigmaX, sigmaY, kernelSize), info);
    bool weightsFinite = false;
    float firstWeight = std::numeric_limits<float>::quiet_NaN();
    if (accepted && info.tilingDataSize >= sizeof(GaussianBlurTilingData)) {
        GaussianBlurTilingData data{};
        std::memcpy(&data, info.tilingData.get(), sizeof(data));
        weightsFinite = true;
        for (size_t i = 0; i < GAUSSIAN_BLUR_KERNEL_MAX_SIZE; ++i) {
            weightsFinite = weightsFinite && std::isfinite(data.weights[i]) && std::isfinite(data.weightsY[i]);
        }
        firstWeight = data.weights[0];
    }
    std::cout << "PROBE arch35_tiling case=" << label << " accepted=" << (accepted ? 1 : 0)
              << " weights_finite=" << (weightsFinite ? 1 : 0) << " first_weight=" << firstWeight
              << " expected=GRAPH_FAILED" << std::endl;
    EXPECT_FALSE(accepted);
}

} // namespace

TEST(GaussianBlurNonFiniteSigmaTiling, acceptsFinitePositiveControl)
{
    TilingInfo info;
    const bool accepted = ExecuteTiling(MakeContext(1.0f, 1.0f), info);
    std::cout << "PROBE arch35_tiling case=finite_positive accepted=" << (accepted ? 1 : 0) << " expected=1"
              << std::endl;
    EXPECT_TRUE(accepted);
}

TEST(GaussianBlurNonFiniteSigmaTiling, acceptsLargestSupportedKernel)
{
    TilingInfo info;
    const bool accepted = ExecuteTiling(MakeContext(3.75f, 1.0f, {0, 0}), info);
    std::cout << "PROBE arch35_tiling case=largest_supported_kernel accepted=" << (accepted ? 1 : 0) << " expected=1"
              << std::endl;
    EXPECT_TRUE(accepted);
}

TEST(GaussianBlurNonFiniteSigmaTiling, rejectsOversizedFiniteSigmaWhenInferringKernel)
{
    ProbeRejected("sigmaX=first_unsupported_kernel", 3.8125f, 1.0f, {0, 0});
    ProbeRejected("sigmaY=first_unsupported_kernel", 1.0f, 3.8125f, {0, 0});
    const float largestFinite = std::numeric_limits<float>::max();
    ProbeRejected("sigmaX=float_max,ksize=0", largestFinite, 1.0f, {0, 0});
    ProbeRejected("sigmaY=float_max,ksize=0", 1.0f, largestFinite, {0, 0});
}

TEST(GaussianBlurNonFiniteSigmaTiling, rejectsNonFiniteSigmaX)
{
    ProbeRejected("sigmaX=NaN", std::numeric_limits<float>::quiet_NaN(), 1.0f);
    ProbeRejected("sigmaX=+Inf", std::numeric_limits<float>::infinity(), 1.0f);
    ProbeRejected("sigmaX=-Inf", -std::numeric_limits<float>::infinity(), 1.0f);
}

TEST(GaussianBlurNonFiniteSigmaTiling, rejectsNonFiniteSigmaY)
{
    ProbeRejected("sigmaY=NaN", 1.0f, std::numeric_limits<float>::quiet_NaN());
    ProbeRejected("sigmaY=+Inf", 1.0f, std::numeric_limits<float>::infinity());
    ProbeRejected("sigmaY=-Inf", 1.0f, -std::numeric_limits<float>::infinity());
}
