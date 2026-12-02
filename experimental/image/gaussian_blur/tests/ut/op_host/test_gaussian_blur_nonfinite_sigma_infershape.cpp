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
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (const auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

gert::InfershapeContextPara MakeParams(float sigmaX, float sigmaY, const std::vector<int64_t>& kernelSize = {3, 3},
                                       std::initializer_list<int64_t> dims = {16, 16, 3})
{
    const auto input = MakeShape(dims);
    gert::StorageShape output;
    return gert::InfershapeContextPara(
        "GaussianBlur", {{input, ge::DT_FLOAT, ge::FORMAT_ND}}, {{output, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("ksize", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(kernelSize)),
         gert::InfershapeContextPara::OpAttr("sigma_x", Ops::Cv::AnyValue::CreateFrom<float>(sigmaX)),
         gert::InfershapeContextPara::OpAttr("sigma_y", Ops::Cv::AnyValue::CreateFrom<float>(sigmaY)),
         gert::InfershapeContextPara::OpAttr("border_type", Ops::Cv::AnyValue::CreateFrom<int64_t>(1))});
}

void ProbeRejected(const char* label, float sigmaX, float sigmaY, const std::vector<int64_t>& kernelSize = {3, 3})
{
    std::cout << "PROBE graph_infershape case=" << label << " expected=GRAPH_FAILED" << std::endl;
    auto params = MakeParams(sigmaX, sigmaY, kernelSize);
    ExecuteTestCase(params, ge::GRAPH_FAILED);
}

} // namespace

TEST(GaussianBlurNonFiniteSigmaInfershape, acceptsFinitePositiveControl)
{
    auto params = MakeParams(1.0f, 1.0f);
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, {{16, 16, 3}});
}

TEST(GaussianBlurNonFiniteSigmaInfershape, acceptsZeroBoundaryControl)
{
    auto params = MakeParams(0.0f, 1.0f);
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, {{16, 16, 3}});
}

TEST(GaussianBlurNonFiniteSigmaInfershape, acceptsLargestSupportedKernel)
{
    auto params = MakeParams(3.75f, 1.0f, {0, 0});
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, {{16, 16, 3}});
}

TEST(GaussianBlurNonFiniteSigmaInfershape, rejectsOversizedFiniteSigmaWhenInferringKernel)
{
    ProbeRejected("sigmaX=first_unsupported_kernel", 3.8125f, 1.0f, {0, 0});
    ProbeRejected("sigmaY=first_unsupported_kernel", 1.0f, 3.8125f, {0, 0});
    const float largestFinite = std::numeric_limits<float>::max();
    ProbeRejected("sigmaX=float_max,ksize=0", largestFinite, 1.0f, {0, 0});
    ProbeRejected("sigmaY=float_max,ksize=0", 1.0f, largestFinite, {0, 0});
}

TEST(GaussianBlurNonFiniteSigmaInfershape, rejectsNonFiniteSigmaX)
{
    ProbeRejected("sigmaX=NaN", std::numeric_limits<float>::quiet_NaN(), 1.0f);
    ProbeRejected("sigmaX=+Inf", std::numeric_limits<float>::infinity(), 1.0f);
    ProbeRejected("sigmaX=-Inf", -std::numeric_limits<float>::infinity(), 1.0f);
}

TEST(GaussianBlurNonFiniteSigmaInfershape, rejectsNonFiniteSigmaY)
{
    ProbeRejected("sigmaY=NaN", 1.0f, std::numeric_limits<float>::quiet_NaN());
    ProbeRejected("sigmaY=+Inf", 1.0f, std::numeric_limits<float>::infinity());
    ProbeRejected("sigmaY=-Inf", 1.0f, -std::numeric_limits<float>::infinity());
}
