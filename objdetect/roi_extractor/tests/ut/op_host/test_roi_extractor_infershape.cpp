/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* RoiExtractor InferShape UT：y = (N_rois, C, pooledH, pooledW)（ND + 逻辑 NCHW 4 维）。 */

#include <iostream>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "any_value.h"

using namespace std;
using namespace ge;

static vector<gert::InfershapeContextPara::OpAttr> MakeAttrs(int64_t pooledH = 7, int64_t pooledW = 7)
{
    vector<gert::InfershapeContextPara::OpAttr> attrs;
    attrs.emplace_back("finest_scale", Ops::Cv::AnyValue::CreateFrom<int64_t>(56));
    attrs.emplace_back("roi_scale_factor", Ops::Cv::AnyValue::CreateFrom<float>(0.0f));
    attrs.emplace_back("spatial_scale",
                       Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.25f, 0.125f, 0.0625f, 0.03125f}));
    attrs.emplace_back("pooled_height", Ops::Cv::AnyValue::CreateFrom<int64_t>(pooledH));
    attrs.emplace_back("pooled_width", Ops::Cv::AnyValue::CreateFrom<int64_t>(pooledW));
    attrs.emplace_back("sample_num", Ops::Cv::AnyValue::CreateFrom<int64_t>(0));
    attrs.emplace_back("pool_mode", Ops::Cv::AnyValue::CreateFrom<string>("avg"));
    attrs.emplace_back("aligned", Ops::Cv::AnyValue::CreateFrom<bool>(true));
    return attrs;
}

// 输入实例展平：features 4 层（动态输入实例，ND + 逻辑 NCHW 4 维）+ rois + index
static vector<gert::InfershapeContextPara::TensorDescription> MakeInputs(ge::DataType featDtype = ge::DT_FLOAT,
                                                                         int64_t roisN = 8,
                                                                         ge::DataType roisDtype = ge::DT_FLOAT)
{
    vector<gert::InfershapeContextPara::TensorDescription> inputs;
    inputs.emplace_back(gert::StorageShape({2, 16, 64, 64}, {2, 16, 64, 64}), featDtype, ge::FORMAT_ND);
    inputs.emplace_back(gert::StorageShape({2, 16, 32, 32}, {2, 16, 32, 32}), featDtype, ge::FORMAT_ND);
    inputs.emplace_back(gert::StorageShape({2, 16, 16, 16}, {2, 16, 16, 16}), featDtype, ge::FORMAT_ND);
    inputs.emplace_back(gert::StorageShape({2, 16, 8, 8}, {2, 16, 8, 8}), featDtype, ge::FORMAT_ND);
    inputs.emplace_back(gert::StorageShape({roisN, 5}, {roisN, 5}), roisDtype, ge::FORMAT_ND);
    inputs.emplace_back(gert::StorageShape({8}, {8}), ge::DT_INT32, ge::FORMAT_ND);
    return inputs;
}

class RoiExtractorInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RoiExtractorInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "RoiExtractorInfershape TearDown" << std::endl; }
};

TEST_F(RoiExtractorInfershape, roi_extractor_infershape_static)
{
    gert::InfershapeContextPara infershapeContextPara("RoiExtractor", MakeInputs(),
                                                      {
                                                          {{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      MakeAttrs(), {4, 1, 1}, {1});
    vector<vector<int64_t>> expectOutputShape = {{8, 16, 7, 7}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(RoiExtractorInfershape, roi_extractor_infershape_dynamic)
{
    gert::InfershapeContextPara infershapeContextPara(
        "RoiExtractor", MakeInputs(ge::DT_FLOAT16, -1, ge::DT_FLOAT16),
        {
            {{{-1, 16, 3, 5}, {-1, 16, 3, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        MakeAttrs(3, 5), {4, 1, 1}, {1});
    vector<vector<int64_t>> expectOutputShape = {{-1, 16, 3, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
