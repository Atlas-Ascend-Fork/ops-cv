/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You should not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file test_keep_ratio_resize_bilinear_infershape.cpp
 * \brief Infershape UT for KeepRatioResizeBilinear operator (new-style framework)
 *
 * Input: images (index 0): 4D, dtype FLOAT16/FLOAT, format NHWC or NCHW
 * Attrs: min_dimension (index 0), max_dimension (index 1), both Int
 * Output: y (index 0): 4D, dtype fixed to DT_FLOAT regardless of input dtype
 *
 * Keep-ratio dual-candidate algorithm:
 *   scale_min = min(H,W)/min_dimension; cand1 = floor(x/scale_min + 0.5)
 *   scale_max = max(H,W)/max_dimension; cand2 = floor(x/scale_max + 0.5)
 *   if cand1's longer side > max_dimension, use cand2, else cand1
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class KeepRatioInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "KeepRatioInfershapeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "KeepRatioInfershapeTest TearDown" << std::endl; }
};

// ==================== Helper ====================
static gert::InfershapeContextPara MakePara(std::initializer_list<int64_t> imagesDims, ge::Format format,
                                            int64_t minDim, int64_t maxDim)
{
    return gert::InfershapeContextPara(
        "KeepRatioResizeBilinear",
        {
            {gert::StorageShape(imagesDims, imagesDims), ge::DT_FLOAT16, format},
        },
        {
            {gert::StorageShape({}, {}), ge::DT_FLOAT, format},
        },
        {gert::InfershapeContextPara::OpAttr("min_dimension", Ops::Cv::AnyValue::CreateFrom<int64_t>(minDim)),
         gert::InfershapeContextPara::OpAttr("max_dimension", Ops::Cv::AnyValue::CreateFrom<int64_t>(maxDim))});
}

// ==================== NHWC 正常用例 ====================

// test01: legacy original case — (2,3096,3096,3) min=max=3000 -> (2,3000,3000,3)
TEST_F(KeepRatioInfershapeTest, test01_nhwc_legacy_original)
{
    auto para = MakePara({2, 3096, 3096, 3}, ge::FORMAT_NHWC, 3000, 3000);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 3000, 3000, 3}});
}

// test02: user-reported case — (99,72,93,3) min=4 max=39 -> (99,4,5,3)
// H=72, W=93: scale_min=72/4=18, cand1={floor(72/18+0.5),floor(93/18+0.5)}={4,5}, max_side=5<=39
TEST_F(KeepRatioInfershapeTest, test02_nhwc_user_case)
{
    auto para = MakePara({99, 72, 93, 3}, ge::FORMAT_NHWC, 4, 39);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{99, 4, 5, 3}});
}

// test03: NHWC axis mapping verification — distinct N/H/W/C values expose axis swap
// (2,100,200,3) min=50 max=100 -> H=100,W=200: scale=100/50=2, cand={50,100}, max_side=100<=100 -> use cand1
TEST_F(KeepRatioInfershapeTest, test03_nhwc_axis_mapping)
{
    auto para = MakePara({2, 100, 200, 3}, ge::FORMAT_NHWC, 50, 100);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 50, 100, 3}});
}

// test04: NHWC upscaling (min_dimension > input H/W)
// (1,50,50,3) min=100 max=200 -> H=50,W=50: scale=50/100=0.5, cand={100,100}, max_side=100<=200 -> use cand1
TEST_F(KeepRatioInfershapeTest, test04_nhwc_upscale)
{
    auto para = MakePara({1, 50, 50, 3}, ge::FORMAT_NHWC, 100, 200);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 100, 100, 3}});
}

// ==================== NCHW 正常用例 ====================

// test05: NCHW axis mapping — (1,3,64,128) min=32 max=64
// H=dims[2]=64, W=dims[3]=128: scale=64/32=2, cand={32,64}, max_side=64<=64 -> use cand1
// Output assembled as [N,C,newH,newW]=[1,3,32,64]
TEST_F(KeepRatioInfershapeTest, test05_nchw_axis_mapping)
{
    auto para = MakePara({1, 3, 64, 128}, ge::FORMAT_NCHW, 32, 64);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 3, 32, 64}});
}

// test06: NCHW max-scale candidate — min candidate's longer side exceeds max_dimension
// (1,3,640,1280) NCHW min=320 max=500
// H=640, W=1280: scale_min=640/320=2, cand1={320,640}, max_side=640>500 -> use cand2
// scale_max=1280/500=2.56, cand2={floor(640/2.56+0.5),floor(1280/2.56+0.5)}={250,500}
// Output assembled as [N,C,newH,newW]=[1,3,250,500]
TEST_F(KeepRatioInfershapeTest, test06_max_scale_candidate)
{
    auto para = MakePara({1, 3, 640, 1280}, ge::FORMAT_NCHW, 320, 500);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 3, 250, 500}});
}

// ==================== 失败用例 ====================

// test07: min_dimension == 0 -> GRAPH_FAILED
TEST_F(KeepRatioInfershapeTest, test07_min_dimension_zero)
{
    auto para = MakePara({2, 100, 100, 3}, ge::FORMAT_NHWC, 0, 50);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// test08: max_dimension == 0 -> GRAPH_FAILED
TEST_F(KeepRatioInfershapeTest, test08_max_dimension_zero)
{
    auto para = MakePara({2, 100, 100, 3}, ge::FORMAT_NHWC, 50, 0);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// test09: images shape not 4D (3D) -> GRAPH_FAILED
TEST_F(KeepRatioInfershapeTest, test09_not_4d)
{
    auto para = MakePara({100, 100, 3}, ge::FORMAT_NHWC, 50, 50);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// test10: images shape not 4D (5D) -> GRAPH_FAILED
TEST_F(KeepRatioInfershapeTest, test10_5d)
{
    auto para = MakePara({1, 2, 100, 100, 3}, ge::FORMAT_NHWC, 50, 50);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// test11: unsupported format (FORMAT_ND) -> GRAPH_FAILED
TEST_F(KeepRatioInfershapeTest, test11_unsupported_format)
{
    auto para = MakePara({2, 100, 100, 3}, ge::FORMAT_ND, 50, 50);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// test12: unsupported format (FORMAT_NCDHW, 4D so the format branch is the reject reason) -> GRAPH_FAILED
TEST_F(KeepRatioInfershapeTest, test12_unsupported_format_ncdhw)
{
    auto para = MakePara({1, 3, 8, 8}, ge::FORMAT_NCDHW, 4, 4);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
