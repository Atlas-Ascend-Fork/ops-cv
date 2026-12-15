/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_iou_tiling.cpp
 * \brief Host tiling UT for Iou.
 */

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

using namespace std;
using namespace ge;

class IouTiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "IouTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "IouTiling TearDown" << endl; }
};

struct IouCompileInfo {};

TEST_F(IouTiling, fp32_cross)
{
    IouCompileInfo compileInfo;
    gert::TilingContextPara para(
        "Iou",
        {
            {{{16, 4}, {16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{7, 4}, {7, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{7, 16}, {7, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("mode", Ops::Cv::AnyValue::CreateFrom<std::string>("iou")),
            gert::TilingContextPara::OpAttr("eps", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
            gert::TilingContextPara::OpAttr("aligned", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_GT(info.blockNum, 0U);
}

TEST_F(IouTiling, fp16_aligned_iof)
{
    IouCompileInfo compileInfo;
    gert::TilingContextPara para(
        "Iou",
        {
            {{{4, 12}, {4, 12}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 12}, {4, 12}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{12, 1}, {12, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("mode", Ops::Cv::AnyValue::CreateFrom<std::string>("iof")),
            gert::TilingContextPara::OpAttr("eps", Ops::Cv::AnyValue::CreateFrom<float>(1.0F)),
            gert::TilingContextPara::OpAttr("aligned", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_GT(info.blockNum, 0U);
}

TEST_F(IouTiling, invalid_last_dim)
{
    IouCompileInfo compileInfo;
    gert::TilingContextPara para(
        "Iou",
        {
            {{{16, 3}, {16, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{7, 4}, {7, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{7, 16}, {7, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("mode", Ops::Cv::AnyValue::CreateFrom<std::string>("iou")),
            gert::TilingContextPara::OpAttr("eps", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
            gert::TilingContextPara::OpAttr("aligned", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
