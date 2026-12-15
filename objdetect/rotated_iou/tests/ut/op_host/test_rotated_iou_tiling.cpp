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
 * \file test_rotated_iou_tiling.cpp
 * \brief Host tiling UT for RotatedIou.
 */

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

using namespace std;
using namespace ge;

class RotatedIouTiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "RotatedIouTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "RotatedIouTiling TearDown" << endl; }
};

struct RotatedIouCompileInfo {};

TEST_F(RotatedIouTiling, fp32_cross)
{
    RotatedIouCompileInfo compileInfo;
    gert::TilingContextPara para(
        "RotatedIou",
        {
            {{{1, 5, 9}, {1, 5, 9}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 5, 7}, {1, 5, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 9, 7}, {1, 9, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("trans", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("mode", Ops::Cv::AnyValue::CreateFrom<std::string>("iof")),
            gert::TilingContextPara::OpAttr("is_cross", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("v_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
            gert::TilingContextPara::OpAttr("e_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_GT(info.blockNum, 0U);
}

TEST_F(RotatedIouTiling, fp32_aligned)
{
    RotatedIouCompileInfo compileInfo;
    gert::TilingContextPara para(
        "RotatedIou",
        {
            {{{1, 5, 6}, {1, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 5, 6}, {1, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 6, 1}, {1, 6, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("trans", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("mode", Ops::Cv::AnyValue::CreateFrom<std::string>("iou")),
            gert::TilingContextPara::OpAttr("is_cross", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("v_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
            gert::TilingContextPara::OpAttr("e_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_GT(info.blockNum, 0U);
}

TEST_F(RotatedIouTiling, invalid_aligned_nk)
{
    RotatedIouCompileInfo compileInfo;
    gert::TilingContextPara para(
        "RotatedIou",
        {
            {{{1, 5, 6}, {1, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 5, 7}, {1, 5, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 6, 1}, {1, 6, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("trans", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("mode", Ops::Cv::AnyValue::CreateFrom<std::string>("iou")),
            gert::TilingContextPara::OpAttr("is_cross", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("v_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
            gert::TilingContextPara::OpAttr("e_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.0F)),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
