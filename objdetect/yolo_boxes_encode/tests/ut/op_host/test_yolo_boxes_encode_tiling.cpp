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
 * \file test_yolo_boxes_encode_tiling.cpp
 * \brief Host tiling UT for YoloBoxesEncode.
 */

#include <gtest/gtest.h>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

using namespace std;
using namespace ge;

class YoloBoxesEncodeTiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "YoloBoxesEncodeTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "YoloBoxesEncodeTiling TearDown" << endl; }
};

struct YoloBoxesEncodeCompileInfo {};

TEST_F(YoloBoxesEncodeTiling, fp32_high_precision)
{
    YoloBoxesEncodeCompileInfo compileInfo;
    gert::TilingContextPara para(
        "YoloBoxesEncode",
        {
            {{{32, 4}, {32, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4}, {32, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32}, {32}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{32, 4}, {32, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("performance_mode",
                                            Ops::Cv::AnyValue::CreateFrom<std::string>("high_precision")),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_GT(info.blockNum, 0U);
}

TEST_F(YoloBoxesEncodeTiling, fp16_high_performance)
{
    YoloBoxesEncodeCompileInfo compileInfo;
    gert::TilingContextPara para(
        "YoloBoxesEncode",
        {
            {{{17, 4}, {17, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17, 4}, {17, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{17}, {17}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{17, 4}, {17, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("performance_mode",
                                            Ops::Cv::AnyValue::CreateFrom<std::string>("high_performance")),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_GT(info.blockNum, 0U);
}

TEST_F(YoloBoxesEncodeTiling, invalid_stride_shape)
{
    YoloBoxesEncodeCompileInfo compileInfo;
    gert::TilingContextPara para(
        "YoloBoxesEncode",
        {
            {{{32, 4}, {32, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4}, {32, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{31}, {31}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{32, 4}, {32, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("performance_mode",
                                            Ops::Cv::AnyValue::CreateFrom<std::string>("high_precision")),
        },
        &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
