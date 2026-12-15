/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// TE: Portions of this code were AI-generated and have been
// technically reviewed for functional accuracy and security

/*!
 * \file test_blend_face_bg_part_one_tiling.cpp
 * \brief Host tiling UT for BlendFaceBgPartOne.
 *
 * Tiling key encoding (ImgDtype bit0, Block bits1-2):
 *   fp32/512 = 0, fp32/1024 = 2, fp32/2048 = 4,
 *   u8/512   = 1, u8/1024   = 3, u8/2048   = 5.
 * Tiling data is (h, w, h_out, w_out) as int64 fields.
 */

#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class BlendFaceBgPartOneTiling : public testing::Test {
public:
    static void SetUpTestCase() { cout << "BlendFaceBgPartOneTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "BlendFaceBgPartOneTiling TearDown" << endl; }
};

struct BlendFaceBgPartOneCompileInfo {};

TEST_F(BlendFaceBgPartOneTiling, fp32_block512)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 5, 3}, {3, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0, "3 5 9 11 ", {0});
}

TEST_F(BlendFaceBgPartOneTiling, u8_block512)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 5, 3}, {3, 5, 3}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 1, "3 5 9 11 ", {0});
}

TEST_F(BlendFaceBgPartOneTiling, fp32_block1024)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 513, 3}, {3, 513, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 513, 1}, {3, 513, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 2, "3 513 16 700 ", {0});
}

TEST_F(BlendFaceBgPartOneTiling, u8_block1024)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 513, 3}, {3, 513, 3}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 513, 1}, {3, 513, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{16, 700, 3}, {16, 700, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 3, "3 513 16 700 ", {0});
}

TEST_F(BlendFaceBgPartOneTiling, fp32_block2048)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{4, 1076, 3}, {4, 1076, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{4, 1076, 1}, {4, 1076, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 4, "4 1076 12 1200 ", {0});
}

TEST_F(BlendFaceBgPartOneTiling, u8_block2048)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{4, 1076, 3}, {4, 1076, 3}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{4, 1076, 1}, {4, 1076, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, 5, "4 1076 12 1200 ", {0});
}

TEST_F(BlendFaceBgPartOneTiling, block_dim_from_work_items)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{4, 1076, 3}, {4, 1076, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{4, 1076, 1}, {4, 1076, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{12, 1200, 3}, {12, 1200, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.blockNum, 4U); // h * ceil(w / 2048) = 4 work items < 64 cores
}

TEST_F(BlendFaceBgPartOneTiling, rank_mismatch)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(BlendFaceBgPartOneTiling, channel_mismatch)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 5, 4}, {3, 5, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(BlendFaceBgPartOneTiling, mask_shape_mismatch)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 5, 3}, {3, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 4, 1}, {3, 4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(BlendFaceBgPartOneTiling, acc_shape_mismatch)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 5, 3}, {3, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 10, 3}, {9, 10, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(BlendFaceBgPartOneTiling, empty_dim)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{0, 5, 3}, {0, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{0, 5, 1}, {0, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(BlendFaceBgPartOneTiling, rect_shape_mismatch)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 5, 3}, {3, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{5}, {5}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(BlendFaceBgPartOneTiling, dtype_mismatch)
{
    BlendFaceBgPartOneCompileInfo compileInfo;
    gert::TilingContextPara para("BlendFaceBgPartOne",
                                 {
                                     {{{3, 5, 3}, {3, 5, 3}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
                                     {{{3, 5, 1}, {3, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {{{9, 11, 3}, {9, 11, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
