/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "any_value.h"
#include "../../../../op_kernel/arch35/ciou_tiling_data.h"
#include "../../../../op_kernel/arch35/ciou_tiling_key.h"

using namespace std;
using namespace ge;

class CIoUTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CIoUTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "CIoUTiling TearDown" << std::endl; }
};

static gert::TilingContextPara::OpAttr MakeBoolAttr(const std::string& name, bool val)
{
    return gert::TilingContextPara::OpAttr(name, Ops::Cv::AnyValue::CreateFrom<bool>(val));
}

static gert::TilingContextPara::OpAttr MakeStrAttr(const std::string& name, const std::string& val)
{
    return gert::TilingContextPara::OpAttr(name, Ops::Cv::AnyValue::CreateFrom<std::string>(val));
}

constexpr size_t CIOU_EXPECT_WORKSPACE_SIZE = 0;

static string PackTilingDataAsInt64String(const CIoUTilingData& td)
{
    const int32_t* p = reinterpret_cast<const int32_t*>(&td);
    const size_t nInt32 = sizeof(CIoUTilingData) / sizeof(int32_t);
    string out;
    for (size_t i = 0; i + 1 < nInt32; i += 2) {
        int64_t packed = static_cast<int64_t>(static_cast<uint32_t>(p[i])) |
                         (static_cast<int64_t>(static_cast<uint32_t>(p[i + 1])) << 32);
        out += to_string(packed);
        out += " ";
    }
    return out;
}

TEST_F(CIoUTiling, ciou_tiling_float32_iou)
{
    struct CIoUCompileInfo {
    } compileInfo;
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        MakeBoolAttr("trans", false),
        MakeBoolAttr("is_cross", false),
        MakeStrAttr("mode", "iou"),
        MakeBoolAttr("atan_sub_flag", true),
    };
    gert::TilingContextPara tilingContextPara("CIoU",
                                              {
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1024}, {1, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1024}, {1, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", 64, 262144, 4096);

    // totalNum=1024,tileN=1024,tileNTail=1024,numTiles=1,numCores=1,tilesMain=1,coresTail=0,perBufBytes=32768
    CIoUTilingData expectTd{};
    expectTd.totalNum = 1024;
    expectTd.tileN = 1024;
    expectTd.tileNTail = 1024;
    expectTd.numTiles = 1;
    expectTd.numCores = 1;
    expectTd.tilesMain = 1;
    expectTd.coresTail = 0;
    expectTd.perBufBytes = 32768;
    const uint64_t expectTilingKey = GET_TPL_TILING_KEY(CIOU_TPL_KEY_TRANS_XYXY, CIOU_TPL_KEY_MODE_IOU);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, PackTilingDataAsInt64String(expectTd),
                    {CIOU_EXPECT_WORKSPACE_SIZE});
}

TEST_F(CIoUTiling, ciou_tiling_float16_iof_trans)
{
    struct CIoUCompileInfo {
    } compileInfo;
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        MakeBoolAttr("trans", true),
        MakeBoolAttr("is_cross", false),
        MakeStrAttr("mode", "iof"),
        MakeBoolAttr("atan_sub_flag", true),
    };
    gert::TilingContextPara tilingContextPara("CIoU",
                                              {
                                                  {{{4, 2048}, {4, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 2048}, {4, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 2048}, {1, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 2048}, {1, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", 64, 262144, 4096);

    // totalNum=2048,tileN=2048,tileNTail=2048,numTiles=1,numCores=1,tilesMain=1,coresTail=0,perBufBytes=32768
    CIoUTilingData expectTd{};
    expectTd.totalNum = 2048;
    expectTd.tileN = 2048;
    expectTd.tileNTail = 2048;
    expectTd.numTiles = 1;
    expectTd.numCores = 1;
    expectTd.tilesMain = 1;
    expectTd.coresTail = 0;
    expectTd.perBufBytes = 32768;
    const uint64_t expectTilingKey = GET_TPL_TILING_KEY(CIOU_TPL_KEY_TRANS_XYWH, CIOU_TPL_KEY_MODE_IOF);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, PackTilingDataAsInt64String(expectTd),
                    {CIOU_EXPECT_WORKSPACE_SIZE});
}

TEST_F(CIoUTiling, ciou_tiling_float32_multi_tile_tail)
{
    // faker 64c/UB=262144 → maxTileN=1344; N=5000 → 4 tiles, tileNTail=968
    struct CIoUCompileInfo {
    } compileInfo;
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        MakeBoolAttr("trans", false),
        MakeBoolAttr("is_cross", false),
        MakeStrAttr("mode", "iou"),
        MakeBoolAttr("atan_sub_flag", true),
    };
    gert::TilingContextPara tilingContextPara("CIoU",
                                              {
                                                  {{{4, 5000}, {4, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 5000}, {4, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 5000}, {1, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 5000}, {1, 5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", 64, 262144, 4096);

    CIoUTilingData expectTd{};
    expectTd.totalNum = 5000;
    expectTd.tileN = 1344;
    expectTd.tileNTail = 968;
    expectTd.numTiles = 4;
    expectTd.numCores = 4;
    expectTd.tilesMain = 1;
    expectTd.coresTail = 0;
    expectTd.perBufBytes = 43008;
    const uint64_t expectTilingKey = GET_TPL_TILING_KEY(CIOU_TPL_KEY_TRANS_XYXY, CIOU_TPL_KEY_MODE_IOU);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, PackTilingDataAsInt64String(expectTd),
                    {CIOU_EXPECT_WORKSPACE_SIZE});
}

TEST_F(CIoUTiling, ciou_tiling_float32_multi_core_cores_tail)
{
    // N=100000 → 75 tiles on 64 cores → coresTail=11, tileNTail=544
    struct CIoUCompileInfo {
    } compileInfo;
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        MakeBoolAttr("trans", false),
        MakeBoolAttr("is_cross", false),
        MakeStrAttr("mode", "iou"),
        MakeBoolAttr("atan_sub_flag", true),
    };
    gert::TilingContextPara tilingContextPara("CIoU",
                                              {
                                                  {{{4, 100000}, {4, 100000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 100000}, {4, 100000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 100000}, {1, 100000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 100000}, {1, 100000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", 64, 262144, 4096);

    CIoUTilingData expectTd{};
    expectTd.totalNum = 100000;
    expectTd.tileN = 1344;
    expectTd.tileNTail = 544;
    expectTd.numTiles = 75;
    expectTd.numCores = 64;
    expectTd.tilesMain = 1;
    expectTd.coresTail = 11;
    expectTd.perBufBytes = 43008;
    const uint64_t expectTilingKey = GET_TPL_TILING_KEY(CIOU_TPL_KEY_TRANS_XYXY, CIOU_TPL_KEY_MODE_IOU);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, PackTilingDataAsInt64String(expectTd),
                    {CIOU_EXPECT_WORKSPACE_SIZE});
}

TEST_F(CIoUTiling, ciou_tiling_is_cross_true_fail)
{
    struct CIoUCompileInfo {
    } compileInfo;
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        MakeBoolAttr("trans", false),
        MakeBoolAttr("is_cross", true),
        MakeStrAttr("mode", "iou"),
        MakeBoolAttr("atan_sub_flag", true),
    };
    gert::TilingContextPara tilingContextPara("CIoU",
                                              {
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 1024}, {4, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1024}, {1, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1024}, {1, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              attrs, &compileInfo, "Ascend950", 64, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
