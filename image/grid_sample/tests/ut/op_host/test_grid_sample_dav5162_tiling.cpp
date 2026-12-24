/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <stdint.h>
#include <iostream>
#include <string>
#include <vector>

#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../op_host/grid_sample_tiling.h"
#include "../../../op_host/grid_sample_tiling_arch35.h"

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace {

struct GridSampleDav5162CompileInfo {
    int64_t coreNum = 1;
    uint64_t ubSizePlatForm = 122880;
    bool regBase = true;
};

class GridSampleDav5162Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GridSampleDav5162Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GridSampleDav5162Tiling TearDown" << std::endl; }
};

gert::TilingContextPara MakeGridSamplePara(const std::initializer_list<int64_t>& xShape,
                                           const std::initializer_list<int64_t>& gridShape,
                                           const std::initializer_list<int64_t>& outShape, ge::DataType dtype,
                                           const std::string& interpolationMode, const std::string& paddingMode,
                                           bool alignCorners, bool channelLast, int64_t schedulerMode,
                                           void* compileInfo, const std::string& socVersion = "Ascend5162A")
{
    gert::StorageShape xStorageShape(xShape, xShape);
    gert::StorageShape gridStorageShape(gridShape, gridShape);
    gert::StorageShape outStorageShape(outShape, outShape);
    return gert::TilingContextPara(
        "GridSample", {{xStorageShape, dtype, ge::FORMAT_ND}, {gridStorageShape, dtype, ge::FORMAT_ND}},
        {{outStorageShape, dtype, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("interpolation_mode",
                                         Ops::Cv::AnyValue::CreateFrom<string>(interpolationMode)),
         gert::TilingContextPara::OpAttr("padding_mode", Ops::Cv::AnyValue::CreateFrom<string>(paddingMode)),
         gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(alignCorners)),
         gert::TilingContextPara::OpAttr("channel_last", Ops::Cv::AnyValue::CreateFrom<bool>(channelLast)),
         gert::TilingContextPara::OpAttr("scheduler_mode", Ops::Cv::AnyValue::CreateFrom<int64_t>(schedulerMode))},
        compileInfo, socVersion);
}

std::string TilingDataToString(const TilingInfo& tilingInfo)
{
    const auto* data = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    const size_t len = tilingInfo.tilingDataSize / sizeof(int64_t);
    std::string result;
    for (size_t i = 0; i < len; ++i) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

void ExpectDav5162Tiling(const gert::TilingContextPara& tilingContextPara, uint64_t expectTilingKey,
                         const std::string& expectTilingData, const std::vector<size_t>& expectWorkspaces)
{
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, expectTilingKey);
    EXPECT_EQ(tilingInfo.blockNum, 1U);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), expectWorkspaces.size());
    for (size_t i = 0; i < expectWorkspaces.size(); ++i) {
        EXPECT_EQ(tilingInfo.workspaceSizes[i], expectWorkspaces[i]);
    }
    EXPECT_EQ(TilingDataToString(tilingInfo), expectTilingData);
    // needCoreNum is the 14th field (index 13) of GridSampleTilingData and must be pinned to 1 on DAV_5162.
    ASSERT_GE(tilingInfo.tilingDataSize, (13 + 1) * sizeof(int64_t));
    const auto* fields = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(fields[0], 1);
    EXPECT_EQ(fields[13], 1);
}

class GridSampleArch35TilingAccess : public optiling::GridSampleArch35Tiling {
public:
    explicit GridSampleArch35TilingAccess(gert::TilingContext* context) : optiling::GridSampleArch35Tiling(context) {}

    bool IsCapableWithDav5162(bool dav5162)
    {
        isDav5162 = dav5162;
        return IsCapable();
    }
};

} // namespace

TEST_F(GridSampleDav5162Tiling, 2dBilinearChannelFirst)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 2, 4, 4}, {2, 2, 2, 2}, {2, 2, 2, 2}, ge::DT_FLOAT, "bilinear",
                                                "zeros", true, false, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 50000, "1 2 2 0 4 4 0 2 2 0 0 1 0 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 2dBilinearChannelFirstYRangeMax)
{
    GridSampleDav5162CompileInfo compileInfo;
    // inC * outHW > xElems and > gridElems, so yElems provides the maximum element index check.
    auto tilingContextPara = MakeGridSamplePara({1, 4, 1, 1}, {1, 2, 2, 2}, {1, 4, 2, 2}, ge::DT_FLOAT, "bilinear",
                                                "zeros", true, false, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 50000, "1 1 4 0 1 1 0 2 2 0 0 1 0 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 2dBilinearChannelLast)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 4, 4, 2}, {2, 2, 2, 2}, {2, 2, 2, 2}, ge::DT_FLOAT, "bilinear",
                                                "border", true, true, 1, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 50010, "1 2 2 0 4 4 0 2 2 0 1 1 1 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 2dNearestChannelFirst)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 1, 4, 4}, {2, 2, 2, 2}, {2, 1, 2, 2}, ge::DT_FLOAT, "nearest",
                                                "border", false, false, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 50100, "1 2 1 0 4 4 0 2 2 1 1 0 0 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 2dNearestChannelLast)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 4, 4, 1}, {2, 2, 2, 2}, {2, 2, 2, 1}, ge::DT_FLOAT, "nearest",
                                                "zeros", true, true, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 50110, "1 2 1 0 4 4 0 2 2 1 0 1 1 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 2dBicubicChannelFirst)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 1, 4, 4}, {2, 2, 2, 2}, {2, 1, 2, 2}, ge::DT_FLOAT, "bicubic",
                                                "reflection", false, false, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 50200, "1 2 1 0 4 4 0 2 2 2 2 0 0 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 2dBicubicChannelLast)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 4, 4, 1}, {2, 2, 2, 2}, {2, 2, 2, 1}, ge::DT_FLOAT, "bicubic",
                                                "zeros", true, true, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 50210, "1 2 1 0 4 4 0 2 2 2 0 1 1 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 3dBilinearChannelFirst)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 1, 4, 4, 4}, {2, 2, 2, 2, 3}, {2, 1, 2, 2, 2}, ge::DT_FLOAT,
                                                "bilinear", "zeros", true, false, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 51000, "1 2 1 4 4 4 2 2 2 0 0 1 0 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 3dBilinearChannelLast)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 4, 4, 4, 1}, {2, 2, 2, 2, 3}, {2, 2, 2, 2, 1}, ge::DT_FLOAT,
                                                "bilinear", "border", true, true, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 51010, "1 2 1 4 4 4 2 2 2 0 1 1 1 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 3dNearestChannelFirst)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 1, 4, 4, 4}, {2, 2, 2, 2, 3}, {2, 1, 2, 2, 2}, ge::DT_FLOAT,
                                                "nearest", "border", false, false, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 51100, "1 2 1 4 4 4 2 2 2 1 1 0 0 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 3dNearestChannelLast)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 4, 4, 4, 1}, {2, 2, 2, 2, 3}, {2, 2, 2, 2, 1}, ge::DT_FLOAT,
                                                "nearest", "reflection", true, true, 0, &compileInfo);
    ExpectDav5162Tiling(tilingContextPara, 51110, "1 2 1 4 4 4 2 2 2 1 2 1 1 1 0 0 0 ", {16777216});
}

TEST_F(GridSampleDav5162Tiling, 2dBilinearChannelLastFp16)
{
    GridSampleDav5162CompileInfo compileInfo;
    auto tilingContextPara = MakeGridSamplePara({2, 4, 4, 1}, {2, 2, 2, 2}, {2, 2, 2, 1}, ge::DT_FLOAT16, "bilinear",
                                                "zeros", true, true, 1, &compileInfo);
    // fp16 adds needCoreNum(1) * inC(1) * hwFactor(512) * sizeof(float) = 2048 bytes on top of the 16MB base.
    ExpectDav5162Tiling(tilingContextPara, 50010, "1 2 1 0 4 4 0 2 2 0 0 1 1 1 0 0 0 ", {16779264});
}

TEST_F(GridSampleDav5162Tiling, 2dBilinearChannelLastDoesNotSelectFullLoad)
{
    // The same small 2D channel-last shape selects FULL_LOAD on Ascend950 (tempType=2, hwFactor=1024,
    // templateCNum=1), observed through the doubled workspace and the legacy tiling key.
    GridSampleDav5162CompileInfo dav5162CompileInfo;
    auto dav5162Para = MakeGridSamplePara({2, 2, 2, 1}, {2, 2, 2, 2}, {2, 2, 2, 1}, ge::DT_FLOAT, "bilinear", "border",
                                          true, true, 1, &dav5162CompileInfo, "Ascend5162A");
    // On Ascend5162A fullLoad is masked: tempType stays 1 and hwFactor/templateCNum stay at defaults,
    // so the workspace stays at the 16MB base (not doubled) and the key is the 50010 SIMD key.
    ExpectDav5162Tiling(dav5162Para, 50010, "1 2 1 0 2 2 0 2 2 0 1 1 1 1 0 0 0 ", {16777216});

    GridSampleDav5162CompileInfo ascend950CompileInfo = {48, 196608, false};
    auto ascend950Para = MakeGridSamplePara({2, 2, 2, 1}, {2, 2, 2, 2}, {2, 2, 2, 1}, ge::DT_FLOAT, "bilinear",
                                            "border", true, true, 1, &ascend950CompileInfo, "Ascend950");
    TilingInfo ascend950TilingInfo;
    ASSERT_TRUE(ExecuteTiling(ascend950Para, ascend950TilingInfo));
    EXPECT_EQ(ascend950TilingInfo.tilingKey, 2101220U);
    EXPECT_EQ(ascend950TilingInfo.blockNum, 2U);
    ASSERT_EQ(ascend950TilingInfo.workspaceSizes.size(), 1U);
    EXPECT_EQ(ascend950TilingInfo.workspaceSizes[0], 33554432U);
    EXPECT_EQ(TilingDataToString(ascend950TilingInfo), "48 2 1 0 2 2 0 2 2 0 1 1 1 2 0 0 0 ");
}

TEST_F(GridSampleDav5162Tiling, 2dIndexRangeOverflowOnXRejected)
{
    GridSampleDav5162CompileInfo compileInfo;
    // H * W = 1.6e9 fits in INT32_MAX, but the x element index reaches 2 * 2 * 40000 * 40000 = 6.4e9.
    auto tilingContextPara = MakeGridSamplePara({2, 2, 40000, 40000}, {2, 2, 2, 2}, {2, 2, 2, 2}, ge::DT_FLOAT,
                                                "bilinear", "zeros", true, false, 0, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(GridSampleDav5162Tiling, 2dIndexRangeOverflowOnGridRejected)
{
    GridSampleDav5162CompileInfo compileInfo;
    // x stays small, while the grid element index reaches 2 * 40000 * 40000 * 2 = 6.4e9.
    auto tilingContextPara = MakeGridSamplePara({2, 1, 2, 2}, {2, 40000, 40000, 2}, {2, 1, 40000, 40000}, ge::DT_FLOAT,
                                                "bilinear", "zeros", true, false, 0, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(GridSampleDav5162Tiling, ubSizeAtReserveRejected)
{
    GridSampleDav5162CompileInfo compileInfo = {1, 8192, true};
    auto tilingContextPara = MakeGridSamplePara({2, 2, 4, 4}, {2, 2, 2, 2}, {2, 2, 2, 2}, ge::DT_FLOAT, "bilinear",
                                                "zeros", true, false, 0, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(GridSampleDav5162Tiling, ubSizeZeroRejected)
{
    GridSampleDav5162CompileInfo compileInfo = {1, 0, true};
    auto tilingContextPara = MakeGridSamplePara({2, 2, 4, 4}, {2, 2, 2, 2}, {2, 2, 2, 2}, ge::DT_FLOAT, "bilinear",
                                                "zeros", true, false, 0, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(GridSampleDav5162Tiling, bilinearChannelFirstRegBaseSelectsSimdTemplate)
{
    // regBase + bilinear + channel_first is the template hand-off case: on Ascend5162A GridSampleTiling
    // stays capable (key 50000) instead of passing ownership to GridSampleArch35Tiling.
    GridSampleDav5162CompileInfo compileInfo = {1, 122880, true};
    auto tilingContextPara = MakeGridSamplePara({2, 2, 4, 4}, {2, 2, 2, 2}, {2, 2, 2, 2}, ge::DT_FLOAT, "bilinear",
                                                "zeros", true, false, 0, &compileInfo, "Ascend5162A");
    ExpectDav5162Tiling(tilingContextPara, 50000, "1 2 2 0 4 4 0 2 2 0 0 1 0 1 0 0 0 ", {16777216});
}

TEST(GridSampleDav5162Arch35, arch35IsCapableRejectsDav5162)
{
    GridSampleArch35TilingAccess arch35Tiling(nullptr);
    EXPECT_FALSE(arch35Tiling.IsCapableWithDav5162(true));
    EXPECT_TRUE(arch35Tiling.IsCapableWithDav5162(false));
}
