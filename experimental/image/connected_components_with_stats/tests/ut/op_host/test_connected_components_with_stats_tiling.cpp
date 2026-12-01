/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <array>
#include "tiling_case_executor.h"
#include "../../../op_kernel/connected_components_with_stats_tiling_data.h"
namespace {
// ASCENDC_TPL_UI_LIST encodes mode7 at index7; parameter values
// and encoded keys differ when mode6 is absent from the declaration.
constexpr uint64_t CC_LINE_TILING_KEY = 7;
// The CANN context builder requires a non-null compile-info address even when
// this operator does not consume compile-time fields.
uint8_t compileInfo = 0;
gert::TilingContextPara MakeCase(int64_t h = 65, int64_t w = 67, int64_t conn = 8)
{
    const int64_t c = 1 + (conn == 4 ? (h * w + 1) / 2 : ((h + 1) / 2) * ((w + 1) / 2));
    return gert::TilingContextPara(
        "ConnectedComponentsWithStats", {{{{h, w}, {h, w}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {{{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{h, w}, {h, w}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{c, 5}, {c, 5}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{c, 2}, {c, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("connectivity", Ops::Cv::AnyValue::CreateFrom<int64_t>(conn))}, &compileInfo,
        "Ascend910B", 40, 196608);
}
} // namespace
TEST(CcStatsTiling, SingleCoreSmall)
{
    auto c = MakeCase(3, 3);
    TilingInfo t;
    ASSERT_TRUE(ExecuteTiling(c, t));
    EXPECT_EQ(t.blockNum, 1);
    EXPECT_EQ(t.tilingKey, 5);
    ASSERT_EQ(t.tilingDataSize, sizeof(ConnectedComponentsWithStatsTilingData));
    auto* data = reinterpret_cast<ConnectedComponentsWithStatsTilingData*>(t.tilingData.get());
    EXPECT_EQ(data->height, 3);
    EXPECT_EQ(data->width, 3);
    EXPECT_EQ(data->capacity, 5);
}
TEST(CcStatsTiling, RejectZeroAivCores)
{
    for (const auto& dims : {std::array<int64_t, 2>{3, 3}, {1, 1024}, {512, 512}}) {
        auto c = MakeCase(dims[0], dims[1]);
        c.coreNum_ = 0;
        TilingInfo t;
        EXPECT_FALSE(ExecuteTiling(c, t));
    }
}
TEST(CcStatsTiling, MultiCoreCapped)
{
    auto c = MakeCase();
    TilingInfo t;
    ASSERT_TRUE(ExecuteTiling(c, t));
    EXPECT_EQ(t.blockNum, 32);
}
TEST(CcStatsTiling, ShortHeightCapsCores)
{
    auto c = MakeCase(2, 4096);
    TilingInfo t;
    ASSERT_TRUE(ExecuteTiling(c, t));
    EXPECT_EQ(t.blockNum, 1);
}
TEST(CcStatsTiling, LargestShapeWorkspace)
{
    auto c = MakeCase(4096, 4096);
    TilingInfo t;
    ASSERT_TRUE(ExecuteTiling(c, t));
    EXPECT_EQ(t.blockNum, 40);
    ASSERT_EQ(t.workspaceSizes.size(), 1);
    EXPECT_EQ(t.workspaceSizes[0], 16LL * 1024 * 1024 + CC_CONTROL_BYTES + 8192LL * 64 + 8192LL * (528 * 44 + 5120));
}
TEST(CcStatsTiling, RejectEmpty)
{
    auto c = MakeCase(0, 9);
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectOversized)
{
    auto c = MakeCase(4097, 9);
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectUnresolvedShape)
{
    auto c = MakeCase(-1, 9);
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectConnectivity)
{
    auto c = MakeCase(9, 9, 6);
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectWrongInputType)
{
    auto c = MakeCase();
    c.inputTensorDesc_[0].dtype_ = ge::DT_FLOAT;
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectWrongInputFormat)
{
    auto c = MakeCase();
    c.inputTensorDesc_[0].storageFormat_ = ge::FORMAT_NCHW;
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectWrongOutputType)
{
    auto c = MakeCase();
    c.outputTensorDesc_[3].dtype_ = ge::DT_FLOAT16;
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectWrongOutputFormat)
{
    auto c = MakeCase();
    c.outputTensorDesc_[2].storageFormat_ = ge::FORMAT_NCHW;
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectInsufficientCapacity)
{
    auto c = MakeCase();
    c.outputTensorDesc_[2].shape_ = gert::StorageShape({{1, 5}, {1, 5}});
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectWrongLabelShape)
{
    auto c = MakeCase();
    c.outputTensorDesc_[1].shape_ = gert::StorageShape({{67, 65}, {67, 65}});
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectSmallUb)
{
    auto c = MakeCase(4096, 4096);
    c.ubSize_ = 32768;
    ExecuteTestCase(c);
}
TEST(CcStatsTiling, RejectRankThree)
{
    auto c = MakeCase();
    c.inputTensorDesc_[0].shape_ = gert::StorageShape({{1, 65, 67}, {1, 65, 67}});
    ExecuteTestCase(c);
}

TEST(CcStatsTiling, FourConnectivityCapacity)
{
    auto c = MakeCase(4096, 4096, 4);
    TilingInfo t;
    ASSERT_TRUE(ExecuteTiling(c, t));
    auto* data = reinterpret_cast<ConnectedComponentsWithStatsTilingData*>(t.tilingData.get());
    EXPECT_EQ(data->connectivity, 4);
    EXPECT_EQ(data->capacity, 8388609);
    EXPECT_EQ(t.blockNum, 40);
    ASSERT_EQ(t.workspaceSizes.size(), 1);
    EXPECT_EQ(t.workspaceSizes[0], 16LL * 1024 * 1024 + CC_CONTROL_BYTES + 8192LL * 64 + 8192LL * 1040 * 44);
}
TEST(CcStatsTiling, OddHeightPairCapsCores)
{
    auto c = MakeCase(3, 4096);
    TilingInfo t;
    ASSERT_TRUE(ExecuteTiling(c, t));
    EXPECT_EQ(t.blockNum, 2);
}

TEST(CcStatsTiling, GeometryAndParentsUseSeparateCacheLinesForOddRows)
{
    auto c = MakeCase(65, 67, 4);
    TilingInfo t;
    ASSERT_TRUE(ExecuteTiling(c, t));
    // ceil(67/2)=34 parents, rounded to 48 to avoid cross-core cache-line writes.
    EXPECT_EQ(t.workspaceSizes[0], 16LL * 1024 * 1024 + CC_CONTROL_BYTES + 65LL * 64 + CC_ROW_NODE_PREFIX_BYTES +
                                       (65LL * 48 + 1) * sizeof(CcRowNode) + 65LL * 48 * 8);
}

TEST(CcStatsTiling, DynamicTileWorkspaceAtLoadBalanceBoundary)
{
    const int64_t shapes[][2] = {{512, 512}, {288, 1024}};
    for (const auto& shape : shapes) {
        for (int64_t conn : {4, 8}) {
            auto c = MakeCase(shape[0], shape[1], conn);
            TilingInfo t;
            ASSERT_TRUE(ExecuteTiling(c, t));
            ASSERT_EQ(t.blockNum, 40);
            // 512 square: max4*2048 ->7*1024 pixels, so choose16. 288x1024:
            // max4*2048 ->8*1024 has no improvement, so retain32.
            const uint64_t tiles = shape[0] == 512 ? 256 : 144;
            const uint64_t stride = shape[0] == 512 ? (conn == 4 ? 528 : 272) : (conn == 4 ? 1040 : 528);
            EXPECT_EQ(t.workspaceSizes[0], 16ULL * 1024 * 1024 + CC_CONTROL_BYTES + tiles * 64 + tiles * stride * 44);
        }
    }
}

TEST(CcStatsTiling, PartialColumnsDoNotJustifySmallerTiles)
{
    for (int64_t conn : {4, 8}) {
        auto c = MakeCase(129, 2049, conn);
        TilingInfo t;
        ASSERT_TRUE(ExecuteTiling(c, t));
        auto* data = reinterpret_cast<ConnectedComponentsWithStatsTilingData*>(t.tilingData.get());
        EXPECT_EQ(data->tileHeight, 32);
        // The busiest valid area is8224 vs8192: far less than12.5% reduction.
        const uint64_t stride = conn == 4 ? 1040 : 528;
        EXPECT_EQ(t.workspaceSizes[0], 16ULL * 1024 * 1024 + CC_CONTROL_BYTES + 165ULL * 64 + 165ULL * stride * 44);
    }
}

TEST(CcStatsTiling, ParallelLineHasMultipleCores)
{
    for (int64_t conn : {4, 8})
        for (int64_t length : {256, 1024, 4096})
            for (bool vertical : {false, true}) {
                auto c = MakeCase(vertical ? length : 1, vertical ? 1 : length, conn);
                TilingInfo t;
                ASSERT_TRUE(ExecuteTiling(c, t));
                EXPECT_EQ(t.blockNum, length < 4096 ? 16 : 32);
            }
}

TEST(CcStatsTiling, SmallImageParallelCrossover)
{
    auto c = MakeCase(32, 32, 4);
    TilingInfo t;
    ASSERT_TRUE(ExecuteTiling(c, t));
    EXPECT_EQ(t.blockNum, 16);
}

TEST(CcStatsTiling, RegisteredKernelModesFollowGeometryAndConnectivity)
{
    for (int64_t conn : {4, 8}) {
        for (int64_t h : {512, 1024}) {
            auto c = MakeCase(h, h, conn);
            TilingInfo t;
            ASSERT_TRUE(ExecuteTiling(c, t));
            EXPECT_EQ(t.tilingKey, conn == 8 && h == 1024 ? 6 : (conn == 4 ? 0 : 2) + (h == 512 ? 1 : 2));
        }
    }
}

TEST(CcStatsTiling, StripeOnlyModesFollowConnectivity)
{
    for (int64_t conn : {4, 8})
        for (auto shape : {std::array<int64_t, 2>{1, 4096}, {4096, 1}, {256, 256}}) {
            auto c = MakeCase(shape[0], shape[1], conn);
            TilingInfo t;
            ASSERT_TRUE(ExecuteTiling(c, t));
            const bool line = (shape[0] == 1 || shape[1] == 1) && shape[0] * shape[1] >= 256;
            EXPECT_EQ(t.tilingKey, line ? CC_LINE_TILING_KEY : (conn == 4 ? 0 : 5));
        }
}

TEST(CcStatsTiling, StaticMatrixModesMatchExactSizeGate)
{
    for (int64_t conn : {4, 8})
        for (auto shape : {std::array<int64_t, 2>{1023, 1025}, {1024, 1024}, {512, 2047}, {512, 2048}}) {
            auto c = MakeCase(shape[0], shape[1], conn);
            TilingInfo t;
            ASSERT_TRUE(ExecuteTiling(c, t));
            auto* data = reinterpret_cast<ConnectedComponentsWithStatsTilingData*>(t.tilingData.get());
            const bool matrix = conn == 8 && shape[0] * shape[1] >= 1048576 && data->tileHeight == 32;
            EXPECT_EQ(t.tilingKey == 6, matrix);
        }
}

TEST(CcStatsTiling, DedicatedLineModeBothAxesAndConnectivities)
{
    for (int64_t conn : {4, 8})
        for (int64_t length : {256, 257, 4095, 4096})
            for (bool vertical : {false, true}) {
                auto c = MakeCase(vertical ? length : 1, vertical ? 1 : length, conn);
                TilingInfo t;
                ASSERT_TRUE(ExecuteTiling(c, t));
                EXPECT_EQ(t.tilingKey, CC_LINE_TILING_KEY);
            }
}
TEST(CcStatsTiling, TinyAndTwoDimensionalInputsAvoidLineMode)
{
    for (int64_t conn : {4, 8})
        for (auto shape : {std::array<int64_t, 2>{1, 1}, {1, 255}, {255, 1}, {2, 128}, {128, 2}}) {
            auto c = MakeCase(shape[0], shape[1], conn);
            TilingInfo t;
            ASSERT_TRUE(ExecuteTiling(c, t));
            EXPECT_EQ(t.tilingKey, conn == 4 ? 0 : 5);
        }
}

TEST(CcStatsTiling, ExactUsableUbBoundary)
{
    // CANN9.1's PlatformAscendC reports raw UB minus256 reserved bytes.
    const uint64_t required = 8192 + 12 * 4096 + 32 * 256 + 3 * (16 * 32) + CC_STATS_BATCH * 28 + 8192;
    for (int64_t conn : {4, 8}) {
        auto c = MakeCase(4096, 4096, conn);
        c.ubSize_ = required + 256;
        TilingInfo t;
        ASSERT_TRUE(ExecuteTiling(c, t));
    }
}
TEST(CcStatsTiling, RejectOneByteBelowUsableUbBoundary)
{
    const uint64_t required = 8192 + 12 * 4096 + 32 * 256 + 3 * (16 * 32) + CC_STATS_BATCH * 28 + 8192;
    for (int64_t conn : {4, 8}) {
        auto c = MakeCase(4096, 4096, conn);
        c.ubSize_ = required + 255;
        ExecuteTestCase(c);
    }
}
