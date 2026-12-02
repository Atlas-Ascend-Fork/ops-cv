/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_sync_resize_bilinear_v2_grad_tiling.cpp
 * \brief Tiling UT；期望数据按int64 token序列化，两个缩放float共用一个token。
 */

#include <iostream>
#include <limits>
#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class SyncResizeBilinearV2GradTiling : public testing::Test {
public:
    // ContextBuilder要求非空存储，即使tiling不读取compileInfo。
    uint8_t unusedCompileInfo = 0;

    static void SetUpTestCase() { cout << "SyncResizeBilinearV2GradTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "SyncResizeBilinearV2GradTiling TearDown" << endl; }
};

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case01_basic_nchw)
{
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &unusedCompileInfo, "Ascend950PR");
    // 上采样可分离形态：numGroups=1<coreNum，MC 路径胜出（溢出防护 2^-7/2^7）
    uint64_t expectTilingKey = 1;
    string expectTilingData = "2 3 4 5 8 10 4827858801547804672 0 0 4 8 0 5 10 5 24 32 10 1 128 1 0 0 3 0 ";
    vector<size_t> expectWorkspaces = {421120};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case02_nhwc_half_pixel_sync)
{
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 7, 10, 3}, {2, 7, 10, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2, 5, 5, 3}, {2, 5, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{2, 5, 5, 3}, {2, 5, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            gert::TilingContextPara::OpAttr("size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({7, 10})),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({5, 5})),
            gert::TilingContextPara::OpAttr("src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(1)),
            gert::TilingContextPara::OpAttr("dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(2)),
            gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
        },
        &unusedCompileInfo, "Ascend950PR");
    // NHWC + half_pixel + Sync 裁剪偏移：numGroups=1<coreNum，MC 路径胜出（溢出防护 2^-7/2^7）
    uint64_t expectTilingKey = 1;
    string expectTilingData = "2 3 5 5 7 10 4827858801547804672 1 -2 10 14 -5 10 20 15 10 32 30 1 32 1 0 0 4 0 ";
    vector<size_t> expectWorkspaces = {175616};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case03_align_corners)
{
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{1, 4, 16, 16}, {1, 4, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{1, 4, 8, 8}, {1, 4, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{1, 4, 8, 8}, {1, 4, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            gert::TilingContextPara::OpAttr("size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({16, 16})),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 8})),
            gert::TilingContextPara::OpAttr("src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)),
            gert::TilingContextPara::OpAttr("dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)),
            gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
        },
        &unusedCompileInfo, "Ascend950PR");
    // align_corners 上采样：numGroups=8<coreNum，MC 路径胜出（溢出防护 2^-7/2^7）
    uint64_t expectTilingKey = 1;
    string expectTilingData = "1 4 8 8 16 16 4827858801547804672 0 0 7 15 0 7 15 8 32 4 16 1 128 1 0 0 7 0 ";
    vector<size_t> expectWorkspaces = {561408};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case04_degenerate_h1_equal_1)
{
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{1, 2, 1, 10}, {1, 2, 1, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{1, 2, 4, 5}, {1, 2, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{1, 2, 4, 5}, {1, 2, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &unusedCompileInfo, "Ascend950PR");
    // H1 = 1 < 2：H轴有理映射退化为 step=0 den=1；H 稀疏触发 Form-X（spPath=1，无 workspace）
    uint64_t expectTilingKey = 1;
    string expectTilingData = "1 2 4 5 1 10 4719772410516078592 0 0 0 1 0 5 10 5 8 32 10 0 0 0 1 0 0 0 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case05_dtype_mismatch)
{
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                  {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &unusedCompileInfo, "Ascend950PR");
    // grads为float16时不支持（仅实现float32，与canndev内置原型对齐），应失败
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case06_align_and_half_pixel_conflict)
{
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
        },
        &unusedCompileInfo, "Ascend950PR");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case07_size_attr_mismatch)
{
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            gert::TilingContextPara::OpAttr("size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 11})),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({4, 5})),
        },
        &unusedCompileInfo, "Ascend950PR");
    // size属性与grads空间维不一致，应失败
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case08_ori_image_size_attr_mismatch)
{
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            gert::TilingContextPara::OpAttr("size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({8, 10})),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({4, 6})),
        },
        &unusedCompileInfo, "Ascend950PR");
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case09_nc_dim_mismatch)
{
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{2, 3, 8, 10}, {2, 3, 8, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2, 4, 4, 5}, {2, 4, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{2, 4, 4, 5}, {2, 4, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &unusedCompileInfo, "Ascend950PR");
    // grads与y的C维不一致，应失败
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SyncResizeBilinearV2GradTiling, sync_resize_bilinear_v2_grad_tiling_case10_small_output_identity)
{
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2Grad",
                                              {
                                                  {{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {
                                                  {{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              {}, &unusedCompileInfo, "Ascend950PR");
    // 恒等缩放：行组路径（numGroups=1）胜出，无 workspace（溢出防护 2^-3/2^3）
    uint64_t expectTilingKey = 1;
    string expectTilingData = "1 1 2 2 2 2 4683743613505503232 0 0 2 2 0 2 2 2 2 16 2 0 0 0 0 0 1 0 ";
    vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

namespace {
gert::TilingContextPara MakeCoordinateContext(void* compileInfo, const std::vector<int64_t>& size,
                                              const std::vector<int64_t>& oriImageSize, int64_t srcStartW = 0,
                                              int64_t dstStartW = 0, bool alignCorners = false, bool halfPixel = false,
                                              int64_t desW = 2)
{
    return gert::TilingContextPara(
        "SyncResizeBilinearV2Grad",
        {
            {{{1, 1, 2, desW}, {1, 1, 2, desW}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {{{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {
            gert::TilingContextPara::OpAttr("size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(size)),
            gert::TilingContextPara::OpAttr("ori_image_size",
                                            Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(oriImageSize)),
            gert::TilingContextPara::OpAttr("src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(srcStartW)),
            gert::TilingContextPara::OpAttr("dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(dstStartW)),
            gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(alignCorners)),
            gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(halfPixel)),
        },
        compileInfo, "Ascend950PR");
}
} // namespace

TEST_F(SyncResizeBilinearV2GradTiling, optional_size_lists)
{
    struct ListCase {
        std::vector<int64_t> size;
        std::vector<int64_t> oriImageSize;
        ge::graphStatus expected;
    };
    const std::vector<ListCase> cases = {
        {{}, {}, ge::GRAPH_SUCCESS},         {{}, {2, 2}, ge::GRAPH_SUCCESS},   {{2, 2}, {}, ge::GRAPH_SUCCESS},
        {{2, 2}, {2, 2}, ge::GRAPH_SUCCESS}, {{2}, {}, ge::GRAPH_FAILED},       {{}, {2}, ge::GRAPH_FAILED},
        {{2, 2, 2}, {}, ge::GRAPH_FAILED},   {{}, {2, 2, 2}, ge::GRAPH_FAILED}, {{2, 3}, {}, ge::GRAPH_FAILED},
        {{}, {2, 3}, ge::GRAPH_FAILED},
    };
    const string expectedData = "1 1 2 2 2 2 4683743613505503232 0 0 2 2 0 2 2 2 2 16 2 0 0 0 0 0 1 0 ";
    for (size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        auto context = MakeCoordinateContext(&unusedCompileInfo, cases[i].size, cases[i].oriImageSize);
        ExecuteTestCase(context, cases[i].expected, 1, expectedData, {0});
    }
}

TEST_F(SyncResizeBilinearV2GradTiling, rejects_unrepresentable_crop_coordinates)
{
    constexpr int64_t MAX_OFFSET = std::numeric_limits<int64_t>::max();
    constexpr int64_t MIN_OFFSET = std::numeric_limits<int64_t>::min();
    struct OffsetCase {
        int64_t src;
        int64_t dst;
        bool align;
        bool half;
    };
    const std::vector<OffsetCase> cases = {
        {0, int64_t(1) << 62, false, true},
        {0, MAX_OFFSET, false, false},
        {MAX_OFFSET, 0, false, false},
        {MIN_OFFSET, 0, false, true},
        {0, MIN_OFFSET, false, false},
        {MIN_OFFSET, MAX_OFFSET, true, false},
        // base 可表示，但最后一个 base+i*step 超界。
        {0, MAX_OFFSET / 2, false, false},
        // base 与最后一个采样点可表示，但反推扫描起点的 diff 超界。
        {0, MIN_OFFSET / 2, false, false},
        {MIN_OFFSET, MAX_OFFSET, false, true},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& c = cases[i];
        auto context = MakeCoordinateContext(&unusedCompileInfo, {2, 2}, {2, 2}, c.src, c.dst, c.align, c.half);
        ExecuteTestCase(context, ge::GRAPH_FAILED);
    }
}

TEST_F(SyncResizeBilinearV2GradTiling, preserves_representable_crop_coordinates)
{
    constexpr int64_t MAX_OFFSET = std::numeric_limits<int64_t>::max();
    constexpr int64_t MIN_OFFSET = std::numeric_limits<int64_t>::min();
    struct OffsetCase {
        int64_t src;
        int64_t dst;
        bool align;
        bool half;
        int64_t desW;
        int64_t expectedBase;
    };
    const std::vector<OffsetCase> cases = {
        {0, 0, false, false, 2, 0},
        {1, 2, false, true, 2, 4},
        {2, 1, false, false, 2, -2},
        {-2, -1, true, false, 2, 1},
        // 大偏移相消后坐标合法，不应按局部图像宽度限制全局偏移。
        {MAX_OFFSET, MAX_OFFSET, false, true, 2, 0},
        {MIN_OFFSET, MIN_OFFSET, false, false, 2, 0},
        {0, MAX_OFFSET / 2 - 1, false, false, 2, MAX_OFFSET - 3},
        {0, MIN_OFFSET / 2 + 2, false, false, 2, MIN_OFFSET + 4},
        // desSize<2 时偏移不参与该轴映射。
        {MIN_OFFSET, MAX_OFFSET, false, true, 1, 0},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        SCOPED_TRACE(i);
        const auto& c = cases[i];
        auto context = MakeCoordinateContext(&unusedCompileInfo, {2, c.desW}, {2, 2}, c.src, c.dst, c.align, c.half,
                                             c.desW);
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(context, info));
        // 序列化布局中 W 轴 numBase 位于第 11 个 int64 token（从 0 开始）。
        constexpr size_t NUM_BASE_W_INDEX = 11;
        ASSERT_GE(info.tilingDataSize, (NUM_BASE_W_INDEX + 1) * sizeof(int64_t));
        int64_t actualBase = 0;
        std::memcpy(&actualBase, info.tilingData.get() + NUM_BASE_W_INDEX * sizeof(int64_t), sizeof(actualBase));
        EXPECT_EQ(actualBase, c.expectedBase);
    }
}

TEST_F(SyncResizeBilinearV2GradTiling, form_t_coordinate_precision_gate)
{
    struct HeightCase {
        int64_t originalHeight;
        bool alignCorners;
        bool halfPixel;
        bool expectFormT;
    };
    // H1=999: largest H0 below the FP32 integer-coordinate limit, then H0+1.
    // The final case reproduces loss in capH - (capH - numH) despite small numH.
    const std::vector<HeightCase> cases = {
        {3000, false, false, true}, {16795, false, false, true},  {16796, false, false, false},
        {16811, true, false, true}, {16812, true, false, false},  {8398, false, true, true},
        {8399, false, true, false}, {20001, false, false, false},
    };
    constexpr size_t SP_PATH_INDEX = 21;
    constexpr int64_t FORM_T_PATH = 5;
    constexpr int64_t DEFAULT_PATH = 0;
    for (const auto& c : cases) {
        SCOPED_TRACE(c.originalHeight);
        gert::TilingContextPara context(
            "SyncResizeBilinearV2Grad",
            {{{{2, 1, 999, 1}, {2, 1, 999, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
             {{{2, 1, c.originalHeight, 1}, {2, 1, c.originalHeight, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
            {{{{2, 1, c.originalHeight, 1}, {2, 1, c.originalHeight, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
            {
                gert::TilingContextPara::OpAttr("size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({999, 1})),
                gert::TilingContextPara::OpAttr(
                    "ori_image_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({c.originalHeight, 1})),
                gert::TilingContextPara::OpAttr("src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)),
                gert::TilingContextPara::OpAttr("dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)),
                gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(c.alignCorners)),
                gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(c.halfPixel)),
            },
            &unusedCompileInfo, "Ascend950PR");
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(context, info));
        ASSERT_GE(info.tilingDataSize, (SP_PATH_INDEX + 1) * sizeof(int64_t));
        int64_t spPath = -1;
        std::memcpy(&spPath, info.tilingData.get() + SP_PATH_INDEX * sizeof(int64_t), sizeof(spPath));
        EXPECT_EQ(spPath, c.expectFormT ? FORM_T_PATH : DEFAULT_PATH);
    }
}

TEST_F(SyncResizeBilinearV2GradTiling, form_z_load_window_size_gate)
{
    struct ShapeCase {
        int64_t batch;
        int64_t channels;
        int64_t height;
        int64_t width;
        bool expectFormZ;
    };
    const std::vector<ShapeCase> cases = {
        {1, 1, 1, 128, false},                        // smallest Form-Z input
        {1, 1, 1, 896, false}, {1, 1, 3, 341, false}, // 1023 elements
        {1, 1, 2, 512, true},                         // 1024 elements
        {1, 1, 5, 205, true},                         // 1025 elements; non-aligned end
        {2, 1, 1, 512, true},                         // full window can span batches
        {1, 2, 1, 512, true},                         // or NCHW channels
    };
    constexpr size_t SP_PATH_INDEX = 21;
    constexpr int64_t FORM_Z_PATH = 4;
    constexpr int64_t OUTPUT_HEIGHT = 16;
    for (const auto format : {ge::FORMAT_NCHW, ge::FORMAT_NHWC}) {
        for (const auto& c : cases) {
            if (format == ge::FORMAT_NHWC && c.channels != 1) {
                continue;
            }
            SCOPED_TRACE(testing::Message() << "format=" << format << " N=" << c.batch << " C=" << c.channels
                                            << " H1=" << c.height << " W1=" << c.width);
            const gert::Shape gradsShape = format == ge::FORMAT_NCHW ?
                                               gert::Shape{c.batch, c.channels, c.height, c.width} :
                                               gert::Shape{c.batch, c.height, c.width, c.channels};
            const gert::Shape outputShape = format == ge::FORMAT_NCHW ?
                                                gert::Shape{c.batch, c.channels, OUTPUT_HEIGHT, 1} :
                                                gert::Shape{c.batch, OUTPUT_HEIGHT, 1, c.channels};
            gert::StorageShape gradsStorage;
            gradsStorage.MutableOriginShape() = gradsShape;
            gradsStorage.MutableStorageShape() = gradsShape;
            gert::StorageShape outputStorage;
            outputStorage.MutableOriginShape() = outputShape;
            outputStorage.MutableStorageShape() = outputShape;
            gert::TilingContextPara context(
                "SyncResizeBilinearV2Grad",
                {{gradsStorage, ge::DT_FLOAT, format}, {outputStorage, ge::DT_FLOAT, format}},
                {{outputStorage, ge::DT_FLOAT, format}}, {}, &unusedCompileInfo, "Ascend950PR");
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(context, info));
            ASSERT_GE(info.tilingDataSize, (SP_PATH_INDEX + 1) * sizeof(int64_t));
            int64_t spPath = -1;
            std::memcpy(&spPath, info.tilingData.get() + SP_PATH_INDEX * sizeof(int64_t), sizeof(spPath));
            if (c.expectFormZ) {
                EXPECT_EQ(spPath, FORM_Z_PATH);
            } else {
                EXPECT_NE(spPath, FORM_Z_PATH);
            }
        }
    }
}
