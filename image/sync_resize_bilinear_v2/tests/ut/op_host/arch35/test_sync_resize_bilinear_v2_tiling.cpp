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
 * \file test_sync_resize_bilinear_v2_tiling.cpp
 * \brief sync_resize_bilinear_v2 tiling UT（arch35）
 *
 * TilingData 共 28 个字段：25 个 int64 + 相邻打包的两个 float（scaleW/scaleH）+
 * 末尾 int64 ubHWFactor，序列化后按 int64 视图打印为 27 个十进制 token（空格分隔、
 * 结尾带空格）。其中 scaleW/scaleH 打包 token 为小端序内存视图，直接取真实运行
 * 输出校准，不手工换算。
 *
 * 属性按索引读取（与 op_def 一致）：0=ori_image_size 1=split_size 2=src_start_w
 * 3=dst_start_w 4=align_corners 5=half_pixel_centers。
 * 警示：属性顺序必须与 op_def 属性序一致（sync_resize_bilinear_v2_def.cpp），
 * tiling 侧 GetAttrPointer 按索引取值，顺序错位将整体读错属性。
 */

#include "../../../../op_host/arch35/sync_resize_bilinear_v2_tiling_arch35.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

namespace {
// 按 op_def 属性序（与 tiling 读取索引一致）构造 6 个属性：
// 0=ori_image_size(ListInt) 1=split_size(ListInt) 2=src_start_w(int64)
// 3=dst_start_w(int64) 4=align_corners(bool) 5=half_pixel_centers(bool)。
// ori_image_size 传空列表：tiling 侧 oriValid_ 为 false；sizeValid_ 由 size 输入张量
// 数据决定（SetGlobalSize，shape==2 且 dtype==int32 且 data 非空才置 true），与
// split_size 属性无关。二者无效时 scale 回退用本地 lenSrc/lenDes 计算，与无 sync 语义
// 时一致。
std::vector<gert::TilingContextPara::OpAttr> MakeAttrs(bool alignCorners, bool halfPixelCenters, int64_t srcStartW = 0,
                                                       int64_t dstStartW = 0,
                                                       const std::vector<int64_t>& oriImageSize = {},
                                                       const std::vector<int64_t>& splitSize = {})
{
    return {
        gert::TilingContextPara::OpAttr("ori_image_size",
                                        Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(oriImageSize)),
        gert::TilingContextPara::OpAttr("split_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(splitSize)),
        gert::TilingContextPara::OpAttr("src_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(srcStartW)),
        gert::TilingContextPara::OpAttr("dst_start_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(dstStartW)),
        gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(alignCorners)),
        gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(halfPixelCenters)),
    };
}
} // namespace

class SyncResizeBilinearV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SyncResizeBilinearV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SyncResizeBilinearV2Tiling TearDown" << std::endl; }
};

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case01)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 30001;
    string expectTilingData = "30001 64 221184 0 0 2 256 12 12 18 18 2 18 18 256 324 2 18 18 256 2592 0 0 0 1 "
                              "4551638025887197867 324 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case02)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{2, 256, 128, 128}, {2, 256, 128, 128}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2, 256, 192, 192}, {2, 256, 192, 192}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        MakeAttrs(true, false), &compileInfo);
    uint64_t expectTilingKey = 30001;
    string expectTilingData = "30001 64 221184 1 0 2 256 128 128 192 192 2 192 192 256 36864 2 192 192 256 294912 0 "
                              "0 0 1 4551512269244741707 36864 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case03)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{2, 128, 128, 256}, {2, 128, 128, 256}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2, 64, 64, 256}, {2, 64, 64, 256}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 40001;
    string expectTilingData = "40001 64 221184 0 0 2 256 128 128 64 64 1 2 64 256 4096 1 1 64 256 0 0 0 0 256 "
                              "4611686019501129728 4096 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case04)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{2, 128, 128, 256}, {2, 128, 128, 256}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2, 192, 192, 256}, {2, 192, 192, 256}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        MakeAttrs(true, false), &compileInfo);
    uint64_t expectTilingKey = 30000;
    string expectTilingData = "30000 64 221184 1 0 2 256 128 128 192 192 2 192 192 256 36864 2 192 192 256 294912 0 "
                              "0 0 256 4551512269244741707 36864 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case05)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{128, 14, 16, 256}, {128, 14, 16, 256}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{128, 5, 8, 256}, {128, 5, 8, 256}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        MakeAttrs(false, true), &compileInfo);
    // scaleH=2.8/scaleW=2.0 均 >= 2.0，当前 tiling 路由为 C_PARALLEL(10000)
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "10000 40 221184 0 1 128 256 14 16 5 8 128 5 8 256 1 21 5 8 256 0 0 0 0 256 "
                              "4626097537449721856 40 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case06)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{10, 10, 10, 10}, {10, 10, 10, 10}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{10, 10, 64, 1024}, {10, 10, 64, 1024}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 30004;
    string expectTilingData = "30004 64 221184 0 0 10 10 10 10 64 1024 10 64 1024 10 65536 10 64 1024 10 1024 0 "
                              "0 0 1 4476578030615003136 65536 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case07)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 36, 15, 128}, {1, 36, 15, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 12, 5, 128}, {1, 12, 5, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, true), &compileInfo);
    uint64_t expectTilingKey = 40001;
    string expectTilingData = "40001 60 221184 0 1 1 128 36 15 12 5 1 1 1 128 60 215 1 1 128 0 0 0 0 128 "
                              "4629700418014806016 60 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case08)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 36, 15, 128}, {1, 36, 15, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 12, 5, 128}, {1, 12, 5, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 40001;
    string expectTilingData = "40001 60 221184 0 0 1 128 36 15 12 5 1 1 1 128 60 215 1 1 128 0 0 0 0 128 "
                              "4629700418014806016 60 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case09)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 36, 15, 128}, {1, 36, 15, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 12, 5, 128}, {1, 12, 5, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, true), &compileInfo);
    uint64_t expectTilingKey = 40001;
    string expectTilingData = "40001 60 221184 0 1 1 128 36 15 12 5 1 1 1 128 60 215 1 1 128 0 0 0 0 128 "
                              "4629700418014806016 60 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// API-3：NHWC C=33（非 8 元素对齐）POINT_COPY —— W 逐点路径（src_start_w=1 使 wAdjust_<0）
// 的 UB 目的偏移 widthIdx*cLength_ 非 32B 对齐；tiling 强制 ubWFactor=1（wLength_==1，
// 逐点 offset 恒 0），保证所有 DataCopyPad 的 UB 目的地址 32B 对齐。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_point_copy_c_unaligned)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 16, 16, 33}, {1, 16, 16, 33}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 16, 8, 33}, {1, 16, 8, 33}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false, 1, 0), &compileInfo);
    uint64_t expectTilingKey = 40001;
    string expectTilingData = "40001 64 221184 0 0 1 33 16 16 16 8 1 1 2 33 128 383 1 1 33 0 0 1 0 33 "
                              "4575657222482165760 128 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case10)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{190, 22, 79, 128}, {190, 22, 79, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{190, 13, 43, 128}, {190, 13, 43, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        MakeAttrs(false, true), &compileInfo);
    // scaleW=79/43≈1.84 < 2.0，不满足 C_PARALLEL 阈值，当前路由为 SIMT_NHWC(30000)；
    // dtype 收窄为 float32 后 SIMT 切分字段均为元素计数，不依赖 dtypeSize，期望串不变
    uint64_t expectTilingKey = 30000;
    string expectTilingData = "30000 64 221184 0 1 190 128 22 79 13 43 190 13 43 128 559 190 13 43 128 212420 0 0 "
                              "0 128 4600600236462385581 559 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case11)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 1, 64}, {1, 1, 1, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 59, 32, 64}, {1, 59, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(true, false), &compileInfo);
    uint64_t expectTilingKey = 40003;
    string expectTilingData = "40003 63 221184 1 0 1 64 1 1 59 32 1 59 32 64 30 1 59 32 64 0 0 0 0 64 0 30 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case12)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 11, 21}, {1, 1, 11, 21}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(true, false), &compileInfo);
    uint64_t expectTilingKey = 40002;
    string expectTilingData = "40002 58 221184 1 0 1 1 1 1 11 21 1 11 21 1 4 1 11 21 1 0 0 0 0 1 0 4 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case13)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 11, 21}, {1, 1, 11, 21}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, true), &compileInfo);
    // dtype 收窄为 float32 后 blockSingleN/blockSingleC 均不变（4B 仍未跨 32B 块），
    // 期望串与原 fp16 版本一致
    uint64_t expectTilingKey = 40002;
    string expectTilingData = "40002 58 221184 0 1 1 1 1 1 11 21 1 11 21 1 4 1 11 21 1 0 0 0 0 1 "
                              "4447918761839889457 4 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case14)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{12768, 10, 128, 256}, {12768, 10, 128, 256}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{12768, 10, 128, 1024}, {12768, 10, 128, 1024}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 30005;
    string expectTilingData = "30005 64 221184 0 0 12768 10 128 256 128 1024 12768 128 1024 10 131072 12768 128 1024 "
                              "10 2048 0 0 0 1 4575657222456999936 131072 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case15)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{12768, 128, 128, 256}, {12768, 128, 128, 256}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{12768, 192, 192, 256}, {12768, 192, 192, 256}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        MakeAttrs(true, false), &compileInfo);
    uint64_t expectTilingKey = 30002;
    string expectTilingData = "30002 64 221184 1 0 12768 256 128 128 192 192 12768 192 192 256 36864 12768 192 192 256 "
                              "1882718208 0 0 0 256 4551512269244741707 36864 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case16)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{3, 11, 21, 5}, {3, 11, 21, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{3, 11, 21, 5}, {3, 11, 21, 5}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    // ubCFactor = halfBlocks*32/dtypeSizeX = 3452*32/4 = 27616（DESIGN §3.10 保守 cap：
    // ubSizeEff = min(GetCoreMemSize(UB), 221184) = 221184 B → ubBlockNum = 6904、halfBlocks = 3452）
    uint64_t expectTilingKey = 40000;
    string expectTilingData = "40000 64 221184 0 0 3 5 11 21 11 21 3 11 21 5 231 3 11 21 27616 54 9 0 0 5 "
                              "4575657222473777152 231 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_case17)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 3, 3, 128}, {1, 3, 3, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 5, 5, 128}, {1, 5, 5, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    // scaleH=3/5=0.6 < 2.0，不满足 C_PARALLEL 阈值，当前路由为 SIMT_NHWC(30000)；
    // dtype 收窄为 float32 后 SIMT 切分字段均为元素计数，不依赖 dtypeSize，期望串不变
    uint64_t expectTilingKey = 30000;
    string expectTilingData = "30000 64 221184 0 0 1 128 3 3 5 5 1 5 5 128 25 1 5 5 128 50 0 0 0 128 "
                              "4546834186569882010 25 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// ------------------------- offset 覆盖用例（事项 3a） -------------------------

// all_copy + offset：等尺寸 NCHW（12x12 -> 12x12），src_start_w=2 / dst_start_w=5，
// 命中合并后的 ALL_COPY(40000)（offset 由 kernel 按 srcStartW/dstStartW 运行时分流；不再有独立 key）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_all_copy_offset)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 8, 12, 12}, {2, 8, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 12, 12}, {2, 8, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 2, 5), &compileInfo);
    uint64_t expectTilingKey = 40000;
    string expectTilingData = "40000 64 221184 0 0 2 8 12 12 12 12 2 12 12 8 144 2 12 12 27616 36 0 2 5 1 "
                              "4575657222473777152 144 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// all_copy 无 offset：同形状，start_w 缺省 0，命中 ALL_COPY(40000)
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_all_copy_no_offset)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 8, 12, 12}, {2, 8, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 8, 12, 12}, {2, 8, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 40000;
    string expectTilingData = "40000 64 221184 0 0 2 8 12 12 12 12 2 12 12 8 144 2 12 12 27616 36 0 0 0 1 "
                              "4575657222473777152 144 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// point_copy + offset：NHWC C=64 fp32（C*4=256>=128），整数 3 倍缩小（36->12；
// halfPixel=false 仅要求整数倍缩小，奇偶约束仅在 halfPixel=true 时有意义），
// src_start_w=1 / dst_start_w=4。
// 回归点：带 offset 仍为 POINT_COPY(40001)，不再拆出 40005。
// ubNFactor = vol4AxisC/(hFactor*wcLenAlign) = (3452*32/4)/192 = 143（DESIGN §3.10 保守 cap ubSizeEff=221184）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_point_copy_offset)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 36, 36, 64}, {1, 36, 36, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 12, 12, 64}, {1, 12, 12, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false, 1, 4), &compileInfo);
    uint64_t expectTilingKey = 40001;
    string expectTilingData = "40001 48 221184 0 0 1 64 36 36 12 12 1 1 3 64 144 143 1 3 64 0 0 1 4 64 "
                              "4629700418014806016 144 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// point_copy 无 offset：同形状，start_w 缺省 0，仍为 POINT_COPY(40001)。
// ubNFactor = 159（同 point_copy_offset，float32 按 4B 计）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_point_copy_no_offset)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 36, 36, 64}, {1, 36, 36, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 12, 12, 64}, {1, 12, 12, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 40001;
    string expectTilingData = "40001 48 221184 0 0 1 64 36 36 12 12 1 1 3 64 144 143 1 3 64 0 0 0 0 64 "
                              "4629700418014806016 144 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// simt + offset：NCHW 放大（12 -> 18，复制 case01 形状），src_start_w/dst_start_w 均非 0。
// key 不变仍为 SIMT_NCHW(30001)：offset 不应把 SIMT 场景误路由到 COPY 路径。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_simt_offset)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 1, 2), &compileInfo);
    uint64_t expectTilingKey = 30001;
    string expectTilingData = "30001 64 221184 0 0 2 256 12 12 18 18 2 18 18 256 324 2 18 18 256 2592 0 1 2 1 "
                              "4551638025887197867 324 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// c_parallel + offset：NHWC C=128 fp32（C*4>=128），scaleH/scaleW=2.5（>=2 且非整数），
// offset 非 0，命中 C_PARALLEL(10000)
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_c_parallel_offset)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 10, 25, 128}, {1, 10, 25, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 4, 10, 128}, {1, 4, 10, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false, 1, 1), &compileInfo);
    uint64_t expectTilingKey = 10000;
    string expectTilingData = "10000 40 221184 0 0 1 128 10 25 4 10 1 4 10 128 1 1 4 10 128 0 0 1 1 128 "
                              "4620693218757967872 40 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// broadcast + offset：NHWC srcH=srcW=1 -> dst 多点，dst_start_w=3，命中 NHWC_BROADCAST(40003)
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_broadcast_offset)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 1, 64}, {1, 1, 1, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 59, 32, 64}, {1, 59, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false, 0, 3), &compileInfo);
    uint64_t expectTilingKey = 40003;
    string expectTilingData = "40003 63 221184 0 0 1 64 1 1 59 32 1 59 32 64 30 1 59 32 64 0 0 0 3 64 "
                              "4362537728273809408 30 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// ------------- MatchTilingStrategyAndSetTilingKey 分支覆盖（迭代二 A2） -------------
// 本组用例聚焦 host 侧固定优先级互斥分发链（ALL_COPY → POINT_COPY → NCHW_BROADCAST →
// NHWC_BROADCAST → C_PARALLEL → SIMT）的分支选择，重点补齐 useIdx32 / needHWSplit /
// hwSizeThreshold 判定，以及 NCHW 兜底中尚未被既有用例覆盖的 SIMT_NCHW_IDX64(30003)。
// 由于超大 shape 序列化后的整数 token 断言脆弱、可读性差，本组仅断言 GRAPH_SUCCESS +
// tilingKey（tilingData 的逐字段一致性由前述 ExecuteTestCase 用例覆盖）。

// A2-1：NCHW 兜底 + useIdx32=false + needHWSplit=false -> SIMT_NCHW_IDX64(30003)。
// useIdx32：xShapeSize = 1*30000000*2*100 = 6.0e9 > UINT32_MAX -> false；
// needHWSplit：lenDesH*lenDesW = 1*50 = 50 < hwSizeThreshold(coreNum*512 = 32768) -> false。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_simt_nchw_idx64_no_hwsplit)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{1, 30000000, 2, 100}, {1, 30000000, 2, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{1, 30000000, 1, 50}, {1, 30000000, 1, 50}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 30003);
}

// A2-2：NCHW 兜底 needHWSplit 的 `xShapeSize != 1` 子条件为假 -> SIMT_NCHW(30001)。
// x 为单元素（shape [1,1,1,1]），即便 W/H 存在缩放也不做 HW 合轴；src 1x1 广播分支
// 因 lenDesH*lenDesW*4 = 16 < MIN_C_SIZE(128) 不成立，落到 NCHW 兜底。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_simt_nchw_xsize_one_no_hwsplit)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 30001);
}

// A2-3：NCHW useIdx32=true，lenDesH*lenDesW = 128*256 = 32768 < hwSizeThreshold
// (coreNum*1024 = 65536) -> needHWSplit=false -> SIMT_NCHW(30001)。
// 与 case06（lenDesH*lenDesW = 65536 恰好命中阈值 -> 30004）构成 idx32 阈值下界对照。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_simt_nchw_hw_thres_below_idx32)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{2, 256, 256, 512}, {2, 256, 256, 512}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2, 256, 128, 256}, {2, 256, 128, 256}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 30001);
}

// A2-4：NCHW useIdx32=false，lenDesH*lenDesW = 128*256 = 32768 恰好达到
// hwSizeThreshold(coreNum*512 = 32768) -> needHWSplit=true -> SIMT_HW_IDX64(30005)。
// useIdx32：xShapeSize = 1*40000*256*512 ≈ 5.24e9 > UINT32_MAX -> false。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_simt_hw_thres_at_idx64)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{1, 40000, 256, 512}, {1, 40000, 256, 512}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{1, 40000, 128, 256}, {1, 40000, 128, 256}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 30005);
}

// A2-5：NCHW useIdx32=false，lenDesH*lenDesW = 127*256 = 32512 < hwSizeThreshold
// (coreNum*512 = 32768) -> needHWSplit=false -> SIMT_NCHW_IDX64(30003)。
// 与 A2-4 构成 idx64 阈值下界/恰达的对照，避免仅凭 30003 单点判定。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_simt_hw_thres_below_idx64)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{1, 40000, 256, 512}, {1, 40000, 256, 512}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{1, 40000, 127, 256}, {1, 40000, 127, 256}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 30003);
}

// ------------------------- 失败路径用例 -------------------------

// 输入 3D：x/y 必须是 4D
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_tiling_case01)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 1}, {1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 空张量：输入 x 形状含 0 维
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_tiling_case02)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 0, 1}, {1, 1, 0, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// align_corners 与 half_pixel_centers 同时为 true
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_tiling_case03)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(true, true), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 输入 ND 格式与输出 NCHW 不一致
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_tiling_case04)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// ------------------------- sync 契约校验用例（CheckSyncContract） -------------------------
// CheckSyncContract（tiling_arch35.cpp）按序校验：ori 正值、size 正值、sizeH==lenDesH、
// src/dst_start_w 非负、srcStartW+lenSrcW<=oriW、dstStartW+lenDesW<=sizeW。
// size 张量数据经 UT 框架 TensorDescription 的 isConst/constValue 注入（gert::Tensor
// 以 host placement 携带 const 指针构造），tiling 侧 SetGlobalSize 通过
// GetInputTensor(1)->GetData<int32_t>() 读取，sizeValid_ 据此置 true。

// 成功用例：ori_image_size=[12,12] 与 x 的 H/W 一致 + offset=0；size 张量携带 [18,18]
// 与 y 的 H/W 一致。oriValid_/sizeValid_ 均为 true 时不误杀（各契约项全部通过），
// 全局 scale（12/18）与本地 scale 相同，期望串与 case01 完全一致。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_sync_contract_ok)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> sizeData = {18, 18};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, sizeData.data()},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 0, 0, {12, 12}), &compileInfo);
    uint64_t expectTilingKey = 30001;
    string expectTilingData = "30001 64 221184 0 0 2 256 12 12 18 18 2 18 18 256 324 2 18 18 256 2592 0 0 0 1 "
                              "4551638025887197867 324 ";
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：src_start_w=-1（负 offset 拒绝）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_neg_src_start_w)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, -1, 0), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：src 窗口越界 —— ori_image_size=[12,14]，src_start_w=3，srcStartW+lenSrcW=15 > oriW=14
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_src_window_out_of_ori)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 3, 0, {12, 14}), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：sizeH 与 y 的 H 不一致 —— size 张量携带 [19,18]，sizeH=19 != lenDesH=18
// （sizeValid_ 路径依赖 size 张量数据注入；H 方向 sync 场景不分片，sizeH 必须等于 y H）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_size_h_mismatch)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> sizeData = {19, 18};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, sizeData.data()},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：dst 窗口越界（sizeValid_ 路径）—— size 张量携带 [18,20]（sizeH 与 y H 一致），
// dst_start_w=3，dstStartW+lenDesW=21 > sizeW=20
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_dst_window_out_of_size)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> sizeData = {18, 20};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, sizeData.data()},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 0, 3), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：split_size 有效但 size 非常量（data 未注入）—— tiling 拿不到全局输出尺寸，
// 全局 scale 会退化为「全局 src / 本地 split 输出」的错误组合，必须明确失败。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_split_nonconst_size)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 2, 20, 125}, {1, 2, 20, 125}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 2, 8, 50}, {1, 2, 8, 50}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 0, 0, {20, 250}, {8, 50}), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：x 含未知维（-1）且 GetShapeSize 乘积为正（-1*2*20*-1=40），inputSize==0 漏判；
// CheckDimsValid 逐维校验必须拒绝，避免负维进入分核/scale。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_unknown_dim)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> sizeData = {8, 50};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{-1, 2, 20, -1}, {-1, 2, 20, -1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, sizeData.data()},
                                              },
                                              {
                                                  {{{-1, 2, 8, 50}, {-1, 2, 8, 50}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 0, 0, {20, 250}), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// ========================= 迭代三 A2 全覆盖 UT：分支补全 =========================
// 本组补齐迭代二遗漏的 host 分支：CheckFormatMatchDims 的 N/C 一致性、CheckDtypeAndFormat 的
// dtype 分支、CheckSyncContract 的 ori/size 正值与 oriH 一致性分支、以及 IsMatchPointCopy 的
// align_corners / halfPixel-even 分类分支。失败用例断言 GRAPH_FAILED，成功用例仅断言 tilingKey
// （逐字段一致性由前述精确期望串用例承担）。

// fail：x/y 的 C 维不一致（CheckFormatMatchDims 的 N/C 一致性分支）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_tiling_nc_mismatch)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 128, 18, 18}, {2, 128, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：dtype 非 FLOAT32（CheckDtypeAndFormat 的 DT_FLOAT 收窄分支，spec dtype_not_supported）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_tiling_dtype_fp16)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
        },
        MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：ori_image_size 含非正值（CheckSyncContract 的 oriH/oriW <= 0 分支）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_ori_nonpositive)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 0, 0, {0, 12}), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：ori_image_size 的 H 与输入 x 的 H 不一致（CheckSyncContract 的 oriH != lenSrcH 分支，H 不分片）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_ori_h_mismatch)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 0, 0, {11, 12}), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fail：const size 张量含负值（CheckSyncContract 的 sizeH/sizeW < 0 分支）；
// y 保持非空（out_h=1）以绕开空输出快路径，直达 sync 契约校验。
// 对齐内置旧版语义：size < 0 为非法输入 → 失败（size == 0 为合法退化，见下方空输出用例）。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_size_negative)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> sizeData = {-1, 18};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, sizeData.data()},
                                              },
                                              {
                                                  {{{2, 256, 1, 18}, {2, 256, 1, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 合法退化：const size=[0,0] → 输出 y 的 H/W 均为 0（空张量）。DoTiling 走空输出快路径：
// 返回 GRAPH_SUCCESS，blockDim=1（最小合法核数），tilingKey=0（kernel 不匹配任何分支 → 不访存）。
// x 非空（2*256*12*12），N/C 一致；size == 0 不触发 CheckSyncContract 失败。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_empty_output_zero_zero)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> sizeData = {0, 0};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, sizeData.data()},
                                              },
                                              {
                                                  {{{2, 256, 0, 0}, {2, 256, 0, 0}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
}

// 合法退化：const size=[0,18] → 输出 y 的 H 为 0（空张量），W 保留 18。空输出快路径。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_empty_output_zero_h)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> sizeData = {0, 18};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, sizeData.data()},
                                              },
                                              {
                                                  {{{2, 256, 0, 18}, {2, 256, 0, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
}

// 合法退化：const size=[18,0] → 输出 y 的 W 为 0（空张量），H 保留 18。空输出快路径。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_empty_output_zero_w)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> sizeData = {18, 0};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, sizeData.data()},
                                              },
                                              {
                                                  {{{2, 256, 18, 0}, {2, 256, 18, 0}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
}

// fail：dst_start_w 为负（CheckSyncContract 的 src/dst 非负分支的 dst 侧）
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_fail_sync_neg_dst_start_w)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 256, 12, 12}, {2, 256, 12, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 256, 18, 18}, {2, 256, 18, 18}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false, 0, -1), &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// point_copy + align_corners=true：scale=(src-1)/(out-1)=(5-1)/(3-1)=2 为整数倍，
// IsMatchPointCopy 的 `alignCorners_ != 0 -> true` 分支命中 -> POINT_COPY(40001)
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_point_copy_align_corners)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 5, 5, 128}, {1, 5, 5, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 3, 3, 128}, {1, 3, 3, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(true, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 40001);
}

// point_copy halfPixelCenters=true 且缩放为偶数整数倍（scale=2）：IsMatchPointCopy 的
// `FloorScale % EVEN_FACTOR == 1` 为假 -> 不命中 POINT_COPY；随后 scale>=2 命中 C_PARALLEL(10000)
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_point_copy_halfpixel_even_to_c_parallel)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 8, 8, 128}, {1, 8, 8, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 4, 4, 128}, {1, 4, 4, 128}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, true), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 10000);
}

// NCHW 单源点广播（多 N/C）：x [2,3,1,1] -> y [2,3,16,16]，lenDesH*lenDesW*4=1024>=128，
// IsMatchBroadCastNCHW 命中 -> NCHW_BROADCAST(40002)
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_regbase_tiling_broadcast_nchw_multi_nc)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{2, 3, 1, 1}, {2, 3, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 3, 16, 16}, {2, 3, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 40002);
}

// ===================== 捷径判定容差边界：精确相等，不用绝对容差 =====================
// ALL_COPY/POINT_COPY 原先用 |scale-1|<1e-6 / |scale-int(scale)|<1e-6，大宽度下 scale 的
// 绝对误差会累积出近整像素漂移（dstW=1e6 时约 1 pixel），从而跳过 README 声明的双线性插值。
// 现改为 scale 精确相等（float32 下 oriW==sizeW / 整数倍成立）。以下用例锁定该边界。

// 反例：oriW=1000001、sizeW=1000000 -> float32 scaleW=1.0000009536743164，|scaleW-1|=9.54e-7<1e-6
// but != 1.0f，不得命中 ALL_COPY(40000)；应走 SIMT_NCHW(30001)（w=500000 处 src=500000.46875、
// delta=0.46875，需按 0.46875/0.53125 权重插值，恒等拷贝会返回单像素）。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_tiling_allcopy_near1_scale_rejected)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> size_data = {1, 1000000};
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{1, 1, 1, 1000000}, {1, 1, 1, 1000000}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{1, 1, 1, 1000000}, {1, 1, 1, 1000000}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        MakeAttrs(false, false, 0, 0, {1, 1000001}), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 30001);
}

// 对照：无 ori（scale 由本地等尺寸推导，scaleW==1.0f 精确成立）仍命中 ALL_COPY(40000)。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_tiling_allcopy_exact_scale1)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> size_data = {4, 8};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 3, 4, 8}, {1, 3, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
                                              },
                                              {
                                                  {{{1, 3, 4, 8}, {1, 3, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 40000);
}

// 反例：scaleW=2097153/1048576=2.0000009536743164，非精确整数倍，不得命中 POINT_COPY(40001)；
// 应走 C_PARALLEL(10000)（NHWC、lenC*4=256>=128、scale>=2）。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_tiling_pointcopy_near_integer_scale_rejected)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> size_data = {2, 1048576};
    gert::TilingContextPara tilingContextPara(
        "SyncResizeBilinearV2",
        {
            {{{1, 4, 2097153, 64}, {1, 4, 2097153, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
        },
        {
            {{{1, 2, 1048576, 64}, {1, 2, 1048576, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        MakeAttrs(false, false, 0, 0, {4, 2097153}), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 10000);
}

// 对照：整数倍 scale 精确成立（16->8、16->8），仍命中 POINT_COPY(40001)。
TEST_F(SyncResizeBilinearV2Tiling, sync_resize_bilinear_v2_tiling_pointcopy_exact_integer_scale)
{
    optiling::SyncResizeBilinearV2CompileInfo compileInfo;
    std::vector<int32_t> size_data = {2, 8};
    gert::TilingContextPara tilingContextPara("SyncResizeBilinearV2",
                                              {
                                                  {{{1, 2, 16, 64}, {1, 2, 16, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, size_data.data()},
                                              },
                                              {
                                                  {{{1, 2, 8, 64}, {1, 2, 8, 64}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              MakeAttrs(false, false), &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 40001);
}
