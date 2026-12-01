/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* RoiExtractor Tiling UT：ttk kernel 模式无"预期报错"语义，异常路径由本 UT 回归。
 * 覆盖：正常 L4/末维5（精确 TilingData 比对）、N=0 空输出、L2 四类拒绝
 * （pool_mode/末维/spatial_scale 长度/dtype 不一致）+ 加固拒绝
 * （scale NaN、sample_num 上界、逐层 dtype、int32 维度、容量上限）。 */

#include <cmath>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "any_value.h"
#include "../../../../op_kernel/arch35/roi_extractor_tiling_data.h"

using namespace std;
using namespace ge;

static std::map<std::string, std::string> soc_versions_infos = {{"Short_SoC_version", "Ascend950"}};

class RoiExtractorTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RoiExtractorTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "RoiExtractorTiling TearDown" << std::endl; }
};

static vector<gert::TilingContextPara::OpAttr> MakeAttrs(
    int64_t finestScale = 56, const vector<float>& spatialScale = {0.25f, 0.125f, 0.0625f, 0.03125f},
    int64_t pooledH = 7, int64_t pooledW = 7, int64_t sampleNum = 0, const string& poolMode = "avg",
    bool aligned = true)
{
    vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.emplace_back("finest_scale", Ops::Cv::AnyValue::CreateFrom<int64_t>(finestScale));
    attrs.emplace_back("roi_scale_factor", Ops::Cv::AnyValue::CreateFrom<float>(0.0f));
    attrs.emplace_back("spatial_scale", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>(spatialScale));
    attrs.emplace_back("pooled_height", Ops::Cv::AnyValue::CreateFrom<int64_t>(pooledH));
    attrs.emplace_back("pooled_width", Ops::Cv::AnyValue::CreateFrom<int64_t>(pooledW));
    attrs.emplace_back("sample_num", Ops::Cv::AnyValue::CreateFrom<int64_t>(sampleNum));
    attrs.emplace_back("pool_mode", Ops::Cv::AnyValue::CreateFrom<string>(poolMode));
    attrs.emplace_back("aligned", Ops::Cv::AnyValue::CreateFrom<bool>(aligned));
    return attrs;
}

// 输入实例展平：features L=4 层（动态输入实例）+ rois + index
static vector<gert::TilingContextPara::TensorDescription> MakeInputs(ge::DataType featDtype = ge::DT_FLOAT,
                                                                     int64_t roisN = 8, int64_t roisCols = 5,
                                                                     ge::DataType roisDtype = ge::DT_FLOAT,
                                                                     int64_t channel = 16, int64_t featH0 = 64)
{
    vector<gert::TilingContextPara::TensorDescription> inputs;
    int64_t h = featH0;
    for (int l = 0; l < 4; ++l) { // L=4 标准金字塔
        inputs.emplace_back(gert::StorageShape({2, channel, h, h}, {2, channel, h, h}), featDtype, ge::FORMAT_ND);
        h = h / 2 > 0 ? h / 2 : 1;
    }
    inputs.emplace_back(gert::StorageShape({roisN, roisCols}, {roisN, roisCols}), roisDtype, ge::FORMAT_ND);
    inputs.emplace_back(gert::StorageShape({8}, {8}), ge::DT_INT32, ge::FORMAT_ND);
    return inputs;
}

// TilingData → int64 字序列串（与 executor to_string<int64_t> 口径一致：size/8 字 + 每词尾随空格）
static string MakeExpectTilingData(const RoiExtractorTilingData& expected)
{
    string result;
    const int64_t* words = reinterpret_cast<const int64_t*>(&expected);
    const size_t wordNum = sizeof(expected) / sizeof(int64_t);
    for (size_t i = 0; i < wordNum; ++i) {
        result += std::to_string(words[i]);
        result += " ";
    }
    return result;
}

TEST_F(RoiExtractorTiling, roi_extractor_normal_fp32_cols5)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("RoiExtractor", MakeInputs(),
                                              {
                                                  {{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);

    RoiExtractorTilingData expected = {};
    expected.numRois = 8;
    expected.batchNum = 2;
    expected.levelNum = 4;
    expected.channel = 16;
    const int32_t featH[4] = {64, 32, 16, 8};
    for (int l = 0; l < 4; ++l) {
        expected.featH[l] = featH[l];
        expected.featW[l] = featH[l];
    }
    const int32_t plane[4] = {4096, 1024, 256, 64};
    const int32_t batchStride[4] = {65536, 16384, 4096, 1024};
    for (int l = 0; l < 4; ++l) {
        expected.inPlaneSize[l] = plane[l];
        expected.inBatchStride[l] = batchStride[l];
    }
    expected.roiCols = 5;
    const float scales[4] = {0.25f, 0.125f, 0.0625f, 0.03125f};
    for (int l = 0; l < 4; ++l) {
        expected.spatialScale[l] = scales[l];
    }
    const float powTable[5] = {56.0f, 112.0f, 224.0f, 448.0f, 896.0f};
    for (int k = 0; k < 5; ++k) {
        expected.powTable[k] = powTable[k];
    }
    expected.pooledHeight = 7;
    expected.pooledWidth = 7;
    expected.sampleNum = 0;
    expected.aligned = 1;
    expected.needCoreNum = 8; // ceilDiv(8, ceilDiv(8,48)=1)
    expected.perCoreRois = 1;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, MakeExpectTilingData(expected), {0});
}

TEST_F(RoiExtractorTiling, roi_extractor_n0_empty_output)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("RoiExtractor", MakeInputs(ge::DT_FLOAT, 0, 5),
                                              {
                                                  {{{0, 16, 7, 7}, {0, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);

    RoiExtractorTilingData expected = {};
    expected.numRois = 0;
    expected.batchNum = 2;
    expected.levelNum = 4;
    expected.channel = 16;
    const int32_t featH[4] = {64, 32, 16, 8};
    for (int l = 0; l < 4; ++l) {
        expected.featH[l] = featH[l];
        expected.featW[l] = featH[l];
    }
    const int32_t plane[4] = {4096, 1024, 256, 64};
    const int32_t batchStride[4] = {65536, 16384, 4096, 1024};
    for (int l = 0; l < 4; ++l) {
        expected.inPlaneSize[l] = plane[l];
        expected.inBatchStride[l] = batchStride[l];
    }
    expected.roiCols = 5;
    const float scales[4] = {0.25f, 0.125f, 0.0625f, 0.03125f};
    for (int l = 0; l < 4; ++l) {
        expected.spatialScale[l] = scales[l];
    }
    const float powTable[5] = {56.0f, 112.0f, 224.0f, 448.0f, 896.0f};
    for (int k = 0; k < 5; ++k) {
        expected.powTable[k] = powTable[k];
    }
    expected.pooledHeight = 7;
    expected.pooledWidth = 7;
    expected.sampleNum = 0;
    expected.aligned = 1;
    expected.needCoreNum = 1; // N=0：needCoreNum/perCoreRois 退化 1（kernel 写空输出）
    expected.perCoreRois = 1;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, MakeExpectTilingData(expected), {0});
}

// ---- L2 四类拒绝（与 CSV L2_022~025 语义一致，库内可回归证据）----

TEST_F(RoiExtractorTiling, roi_extractor_reject_pool_mode_max)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("RoiExtractor", MakeInputs(),
                                              {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(56, {0.25f, 0.125f, 0.0625f, 0.03125f}, 7, 7, 0, "max"),
                                              {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_rois_last_dim6)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("RoiExtractor", MakeInputs(ge::DT_FLOAT, 8, 6),
                                              {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_spatial_scale_len3)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "RoiExtractor", MakeInputs(), {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        MakeAttrs(56, {0.25f, 0.125f, 0.0625f}), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_rois_dtype_mismatch)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("RoiExtractor", MakeInputs(ge::DT_FLOAT, 8, 5, ge::DT_FLOAT16),
                                              {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// ---- 参数加固拒绝路径 ----

TEST_F(RoiExtractorTiling, roi_extractor_reject_spatial_scale_nan)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    const float nanScale[4] = {0.25f, std::nanf(""), 0.0625f, 0.03125f};
    gert::TilingContextPara tilingContextPara("RoiExtractor", MakeInputs(),
                                              {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(56, {nanScale[0], nanScale[1], nanScale[2], nanScale[3]}),
                                              {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_sample_num_over_bound)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara("RoiExtractor", MakeInputs(),
                                              {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(56, {0.25f, 0.125f, 0.0625f, 0.03125f}, 7, 7, 46341), {4, 1, 1},
                                              {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_level_dtype_mismatch)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    auto inputs = MakeInputs();
    inputs[1] = gert::TilingContextPara::TensorDescription( // 第 1 层 fp16
        gert::StorageShape({2, 16, 32, 32}, {2, 16, 32, 32}), ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("RoiExtractor", inputs,
                                              {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_dim_over_int32)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    auto inputs = MakeInputs();
    inputs[0] = gert::TilingContextPara::TensorDescription( // H 超 int32
        gert::StorageShape({2, 16, 3000000000LL, 64}, {2, 16, 3000000000LL, 64}), ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("RoiExtractor", inputs,
                                              {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_output_over_capacity)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    // totalOut = 60000 × 88 × 7 × 7 ≈ 2.59e8 > 2e8 上限（仅维度声明，无实际数据）
    gert::TilingContextPara tilingContextPara("RoiExtractor", MakeInputs(ge::DT_FLOAT, 60000, 5, ge::DT_FLOAT, 88),
                                              {{{{60000, 88, 7, 7}, {60000, 88, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_features_n0_rois_gt0)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    // features N=0 且 rois>0：kernel batchIdx clamp 上界为 batchNum-1=-1，负偏移读 GM，host 直接拒绝
    auto inputs = MakeInputs(ge::DT_FLOAT, 8, 5);
    for (int l = 0; l < 4; ++l) {
        inputs[l] = gert::TilingContextPara::TensorDescription(gert::StorageShape({0, 16, 64, 64}, {0, 16, 64, 64}),
                                                               ge::DT_FLOAT, ge::FORMAT_ND);
    }
    gert::TilingContextPara tilingContextPara("RoiExtractor", inputs,
                                              {{{{8, 16, 7, 7}, {8, 16, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(RoiExtractorTiling, roi_extractor_reject_totalout_int64_overflow)
{
    struct RoiExtractorCompileInfo {
    } compileInfo;
    // 各因子单独合法（roisN/C ≤ INT32_MAX、H=W=1、pooled=7），四因子乘积 2e9×2e9×49≈2e20
    // 超出 int64 表示域——__int128 比较防回绕绕过总量上限（H=W=1 时 batchStride 也在 int32 内）
    gert::TilingContextPara tilingContextPara(
        "RoiExtractor", MakeInputs(ge::DT_FLOAT, 2000000000LL, 5, ge::DT_FLOAT, 2000000000LL, 1),
        {{{{2000000000LL, 2000000000LL, 7, 7}, {2000000000LL, 2000000000LL, 7, 7}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        MakeAttrs(), {4, 1, 1}, {1}, &compileInfo, "Ascend950", 48, 262144, 4096);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}
