/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "base/err_msg.h"
#include <cstring>
#include <limits>
#include "../../../../op_host/arch35/resize_nearest_neighbor_v2_grad_tiling_base.h"

class ResizeNearestNeighborV2GradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ResizeNearestNeighborV2GradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ResizeNearestNeighborV2GradTiling TearDown" << std::endl; }
};

struct ResizeNearestNeighborV2GradCompileInfo {
    int32_t core_num = 0;
    int32_t ubSize = 0;
};

// Test 01: NCHW same size (ALL_COPY)
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_nchw_fp32)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {2, 2};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 02: NCHW upsample FP16 (DETERMINE)
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_nchw_fp16)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {4, 4};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT16, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 1, 4, 4}, {1, 1, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 03: NCHW upsample BF16 (DETERMINE)
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_nchw_bf16)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {8, 8};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{2, 3, 4, 4}, {2, 3, 4, 4}}, ge::DT_BF16, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{2, 3, 8, 8}, {2, 3, 8, 8}}, ge::DT_BF16, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 04: NHWC upsample FP32 (DETERMINE with NHWC)
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_nhwc_fp32)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {4, 4};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 2, 2, 1}, {1, 2, 2, 1}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 4, 4, 1}, {1, 4, 4, 1}}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 05: NCHW large upsample FP32 (DETERMINE)
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_large_nchw_fp32)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 100};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{2, 3, 50, 50}, {2, 3, 50, 50}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{2, 3, 100, 100}, {2, 3, 100, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 06: NOT_DETERMINE path with align_corners=true
// Coverage: DoTilingSimtNotDetermine, SetScales align_corners+!isDetermine
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_not_determine_align_corners)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 100};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{2, 3, 60, 60}, {2, 3, 60, 60}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{2, 3, 100, 100}, {2, 3, 100, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 07: NOT_DETERMINE_HW path with align_corners and large HW ratio
// Coverage: DoTilingSimtNotDetermineHW, IsSimtNotDetermineHW
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_not_determine_hw)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 200};
    // dstW=2400 >= 2048, ratio ~12, srcHW=20000 >= 4096
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 1, 1200, 2400}, {1, 1, 1200, 2400}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 1, 100, 200}, {1, 1, 100, 200}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 08: DETERMINE_HW path
// Coverage: DoTilingSimtDetermineHW, IsSimtDetermineHW
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_determine_hw)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 200};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 1, 1200, 2400}, {1, 1, 1200, 2400}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 1, 100, 200}, {1, 1, 100, 200}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 09: DETERMINE_1D path (W=1, H mismatched)
// Coverage: DETERMINE_1D tiling key, FillTilingData H/W swap branch
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_determine_1d)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 1};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 3, 200, 1}, {1, 3, 200, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 3, 100, 1}, {1, 3, 100, 1}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 10: DETERMINE with half_pixel_centers=true
// Coverage: halfPixelCenters=TRUE in tiling key
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_half_pixel_determine)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {1000, 1000};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 1, 500, 500}, {1, 1, 500, 500}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 1, 1000, 1000}, {1, 1, 1000, 1000}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 11: Error case - align_corners && half_pixel_centers both true
// Coverage: CheckAttrsParams error return
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_error_align_and_halfpixel)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 100};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 1, 100, 100}, {1, 1, 100, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 1, 100, 100}, {1, 1, 100, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 12: Error case - N-dim mismatch
// Coverage: SetDims N-dim error
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_error_n_dim_mismatch)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 100};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{2, 3, 100, 100}, {2, 3, 100, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 3, 100, 100}, {1, 3, 100, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 13: Error case - C-dim mismatch (NCHW)
// Coverage: SetDims NCHW C-dim error
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_error_c_dim_mismatch_nchw)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 100};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 4, 100, 100}, {1, 4, 100, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 3, 100, 100}, {1, 3, 100, 100}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 15: origin format(ND) != storage format(NCHW)
// 场景: 图优化后张量的原始format被改写为ND, 而运行时(storage)format为真实排布NCHW。
// 覆盖 issue-17 修复: tiling 必须校验运行时(storage)format而非origin format。
// 若回退为 GetOriginFormat, 将拿到 ND 导致 "NHWC or NCHW" 校验失败, 本用例即失效(EXPECT_TRUE 变 FALSE)。
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_origin_ne_storage_nchw)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {4, 4};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_ND, false, nullptr, ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 4, 4}, {1, 1, 4, 4}), ge::DT_FLOAT,
                                                    ge::FORMAT_ND, false, nullptr, ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 16: origin format(ND) != storage format(NHWC)
// 与 Test 15 同理, 覆盖 NHWC 运行时format分支。
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_origin_ne_storage_nhwc)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {4, 4};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 2, 2, 1}, {1, 2, 2, 1}), ge::DT_FLOAT,
                                                    ge::FORMAT_ND, false, nullptr, ge::FORMAT_NHWC),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 4, 4, 1}, {1, 4, 4, 1}), ge::DT_FLOAT,
                                                    ge::FORMAT_ND, false, nullptr, ge::FORMAT_NHWC)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 14: DETERMINE_HW with half_pixel=true
// Coverage: DETERMINE_HW strategy with halfPixelCenters=TRUE tiling key
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_determine_hw_halfpixel)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 200};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 1, 1200, 2400}, {1, 1, 1200, 2400}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 1, 100, 200}, {1, 1, 100, 200}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 17: Error case - unknown dims {1, 2, -1, -1}, size {-1,-1} 与 y 的 H/W 自洽
// Coverage: CheckInOutShape per-dim validation (CODE.04)
// {1,2,-1,-1} 两个未知维的乘积为正, 仅靠 GetShapeSize 判断会被绕过;
// 且 size 与 y 的 H/W 均为 -1, 移除逐维校验后 SetDims(origHeight_==lenSrcH_) 仍可通过,
// 因此只有逐维校验存在时该用例才会失败, 具备针对本次修复的真实回归保护。
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_error_unknown_dim)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {-1, -1};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 2, -1, -1}, {1, 2, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 2, -1, -1}, {1, 2, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test 18: Error case - unknown dims only in grads, y/size 自洽
// Coverage: CheckInOutShape per-dim validation on grads (CODE.04)
// grads={1,2,-1,-1} 乘积为正且 y={1,2,2,2} 与 size={2,2} 完全自洽, 移除逐维校验后
// SetDims 不会拦截, 用于验证对 grads 侧未知维的拦截能力。
TEST_F(ResizeNearestNeighborV2GradTiling, resize_nearest_neighbor_v2_grad_tiling_error_grads_unknown_dim)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {2, 2};
    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 2, -1, -1}, {1, 2, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {{{{1, 2, 2, 2}, {1, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

namespace {
// EZ1008 的预定义码注册表位于目标版本 libnnopbase（库内嵌 json，Arglist: opName, reason）。
// UT 进程不执行 nnopbase 的注册初始化，这里按目标版本原文注入同一注册项，使 ErrorManager 能接受该码并校验 Arglist。
static const char* kEz1008Registry = R"({"error_info_list":[{
  "errClass": "Nnopbase Errors",
  "errTitle": "Execution_Error",
  "ErrCode": "EZ1008",
  "ErrMessage": "Failed to execute operator %s. Reason: %s.",
  "Arglist": "opName, reason",
  "suggestion": {"Possible Cause": "N/A", "Solution": "1.If the tiling function does not exist, check whether the tiling function is registered successfully. 2.If the tiling function fails to be executed, check the implementation logic of the tiling function."}
}]})";
REG_FORMAT_ERROR_MSG(kEz1008Registry, strlen(kEz1008Registry));
} // namespace

// ---- 错误码负向用例：平台信息（compile info）非法属于合法输入下的 Tiling 阶段契约失败，应上报 EZ1008 且仅一次 ----
static gert::TilingContextPara MakeBaseCase(ResizeNearestNeighborV2GradCompileInfo& compileInfo,
                                            const gert::StorageShape& sizeShape = gert::StorageShape({2}, {2}),
                                            const std::vector<float>& scales = {0.0f, 0.0f})
{
    // TilingContextPara 按值返回，const 数据需静态存储期，避免 ExecuteTiling 时读到已失效的栈帧
    static int32_t sizeData[] = {2, 2};
    return gert::TilingContextPara(
        "ResizeNearestNeighborV2Grad",
        {{{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
         gert::TilingContextPara::TensorDescription(sizeShape, ge::DT_INT32, ge::FORMAT_ND, true, sizeData)},
        {{{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>(scales))},
        &compileInfo, "Ascend950", 1, 253952);
}

static void PrepareErrorManager()
{
    auto& errorManager = ErrorManager::GetInstance();
    ASSERT_EQ(errorManager.Init(), 0);
    errorManager.GenWorkStreamIdDefault();
    (void)errorManager.GetRawErrorMessages();
}

TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_core_num_non_positive_reports_ez1008_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {0, 253952};
    auto para = MakeBaseCase(compileInfo);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_NE(errors[0].args_map.at("opName").find("ResizeNearestNeighborV2Grad"), std::string::npos);
    EXPECT_NE(errors[0].args_map.at("reason").find("aiv core num"), std::string::npos);
}

TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_ub_size_non_positive_reports_ez1008_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 0};
    auto para = MakeBaseCase(compileInfo);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_NE(errors[0].args_map.at("reason").find("ub size"), std::string::npos);
}

// size 秩 != 1（元素数仍为 2，shape (1,2)）：应上报 EZ0012 且仅一次，首报位于 CheckInputSizeParams
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_size_rank_not_one_reports_ez0012_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    auto para = MakeBaseCase(compileInfo, gert::StorageShape({1, 2}, {1, 2}));
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0012");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "size");
    EXPECT_EQ(errors[0].args_map.at("incorrect_dim"), "2");
    EXPECT_NE(errors[0].args_map.at("reason").find("rank must be 1"), std::string::npos);
}

// scales 成员为非有限值（inf/nan）：应上报 EZ0027 且仅一次，首报位于 CheckAttrsParams
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_scales_not_finite_reports_ez0027_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    auto para = MakeBaseCase(compileInfo, gert::StorageShape({2}, {2}), {std::numeric_limits<float>::infinity(), 1.0f});
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0027");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "scales");
    EXPECT_NE(errors[0].args_map.at("reason").find("finite"), std::string::npos);
}

// 以下 4 例验证 TilingContext 框架契约失败路径：均应上报 EZ1008 且仅一次（reason 区分具体缺失项）

// 注：0 输入（inputs={}）场景 UT faker 无法构建上下文（NodeIoNum(0,n) 后 GetContext() 为空），不可构造；
//     省输出（outputs={}）会使 faker 追加的 tilingData/workspace 槽位与 GetOutputShape(0) 错位，亦不可构造。

// 注：compileInfo=nullptr 场景 UT faker 的 Build() 失败（GetContext() 为空），不可构造。

TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_missing_size_input_reports_ez1008_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad", {{{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {{{{1, 1, 2, 2}, {1, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_NE(errors[0].args_map.at("reason").find("size shape is null"), std::string::npos);
}

// ---- G09 待补负向用例：代码已拒绝但缺专门错误码断言，逐条断言 Host 侧正式错误码 ----

// 4597：size dtype 必须为 int32（InferShape 放行 int32/int64，Tiling 仅认 int32）→ EZ0019
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_size_dtype_int64_reports_ez0019_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int64_t sizeData[] = {2, 2};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT64, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0019");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "size");
    EXPECT_EQ(errors[0].args_map.at("correct_dtype"), "int32");
}

// 14796：grads/y dtype 必须为 FLOAT/FLOAT16/BFLOAT16（grads=y=INT32，同 dtype 绕过一致性检查）→ EZ0019
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_grads_dtype_int32_reports_ez0019_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {2, 2};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_INT32,
                                                    ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_INT32,
                                                    ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0019");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "grads");
    EXPECT_EQ(errors[0].args_map.at("correct_dtype"), "FLOAT, FLOAT16 or BFLOAT16");
}

// 4569：grads 与 y dtype 必须一致（grads fp32 / y fp16）→ EZ0021
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_grads_y_dtype_mismatch_reports_ez0021_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {2, 2};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT16,
                                                    ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0021");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "grads and y");
}

// 4598：grads 与 y 数据格式必须一致（grads NCHW / y NHWC）→ EZ0018
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_grads_y_format_mismatch_reports_ez0018_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {2, 2};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 2, 2, 1}, {1, 2, 2, 1}), ge::DT_FLOAT,
                                                    ge::FORMAT_NHWC)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0018");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "grads and y");
}

// 4599：align_corners 与 half_pixel_centers 不可同时为 true → EZ0027
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_align_and_halfpixel_reports_ez0027_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {2, 2};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0027");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "align_corners and half_pixel_centers");
}

// 4600：scales 元素数必须为 2（scales=[1.0]）→ EZ0025
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_scales_num_not_two_reports_ez0025_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {2, 2};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({1.0f}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0025");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "scales");
    EXPECT_EQ(errors[0].args_map.at("incorrect_size"), "1");
    EXPECT_EQ(errors[0].args_map.at("correct_size"), "2");
}

// 4602：grads 与 y 的 N 维必须相等（grads N=2 / y N=1）→ EZ0010
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_grads_y_n_dim_mismatch_reports_ez0010_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 100};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({2, 3, 100, 100}, {2, 3, 100, 100}),
                                                    ge::DT_FLOAT, ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 3, 100, 100}, {1, 3, 100, 100}),
                                                    ge::DT_FLOAT, ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0010");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "grads and y");
}

// 14780：grads 与 y 的 C 维必须相等（grads C=4 / y C=3，NCHW）→ EZ0010
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_grads_y_c_dim_mismatch_reports_ez0010_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {100, 100};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 4, 100, 100}, {1, 4, 100, 100}),
                                                    ge::DT_FLOAT, ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 3, 100, 100}, {1, 3, 100, 100}),
                                                    ge::DT_FLOAT, ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0010");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "grads and y");
}

// 14787：y 的 H/W 必须与 size 值一致（size=[4,4]、y 为 2×2）→ EZ0009
TEST_F(ResizeNearestNeighborV2GradTiling, tiling_error_y_hw_not_equal_size_reports_ez0009_once)
{
    ResizeNearestNeighborV2GradCompileInfo compileInfo = {1, 253952};
    int32_t sizeData[] = {4, 4};
    gert::TilingContextPara para(
        "ResizeNearestNeighborV2Grad",
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 4, 4}, {1, 1, 4, 4}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW),
         gert::TilingContextPara::TensorDescription(gert::StorageShape({2}, {2}), ge::DT_INT32, ge::FORMAT_ND, true,
                                                    sizeData)},
        {gert::TilingContextPara::TensorDescription(gert::StorageShape({1, 1, 2, 2}, {1, 1, 2, 2}), ge::DT_FLOAT,
                                                    ge::FORMAT_NCHW)},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo, "Ascend950", 1, 253952);
    PrepareErrorManager();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0009");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "y");
}
