/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Core"
#include <cstdint>
#include <vector>

using namespace std;
using namespace aicpu;

class TEST_ROIPOOLINGWITHARGMAX_UT : public testing::Test {};

namespace {
void RunRoiPoolingWithArgMax(const vector<vector<int64_t>>& shapes, const vector<DataType>& dataTypes,
                             const vector<void*>& datas, int64_t pooledH, int64_t pooledW, float spatialScaleH,
                             float spatialScaleW, int64_t poolChannel, uint32_t expectedStatus)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "RoiPoolingWithArgMax", "RoiPoolingWithArgMax")
        .Input({"x", dataTypes[0], shapes[0], datas[0]})
        .Input({"rois", dataTypes[1], shapes[1], datas[1]})
        .Input({"roi_actual_num", DT_INT32, shapes[2], datas[2]})
        .Output({"y", dataTypes[2], shapes[3], datas[3]})
        .Output({"argmax", DT_INT32, shapes[4], datas[4]})
        .Attr("pooled_h", pooledH)
        .Attr("pooled_w", pooledW)
        .Attr("spatial_scale_h", spatialScaleH)
        .Attr("spatial_scale_w", spatialScaleW)
        .Attr("pool_channel", poolChannel);
    RUN_KERNEL(nodeDef, HOST, expectedStatus);
}
} // namespace

TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, Float32MultiRoi)
{
    constexpr int64_t batch = 2;
    constexpr int64_t channels = 2;
    constexpr int64_t height = 4;
    constexpr int64_t width = 4;
    float x[batch * channels * height * width];
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t c = 0; c < channels; ++c) {
            for (int64_t h = 0; h < height; ++h) {
                for (int64_t w = 0; w < width; ++w) {
                    x[(b * channels + c) * height * width + h * width + w] = static_cast<float>(b * 100 + c * 10 +
                                                                                                h * width + w);
                }
            }
        }
    }
    float rois[2][5] = {{0.0f, 0.0f, 0.0f, 3.0f, 3.0f}, {1.0f, 0.0f, 0.0f, 3.0f, 3.0f}};
    float y[batch * channels * 2 * 2] = {0.0f};
    int32_t argmax[batch * channels * 2 * 2] = {0};
    int32_t roiActualNum[1] = {2};

    vector<vector<int64_t>> shapes = {
        {batch, channels, height, width}, {2, 5}, {1}, {batch, channels, 2, 2}, {batch, channels, 2, 2}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 2, 2, 1.0f, 1.0f, channels, KERNEL_STATUS_OK);

    float expectedY[batch * channels * 2 * 2] = {5.0f,   7.0f,   13.0f,  15.0f,  15.0f,  17.0f,  23.0f,  25.0f,
                                                 105.0f, 107.0f, 113.0f, 115.0f, 115.0f, 117.0f, 123.0f, 125.0f};
    int32_t expectedArgmax[batch * channels * 2 * 2] = {5, 7, 13, 15, 5, 7, 13, 15, 5, 7, 13, 15, 5, 7, 13, 15};
    EXPECT_TRUE(CompareResult(y, expectedY, batch * channels * 2 * 2));
    EXPECT_TRUE(CompareResult(argmax, expectedArgmax, batch * channels * 2 * 2));
}

TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, Float16MultiRoi)
{
    constexpr int64_t batch = 1;
    constexpr int64_t channels = 2;
    constexpr int64_t height = 4;
    constexpr int64_t width = 4;
    Eigen::half x[batch * channels * height * width];
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t c = 0; c < channels; ++c) {
            for (int64_t h = 0; h < height; ++h) {
                for (int64_t w = 0; w < width; ++w) {
                    x[(b * channels + c) * height * width + h * width + w] = static_cast<Eigen::half>(c * 10 +
                                                                                                      h * width + w);
                }
            }
        }
    }
    Eigen::half rois[1][5] = {{static_cast<Eigen::half>(0), static_cast<Eigen::half>(0), static_cast<Eigen::half>(0),
                               static_cast<Eigen::half>(3), static_cast<Eigen::half>(3)}};
    Eigen::half y[batch * channels * 2 * 2] = {static_cast<Eigen::half>(0)};
    int32_t argmax[batch * channels * 2 * 2] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {
        {batch, channels, height, width}, {1, 5}, {1}, {batch, channels, 2, 2}, {batch, channels, 2, 2}};
    vector<DataType> dataTypes = {DT_FLOAT16, DT_FLOAT16, DT_FLOAT16};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 2, 2, 1.0f, 1.0f, channels, KERNEL_STATUS_OK);

    Eigen::half expectedY[batch * channels * 2 * 2] = {static_cast<Eigen::half>(5),  static_cast<Eigen::half>(7),
                                                       static_cast<Eigen::half>(13), static_cast<Eigen::half>(15),
                                                       static_cast<Eigen::half>(15), static_cast<Eigen::half>(17),
                                                       static_cast<Eigen::half>(23), static_cast<Eigen::half>(25)};
    int32_t expectedArgmax[batch * channels * 2 * 2] = {5, 7, 13, 15, 5, 7, 13, 15};
    EXPECT_TRUE(CompareResult(y, expectedY, batch * channels * 2 * 2));
    EXPECT_TRUE(CompareResult(argmax, expectedArgmax, batch * channels * 2 * 2));
}

// x/y 方向分别使用 spatial_scale_w / spatial_scale_h，二者不等时结果可区分
TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, DifferentScaleHAndW)
{
    float x[8] = {0.0f, 1.0f, 2.0f, 3.0f, 10.0f, 11.0f, 12.0f, 13.0f};
    float rois[1][5] = {{0.0f, 0.0f, 0.0f, 1.0f, 1.0f}};
    float y[1] = {0.0f};
    int32_t argmax[1] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 1, 2, 4}, {1, 5}, {1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 1, 1, 1.0f, 2.0f, 1, KERNEL_STATUS_OK);

    EXPECT_FLOAT_EQ(y[0], 13.0f);
    EXPECT_EQ(argmax[0], 7);
}

// roi 完全落在特征图左侧之外，所有 bin 被裁剪为空，输出 0 且 argmax 为 -1
TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, EmptyBinAfterClip)
{
    float x[16];
    for (int64_t i = 0; i < 16; ++i) {
        x[i] = static_cast<float>(i);
    }
    float rois[1][5] = {{0.0f, -4.0f, -4.0f, -3.0f, -3.0f}};
    float y[4] = {0.0f};
    int32_t argmax[4] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 1, 4, 4}, {1, 5}, {1}, {1, 1, 2, 2}, {1, 1, 2, 2}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 2, 2, 1.0f, 1.0f, 1, KERNEL_STATUS_OK);

    float expectedY[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t expectedArgmax[4] = {-1, -1, -1, -1};
    EXPECT_TRUE(CompareResult(y, expectedY, 4));
    EXPECT_TRUE(CompareResult(argmax, expectedArgmax, 4));
}

// roi 宽或高不为正时，y 全 0、argmax 全 -1
TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, MalformedRoi)
{
    float x[16];
    for (int64_t i = 0; i < 16; ++i) {
        x[i] = static_cast<float>(i);
    }
    float rois[1][5] = {{0.0f, 3.0f, 3.0f, 1.0f, 1.0f}};
    float y[4] = {0.0f};
    int32_t argmax[4] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 1, 4, 4}, {1, 5}, {1}, {1, 1, 2, 2}, {1, 1, 2, 2}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 2, 2, 1.0f, 1.0f, 1, KERNEL_STATUS_OK);

    float expectedY[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t expectedArgmax[4] = {-1, -1, -1, -1};
    EXPECT_TRUE(CompareResult(y, expectedY, 4));
    EXPECT_TRUE(CompareResult(argmax, expectedArgmax, 4));
}

TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, UnsupportedInputDtype)
{
    int32_t x[4] = {0, 1, 2, 3};
    float rois[1][5] = {{0.0f, 0.0f, 0.0f, 1.0f, 1.0f}};
    float y[1] = {0.0f};
    int32_t argmax[1] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 5}, {1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    vector<DataType> dataTypes = {DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 1, 1, 1.0f, 1.0f, 1, KERNEL_STATUS_PARAM_INVALID);
}

// x 不是 4 维
TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, InvalidXRank)
{
    float x[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    float rois[1][5] = {{0.0f, 0.0f, 0.0f, 1.0f, 1.0f}};
    float y[1] = {0.0f};
    int32_t argmax[1] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 2, 2}, {1, 5}, {1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 1, 1, 1.0f, 1.0f, 1, KERNEL_STATUS_PARAM_INVALID);
}

// rois 第二维不是 5
TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, InvalidRoisCoordinateDim)
{
    float x[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    float rois[1][4] = {{0.0f, 0.0f, 0.0f, 1.0f}};
    float y[1] = {0.0f};
    int32_t argmax[1] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 4}, {1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 1, 1, 1.0f, 1.0f, 1, KERNEL_STATUS_PARAM_INVALID);
}

// x 存在为 0 的维
TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, ZeroDimOfX)
{
    float x[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    float rois[1][5] = {{0.0f, 0.0f, 0.0f, 1.0f, 1.0f}};
    float y[1] = {0.0f};
    int32_t argmax[1] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 0, 2, 2}, {1, 5}, {1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 1, 1, 1.0f, 1.0f, 1, KERNEL_STATUS_PARAM_INVALID);
}

// roi_batch_index 大于等于 x 的 batch 大小
TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, RoiBatchIndexOutOfRange)
{
    float x[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    float rois[1][5] = {{1.0f, 0.0f, 0.0f, 1.0f, 1.0f}};
    float y[1] = {0.0f};
    int32_t argmax[1] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 5}, {1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 1, 1, 1.0f, 1.0f, 1, KERNEL_STATUS_PARAM_INVALID);
}

// roi_batch_index 为负数
TEST_F(TEST_ROIPOOLINGWITHARGMAX_UT, NegativeRoiBatchIndex)
{
    float x[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    float rois[1][5] = {{-1.0f, 0.0f, 0.0f, 1.0f, 1.0f}};
    float y[1] = {0.0f};
    int32_t argmax[1] = {0};
    int32_t roiActualNum[1] = {1};

    vector<vector<int64_t>> shapes = {{1, 1, 2, 2}, {1, 5}, {1}, {1, 1, 1, 1}, {1, 1, 1, 1}};
    vector<DataType> dataTypes = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<void*> datas = {x, rois, roiActualNum, y, argmax};
    RunRoiPoolingWithArgMax(shapes, dataTypes, datas, 1, 1, 1.0f, 1.0f, 1, KERNEL_STATUS_PARAM_INVALID);
}
