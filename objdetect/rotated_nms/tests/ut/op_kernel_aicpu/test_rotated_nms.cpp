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

using namespace aicpu;

namespace {
// 与 canndev rotated_nms 源侧用例保持一致的数据
constexpr int64_t kBoxesNum = 4;
constexpr int64_t kBoxInfoLen = 5;
const float kBoxes[kBoxesNum * kBoxInfoLen] = {44, 30, 28, 46, 18, 27, 34, 46, 29, 11,
                                               30, 21, 20, 14, 12, 8,  29, 37, 3,  12};
const float kAngleScores[kBoxesNum] = {107.0F, 97.0F, 103.0F, 85.0F};
const float kRadianScores[kBoxesNum] = {1.8F, 1.6F, 1.8F, 1.4F};
// 得分从高到低依次为 0、2、1、3，所有框均被保留
const int32_t kExpectIndices[kBoxesNum] = {0, 2, 1, 3};
const float kExpectBoxes[kBoxesNum * kBoxInfoLen] = {44, 30, 28, 46, 18, 30, 21, 20, 14, 12,
                                                     27, 34, 46, 29, 11, 8,  29, 37, 3,  12};
} // namespace

class TEST_ROTATED_NMS_UT : public testing::Test {};

TEST_F(TEST_ROTATED_NMS_UT, angle_input_success)
{
    float boxes[kBoxesNum * kBoxInfoLen];
    float scores[kBoxesNum];
    int32_t labels[kBoxesNum];
    for (int64_t i = 0; i < kBoxesNum * kBoxInfoLen; i++) {
        boxes[i] = kBoxes[i];
    }
    for (int64_t i = 0; i < kBoxesNum; i++) {
        scores[i] = kAngleScores[i];
        labels[i] = 0;
    }
    float selectedDetections[kBoxesNum * kBoxInfoLen] = {0};
    int32_t keepIndices[kBoxesNum] = {0};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "RotatedNMS", "RotatedNMS")
        .Input({"boxes", DT_FLOAT, {kBoxesNum, kBoxInfoLen}, (void*)boxes})
        .Input({"scores", DT_FLOAT, {kBoxesNum}, (void*)scores})
        .Input({"labels", DT_INT32, {kBoxesNum}, (void*)labels})
        .Output({"selected_detections", DT_FLOAT, {kBoxesNum, kBoxInfoLen}, (void*)selectedDetections})
        .Output({"keep_indices", DT_INT32, {kBoxesNum}, (void*)keepIndices})
        .Attr("iou_threshold", 0.5F)
        .Attr("is_angle", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    for (int64_t i = 0; i < kBoxesNum * kBoxInfoLen; i++) {
        EXPECT_FLOAT_EQ(selectedDetections[i], kExpectBoxes[i]);
    }
    for (int64_t i = 0; i < kBoxesNum; i++) {
        EXPECT_EQ(keepIndices[i], kExpectIndices[i]);
    }
}

TEST_F(TEST_ROTATED_NMS_UT, radian_input_success)
{
    float boxes[kBoxesNum * kBoxInfoLen];
    float scores[kBoxesNum];
    int32_t labels[kBoxesNum];
    for (int64_t i = 0; i < kBoxesNum * kBoxInfoLen; i++) {
        boxes[i] = kBoxes[i];
    }
    for (int64_t i = 0; i < kBoxesNum; i++) {
        scores[i] = kRadianScores[i];
        labels[i] = 0;
    }
    float selectedDetections[kBoxesNum * kBoxInfoLen] = {0};
    int32_t keepIndices[kBoxesNum] = {0};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "RotatedNMS", "RotatedNMS")
        .Input({"boxes", DT_FLOAT, {kBoxesNum, kBoxInfoLen}, (void*)boxes})
        .Input({"scores", DT_FLOAT, {kBoxesNum}, (void*)scores})
        .Input({"labels", DT_INT32, {kBoxesNum}, (void*)labels})
        .Output({"selected_detections", DT_FLOAT, {kBoxesNum, kBoxInfoLen}, (void*)selectedDetections})
        .Output({"keep_indices", DT_INT32, {kBoxesNum}, (void*)keepIndices})
        .Attr("iou_threshold", 0.5F)
        .Attr("is_angle", false);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    for (int64_t i = 0; i < kBoxesNum * kBoxInfoLen; i++) {
        EXPECT_FLOAT_EQ(selectedDetections[i], kExpectBoxes[i]);
    }
    for (int64_t i = 0; i < kBoxesNum; i++) {
        EXPECT_EQ(keepIndices[i], kExpectIndices[i]);
    }
}

TEST_F(TEST_ROTATED_NMS_UT, suppress_overlapped_boxes)
{
    // 两个完全重合的框，IoU 为 1，得分低的框应被抑制
    constexpr int64_t kCaseBoxesNum = 2;
    float boxes[kCaseBoxesNum * kBoxInfoLen] = {10, 10, 4, 4, 0, 10, 10, 4, 4, 0};
    float scores[kCaseBoxesNum] = {0.9F, 0.8F};
    int32_t labels[kCaseBoxesNum] = {0, 0};
    float selectedDetections[kCaseBoxesNum * kBoxInfoLen] = {0};
    int32_t keepIndices[kCaseBoxesNum] = {-1, -1};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "RotatedNMS", "RotatedNMS")
        .Input({"boxes", DT_FLOAT, {kCaseBoxesNum, kBoxInfoLen}, (void*)boxes})
        .Input({"scores", DT_FLOAT, {kCaseBoxesNum}, (void*)scores})
        .Input({"labels", DT_INT32, {kCaseBoxesNum}, (void*)labels})
        .Output({"selected_detections", DT_FLOAT, {kCaseBoxesNum, kBoxInfoLen}, (void*)selectedDetections})
        .Output({"keep_indices", DT_INT32, {kCaseBoxesNum}, (void*)keepIndices})
        .Attr("iou_threshold", 0.5F)
        .Attr("is_angle", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    EXPECT_EQ(keepIndices[0], 0);
    EXPECT_EQ(keepIndices[1], -1);
    for (int64_t i = 0; i < kBoxInfoLen; i++) {
        EXPECT_FLOAT_EQ(selectedDetections[i], boxes[i]);
    }
    for (int64_t i = kBoxInfoLen; i < kCaseBoxesNum * kBoxInfoLen; i++) {
        EXPECT_FLOAT_EQ(selectedDetections[i], 0.0F);
    }
}

TEST_F(TEST_ROTATED_NMS_UT, xy_mode_suppress_overlapped_boxes)
{
    // mode 为 1 时输入按 (x1, y1, x2, y2, angle) 解析，完全重合的框仍应被抑制
    constexpr int64_t kCaseBoxesNum = 2;
    float boxes[kCaseBoxesNum * kBoxInfoLen] = {0, 0, 4, 4, 0, 0, 0, 4, 4, 0};
    float scores[kCaseBoxesNum] = {0.9F, 0.8F};
    int32_t labels[kCaseBoxesNum] = {0, 0};
    float selectedDetections[kCaseBoxesNum * kBoxInfoLen] = {0};
    int32_t keepIndices[kCaseBoxesNum] = {-1, -1};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "RotatedNMS", "RotatedNMS")
        .Input({"boxes", DT_FLOAT, {kCaseBoxesNum, kBoxInfoLen}, (void*)boxes})
        .Input({"scores", DT_FLOAT, {kCaseBoxesNum}, (void*)scores})
        .Input({"labels", DT_INT32, {kCaseBoxesNum}, (void*)labels})
        .Output({"selected_detections", DT_FLOAT, {kCaseBoxesNum, kBoxInfoLen}, (void*)selectedDetections})
        .Output({"keep_indices", DT_INT32, {kCaseBoxesNum}, (void*)keepIndices})
        .Attr("iou_threshold", 0.5F)
        .Attr("is_angle", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    EXPECT_EQ(keepIndices[0], 0);
    EXPECT_EQ(keepIndices[1], -1);
}

TEST_F(TEST_ROTATED_NMS_UT, input_num_mismatch_failed)
{
    float boxes[kBoxesNum * kBoxInfoLen] = {0};
    float scores[kBoxesNum] = {0};
    float selectedDetections[kBoxesNum * kBoxInfoLen] = {0};
    int32_t keepIndices[kBoxesNum] = {0};

    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(nodeDef.get(), "RotatedNMS", "RotatedNMS")
        .Input({"boxes", DT_FLOAT, {kBoxesNum, kBoxInfoLen}, (void*)boxes})
        .Input({"scores", DT_FLOAT, {kBoxesNum}, (void*)scores})
        .Output({"selected_detections", DT_FLOAT, {kBoxesNum, kBoxInfoLen}, (void*)selectedDetections})
        .Output({"keep_indices", DT_INT32, {kBoxesNum}, (void*)keepIndices})
        .Attr("iou_threshold", 0.5F)
        .Attr("is_angle", true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
}
