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
 * \file test_yolo_v5_detection_output_infershape.cpp
 * \brief Infershape UT for YoloV5DetectionOutput (ascend950)。
 *
 * InferShape 仅读 img_info(index 9) 第 0 维作为 batch, 并读取属性 post_nms_topn(6)/out_box_dim(12)。
 * InferShapeContextFaker::Attr 忽略属性名、按 AppendAttr 顺序定位, 覆盖非默认属性时须完整提供 14 个。
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>

#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

namespace {
constexpr int64_t kBoxes = 3;      // boxes
constexpr int64_t kClasses = 80;   // classes
constexpr int64_t kImgInfoIdx = 9; // 动态输入 x 的第 10 张
constexpr int64_t kGridH = 8;      // 特征图高
constexpr int64_t kGridW = 8;      // 特征图宽

gert::InfershapeContextPara::TensorDescription MakeTensor(const gert::StorageShape& shape,
                                                          ge::DataType dtype = ge::DT_FLOAT16)
{
    return gert::InfershapeContextPara::TensorDescription(shape, dtype, ge::FORMAT_ND);
}

// 10 个输入张量：coord×3 + obj×3 + cls×3 + img_info，img_info 位于 index 9。
std::vector<gert::InfershapeContextPara::TensorDescription> MakeInputs(int64_t batch)
{
    std::vector<gert::InfershapeContextPara::TensorDescription> inputs;
    for (int64_t i = 0; i < kBoxes; ++i) {
        inputs.emplace_back(MakeTensor({{batch, kBoxes * 4, kGridH * kGridW}, {batch, kBoxes * 4, kGridH * kGridW}}));
    }
    for (int64_t i = 0; i < kBoxes; ++i) {
        inputs.emplace_back(MakeTensor({{batch, kBoxes, kGridH, kGridW}, {batch, kBoxes, kGridH, kGridW}}));
    }
    for (int64_t i = 0; i < kBoxes; ++i) {
        inputs.emplace_back(MakeTensor({{batch, kClasses, kGridH, kGridW}, {batch, kClasses, kGridH, kGridW}}));
    }
    inputs.emplace_back(MakeTensor({{batch, 4}, {batch, 4}})); // img_info
    return inputs;
}

// 等价于 MakeInputs，但把 img_info 替换为调用方指定的形状（用于非法 rank 用例）。
std::vector<gert::InfershapeContextPara::TensorDescription> MakeInputsWithImgInfo(const gert::StorageShape& imgInfo)
{
    const gert::Shape& shape = imgInfo.GetShape();
    auto inputs = MakeInputs(shape.GetDimNum() > 0 ? shape.GetDim(0) : 1);
    inputs[kImgInfoIdx] = MakeTensor(imgInfo);
    return inputs;
}

// 14 属性按 def 声明顺序完整提供（faker 按顺序定位，与属性名无关）：
// biases, boxes, coords, classes, relative, obj_threshold, post_nms_topn, score_threshold,
// iou_threshold, pre_nms_topn, N, resize_origin_img_to_net, out_box_dim, alpha
std::vector<gert::InfershapeContextPara::OpAttr> MakeFullAttrs(int64_t postNmsTopn, int64_t outBoxDim)
{
    return {
        gert::InfershapeContextPara::OpAttr(
            "biases", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>(
                          {10.0f, 13.0f, 16.0f, 30.0f, 33.0f, 23.0f, 30.0f, 61.0f, 62.0f, 45.0f, 59.0f, 119.0f, 116.0f,
                           90.0f, 156.0f, 198.0f, 373.0f, 326.0f})),
        gert::InfershapeContextPara::OpAttr("boxes", Ops::Cv::AnyValue::CreateFrom<int64_t>(kBoxes)),
        gert::InfershapeContextPara::OpAttr("coords", Ops::Cv::AnyValue::CreateFrom<int64_t>(4)),
        gert::InfershapeContextPara::OpAttr("classes", Ops::Cv::AnyValue::CreateFrom<int64_t>(kClasses)),
        gert::InfershapeContextPara::OpAttr("relative", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
        gert::InfershapeContextPara::OpAttr("obj_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.5f)),
        gert::InfershapeContextPara::OpAttr("post_nms_topn", Ops::Cv::AnyValue::CreateFrom<int64_t>(postNmsTopn)),
        gert::InfershapeContextPara::OpAttr("score_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.5f)),
        gert::InfershapeContextPara::OpAttr("iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.45f)),
        gert::InfershapeContextPara::OpAttr("pre_nms_topn", Ops::Cv::AnyValue::CreateFrom<int64_t>(512)),
        gert::InfershapeContextPara::OpAttr("N", Ops::Cv::AnyValue::CreateFrom<int64_t>(10)),
        gert::InfershapeContextPara::OpAttr("resize_origin_img_to_net", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
        gert::InfershapeContextPara::OpAttr("out_box_dim", Ops::Cv::AnyValue::CreateFrom<int64_t>(outBoxDim)),
        gert::InfershapeContextPara::OpAttr("alpha", Ops::Cv::AnyValue::CreateFrom<float>(2.0f)),
    };
}

std::vector<gert::InfershapeContextPara::TensorDescription> MakeOutputs()
{
    return {
        MakeTensor({{}, {}}),               // box_out
        MakeTensor({{}, {}}, ge::DT_INT32), // box_out_num
    };
}
} // namespace

class YoloV5DetectionOutputInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "YoloV5DetectionOutputInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "YoloV5DetectionOutputInfershape TearDown" << std::endl; }
};

/* ------------------------------ 成功路径 ------------------------------ */

TEST_F(YoloV5DetectionOutputInfershape, infershape_out_box_dim_3_batch1)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(1), MakeOutputs(),
                                                      MakeFullAttrs(512, 3));
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 6, 512}, {1, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(YoloV5DetectionOutputInfershape, infershape_out_box_dim_3_batch4)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(4), MakeOutputs(),
                                                      MakeFullAttrs(512, 3));
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 6, 512}, {4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(YoloV5DetectionOutputInfershape, infershape_out_box_dim_2_batch1)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(1), MakeOutputs(),
                                                      MakeFullAttrs(512, 2));
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 6 * 512}, {1, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(YoloV5DetectionOutputInfershape, infershape_out_box_dim_2_batch4)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(4), MakeOutputs(),
                                                      MakeFullAttrs(512, 2));
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 6 * 512}, {4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(YoloV5DetectionOutputInfershape, infershape_nondefault_post_nms_topn_128_dim3)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(4), MakeOutputs(),
                                                      MakeFullAttrs(128, 3));
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 6, 128}, {4, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(YoloV5DetectionOutputInfershape, infershape_nondefault_post_nms_topn_128_dim2)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(2), MakeOutputs(),
                                                      MakeFullAttrs(128, 2));
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 6 * 128}, {2, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 补充：完全不传 attrs，验证实现内建的默认值 post_nms_topn=512、out_box_dim=3。
TEST_F(YoloV5DetectionOutputInfershape, infershape_default_attrs_fallback_batch2)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(2), MakeOutputs());
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 6, 512}, {2, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/* ------------------------------ 失败路径 ------------------------------ */

TEST_F(YoloV5DetectionOutputInfershape, infershape_rejects_img_info_rank1)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputsWithImgInfo({{4}, {4}}),
                                                      MakeOutputs(), MakeFullAttrs(512, 3));
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(YoloV5DetectionOutputInfershape, infershape_rejects_post_nms_topn_zero)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(1), MakeOutputs(),
                                                      MakeFullAttrs(0, 3));
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(YoloV5DetectionOutputInfershape, infershape_rejects_post_nms_topn_negative)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(1), MakeOutputs(),
                                                      MakeFullAttrs(-1, 3));
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(YoloV5DetectionOutputInfershape, infershape_rejects_invalid_out_box_dim)
{
    gert::InfershapeContextPara infershapeContextPara("YoloV5DetectionOutput", MakeInputs(1), MakeOutputs(),
                                                      MakeFullAttrs(512, 4));
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}
