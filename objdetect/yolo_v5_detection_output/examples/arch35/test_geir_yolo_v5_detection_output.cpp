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
 * \file test_geir_yolo_v5_detection_output.cpp
 * \brief YoloV5DetectionOutput GE IR 图模式样例（ascend950，PyPTO kernel）
 *
 * 确定性输入：1 batch、3 个尺度(4x4)、boxes=1、classes=1、coord=0.75、obj=cls≈0.9、
 * img_info=[4,4,4,4]、锚框先验取极小值。三个尺度几何完全一致，scale-1/2 的候选框与
 * scale-0 对应框重合而被抑制，因此期望有效框数为 16，且坐标为交换后的整数格点。
 *
 * dtype 由环境变量 YOLO_IO_DTYPE 选择：fp16（默认）或 fp32，覆盖原型声明的两种 dtype。
 */

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "../../op_graph/yolo_v5_detection_output_proto.h"

namespace {

constexpr int32_t kSuccess = 0;
constexpr int32_t kFailed = -1;

constexpr int64_t kNumInputs = 10;
constexpr int64_t kBatch = 1;
constexpr int64_t kBoxes = 1;
constexpr int64_t kClasses = 1;
constexpr int64_t kGridH = 4;
constexpr int64_t kGridW = 4;
constexpr int64_t kGridSize = kGridH * kGridW;
constexpr int64_t kPostNmsTopn = 64;
constexpr int64_t kBoxOutPlanes = 6; // x1,y1,x2,y2,score,label
constexpr int64_t kBoxOutNumDim = 8;
constexpr int32_t kExpectedCount = 16;

// fp16 位模式: 0.75, 0.9(0x3B33≈0.89990), 4.0
constexpr uint16_t kHalfCoord = 0x3A00;
constexpr uint16_t kHalfProb = 0x3B33;
constexpr uint16_t kHalfImg = 0x4400;

const std::vector<std::vector<int64_t>> kInputShapes = {
    {kBatch, kBoxes * 4, kGridSize},    {kBatch, kBoxes * 4, kGridSize},
    {kBatch, kBoxes * 4, kGridSize},    {kBatch, kBoxes, kGridH, kGridW},
    {kBatch, kBoxes, kGridH, kGridW},   {kBatch, kBoxes, kGridH, kGridW},
    {kBatch, kClasses, kGridH, kGridW}, {kBatch, kClasses, kGridH, kGridW},
    {kBatch, kClasses, kGridH, kGridW}, {kBatch, 4},
};

// scale-0 各格 x1/y1 与 x2/y2 的期望值(交换后): 边缘格 x2 被单侧裁剪为 img-1 后交换。
constexpr float kExpectedX1[4] = {1.0f, 2.0f, 3.0f, 3.0f};
constexpr float kExpectedY1[4] = {1.0f, 2.0f, 3.0f, 3.0f};
constexpr float kExpectedX2[4] = {1.0f, 2.0f, 3.0f, 4.0f};
constexpr float kExpectedY2[4] = {1.0f, 2.0f, 3.0f, 4.0f};

// fp16 下锚框半宽被舍入，坐标恰为整数格点；fp32 保留半宽 1.125e-4 的偏移，需容差比较。
constexpr float kCoordTolFp32 = 1e-3f;

int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

// 输入/输出 dtype：环境变量 YOLO_IO_DTYPE=fp32 切换，默认 fp16。
ge::DataType IoDtype()
{
    const char* env = std::getenv("YOLO_IO_DTYPE");
    return (env != nullptr && std::string(env) == "fp32") ? ge::DT_FLOAT : ge::DT_FLOAT16;
}

int64_t IoElemBytes() { return (IoDtype() == ge::DT_FLOAT) ? 4 : 2; }

float HalfToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant != 0) {
            uint32_t m = mant;
            int e = -1;
            do {
                m <<= 1;
                ++e;
            } while ((m & 0x400u) == 0);
            bits = sign | ((127u - 15u - static_cast<uint32_t>(e)) << 23) | ((m & 0x3ffu) << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint16_t ReadHalf(const uint8_t* data, int64_t offset)
{
    uint16_t raw = 0;
    std::memcpy(&raw, data + offset, sizeof(raw));
    return raw;
}

std::vector<uint8_t> MakeInputData(int64_t index)
{
    const int64_t elems = ShapeSize(kInputShapes[static_cast<size_t>(index)]);
    const int64_t elemBytes = IoElemBytes();
    std::vector<uint8_t> data(static_cast<size_t>(elems * elemBytes));
    if (elemBytes == 2) {
        const uint16_t value = (index < 3) ? kHalfCoord : ((index < 9) ? kHalfProb : kHalfImg);
        for (int64_t i = 0; i < elems; ++i) {
            std::memcpy(data.data() + i * 2, &value, sizeof(value));
        }
    } else {
        const float value = (index < 3) ? 0.75f : ((index < 9) ? 0.9f : 4.0f);
        for (int64_t i = 0; i < elems; ++i) {
            std::memcpy(data.data() + i * 4, &value, sizeof(value));
        }
    }
    return data;
}

void PrintTensorDesc(const char* tag, const ge::Tensor& tensor)
{
    const auto& desc = tensor.GetTensorDesc();
    const auto dims = desc.GetShape().GetDims();
    std::cout << tag << " dtype=" << static_cast<int32_t>(desc.GetDataType()) << " shape=[";
    for (size_t i = 0; i < dims.size(); ++i) {
        std::cout << (i == 0 ? "" : ",") << dims[i];
    }
    std::cout << "] bytes=" << tensor.GetSize() << std::endl;
}

float ReadBoxValue(const uint8_t* boxData, int64_t plane, int64_t index)
{
    const int64_t elemBytes = IoElemBytes();
    const int64_t offset = (plane * kPostNmsTopn + index) * elemBytes;
    if (elemBytes == 2) {
        return HalfToFloat(ReadHalf(boxData, offset));
    }
    float value = 0.0f;
    std::memcpy(&value, boxData + offset, sizeof(value));
    return value;
}

bool CheckOutput(const std::vector<ge::Tensor>& outputs)
{
    if (outputs.size() != 2) {
        std::cerr << "unexpected output count: " << outputs.size() << std::endl;
        return false;
    }

    PrintTensorDesc("[GEIR] out[0] box_out", outputs[0]);
    PrintTensorDesc("[GEIR] out[1] box_out_num", outputs[1]);

    const auto boxDims = outputs[0].GetTensorDesc().GetShape().GetDims();
    const auto numDims = outputs[1].GetTensorDesc().GetShape().GetDims();
    const std::vector<int64_t> expectedBoxShape = {kBatch, kBoxOutPlanes, kPostNmsTopn};
    const std::vector<int64_t> expectedNumShape = {kBatch, kBoxOutNumDim};
    if (boxDims != expectedBoxShape || numDims != expectedNumShape ||
        outputs[0].GetTensorDesc().GetDataType() != IoDtype() ||
        outputs[1].GetTensorDesc().GetDataType() != ge::DT_INT32) {
        std::cerr << "unexpected output descriptor" << std::endl;
        return false;
    }

    const uint8_t* boxData = outputs[0].GetData();
    const uint8_t* numData = outputs[1].GetData();
    if (boxData == nullptr || numData == nullptr) {
        std::cerr << "output data is null" << std::endl;
        return false;
    }

    int32_t valid = 0;
    std::memcpy(&valid, numData, sizeof(valid));
    if (valid != kExpectedCount) {
        std::cerr << "valid_num = " << valid << ", expected " << kExpectedCount << std::endl;
        return false;
    }

    bool pass = true;
    for (int64_t i = 0; i < kExpectedCount; ++i) {
        const int64_t row = i / kGridW;
        const int64_t col = i % kGridW;
        const float x1 = ReadBoxValue(boxData, 0, i);
        const float y1 = ReadBoxValue(boxData, 1, i);
        const float x2 = ReadBoxValue(boxData, 2, i);
        const float y2 = ReadBoxValue(boxData, 3, i);
        const float score = ReadBoxValue(boxData, 4, i);
        const float label = ReadBoxValue(boxData, 5, i);
        const float tol = (IoDtype() == ge::DT_FLOAT) ? kCoordTolFp32 : 0.0f;
        if (!(std::fabs(x1 - kExpectedX1[col]) <= tol) || !(std::fabs(y1 - kExpectedY1[row]) <= tol) ||
            !(std::fabs(x2 - kExpectedX2[col]) <= tol) || !(std::fabs(y2 - kExpectedY2[row]) <= tol) || label != 0.0f ||
            !(score > 0.5f && score <= 1.0f)) {
            std::cerr << "box[" << i << "] x1=" << x1 << " y1=" << y1 << " x2=" << x2 << " y2=" << y2
                      << " score=" << score << " label=" << label << std::endl;
            pass = false;
        }
        if (i < 4) {
            std::cout << "[GEIR] box[" << i << "] x1=" << x1 << " y1=" << y1 << " x2=" << x2 << " y2=" << y2
                      << " score=" << score << " label=" << label << std::endl;
        }
    }
    std::cout << "[GEIR] valid_num=" << valid << " (expected " << kExpectedCount << ")" << std::endl;
    return pass;
}

} // namespace

int main(int argc, char** argv)
{
    (void)argc;
    (void)argv;

    const char* deviceEnv = std::getenv("TILE_FWK_DEVICE_ID");
    const std::string deviceId = (deviceEnv != nullptr) ? deviceEnv : "0";

    std::map<ge::AscendString, ge::AscendString> globalOptions;
    globalOptions.emplace(ge::AscendString("ge.exec.deviceId"), ge::AscendString(deviceId.c_str()));
    globalOptions.emplace(ge::AscendString("ge.graphRunMode"), ge::AscendString("1"));
    ge::Status ret = ge::GEInitialize(globalOptions);
    if (ret != ge::GRAPH_SUCCESS) {
        std::cerr << "[GEIR] GEInitialize failed: " << ret << " device=" << deviceId << std::endl;
        return kFailed;
    }
    std::cout << "[GEIR] GEInitialize ok, device=" << deviceId << std::endl;

    int32_t exitCode = kFailed;
    {
        ge::Graph graph("yolo_v5_detection_output_geir_graph");
        auto yolo = ge::op::YoloV5DetectionOutput("yolo_v5_detection_output");
        yolo.create_dynamic_input_x(static_cast<uint32_t>(kNumInputs), false);

        std::vector<ge::Tensor> inputTensors;
        std::vector<std::vector<uint8_t>> inputBuffers;
        std::vector<ge::Operator> graphInputs;
        inputTensors.reserve(kNumInputs);
        inputBuffers.reserve(kNumInputs);
        graphInputs.reserve(kNumInputs);

        for (int64_t i = 0; i < kNumInputs; ++i) {
            inputBuffers.push_back(MakeInputData(i));

            // feeds 用具体 shape; 图描述携带 shape range 走动态 shape 编译, batch 维放开为 [1,8]。
            const std::vector<int64_t>& shape = kInputShapes[static_cast<size_t>(i)];
            ge::TensorDesc feedDesc(ge::Shape(shape), ge::FORMAT_ND, IoDtype());
            feedDesc.SetPlacement(ge::kPlacementHost);
            feedDesc.SetRealDimCnt(shape.size());
            ge::Tensor tensor(feedDesc);
            tensor.SetData(inputBuffers[static_cast<size_t>(i)].data(), inputBuffers[static_cast<size_t>(i)].size());
            inputTensors.push_back(tensor);

            std::vector<int64_t> dynShape = shape;
            dynShape[0] = -1;
            ge::TensorDesc graphDesc(ge::Shape(dynShape), ge::FORMAT_ND, IoDtype());
            graphDesc.SetPlacement(ge::kPlacementHost);
            graphDesc.SetRealDimCnt(dynShape.size());
            graphDesc.SetOriginShape(ge::Shape(dynShape));
            std::vector<std::pair<int64_t, int64_t>> shapeRange;
            shapeRange.reserve(shape.size());
            for (size_t d = 0; d < shape.size(); ++d) {
                if (d == 0) {
                    shapeRange.emplace_back(1, 8);
                } else {
                    shapeRange.emplace_back(shape[d], shape[d]);
                }
            }
            if (graphDesc.SetShapeRange(shapeRange) != ge::GRAPH_SUCCESS) {
                std::cerr << "[GEIR] SetShapeRange failed for input " << i << std::endl;
                break;
            }

            const std::string name = "x" + std::to_string(i);
            auto dataOp = ge::op::Data(name).set_attr_index(i);
            dataOp.update_input_desc_x(graphDesc);
            dataOp.update_output_desc_y(graphDesc);
            graph.AddOp(dataOp);
            graphInputs.push_back(dataOp);

            yolo.update_dynamic_input_desc_x(static_cast<uint32_t>(i), graphDesc);
            yolo.set_dynamic_input_x(static_cast<uint32_t>(i), dataOp);
        }

        // 14 个属性，与 REG_OP(YoloV5DetectionOutput) 声明顺序/名称一致
        std::vector<float> biases = {1e-4f, 1e-4f, 1e-4f, 1e-4f, 1e-4f, 1e-4f};
        yolo.set_attr_biases(biases);
        yolo.set_attr_boxes(kBoxes);
        yolo.set_attr_coords(static_cast<int64_t>(4));
        yolo.set_attr_classes(kClasses);
        yolo.set_attr_relative(true);
        yolo.set_attr_obj_threshold(0.5f);
        yolo.set_attr_post_nms_topn(kPostNmsTopn);
        yolo.set_attr_score_threshold(0.5f);
        yolo.set_attr_iou_threshold(0.45f);
        yolo.set_attr_pre_nms_topn(static_cast<int64_t>(512));
        yolo.set_attr_N(kNumInputs);
        yolo.set_attr_resize_origin_img_to_net(false);
        yolo.set_attr_out_box_dim(static_cast<int64_t>(3));
        yolo.set_attr_alpha(2.0f);

        // 输出 batch 维动态；其余维与 infershape 契约一致
        ge::TensorDesc boxOutDesc(ge::Shape({-1, kBoxOutPlanes, kPostNmsTopn}), ge::FORMAT_ND, IoDtype());
        boxOutDesc.SetOriginShape(ge::Shape({-1, kBoxOutPlanes, kPostNmsTopn}));
        (void)boxOutDesc.SetShapeRange({{1, 8}, {kBoxOutPlanes, kBoxOutPlanes}, {kPostNmsTopn, kPostNmsTopn}});
        ge::TensorDesc boxNumDesc(ge::Shape({-1, kBoxOutNumDim}), ge::FORMAT_ND, ge::DT_INT32);
        boxNumDesc.SetOriginShape(ge::Shape({-1, kBoxOutNumDim}));
        (void)boxNumDesc.SetShapeRange({{1, 8}, {kBoxOutNumDim, kBoxOutNumDim}});
        yolo.update_output_desc_box_out(boxOutDesc);
        yolo.update_output_desc_box_out_num(boxNumDesc);

        if (graphInputs.size() != kNumInputs) {
            std::cerr << "[GEIR] input preparation failed" << std::endl;
        } else {
            graph.SetInputs(graphInputs).SetOutputs({yolo});

            std::map<ge::AscendString, ge::AscendString> sessionOptions;
            std::map<ge::AscendString, ge::AscendString> graphOptions;
            ge::Session session(sessionOptions);
            ret = session.AddGraph(0, graph, graphOptions);
            if (ret != ge::GRAPH_SUCCESS) {
                std::cerr << "[GEIR] AddGraph failed: " << ret << " msg=" << ge::GEGetErrorMsgV2().GetString()
                          << std::endl;
            } else {
                std::vector<ge::Tensor> outputs;
                ret = session.RunGraph(0, inputTensors, outputs);
                if (ret != ge::GRAPH_SUCCESS) {
                    std::cerr << "[GEIR] RunGraph failed: " << ret << " msg=" << ge::GEGetErrorMsgV2().GetString()
                              << std::endl;
                } else if (CheckOutput(outputs)) {
                    exitCode = kSuccess;
                }
            }
        }
    }

    ret = ge::GEFinalize();
    if (ret != ge::GRAPH_SUCCESS) {
        std::cerr << "[GEIR] GEFinalize failed: " << ret << std::endl;
        return kFailed;
    }
    std::cout << "[GEIR] " << (exitCode == kSuccess ? "SUCCESS" : "FAILED") << std::endl;
    return exitCode;
}
