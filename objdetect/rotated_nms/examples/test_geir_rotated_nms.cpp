/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <iostream>
#include <map>
#include <new>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "graph/operator.h"
#include "graph/operator_reg.h"
#include "ops_proto_cv.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
}

using namespace ge;

namespace {
constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
constexpr int64_t kBoxesNum = 4;
constexpr int64_t kBoxInfoLen = 5;
constexpr int64_t kOutputShapeSize = kBoxesNum * kBoxInfoLen;
constexpr double kTolerance = 1e-5;

const float kBoxes[kOutputShapeSize] = {44, 30, 28, 46, 18, 27, 34, 46, 29, 11, 30, 21, 20, 14, 12, 8, 29, 37, 3, 12};
const float kScores[kBoxesNum] = {107.0F, 97.0F, 103.0F, 85.0F};
const int32_t kLabels[kBoxesNum] = {0, 0, 0, 0};
const float kIouThreshold = 0.5F;

// 得分从高到低依次为 0、2、1、3，所有框均被保留
const int32_t kExpectIndices[kBoxesNum] = {0, 2, 1, 3};
const float kExpectDetections[kOutputShapeSize] = {44, 30, 28, 46, 18, 30, 21, 20, 14, 12,
                                                   27, 34, 46, 29, 11, 8,  29, 37, 3,  12};

std::string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

const char* DataTypeToString(DataType dtype)
{
    switch (dtype) {
        case DT_FLOAT:
            return "DT_FLOAT";
        case DT_FLOAT16:
            return "DT_FLOAT16";
        case DT_INT32:
            return "DT_INT32";
        case DT_INT64:
            return "DT_INT64";
        default:
            return "DTYPE_UNKNOWN";
    }
}

int32_t GenFloatData(const std::vector<int64_t>& shape, const float* value, size_t valueSize, Tensor& tensor,
                     TensorDesc& desc)
{
    desc.SetRealDimCnt(shape.size());
    size_t size = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        size *= static_cast<size_t>(shape[i]);
    }
    if (size != valueSize) {
        std::cout << GetTime() << " - ERROR - input data size mismatch, shape size: " << size
                  << ", data size: " << valueSize << std::endl;
        return kFailed;
    }

    float* data = new (std::nothrow) float[size];
    if (data == nullptr) {
        std::cout << GetTime() << " - ERROR - allocate input data failed" << std::endl;
        return kFailed;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = value[i];
    }
    const uint32_t dataLen = static_cast<uint32_t>(size * sizeof(float));
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(data), dataLen);
    delete[] data;
    return kSuccess;
}

int32_t GenInt32Data(const std::vector<int64_t>& shape, const int32_t* value, size_t valueSize, Tensor& tensor,
                     TensorDesc& desc)
{
    desc.SetRealDimCnt(shape.size());
    size_t size = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        size *= static_cast<size_t>(shape[i]);
    }
    if (size != valueSize) {
        std::cout << GetTime() << " - ERROR - input data size mismatch, shape size: " << size
                  << ", data size: " << valueSize << std::endl;
        return kFailed;
    }

    int32_t* data = new (std::nothrow) int32_t[size];
    if (data == nullptr) {
        std::cout << GetTime() << " - ERROR - allocate input data failed" << std::endl;
        return kFailed;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = value[i];
    }
    const uint32_t dataLen = static_cast<uint32_t>(size * sizeof(int32_t));
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(data), dataLen);
    delete[] data;
    return kSuccess;
}

int32_t AddFloatInputNode(const std::string& name, uint32_t index, const std::vector<int64_t>& shape,
                          const float* value, size_t valueSize, std::vector<Tensor>& input,
                          std::vector<Operator>& inputs, Graph& graph, Operator& placeholder)
{
    op::Data data(name.c_str());
    data.set_attr_index(index);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    Tensor inputTensor;
    if (GenFloatData(shape, value, valueSize, inputTensor, desc) != kSuccess) {
        std::cout << GetTime() << " - ERROR - [XIR]: Generate input data [" << name << "] failed" << std::endl;
        return kFailed;
    }
    data.update_input_desc_x(desc);
    placeholder = data;
    input.push_back(inputTensor);
    graph.AddOp(placeholder);
    inputs.push_back(placeholder);
    return kSuccess;
}

int32_t AddInt32InputNode(const std::string& name, uint32_t index, const std::vector<int64_t>& shape,
                          const int32_t* value, size_t valueSize, std::vector<Tensor>& input,
                          std::vector<Operator>& inputs, Graph& graph, Operator& placeholder)
{
    op::Data data(name.c_str());
    data.set_attr_index(index);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_INT32);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    Tensor inputTensor;
    if (GenInt32Data(shape, value, valueSize, inputTensor, desc) != kSuccess) {
        std::cout << GetTime() << " - ERROR - [XIR]: Generate input data [" << name << "] failed" << std::endl;
        return kFailed;
    }
    data.update_input_desc_x(desc);
    placeholder = data;
    input.push_back(inputTensor);
    graph.AddOp(placeholder);
    inputs.push_back(placeholder);
    return kSuccess;
}

int32_t CreateOppInGraph(std::vector<Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                         Graph& graph)
{
    auto rotatedNms = op::RotatedNMS("RotatedNMS");

    Operator boxes;
    if (AddFloatInputNode("boxes", 0, {kBoxesNum, kBoxInfoLen}, kBoxes, sizeof(kBoxes) / sizeof(float), input, inputs,
                          graph, boxes) != kSuccess) {
        return kFailed;
    }
    Operator scores;
    if (AddFloatInputNode("scores", 1, {kBoxesNum}, kScores, sizeof(kScores) / sizeof(float), input, inputs, graph,
                          scores) != kSuccess) {
        return kFailed;
    }
    Operator labels;
    if (AddInt32InputNode("labels", 2, {kBoxesNum}, kLabels, sizeof(kLabels) / sizeof(int32_t), input, inputs, graph,
                          labels) != kSuccess) {
        return kFailed;
    }
    rotatedNms.set_input_boxes(boxes);
    rotatedNms.set_input_scores(scores);
    rotatedNms.set_input_labels(labels);
    rotatedNms.set_attr_iou_threshold(kIouThreshold);
    rotatedNms.set_attr_is_angle(true);

    rotatedNms.update_output_desc_selected_detections(
        TensorDesc(ge::Shape({kBoxesNum, kBoxInfoLen}), FORMAT_ND, DT_FLOAT));
    rotatedNms.update_output_desc_keep_indices(TensorDesc(ge::Shape({kBoxesNum}), FORMAT_ND, DT_INT32));

    outputs.push_back(rotatedNms);
    return kSuccess;
}

bool InitEnv()
{
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        std::cout << GetTime() << " - INFO - [XIR]: Initialize ge using ge global options failed" << std::endl;
        return false;
    }
    return true;
}

bool CreateAndConfigGraph(Graph& graph, std::vector<Tensor>& input)
{
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};
    if (CreateOppInGraph(input, inputs, outputs, graph) != kSuccess) {
        std::cout << GetTime() << " - ERROR - [XIR]: Create ir session using build options failed" << std::endl;
        return false;
    }
    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }
    return true;
}

bool DumpAndRunGraph(Session* session, Graph& graph, std::vector<Tensor>& input, std::vector<Tensor>& output,
                     uint32_t graphId)
{
    const std::string filePath = "./dump";
    aclgrphDumpGraph(graph, filePath.c_str(), filePath.length());

    if (session->RunGraph(graphId, input, output) != SUCCESS) {
        std::cout << GetTime() << " - INFO - [XIR]: Run graph failed" << std::endl;
        ge::AscendString errorMsg = ge::GEGetErrorMsgV2();
        if (errorMsg.GetString() != nullptr && strlen(errorMsg.GetString()) > 0) {
            std::cout << "Error message: " << errorMsg.GetString() << std::endl;
        }
        ge::AscendString warningMsg = ge::GEGetWarningMsgV2();
        if (warningMsg.GetString() != nullptr && strlen(warningMsg.GetString()) > 0) {
            std::cout << "Warning message: " << warningMsg.GetString() << std::endl;
        }
        return false;
    }
    return true;
}

bool VerifyFloatOutput(const Tensor& tensor, const float* expect, int64_t size, const char* name)
{
    const TensorDesc& desc = tensor.GetTensorDesc();
    std::cout << name << " dtype: " << DataTypeToString(desc.GetDataType())
              << ", shape size: " << desc.GetShape().GetShapeSize() << std::endl;
    if (desc.GetDataType() != DT_FLOAT || desc.GetShape().GetShapeSize() != size) {
        std::cout << "ERROR: unexpected " << name << " dtype or shape size, expect " << size << std::endl;
        return false;
    }
    const float* data = reinterpret_cast<const float*>(tensor.GetData());
    bool passed = true;
    for (int64_t i = 0; i < size; ++i) {
        std::cout << name << "[" << i << "] is: " << data[i] << std::endl;
        if (std::abs(static_cast<double>(data[i]) - static_cast<double>(expect[i])) > kTolerance) {
            std::cout << "MISMATCH at " << name << " index " << i << ", expect: " << expect[i] << std::endl;
            passed = false;
        }
    }
    return passed;
}

bool VerifyInt32Output(const Tensor& tensor, const int32_t* expect, int64_t size, const char* name)
{
    const TensorDesc& desc = tensor.GetTensorDesc();
    std::cout << name << " dtype: " << DataTypeToString(desc.GetDataType())
              << ", shape size: " << desc.GetShape().GetShapeSize() << std::endl;
    if (desc.GetDataType() != DT_INT32 || desc.GetShape().GetShapeSize() != size) {
        std::cout << "ERROR: unexpected " << name << " dtype or shape size, expect " << size << std::endl;
        return false;
    }
    const int32_t* data = reinterpret_cast<const int32_t*>(tensor.GetData());
    bool passed = true;
    for (int64_t i = 0; i < size; ++i) {
        std::cout << name << "[" << i << "] is: " << data[i] << std::endl;
        if (data[i] != expect[i]) {
            std::cout << "MISMATCH at " << name << " index " << i << ", expect: " << expect[i] << std::endl;
            passed = false;
        }
    }
    return passed;
}

bool VerifyOutput(const std::vector<Tensor>& output)
{
    if (output.size() != 2) {
        std::cout << "ERROR: expect 2 outputs, but got " << output.size() << std::endl;
        return false;
    }
    bool passed = true;
    passed = VerifyFloatOutput(output[0], kExpectDetections, kOutputShapeSize, "selected_detections") && passed;
    passed = VerifyInt32Output(output[1], kExpectIndices, kBoxesNum, "keep_indices") && passed;
    return passed;
}
} // namespace

int main(int argc, char* argv[])
{
    std::cout << "=== RotatedNMS GEIR Test Start ===" << std::endl;
    if (!InitEnv()) {
        return kFailed;
    }

    const char* graphName = "tc_ge_irrun_test";
    Graph graph(graphName);
    std::vector<Tensor> input;
    if (!CreateAndConfigGraph(graph, input)) {
        std::cout << "ERROR: CreateAndConfigGraph failed" << std::endl;
        return kFailed;
    }

    std::map<AscendString, AscendString> buildOptions = {};
    Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        std::cout << "ERROR: Failed to create session" << std::endl;
        ge::GEFinalize();
        return kFailed;
    }

    uint32_t graphId = 0;
    if (session->AddGraph(graphId, graph, std::map<AscendString, AscendString>{}) != SUCCESS) {
        std::cout << "ERROR: AddGraph failed" << std::endl;
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    std::vector<Tensor> output;
    if (!DumpAndRunGraph(session, graph, input, output, graphId)) {
        std::cout << "ERROR: RunGraph failed" << std::endl;
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    const bool passed = VerifyOutput(output);
    delete session;
    if (ge::GEFinalize() != SUCCESS) {
        std::cout << GetTime() << " - INFO - [XIR]: Finalize ir graph session failed" << std::endl;
        return kFailed;
    }
    if (!passed) {
        std::cout << "=== RotatedNMS GEIR Test Failed ===" << std::endl;
        return kFailed;
    }
    std::cout << "=== RotatedNMS GEIR Test Passed ===" << std::endl;
    return kSuccess;
}
