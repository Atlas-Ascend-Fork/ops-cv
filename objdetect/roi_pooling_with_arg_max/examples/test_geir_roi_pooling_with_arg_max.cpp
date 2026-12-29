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

#include "../op_graph/roi_pooling_with_arg_max_proto.h"
#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
}

using namespace ge;

namespace {
constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
constexpr int64_t kBatchNum = 2;
constexpr int64_t kChannels = 2;
constexpr int64_t kFeatureH = 4;
constexpr int64_t kFeatureW = 4;
constexpr int64_t kRoiNum = 2;
constexpr int64_t kRoiLen = 5;
constexpr int64_t kPooledH = 2;
constexpr int64_t kPooledW = 2;
constexpr int64_t kOutputSize = kRoiNum * kChannels * kPooledH * kPooledW;
constexpr double kTolerance = 1e-5;

// 期望输出：ROI 0 覆盖特征图左上 4x4 区域，ROI 1 对应 batch 1 的同位置区域
const float kExpectY[kOutputSize] = {5, 7, 13, 15, 15, 17, 23, 25, 105, 107, 113, 115, 115, 117, 123, 125};
const int32_t kExpectArgmax[kOutputSize] = {5, 7, 13, 15, 5, 7, 13, 15, 5, 7, 13, 15, 5, 7, 13, 15};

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
        case DT_INT32:
            return "DT_INT32";
        default:
            return "DTYPE_UNKNOWN";
    }
}

int32_t AddDataNode(const std::string& name, uint32_t index, const std::vector<int64_t>& shape,
                    const std::vector<float>& values, std::vector<Tensor>& input, std::vector<Operator>& inputs,
                    Graph& graph, Operator& placeholder)
{
    size_t size = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        size *= static_cast<size_t>(shape[i]);
    }
    if (size != values.size()) {
        std::cout << GetTime() << " - ERROR - input data size mismatch, shape size: " << size
                  << ", value size: " << values.size() << std::endl;
        return kFailed;
    }

    float* data = new (std::nothrow) float[size];
    if (data == nullptr) {
        std::cout << GetTime() << " - ERROR - allocate input data failed" << std::endl;
        return kFailed;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = values[i];
    }
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    const size_t dataLen = size * sizeof(float);
    Tensor inputTensor(desc, reinterpret_cast<uint8_t*>(data), dataLen);
    delete[] data;

    op::Data dataOp(name.c_str());
    dataOp.set_attr_index(index);
    dataOp.update_input_desc_x(desc);
    placeholder = dataOp;
    input.push_back(inputTensor);
    graph.AddOp(placeholder);
    inputs.push_back(placeholder);
    return kSuccess;
}

int32_t CreateOppInGraph(std::vector<Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                         Graph& graph)
{
    auto roiPooling = op::RoiPoolingWithArgMax("RoiPoolingWithArgMax");

    // 输入 x：值按 batch、channel、h、w 递增构造，便于人工核对池化结果
    std::vector<float> xValues;
    for (int64_t n = 0; n < kBatchNum; ++n) {
        for (int64_t c = 0; c < kChannels; ++c) {
            for (int64_t h = 0; h < kFeatureH; ++h) {
                for (int64_t w = 0; w < kFeatureW; ++w) {
                    xValues.push_back(static_cast<float>(n * 100 + c * 10 + h * kFeatureW + w));
                }
            }
        }
    }
    // 输入 rois：每行为 (batch_idx, x1, y1, x2, y2)
    const std::vector<float> roisValues = {0.0F, 0.0F, 0.0F, 3.0F, 3.0F, 1.0F, 0.0F, 0.0F, 3.0F, 3.0F};

    Operator x;
    if (AddDataNode("x", 0, {kBatchNum, kChannels, kFeatureH, kFeatureW}, xValues, input, inputs, graph, x) !=
        kSuccess) {
        return kFailed;
    }
    Operator rois;
    if (AddDataNode("rois", 1, {kRoiNum, kRoiLen}, roisValues, input, inputs, graph, rois) != kSuccess) {
        return kFailed;
    }

    roiPooling.set_input_x(x);
    roiPooling.set_input_rois(rois);
    roiPooling.set_attr_pooled_h(kPooledH);
    roiPooling.set_attr_pooled_w(kPooledW);
    roiPooling.set_attr_spatial_scale_h(1.0F);
    roiPooling.set_attr_spatial_scale_w(1.0F);
    roiPooling.set_attr_pool_channel(kChannels);

    roiPooling.update_output_desc_y(
        TensorDesc(ge::Shape({kRoiNum, kChannels, kPooledH, kPooledW}), FORMAT_ND, DT_FLOAT));
    roiPooling.update_output_desc_argmax(
        TensorDesc(ge::Shape({kRoiNum, kChannels, kPooledH, kPooledW}), FORMAT_ND, DT_INT32));

    outputs.push_back(roiPooling);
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

bool VerifyY(const Tensor& tensor)
{
    const TensorDesc& desc = tensor.GetTensorDesc();
    std::cout << "y dtype: " << DataTypeToString(desc.GetDataType())
              << ", shape size: " << desc.GetShape().GetShapeSize() << std::endl;
    if (desc.GetDataType() != DT_FLOAT || desc.GetShape().GetShapeSize() != kOutputSize) {
        std::cout << "ERROR: unexpected y dtype or shape size, expect " << kOutputSize << std::endl;
        return false;
    }
    const float* data = reinterpret_cast<const float*>(tensor.GetData());
    bool passed = true;
    for (int64_t i = 0; i < kOutputSize; ++i) {
        std::cout << "y[" << i << "] is: " << data[i] << std::endl;
        if (std::abs(static_cast<double>(data[i]) - static_cast<double>(kExpectY[i])) > kTolerance) {
            std::cout << "MISMATCH at y index " << i << ", expect: " << kExpectY[i] << std::endl;
            passed = false;
        }
    }
    return passed;
}

bool VerifyArgmax(const Tensor& tensor)
{
    const TensorDesc& desc = tensor.GetTensorDesc();
    std::cout << "argmax dtype: " << DataTypeToString(desc.GetDataType())
              << ", shape size: " << desc.GetShape().GetShapeSize() << std::endl;
    if (desc.GetDataType() != DT_INT32 || desc.GetShape().GetShapeSize() != kOutputSize) {
        std::cout << "ERROR: unexpected argmax dtype or shape size, expect " << kOutputSize << std::endl;
        return false;
    }
    const int32_t* data = reinterpret_cast<const int32_t*>(tensor.GetData());
    bool passed = true;
    for (int64_t i = 0; i < kOutputSize; ++i) {
        std::cout << "argmax[" << i << "] is: " << data[i] << std::endl;
        if (data[i] != kExpectArgmax[i]) {
            std::cout << "MISMATCH at argmax index " << i << ", expect: " << kExpectArgmax[i] << std::endl;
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
    const bool yPassed = VerifyY(output[0]);
    const bool argmaxPassed = VerifyArgmax(output[1]);
    return yPassed && argmaxPassed;
}
} // namespace

int main(int argc, char* argv[])
{
    std::cout << "=== RoiPoolingWithArgMax GEIR Test Start ===" << std::endl;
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
        std::cout << "=== RoiPoolingWithArgMax GEIR Test Failed ===" << std::endl;
        return kFailed;
    }
    std::cout << "=== RoiPoolingWithArgMax GEIR Test Passed ===" << std::endl;
    return kSuccess;
}
