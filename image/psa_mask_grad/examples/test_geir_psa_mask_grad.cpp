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
#include "../op_graph/psa_mask_grad_proto.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
}

using namespace ge;

namespace {
constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
constexpr int64_t kBatchNum = 1;
constexpr int64_t kFeatureH = 2;
constexpr int64_t kFeatureW = 2;
constexpr int64_t kMaskH = 4;
constexpr int64_t kMaskW = 4;
constexpr int64_t kHalfMask = 2;
constexpr int64_t kInputSize = kFeatureH * kFeatureW * kFeatureH * kFeatureW;
constexpr int64_t kOutputSize = kMaskH * kMaskW * kFeatureH * kFeatureW;
constexpr double kTolerance = 1e-5;

// collect 模式（psa_type=0）的期望输出，y_grad 按 1..16 顺序填充；未被 mask 窗口覆盖的位置为 0，
// kernel 不写入这些位置，示例不校验
const float kExpectOutput[kOutputSize] = {0, 0, 0,  0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0,  0,  0, 0, 0,  0,
                                          0, 4, 0,  0, 3, 8, 0, 0, 7, 0,  0, 0, 0, 0,  0, 2, 0,  12, 1, 6, 11, 16,
                                          5, 0, 15, 0, 0, 0, 0, 0, 0, 10, 0, 0, 9, 14, 0, 0, 13, 0,  0, 0};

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
        default:
            return "DTYPE_UNKNOWN";
    }
}

int32_t GenFloatInputData(const std::vector<int64_t>& shape, Tensor& tensor, TensorDesc& desc)
{
    desc.SetRealDimCnt(shape.size());
    size_t size = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        size *= static_cast<size_t>(shape[i]);
    }
    if (static_cast<int64_t>(size) != kInputSize) {
        std::cout << GetTime() << " - ERROR - input data size mismatch, shape size: " << size
                  << ", expect: " << kInputSize << std::endl;
        return kFailed;
    }

    float* data = new (std::nothrow) float[size];
    if (data == nullptr) {
        std::cout << GetTime() << " - ERROR - allocate input data failed" << std::endl;
        return kFailed;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<float>(i + 1);
    }
    const size_t dataLen = size * sizeof(float);
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(data), dataLen);
    delete[] data;
    return kSuccess;
}

int32_t AddInputNode(const std::string& name, uint32_t index, const std::vector<int64_t>& shape,
                     std::vector<Tensor>& input, std::vector<Operator>& inputs, Graph& graph, Operator& placeholder)
{
    op::Data data(name.c_str());
    data.set_attr_index(index);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    Tensor inputTensor;
    if (GenFloatInputData(shape, inputTensor, desc) != kSuccess) {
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
    auto psaMaskGrad = op::PSAMaskGrad("PSAMaskGrad");

    Operator yGrad;
    if (AddInputNode("y_grad", 0, {kBatchNum, kFeatureH * kFeatureW, kFeatureH, kFeatureW}, input, inputs, graph,
                     yGrad) != kSuccess) {
        return kFailed;
    }
    psaMaskGrad.set_input_y_grad(yGrad);
    psaMaskGrad.set_attr_psa_type(0);
    psaMaskGrad.set_attr_num(kBatchNum);
    psaMaskGrad.set_attr_h_feature(kFeatureH);
    psaMaskGrad.set_attr_w_feature(kFeatureW);
    psaMaskGrad.set_attr_h_mask(kMaskH);
    psaMaskGrad.set_attr_w_mask(kMaskW);
    psaMaskGrad.set_attr_half_h_mask(kHalfMask);
    psaMaskGrad.set_attr_half_w_mask(kHalfMask);

    psaMaskGrad.update_output_desc_x_grad(
        TensorDesc(ge::Shape({kBatchNum, kMaskH * kMaskW, kFeatureH, kFeatureW}), FORMAT_ND, DT_FLOAT));

    outputs.push_back(psaMaskGrad);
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

bool VerifyOutput(const std::vector<Tensor>& output)
{
    if (output.size() != 1) {
        std::cout << "ERROR: expect 1 output, but got " << output.size() << std::endl;
        return false;
    }
    const Tensor& tensor = output[0];
    const TensorDesc& desc = tensor.GetTensorDesc();
    std::cout << "x_grad dtype: " << DataTypeToString(desc.GetDataType())
              << ", shape size: " << desc.GetShape().GetShapeSize() << std::endl;
    if (desc.GetDataType() != DT_FLOAT || desc.GetShape().GetShapeSize() != kOutputSize) {
        std::cout << "ERROR: unexpected x_grad dtype or shape size, expect " << kOutputSize << std::endl;
        return false;
    }
    const float* data = reinterpret_cast<const float*>(tensor.GetData());
    if (data == nullptr) {
        std::cout << "ERROR: x_grad data is nullptr" << std::endl;
        return false;
    }
    bool passed = true;
    for (int64_t i = 0; i < kOutputSize; ++i) {
        std::cout << "x_grad[" << i << "] is: " << data[i] << std::endl;
        // 输入数据为 1..16，被覆盖位置的期望值必不为 0；期望为 0 的位置 kernel 未写入，不校验
        if (kExpectOutput[i] == 0) {
            continue;
        }
        if (std::abs(static_cast<double>(data[i]) - static_cast<double>(kExpectOutput[i])) > kTolerance) {
            std::cout << "MISMATCH at x_grad index " << i << ", expect: " << kExpectOutput[i] << std::endl;
            passed = false;
        }
    }
    return passed;
}
} // namespace

int main(int argc, char* argv[])
{
    std::cout << "=== PSAMaskGrad GEIR Test Start ===" << std::endl;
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
        std::cout << "=== PSAMaskGrad GEIR Test Failed ===" << std::endl;
        return kFailed;
    }
    std::cout << "=== PSAMaskGrad GEIR Test Passed ===" << std::endl;
    return kSuccess;
}
