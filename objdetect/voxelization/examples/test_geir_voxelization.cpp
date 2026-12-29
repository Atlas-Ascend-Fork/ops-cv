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
#include "../op_graph/voxelization_proto.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
}

using namespace ge;

namespace {
constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
constexpr int64_t kPointNum = 2;
constexpr int64_t kFeatureNum = 4;
constexpr int64_t kMaxPoints = 2;
constexpr int64_t kMaxVoxels = 2;
constexpr int64_t kVoxelShapeSize = kPointNum * kMaxPoints * kFeatureNum;
constexpr int64_t kCoorShapeSize = kPointNum * 3;
constexpr int64_t kPointNumShapeSize = kPointNum;
constexpr int64_t kVoxelNumShapeSize = 1;
constexpr double kTolerance = 1e-3;

const float kPoints[kPointNum * kFeatureNum] = {18.324F, 0.049F, 0.829F, 5.069F, 18.344F, 0.106F, 0.829F, 5.069F};
const float kVoxelSize[3] = {0.5F, 0.5F, 0.5F};
const float kCoorsRange[6] = {0.F, -40.F, -3.F, 70.4F, 40.F, 1.F};

const float kExpectVoxels[kVoxelShapeSize] = {18.324F, 0.049F, 0.829F, 5.069F, 18.344F, 0.106F, 0.829F, 5.069F,
                                              0.F,     0.F,    0.F,    0.F,    0.F,     0.F,    0.F,    0.F};
const int32_t kExpectCoors[kCoorShapeSize] = {7, 80, 36, 0, 0, 0};
const int32_t kExpectPointNum[kPointNumShapeSize] = {2, 0};
const int32_t kExpectVoxelNum = 1;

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
        case DT_DOUBLE:
            return "DT_DOUBLE";
        case DT_INT32:
            return "DT_INT32";
        default:
            return "DTYPE_UNKNOWN";
    }
}

int32_t GenData(const std::vector<int64_t>& shape, const float* value, size_t value_size, Tensor& tensor,
                TensorDesc& desc)
{
    desc.SetRealDimCnt(shape.size());
    size_t size = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        size *= static_cast<size_t>(shape[i]);
    }
    if (size != value_size) {
        std::cout << GetTime() << " - ERROR - input data size mismatch, shape size: " << size
                  << ", data size: " << value_size << std::endl;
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
    uint32_t dataLen = static_cast<uint32_t>(size * sizeof(float));
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(data), dataLen);
    delete[] data;
    return kSuccess;
}

int32_t AddInputNode(const std::string& name, uint32_t index, const std::vector<int64_t>& shape, const float* value,
                     size_t valueSize, std::vector<Tensor>& input, std::vector<Operator>& inputs, Graph& graph,
                     Operator& placeholder)
{
    op::Data data(name.c_str());
    data.set_attr_index(index);
    TensorDesc desc = TensorDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetOriginFormat(FORMAT_ND);
    Tensor inputTensor;
    if (GenData(shape, value, valueSize, inputTensor, desc) != kSuccess) {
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
    auto voxelization = op::Voxelization("Voxelization");

    Operator points;
    if (AddInputNode("points", 0, {kPointNum, kFeatureNum}, kPoints, sizeof(kPoints) / sizeof(float), input, inputs,
                     graph, points) != kSuccess) {
        return kFailed;
    }
    Operator voxelSize;
    if (AddInputNode("voxel_size", 1, {3}, kVoxelSize, sizeof(kVoxelSize) / sizeof(float), input, inputs, graph,
                     voxelSize) != kSuccess) {
        return kFailed;
    }
    Operator coorsRange;
    if (AddInputNode("coors_range", 2, {6}, kCoorsRange, sizeof(kCoorsRange) / sizeof(float), input, inputs, graph,
                     coorsRange) != kSuccess) {
        return kFailed;
    }
    voxelization.set_input_points(points);
    voxelization.set_input_voxel_size(voxelSize);
    voxelization.set_input_coors_range(coorsRange);
    voxelization.set_attr_max_points(kMaxPoints);
    voxelization.set_attr_max_voxels(kMaxVoxels);
    voxelization.set_attr_deterministic(true);

    voxelization.update_output_desc_voxels(
        TensorDesc(ge::Shape({kPointNum, kMaxPoints, kFeatureNum}), FORMAT_ND, DT_FLOAT));
    voxelization.update_output_desc_coors(TensorDesc(ge::Shape({kPointNum, 3}), FORMAT_ND, DT_INT32));
    voxelization.update_output_desc_num_points_per_voxel(TensorDesc(ge::Shape({kPointNum}), FORMAT_ND, DT_INT32));
    voxelization.update_output_desc_voxel_num(TensorDesc(ge::Shape({1}), FORMAT_ND, DT_INT32));

    outputs.push_back(voxelization);
    return kSuccess;
}

bool InitEnv()
{
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        std::cout << GetTime() << " - INFO - [XIR]: Initialize ge using ge global options failed" << std::endl;
        return false;
    }
    return true;
}

bool CreateAndConfigGraph(Graph& graph, std::vector<Tensor>& input)
{
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};
    int32_t ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != kSuccess) {
        std::cout << GetTime() << " - ERROR - [XIR]: Create ir session using build options failed" << std::endl;
        return false;
    }
    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }
    return true;
}

bool DumpAndRunGraph(Session* session, Graph& graph, std::vector<Tensor>& input, std::vector<Tensor>& output,
                     uint32_t graph_id)
{
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());

    Status ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        std::cout << GetTime() << " - INFO - [XIR]: Run graph failed" << std::endl;
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        if (error_msg.GetString() != nullptr && strlen(error_msg.GetString()) > 0) {
            std::cout << "Error message: " << error_msg.GetString() << std::endl;
        }
        ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
        if (warning_msg.GetString() != nullptr && strlen(warning_msg.GetString()) > 0) {
            std::cout << "Warning message: " << warning_msg.GetString() << std::endl;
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
    if (data == nullptr) {
        std::cout << "ERROR: " << name << " data is null" << std::endl;
        return false;
    }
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
    if (data == nullptr) {
        std::cout << "ERROR: " << name << " data is null" << std::endl;
        return false;
    }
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
    if (output.size() != 4) {
        std::cout << "ERROR: expect 4 outputs, but got " << output.size() << std::endl;
        return false;
    }
    bool passed = true;
    passed = VerifyFloatOutput(output[0], kExpectVoxels, kVoxelShapeSize, "voxels") && passed;
    passed = VerifyInt32Output(output[1], kExpectCoors, kCoorShapeSize, "coors") && passed;
    passed = VerifyInt32Output(output[2], kExpectPointNum, kPointNumShapeSize, "num_points_per_voxel") && passed;
    passed = VerifyInt32Output(output[3], &kExpectVoxelNum, kVoxelNumShapeSize, "voxel_num") && passed;
    return passed;
}
} // namespace

int main(int argc, char* argv[])
{
    std::cout << "=== Voxelization GEIR Test Start ===" << std::endl;
    if (!InitEnv()) {
        return kFailed;
    }

    const char* graph_name = "tc_ge_irrun_test";
    Graph graph(graph_name);
    std::vector<Tensor> input;
    if (!CreateAndConfigGraph(graph, input)) {
        std::cout << "ERROR: CreateAndConfigGraph failed" << std::endl;
        return kFailed;
    }

    std::map<AscendString, AscendString> build_options = {};
    Session* session = new (std::nothrow) Session(build_options);
    if (session == nullptr) {
        std::cout << "ERROR: Failed to create session" << std::endl;
        ge::GEFinalize();
        return kFailed;
    }

    uint32_t graph_id = 0;
    Status ret = session->AddGraph(graph_id, graph, std::map<AscendString, AscendString>{});
    if (ret != SUCCESS) {
        std::cout << "ERROR: AddGraph failed" << std::endl;
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    std::vector<Tensor> output;
    if (!DumpAndRunGraph(session, graph, input, output, graph_id)) {
        std::cout << "ERROR: RunGraph failed" << std::endl;
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    bool passed = VerifyOutput(output);
    delete session;
    if (ge::GEFinalize() != SUCCESS) {
        std::cout << GetTime() << " - INFO - [XIR]: Finalize ir graph session failed" << std::endl;
        return kFailed;
    }
    if (!passed) {
        std::cout << "=== Voxelization GEIR Test Failed ===" << std::endl;
        return kFailed;
    }
    std::cout << "=== Voxelization GEIR Test Passed ===" << std::endl;
    return kSuccess;
}
