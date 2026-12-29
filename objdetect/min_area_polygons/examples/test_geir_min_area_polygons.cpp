/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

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
#include "../op_graph/min_area_polygons_proto.h"

namespace ge {
REG_OP(Data).INPUT(x, TensorType::ALL()).OUTPUT(y, TensorType::ALL()).ATTR(index, Int, 0).OP_END_FACTORY_REG(Data)
}

using namespace ge;

namespace {
constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
constexpr int64_t kBatch = 4;
constexpr int64_t kInputPointNum = 18;
constexpr int64_t kOutputPointNum = 8;
constexpr double kTolerance = 1e-3;

const float kInputData[kBatch * kInputPointNum] = {
    1.0,        1.0,        2.0,        2.0,        1.0,        2.0,        2.0,        1.0,        1.0,
    3.0,        3.0,        1.0,        2.0,        3.0,        3.0,        2.0,        1.5,        1.5,
    1.0,        1.0,        8.0,        8.0,        1.0,        2.0,        2.0,        1.0,        1.0,
    3.0,        3.0,        1.0,        2.0,        3.0,        3.0,        2.0,        1.5,        1.5,
    0.3469529,  0.6735269,  0.23044688, 0.9215972,  0.54272586, 0.89568275, 0.7835447,  0.5171106,  0.14013052,
    0.6594079,  0.32202694, 0.26006168, 0.02849864, 0.22608376, 0.15502024, 0.2440195,  0.5030968,  0.02142275,
    0.28560567, 0.61931825, 0.8127807,  0.7442538,  0.7190007,  0.4638492,  0.8866786,  0.3816643,  0.8345027,
    0.93600816, 0.5437755,  0.7421679,  0.5717698,  0.38039595, 0.6384982,  0.76977545, 0.56413347, 0.8741483,
};

const float kExpectData[kBatch * kOutputPointNum] = {
    3.0000,     1.0000,     1.0000,     1.0000,      1.0000,      3.0000,     3.0000,     3.0000,
    8.0,        8.0,        2.3243,     0.0541,      0.0541,      1.6757,     5.7297,     9.6216,
    0.8834378,  0.7487574,  0.55933166, -0.00282751, -0.05411646, 0.26170987, 0.26998967, 1.0132948,
    0.88667864, 0.38166434, 0.3130558,  0.32767382,  0.2608799,   0.8820177,  0.83450276, 0.93600816,
};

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
        default:
            return "DTYPE_UNKNOWN";
    }
}

int32_t GenData(const std::vector<int64_t>& shape, const float* value, size_t value_size, Tensor& tensor,
                TensorDesc& desc, DataType dtype)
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

    float* p_data = new (std::nothrow) float[size];
    if (p_data == nullptr) {
        std::cout << GetTime() << " - ERROR - allocate input data failed" << std::endl;
        return kFailed;
    }
    for (size_t i = 0; i < size; ++i) {
        p_data[i] = value[i];
    }
    uint32_t data_len = static_cast<uint32_t>(size * sizeof(float));
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(p_data), data_len);
    delete[] p_data;
    return kSuccess;
}

int32_t CreateOppInGraph(std::vector<Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                         Graph& graph)
{
    int32_t ret = kSuccess;
    auto min_area_polygons = op::MinAreaPolygons("MinAreaPolygons");

    std::vector<int64_t> input_shape = {kBatch, kInputPointNum};
    auto placeholder = op::Data("placeholder").set_attr_index(0);
    TensorDesc placeholder_desc = TensorDesc(ge::Shape(input_shape), FORMAT_ND, DT_FLOAT);
    placeholder_desc.SetPlacement(ge::kPlacementHost);
    placeholder_desc.SetFormat(FORMAT_ND);
    placeholder_desc.SetOriginFormat(FORMAT_ND);
    Tensor input_tensor;
    ret = GenData(input_shape, kInputData, sizeof(kInputData) / sizeof(float), input_tensor, placeholder_desc,
                  DT_FLOAT);
    if (ret != kSuccess) {
        std::cout << GetTime() << " - ERROR - [XIR]: Generate input data failed" << std::endl;
        return kFailed;
    }
    placeholder.update_input_desc_x(placeholder_desc);
    input.push_back(input_tensor);
    graph.AddOp(placeholder);
    min_area_polygons.set_input_pointsets(placeholder);
    inputs.push_back(placeholder);

    std::vector<int64_t> output_shape = {kBatch, kOutputPointNum};
    TensorDesc output_desc = TensorDesc(ge::Shape(output_shape), FORMAT_ND, DT_FLOAT);
    output_desc.SetFormat(FORMAT_ND);
    output_desc.SetOriginFormat(FORMAT_ND);
    min_area_polygons.update_output_desc_polygons(output_desc);

    outputs.push_back(min_area_polygons);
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

bool VerifyOutput(const std::vector<Tensor>& output)
{
    if (output.empty()) {
        std::cout << "ERROR: graph returned no output" << std::endl;
        return false;
    }

    int64_t shape_size = output[0].GetTensorDesc().GetShape().GetShapeSize();
    std::cout << "output dtype: " << DataTypeToString(output[0].GetTensorDesc().GetDataType())
              << ", shape size: " << shape_size << std::endl;
    if (shape_size != kBatch * kOutputPointNum) {
        std::cout << "ERROR: unexpected output shape size, expect " << kBatch * kOutputPointNum << std::endl;
        return false;
    }

    const float* output_data = reinterpret_cast<const float*>(output[0].GetData());
    bool passed = true;
    for (int64_t i = 0; i < shape_size; ++i) {
        std::cout << "result[" << i << "] is: " << output_data[i] << std::endl;
        if (std::abs(static_cast<double>(output_data[i]) - kExpectData[i]) > kTolerance) {
            std::cout << "MISMATCH at index " << i << ", expect: " << kExpectData[i] << std::endl;
            passed = false;
        }
    }
    return passed;
}
} // namespace

int main(int argc, char* argv[])
{
    std::cout << "=== MinAreaPolygons GEIR Test Start ===" << std::endl;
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
        std::cout << "=== MinAreaPolygons GEIR Test Failed ===" << std::endl;
        return kFailed;
    }
    std::cout << "=== MinAreaPolygons GEIR Test Passed ===" << std::endl;
    return kSuccess;
}
