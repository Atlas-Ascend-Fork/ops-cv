/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <ctime>
#include <iostream>
#include <new>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "array_ops.h"
#include "../op_graph/upsample_trilinear3d_grad_proto.h"
#include "tensor.h"
#include "types.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;

namespace {
std::string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

std::string DataTypeToString(DataType dt)
{
    switch (dt) {
        case DT_DOUBLE:
            return "DT_DOUBLE";
        case DT_FLOAT:
            return "DT_FLOAT";
        case DT_FLOAT16:
            return "DT_FLOAT16";
        case DT_INT32:
            return "DT_INT32";
        default:
            return "DTYPE(" + std::to_string(static_cast<int>(dt)) + ")";
    }
}

int32_t GenGradDataFloat(const std::vector<int64_t>& shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc)
{
    input_tensor_desc.SetRealDimCnt(static_cast<uint32_t>(shapes.size()));
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= static_cast<size_t>(shapes[i]);
    }
    const size_t data_len = size * sizeof(float);
    float* data = new (std::nothrow) float[size];
    if (data == nullptr) {
        printf("%s - ERROR - [XIR]: new grad buffer failed\n", GetTime().c_str());
        return FAILED;
    }
    // all-ones upsampled gradient: 8x8x8x1 -> scattered evenly onto the 2x2x2 input
    for (size_t i = 0; i < size; ++i) {
        data[i] = 1.0f;
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(data), data_len);
    delete[] data;
    return SUCCESS;
}
} // namespace

int CreateOppInGraph(Graph& graph, std::vector<ge::Tensor>& input, std::vector<Operator>& graph_inputs,
                     std::vector<Operator>& graph_outputs)
{
    // grad_output: [1, 1, 4, 4, 4] NCDHW float all ones; input_size={1,1,2,2,2};
    // output_size={4,4,4}; align_corners=false. Expected: every y element = 8 (each of the
    // 64 outputs scatters weight-1 onto 8 inputs; 64/8 = 8).
    auto grad_node = op::UpsampleTrilinear3dGrad("upsample_trilinear3d_grad");
    std::vector<int64_t> gradShape = {1, 1, 4, 4, 4};

    auto placeholder_grad = op::Data("placeholder_grad").set_attr_index(0);
    TensorDesc gradDesc = TensorDesc(ge::Shape(gradShape), FORMAT_NCDHW, DT_FLOAT);
    gradDesc.SetPlacement(ge::kPlacementHost);
    gradDesc.SetFormat(FORMAT_NCDHW);
    Tensor tensor_grad;
    if (GenGradDataFloat(gradShape, tensor_grad, gradDesc) != SUCCESS) {
        return FAILED;
    }
    input.push_back(tensor_grad);
    graph.AddOp(placeholder_grad);
    grad_node.set_input_grad_output(placeholder_grad);
    grad_node.update_input_desc_grad_output(gradDesc);

    std::vector<int64_t> yShape = {1, 1, 2, 2, 2};
    TensorDesc yDesc = TensorDesc(ge::Shape(yShape), FORMAT_NCDHW, DT_FLOAT);
    (void)grad_node.update_output_desc_y(yDesc);

    std::vector<int64_t> inputSize = {1, 1, 2, 2, 2};
    std::vector<int64_t> outputSize = {4, 4, 4};
    std::vector<float> scales = {};
    grad_node.set_attr_input_size(inputSize);
    grad_node.set_attr_output_size(outputSize);
    grad_node.set_attr_scales(scales);
    grad_node.set_attr_align_corners(false);

    graph.AddOp(grad_node);
    graph_inputs = {placeholder_grad};
    graph_outputs = {grad_node};
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    const char* graph_name = "tc_ge_irrun_upsample_trilinear3d_grad";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;
    std::vector<Operator> graph_inputs{};
    std::vector<Operator> graph_outputs{};

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(global_options) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }

    if (CreateOppInGraph(graph, input, graph_inputs, graph_outputs) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph inputs failed\n", GetTime().c_str());
        (void)ge::GEFinalize();
        return FAILED;
    }
    (void)graph.SetInputs(graph_inputs).SetOutputs(graph_outputs);

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create ir session\n", GetTime().c_str());
    ge::Session* session = new (std::nothrow) Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session failed\n", GetTime().c_str());
        (void)ge::GEFinalize();
        return FAILED;
    }
    uint32_t graph_id = 0;
    std::map<AscendString, AscendString> graph_options = {};
    if (session->AddGraph(graph_id, graph, graph_options) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        delete session;
        (void)ge::GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    if (session->RunGraph(graph_id, input, output) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        (void)ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    // the graph has exactly one output: fail fast instead of silently passing when it is missing or empty
    if (output.size() != 1) {
        printf("ERROR: expect 1 output tensor but get %zu\n", output.size());
        delete session;
        (void)ge::GEFinalize();
        return FAILED;
    }
    for (size_t i = 0; i < output.size(); i++) {
        const int64_t output_size = output[i].GetTensorDesc().GetShape().GetShapeSize();
        printf("output %zu dtype: %s, shape size = %ld\n", i,
               DataTypeToString(output[i].GetTensorDesc().GetDataType()).c_str(), output_size);
        const float* result = reinterpret_cast<const float*>(output[i].GetData());
        // print actual output content before validation (skill: observable output)
        if (result == nullptr || output_size <= 0) {
            printf("ERROR: output[%zu] data is nullptr or shape size is non-positive (size = %ld)\n", i, output_size);
            delete session;
            (void)ge::GEFinalize();
            return FAILED;
        }
        for (int64_t j = 0; j < output_size; ++j) {
            printf("result[%ld] is: %f\n", j, result[j]);
        }
        // every element of the 2x2x2 grad_input receives 64/8 = 8
        bool all_match = true;
        for (int64_t j = 0; j < output_size; ++j) {
            if (result[j] != 8.0f) {
                printf("MISMATCH at %ld: got %f, expect 8.000000\n", j, result[j]);
                all_match = false;
            }
        }
        printf("output validation %s\n", all_match ? "PASSED" : "FAILED");
        if (!all_match) {
            delete session;
            (void)ge::GEFinalize();
            return FAILED;
        }
    }

    // print error/warning messages only when non-empty (avoid confusing empty lines on success)
    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    const char* error_str = error_msg.GetString();
    if (error_str != nullptr && error_str[0] != '\0') {
        std::cout << "Error message: " << error_str << std::endl;
    }
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    const char* warning_str = warning_msg.GetString();
    if (warning_str != nullptr && warning_str[0] != '\0') {
        std::cout << "Warning message: " << warning_str << std::endl;
    }

    delete session;
    printf("%s - INFO - [XIR]: Finalize ir graph session\n", GetTime().c_str());
    if (ge::GEFinalize() != SUCCESS) {
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
