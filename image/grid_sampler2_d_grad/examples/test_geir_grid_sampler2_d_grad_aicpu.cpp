/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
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
#include "../op_graph/grid_sampler2_d_grad_proto.h"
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

// Identity backward case (DOUBLE, AI CPU path): grad [1,1,2,2] all ones; x [1,1,2,2];
// grid [1,2,2,2] identity with align_corners=true. Expected dx = grad (each output
// pixel scatters weight-1 onto its own input corner).
int32_t GenTensorData(const std::vector<int64_t>& shape, const std::vector<double>& values, TensorDesc& desc,
                      Tensor& tensor)
{
    const size_t size = values.size();
    const size_t len = size * sizeof(double);
    double* data = new (std::nothrow) double[size];
    if (data == nullptr) {
        printf("%s - ERROR - [XIR]: new buffer failed\n", GetTime().c_str());
        return FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = values[i];
    }
    desc.SetRealDimCnt(static_cast<uint32_t>(shape.size()));
    tensor = Tensor(desc, reinterpret_cast<uint8_t*>(data), len);
    delete[] data;
    return SUCCESS;
}
} // namespace

int CreateOppInGraph(Graph& graph, std::vector<ge::Tensor>& input, std::vector<Operator>& graph_inputs,
                     std::vector<Operator>& graph_outputs)
{
    auto grad_node = op::GridSampler2DGrad("grid_sampler2_d_grad_aicpu");

    auto placeholder_grad = op::Data("placeholder_grad").set_attr_index(0);
    TensorDesc gradDesc = TensorDesc(ge::Shape({1, 1, 2, 2}), FORMAT_NCHW, DT_DOUBLE);
    gradDesc.SetPlacement(ge::kPlacementHost);
    gradDesc.SetFormat(FORMAT_NCHW);
    Tensor tensor_grad;
    if (GenTensorData({1, 1, 2, 2}, {1.0, 1.0, 1.0, 1.0}, gradDesc, tensor_grad) != SUCCESS) {
        return FAILED;
    }
    input.push_back(tensor_grad);

    auto placeholder_x = op::Data("placeholder_x").set_attr_index(1);
    TensorDesc xDesc = TensorDesc(ge::Shape({1, 1, 2, 2}), FORMAT_NCHW, DT_DOUBLE);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_NCHW);
    Tensor tensor_x;
    if (GenTensorData({1, 1, 2, 2}, {5.0, 6.0, 7.0, 8.0}, xDesc, tensor_x) != SUCCESS) {
        return FAILED;
    }
    input.push_back(tensor_x);

    auto placeholder_grid = op::Data("placeholder_grid").set_attr_index(2);
    TensorDesc gridDesc = TensorDesc(ge::Shape({1, 2, 2, 2}), FORMAT_ND, DT_DOUBLE);
    gridDesc.SetPlacement(ge::kPlacementHost);
    gridDesc.SetFormat(FORMAT_ND);
    Tensor tensor_grid;
    if (GenTensorData({1, 2, 2, 2}, {-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0}, gridDesc, tensor_grid) != SUCCESS) {
        return FAILED;
    }
    input.push_back(tensor_grid);

    graph.AddOp(placeholder_grad);
    graph.AddOp(placeholder_x);
    graph.AddOp(placeholder_grid);
    grad_node.set_input_grad(placeholder_grad);
    grad_node.update_input_desc_grad(gradDesc);
    grad_node.set_input_x(placeholder_x);
    grad_node.update_input_desc_x(xDesc);
    grad_node.set_input_grid(placeholder_grid);
    grad_node.update_input_desc_grid(gridDesc);

    TensorDesc dxDesc = TensorDesc(ge::Shape({1, 1, 2, 2}), FORMAT_NCHW, DT_DOUBLE);
    (void)grad_node.update_output_desc_dx(dxDesc);
    TensorDesc dgridDesc = TensorDesc(ge::Shape({1, 2, 2, 2}), FORMAT_ND, DT_DOUBLE);
    (void)grad_node.update_output_desc_dgrid(dgridDesc);

    grad_node.set_attr_interpolation_mode("bilinear");
    grad_node.set_attr_padding_mode("zeros");
    grad_node.set_attr_align_corners(true);

    graph.AddOp(grad_node);
    graph_inputs = {placeholder_grad, placeholder_x, placeholder_grid};
    graph_outputs = {grad_node};
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    const char* graph_name = "tc_ge_irrun_grid_sampler2_d_grad_aicpu";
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

    // the graph has two outputs (dx, dgrid): fail fast when missing or empty
    if (output.size() != 2) {
        printf("ERROR: expect 2 output tensors but get %zu\n", output.size());
        delete session;
        (void)ge::GEFinalize();
        return FAILED;
    }
    for (size_t i = 0; i < output.size(); i++) {
        const int64_t output_size = output[i].GetTensorDesc().GetShape().GetShapeSize();
        printf("output %zu dtype: %s, shape size = %ld\n", i,
               DataTypeToString(output[i].GetTensorDesc().GetDataType()).c_str(), output_size);
        const double* result = reinterpret_cast<const double*>(output[i].GetData());
        // print actual output content before validation (skill: observable output)
        if (result == nullptr || output_size <= 0) {
            printf("ERROR: output[%zu] data is nullptr or shape size is non-positive (size = %ld)\n", i, output_size);
            delete session;
            (void)ge::GEFinalize();
            return FAILED;
        }
        // guard the double-typed read: a dtype downgrade (f64 -> f32/f16) would leave the buffer
        // smaller than output_size * 8 bytes and turn the reads below into out-of-bounds accesses
        const DataType output_dtype = output[i].GetTensorDesc().GetDataType();
        if (output_dtype != DT_DOUBLE) {
            printf("ERROR: output[%zu] dtype is %s, expect DT_DOUBLE (no f64 downgrade allowed)\n", i,
                   DataTypeToString(output_dtype).c_str());
            delete session;
            (void)ge::GEFinalize();
            return FAILED;
        }
        for (int64_t j = 0; j < output_size; ++j) {
            printf("result[%ld] is: %f\n", j, result[j]);
        }
        // output 0 is dx: identity backward scatters all-ones grad onto its own pixels
        if (i == 0) {
            bool all_match = true;
            for (int64_t j = 0; j < output_size; ++j) {
                if (result[j] != 1.0) {
                    printf("MISMATCH at %ld: got %f, expect 1.000000\n", j, result[j]);
                    all_match = false;
                }
            }
            printf("dx validation %s\n", all_match ? "PASSED" : "FAILED");
            if (!all_match) {
                delete session;
                (void)ge::GEFinalize();
                return FAILED;
            }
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
