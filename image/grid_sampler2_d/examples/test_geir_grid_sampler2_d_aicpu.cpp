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
#include "../op_graph/grid_sampler2_d_proto.h"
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

// x: [1, 1, 2, 2] = {{1, 2}, {3, 4}}; grid: [1, 1, 1, 2] = {(-1, -1)}; align_corners=true.
// (-1, -1) maps to the source corner (0, 0), bilinear returns exactly x[0][0] = 1.
int32_t GenInputData(Tensor& x_tensor, TensorDesc& x_desc, Tensor& grid_tensor, TensorDesc& grid_desc)
{
    std::vector<int64_t> x_shape = {1, 1, 2, 2};
    const size_t x_size = 4;
    const size_t x_len = x_size * sizeof(double);
    double* x_data = new (std::nothrow) double[x_size];
    if (x_data == nullptr) {
        printf("%s - ERROR - [XIR]: new x buffer failed\n", GetTime().c_str());
        return FAILED;
    }
    x_data[0] = 1.0f;
    x_data[1] = 2.0f;
    x_data[2] = 3.0f;
    x_data[3] = 4.0f;

    x_desc.SetRealDimCnt(static_cast<uint32_t>(x_shape.size()));
    x_tensor = Tensor(x_desc, reinterpret_cast<uint8_t*>(x_data), x_len);
    delete[] x_data;

    std::vector<int64_t> grid_shape = {1, 1, 1, 2};
    const size_t grid_size = 2;
    const size_t grid_len = grid_size * sizeof(double);
    double* grid_data = new (std::nothrow) double[grid_size];
    if (grid_data == nullptr) {
        printf("%s - ERROR - [XIR]: new grid buffer failed\n", GetTime().c_str());
        return FAILED;
    }
    grid_data[0] = -1.0f;
    grid_data[1] = -1.0f;

    grid_desc.SetRealDimCnt(static_cast<uint32_t>(grid_shape.size()));
    grid_tensor = Tensor(grid_desc, reinterpret_cast<uint8_t*>(grid_data), grid_len);
    delete[] grid_data;
    return SUCCESS;
}
} // namespace

int CreateOppInGraph(Graph& graph, std::vector<ge::Tensor>& input, std::vector<Operator>& graph_inputs,
                     std::vector<Operator>& graph_outputs)
{
    // x: [1, 1, 2, 2] float; grid: [1, 1, 1, 2] = {(-1, -1)}; bilinear + zeros + align_corners=true.
    // Expected: y[0][0][0][0] = x[0][0][0][0] = 1 (corner aligned exact sample).
    auto grid_sampler_node = op::GridSampler2D("grid_sampler2_d");

    auto placeholder_x = op::Data("placeholder_x").set_attr_index(0);
    TensorDesc xDesc = TensorDesc(ge::Shape({1, 1, 2, 2}), FORMAT_NCHW, DT_DOUBLE);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_NCHW);
    Tensor tensor_x;
    auto placeholder_grid = op::Data("placeholder_grid").set_attr_index(1);
    TensorDesc gridDesc = TensorDesc(ge::Shape({1, 1, 1, 2}), FORMAT_ND, DT_DOUBLE);
    gridDesc.SetPlacement(ge::kPlacementHost);
    gridDesc.SetFormat(FORMAT_ND);
    Tensor tensor_grid;
    if (GenInputData(tensor_x, xDesc, tensor_grid, gridDesc) != SUCCESS) {
        return FAILED;
    }
    input.push_back(tensor_x);
    input.push_back(tensor_grid);
    graph.AddOp(placeholder_x);
    graph.AddOp(placeholder_grid);
    grid_sampler_node.set_input_x(placeholder_x);
    grid_sampler_node.update_input_desc_x(xDesc);
    grid_sampler_node.set_input_grid(placeholder_grid);
    grid_sampler_node.update_input_desc_grid(gridDesc);

    std::vector<int64_t> yShape = {1, 1, 1, 1};
    TensorDesc yDesc = TensorDesc(ge::Shape(yShape), FORMAT_NCHW, DT_DOUBLE);
    (void)grid_sampler_node.update_output_desc_y(yDesc);

    grid_sampler_node.set_attr_interpolation_mode("bilinear");
    grid_sampler_node.set_attr_padding_mode("zeros");
    grid_sampler_node.set_attr_align_corners(true);

    graph.AddOp(grid_sampler_node);
    graph_inputs = {placeholder_x, placeholder_grid};
    graph_outputs = {grid_sampler_node};
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    const char* graph_name = "tc_ge_irrun_grid_sampler2_d";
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
        // align_corners=true + grid (-1,-1) samples the exact corner x[0][0][0][0] = 1
        bool all_match = true;
        for (int64_t j = 0; j < output_size; ++j) {
            if (result[j] != 1.0) {
                printf("MISMATCH at %ld: got %f, expect 1.000000\n", j, result[j]);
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
