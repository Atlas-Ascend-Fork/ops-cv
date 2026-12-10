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
#include "../op_graph/resize_trilinear_proto.h"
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

int32_t GenInputDataFloat(const std::vector<int64_t>& shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc)
{
    input_tensor_desc.SetRealDimCnt(static_cast<uint32_t>(shapes.size()));
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= static_cast<size_t>(shapes[i]);
    }
    const uint32_t data_len = size * sizeof(float);
    float* data = new (std::nothrow) float[size];
    if (data == nullptr) {
        printf("%s - ERROR - [XIR]: new input buffer failed\n", GetTime().c_str());
        return FAILED;
    }
    // deterministic ramp input: v[k] = k
    for (size_t i = 0; i < size; ++i) {
        data[i] = static_cast<float>(i);
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(data), data_len);
    delete[] data;
    return SUCCESS;
}

int32_t GenSizeDataInt32(const std::vector<int64_t>& shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                         const int32_t* values)
{
    input_tensor_desc.SetRealDimCnt(static_cast<uint32_t>(shapes.size()));
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); i++) {
        size *= static_cast<size_t>(shapes[i]);
    }
    const uint32_t data_len = size * sizeof(int32_t);
    int32_t* data = new (std::nothrow) int32_t[size];
    if (data == nullptr) {
        printf("%s - ERROR - [XIR]: new size buffer failed\n", GetTime().c_str());
        return FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        data[i] = values[i];
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(data), data_len);
    delete[] data;
    return SUCCESS;
}
} // namespace

int CreateOppInGraph(Graph& graph, std::vector<ge::Tensor>& input, std::vector<Operator>& graph_inputs,
                     std::vector<Operator>& graph_outputs)
{
    // x: [1, 1, 2, 2, 2] NCDHW float ramp 0..7; size: {4, 4, 4}; align_corners=false,
    // half_pixel_centers=true. Expected: trilinear upscale 2x on each axis, values are the same
    // exact quarters verified by the kernel UT (0, 0.25f, 0.75f, 1, ... 7).
    auto resize_trilinear = op::ResizeTrilinear("resize_trilinear");
    std::vector<int64_t> xShape = {1, 1, 2, 2, 2};
    std::vector<int64_t> sizeShape = {3};

    auto placeholder_x = op::Data("placeholder_x").set_attr_index(0);
    TensorDesc xDesc = TensorDesc(ge::Shape(xShape), FORMAT_NCDHW, DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_NCDHW);
    Tensor tensor_x;
    if (GenInputDataFloat(xShape, tensor_x, xDesc) != SUCCESS) {
        return FAILED;
    }
    input.push_back(tensor_x);
    graph.AddOp(placeholder_x);
    resize_trilinear.set_input_x(placeholder_x);
    resize_trilinear.update_input_desc_x(xDesc);

    auto placeholder_size = op::Data("placeholder_size").set_attr_index(1);
    TensorDesc sizeDesc = TensorDesc(ge::Shape(sizeShape), FORMAT_ND, DT_INT32);
    sizeDesc.SetPlacement(ge::kPlacementHost);
    const int32_t sizeValues[3] = {4, 4, 4};
    Tensor tensor_size;
    if (GenSizeDataInt32(sizeShape, tensor_size, sizeDesc, sizeValues) != SUCCESS) {
        return FAILED;
    }
    input.push_back(tensor_size);
    graph.AddOp(placeholder_size);
    resize_trilinear.set_input_size(placeholder_size);
    resize_trilinear.update_input_desc_size(sizeDesc);

    resize_trilinear.set_attr_align_corners(false);
    resize_trilinear.set_attr_half_pixel_centers(true);

    std::vector<int64_t> yShape = {1, 1, 4, 4, 4};
    TensorDesc yDesc = TensorDesc(ge::Shape(yShape), FORMAT_NCDHW, DT_FLOAT);
    (void)resize_trilinear.update_output_desc_y(yDesc);

    graph.AddOp(resize_trilinear);
    graph_inputs = {placeholder_x, placeholder_size};
    graph_outputs = {resize_trilinear};
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    const char* graph_name = "tc_ge_irrun_resize_trilinear";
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

    for (size_t i = 0; i < output.size(); i++) {
        const int64_t output_size = output[i].GetTensorDesc().GetShape().GetShapeSize();
        printf("output %zu dtype: %s, shape size = %ld\n", i,
               DataTypeToString(output[i].GetTensorDesc().GetDataType()).c_str(), output_size);
        const float* result = reinterpret_cast<const float*>(output[i].GetData());
        // print actual output content before validation (skill: observable output)
        if (result == nullptr) {
            continue;
        }
        for (int64_t j = 0; j < output_size; ++j) {
            printf("result[%ld] is: %f\n", j, result[j]);
        }
        // validate against the exact trilinear quarters from the kernel UT
        const float expected[64] = {
            0, 0.25f, 0.75f, 1, 0.5f, 0.75f, 1.25f, 1.5f, 1.5f, 1.75f, 2.25f, 2.5f, 2, 2.25f, 2.75f, 3,
            1, 1.25f, 1.75f, 2, 1.5f, 1.75f, 2.25f, 2.5f, 2.5f, 2.75f, 3.25f, 3.5f, 3, 3.25f, 3.75f, 4,
            3, 3.25f, 3.75f, 4, 3.5f, 3.75f, 4.25f, 4.5f, 4.5f, 4.75f, 5.25f, 5.5f, 5, 5.25f, 5.75f, 6,
            4, 4.25f, 4.75f, 5, 4.5f, 4.75f, 5.25f, 5.5f, 5.5f, 5.75f, 6.25f, 6.5f, 6, 6.25f, 6.75f, 7};
        bool all_match = true;
        for (int64_t j = 0; j < output_size && j < 64; ++j) {
            if (result[j] != expected[j]) {
                printf("MISMATCH at %ld: got %f, expect %f\n", j, result[j], expected[j]);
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
