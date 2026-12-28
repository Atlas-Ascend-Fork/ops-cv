/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <vector>
#include <string>
#include <map>
#include <new>
#include <memory>
#include <ctime>
#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "ge_ir_build.h"
#include "array_ops.h"
#include "gnode.h"
#include "named_io_node_builder.h"
#include "../op_graph/upsample_nearest3d_grad_proto.h"
#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t currentTime = 0;
    if (time(&currentTime) == static_cast<time_t>(-1)) {
        return "1970-01-01 00:00:00,000";
    }
    constexpr size_t timeBufferSize = 64;
    char timeBuffer[timeBufferSize] = {0};
    struct tm* localTime = localtime(&currentTime);
    if (localTime == nullptr || strftime(timeBuffer, sizeof(timeBuffer), "%Y-%m-%d %H:%M:%S,000", localTime) == 0) {
        return "1970-01-01 00:00:00,000";
    }
    return timeBuffer;
}

static Operator MkData(const string& name, int idx, const vector<int64_t>& shape, DataType dtype, vector<Tensor>& input,
                       double fill, bool& ok)
{
    auto dataOp = op::Data(name.c_str()).set_attr_index(idx);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    size_t elementCount = 1;
    for (auto dimSize : shape) {
        elementCount *= static_cast<size_t>(dimSize);
    }
    if (dtype == DT_DOUBLE) {
        std::vector<double> values(elementCount, static_cast<double>(fill));
        Tensor tensor(desc, static_cast<const uint8_t*>(static_cast<const void*>(values.data())),
                      values.size() * sizeof(double));
        input.push_back(tensor);
    } else if (dtype == DT_INT32) {
        std::vector<int32_t> values(elementCount, static_cast<int32_t>(fill));
        Tensor tensor(desc, static_cast<const uint8_t*>(static_cast<const void*>(values.data())),
                      values.size() * sizeof(int32_t));
        input.push_back(tensor);
    } else if (dtype == DT_INT64) {
        std::vector<int64_t> values(elementCount, static_cast<int64_t>(fill));
        Tensor tensor(desc, static_cast<const uint8_t*>(static_cast<const void*>(values.data())),
                      values.size() * sizeof(int64_t));
        input.push_back(tensor);
    }
    ok = (dataOp.update_input_desc_x(desc) == GRAPH_SUCCESS && dataOp.update_output_desc_y(desc) == GRAPH_SUCCESS);
    if (!ok) {
        printf("%s - ERROR - [XIR]: update input/output desc failed\n", GetTime().c_str());
    }
    return dataOp;
}

int CreateOppInGraph(vector<Tensor>& input, vector<Operator>& inputs, Graph& graph)
{
    vector<GNode> dataNodes;
    auto addData = [&](const string& name, const vector<int64_t>& shape, DataType dtype, double fill) -> bool {
        bool ok = false;
        auto dataOp = MkData(name, static_cast<int>(input.size()), shape, dtype, input, fill, ok);
        if (!ok) {
            return false;
        }
        dataNodes.push_back(graph.AddNodeByOp(dataOp));
        inputs.push_back(dataOp);
        return true;
    };
    constexpr int64_t batchSize = 1;
    constexpr int64_t channels = 1;
    constexpr int64_t outputDepth = 4;
    constexpr int64_t outputHeight = 4;
    constexpr int64_t outputWidth = 4;
    constexpr int64_t inputDepth = 2;
    constexpr int64_t inputHeight = 2;
    constexpr int64_t inputWidth = 2;
    constexpr double inputFill = 1.0;
    NamedIoNodeBuilder builder(graph);
    builder.Type("UpsampleNearest3dGrad").Name("upsample_nearest3d_grad1");
    if (!addData("grad_output", {batchSize, channels, outputDepth, outputHeight, outputWidth}, DT_DOUBLE, inputFill)) {
        return FAILED;
    }
    builder.AddInput("grad_output", TensorDesc(ge::Shape({batchSize, channels, outputDepth, outputHeight, outputWidth}),
                                               FORMAT_ND, DT_DOUBLE));
    {
        AttrValue attrValue;
        attrValue.SetAttrValue(std::vector<int64_t>{batchSize, channels, inputDepth, inputHeight, inputWidth});
        builder.Attr("input_size", attrValue);
    }
    {
        AttrValue attrValue;
        attrValue.SetAttrValue(std::vector<int64_t>{outputDepth, outputHeight, outputWidth});
        builder.Attr("output_size", attrValue);
    }
    builder.AddOutput(
        "y", TensorDesc(ge::Shape({batchSize, channels, inputDepth, inputHeight, inputWidth}), FORMAT_ND, DT_DOUBLE));
    AscendString errMsg;
    auto opNode = builder.Build(errMsg);
    if (opNode == nullptr) {
        printf("%s - ERROR - [XIR]: NamedIoNodeBuilder Build failed: %s\n", GetTime().c_str(), errMsg.GetString());
        return FAILED;
    }
    for (size_t portIndex = 0; portIndex < dataNodes.size(); ++portIndex) {
        if (graph.AddDataEdge(dataNodes[portIndex], 0, *opNode, static_cast<int32_t>(portIndex)) != GRAPH_SUCCESS) {
            printf("%s - ERROR - [XIR]: AddDataEdge failed at port %zu\n", GetTime().c_str(), portIndex);
            return FAILED;
        }
    }
    vector<std::pair<GNode, int32_t>> outPorts;
    outPorts.push_back({*opNode, 0});
    if (graph.SetOutputs(outPorts) != GRAPH_SUCCESS) {
        printf("%s - ERROR - [XIR]: SetOutputs failed\n", GetTime().c_str());
        return FAILED;
    }
    return SUCCESS;
}

int main()
{
    Graph graph("tc_ge_irrun_aicpu_test");
    vector<ge::Tensor> input;
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());
    struct GeFinalizeGuard {
        ~GeFinalizeGuard()
        {
            if (ge::GEFinalize() != SUCCESS) {
                printf("%s - ERROR - [XIR]: GEFinalize failed\n", GetTime().c_str());
            }
        }
    } finalizeGuard;
    vector<Operator> inputs;
    if (CreateOppInGraph(input, inputs, graph) != SUCCESS) {
        return FAILED;
    }
    if (!inputs.empty()) {
        graph.SetInputs(inputs);
    }
    map<AscendString, AscendString> sessionOptions = {};
    std::unique_ptr<Session> session(new (std::nothrow) Session(sessionOptions));
    if (session == nullptr) {
        return FAILED;
    }
    uint32_t graphId = 0;
    if (session->AddGraph(graphId, graph, sessionOptions) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Session AddGraph failed\n", GetTime().c_str());
        return FAILED;
    }
    vector<ge::Tensor> output;
    if (session->RunGraph(graphId, input, output) != SUCCESS) {
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success, output num %zu\n", GetTime().c_str(),
           output.size());
    // print and validate output: forward 2x upsample backward, each input voxel sums its 2x2x2 output block
    // (all fill=1.0), so every y element equals 8.0
    if (output.empty()) {
        printf("%s - ERROR - [XIR]: output is empty\n", GetTime().c_str());
        return FAILED;
    }
    const int64_t shapeSize = output[0].GetTensorDesc().GetShape().GetShapeSize();
    // validate dtype and exact shape before interpreting the buffer as double
    if (output[0].GetTensorDesc().GetDataType() != DT_DOUBLE) {
        printf("%s - ERROR - [XIR]: output dtype is not DT_DOUBLE\n", GetTime().c_str());
        return FAILED;
    }
    constexpr int64_t kExpectedShapeSize = 8; // y shape {1,1,2,2,2}
    if (shapeSize != kExpectedShapeSize) {
        printf("%s - ERROR - [XIR]: output shape size is %lld, expect %lld\n", GetTime().c_str(),
               static_cast<long long>(shapeSize), static_cast<long long>(kExpectedShapeSize));
        return FAILED;
    }
    const double* result = reinterpret_cast<const double*>(output[0].GetData());
    printf("output[0] dtype=DT_DOUBLE shape_size=%lld\n", static_cast<long long>(shapeSize));
    if (result == nullptr) {
        printf("%s - ERROR - [XIR]: output data is null\n", GetTime().c_str());
        return FAILED;
    }
    for (int64_t j = 0; j < shapeSize; ++j) {
        printf("result[%lld] is: %f\n", static_cast<long long>(j), result[j]);
    }
    constexpr double expected = 8.0;
    bool allMatch = true;
    for (int64_t j = 0; j < shapeSize; ++j) {
        if (result[j] != expected) {
            printf("MISMATCH at %lld: got %f, expect %f\n", static_cast<long long>(j), result[j], expected);
            allMatch = false;
        }
    }
    printf("output validation %s\n", allMatch ? "PASSED" : "FAILED");
    if (!allMatch) {
        return FAILED;
    }
    return SUCCESS;
}
