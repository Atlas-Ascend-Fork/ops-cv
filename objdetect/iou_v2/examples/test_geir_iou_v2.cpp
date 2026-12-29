/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_geir_iou_v2.cpp
 * \brief Graph-mode (GE IR) sample for the IouV2 operator.
 */

#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <memory>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/iou_v2_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

static const vector<float> kBboxesData = {
    0.0f, 0.0f, 2.0f, 2.0f, 1.0f, 1.0f, 3.0f, 3.0f, 0.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f, 4.0f, 4.0f,
};
static const vector<float> kGtboxesData = {
    0.0f, 0.0f, 2.0f, 2.0f, 1.0f, 1.0f, 3.0f, 3.0f, 0.0f, 0.0f, 3.0f, 3.0f, 2.0f, 2.0f, 4.0f, 4.0f,
};

struct GeFinalizer {
    bool active = false;

    ~GeFinalizer()
    {
        if (active) {
            (void)ge::GEFinalize();
        }
    }
};

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_FLOAT) {
        return 4;
    }
    if (dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
        return 2;
    }
    if (dt == ge::DT_INT32 || dt == ge::DT_UINT32) {
        return 4;
    }
    if (dt == ge::DT_INT64 || dt == ge::DT_UINT64) {
        return 8;
    }
    return 1;
}

int32_t GenFloatData(const vector<int64_t>& shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                     const vector<float>& values)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (uint32_t i = 0; i < shapes.size(); i++) {
        size *= shapes[i];
    }
    if (size == 0 || values.size() != size) {
        return FAILED;
    }
    uint32_t data_len = size * sizeof(float);
    float* pData = new (std::nothrow) float[size];
    if (pData == nullptr) {
        printf("GenFloatData: failed to allocate %zu bytes\n", static_cast<size_t>(data_len));
        return FAILED;
    }
    for (size_t i = 0; i < size; ++i) {
        pData[i] = values[i];
    }
    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<uint8_t*>(pData), data_len);
    delete[] pData;
    return SUCCESS;
}

int32_t WriteDataToFile(string bin_file, uint64_t data_size, uint8_t* inputData)
{
    FILE* fp = fopen(bin_file.c_str(), "wb");
    if (fp == nullptr) {
        printf("WriteDataToFile: failed to open file %s\n", bin_file.c_str());
        return FAILED;
    }
    size_t written = fwrite(inputData, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    if (written != data_size) {
        printf("WriteDataToFile: short write %zu/%llu for %s\n", written, static_cast<unsigned long long>(data_size),
               bin_file.c_str());
        return FAILED;
    }
    return SUCCESS;
}

float CalcIou(const float* b, const float* g, float eps)
{
    float areaB = (b[2] - b[0] + eps) * (b[3] - b[1] + eps);
    float areaG = (g[2] - g[0] + eps) * (g[3] - g[1] + eps);
    float iw = std::max(std::min(b[2], g[2]) + eps - std::max(b[0], g[0]), 0.0f);
    float ih = std::max(std::min(b[3], g[3]) + eps - std::max(b[1], g[1]), 0.0f);
    float inter = iw * ih;
    return inter / (areaB + areaG - inter);
}

int32_t CheckOutput(const ge::Tensor& output, float eps, bool printError = true)
{
    if (output.GetData() == nullptr) {
        printf("CheckOutput: output data is null\n");
        return FAILED;
    }
    constexpr size_t kBoxNum = 4;
    const int64_t shapeSize = output.GetTensorDesc().GetShape().GetShapeSize();
    if (shapeSize != static_cast<int64_t>(kBoxNum * kBoxNum)) {
        printf("CheckOutput: unexpected output shape size %lld\n", static_cast<long long>(shapeSize));
        return FAILED;
    }
    const float* actualData = reinterpret_cast<const float*>(output.GetData());
    for (size_t gtIdx = 0; gtIdx < kBoxNum; ++gtIdx) {
        for (size_t boxIdx = 0; boxIdx < kBoxNum; ++boxIdx) {
            const float expected = CalcIou(&kBboxesData[boxIdx * 4], &kGtboxesData[gtIdx * 4], eps);
            const float actual = actualData[gtIdx * kBoxNum + boxIdx];
            if (!std::isfinite(actual) || std::fabs(actual - expected) > 1e-4f) {
                if (printError) {
                    printf("CheckOutput failed at overlap[%zu][%zu]: expected %f, actual %f\n", gtIdx, boxIdx, expected,
                           actual);
                }
                return FAILED;
            }
        }
    }
    return SUCCESS;
}

int32_t CheckOutputRejectsNaN()
{
    TensorDesc desc(ge::Shape({4, 4}), FORMAT_ND, DT_FLOAT);
    std::vector<float> nanData(16, std::nanf(""));
    ge::Tensor nanTensor(desc, reinterpret_cast<uint8_t*>(nanData.data()), nanData.size() * sizeof(float));
    if (CheckOutput(nanTensor, 1.0f, false) != FAILED) {
        printf("CheckOutputRejectsNaN: NaN output was not rejected\n");
        return FAILED;
    }
    return SUCCESS;
}

int CreateOppInGraph(std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     Graph& graph)
{
    Status ret = SUCCESS;
    auto opNode = op::IouV2("iouV21");

    std::vector<int64_t> bboxesShape = {4, 4};
    auto bboxesPh = op::Data("bboxes_ph").set_attr_index(0);
    TensorDesc bboxesDesc = TensorDesc(ge::Shape(bboxesShape), FORMAT_ND, DT_FLOAT);
    bboxesDesc.SetPlacement(ge::kPlacementHost);
    bboxesDesc.SetFormat(FORMAT_ND);
    Tensor bboxesTensor;
    ret = GenFloatData(bboxesShape, bboxesTensor, bboxesDesc, kBboxesData);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate bboxes data failed\n", GetTime().c_str());
        return FAILED;
    }
    bboxesPh.update_input_desc_x(bboxesDesc);
    bboxesPh.update_output_desc_y(bboxesDesc);
    input.push_back(bboxesTensor);
    graph.AddOp(bboxesPh);
    inputs.push_back(bboxesPh);
    opNode.set_input_bboxes(bboxesPh);

    std::vector<int64_t> gtboxesShape = {4, 4};
    auto gtboxesPh = op::Data("gtboxes_ph").set_attr_index(1);
    TensorDesc gtboxesDesc = TensorDesc(ge::Shape(gtboxesShape), FORMAT_ND, DT_FLOAT);
    gtboxesDesc.SetPlacement(ge::kPlacementHost);
    gtboxesDesc.SetFormat(FORMAT_ND);
    Tensor gtboxesTensor;
    ret = GenFloatData(gtboxesShape, gtboxesTensor, gtboxesDesc, kGtboxesData);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate gtboxes data failed\n", GetTime().c_str());
        return FAILED;
    }
    gtboxesPh.update_input_desc_x(gtboxesDesc);
    gtboxesPh.update_output_desc_y(gtboxesDesc);
    input.push_back(gtboxesTensor);
    graph.AddOp(gtboxesPh);
    inputs.push_back(gtboxesPh);
    opNode.set_input_gtboxes(gtboxesPh);

    opNode.set_attr_mode("iou");
    opNode.set_attr_eps(1.0f);
    opNode.set_attr_aligned(false);

    opNode.update_output_desc_overlap(TensorDesc(ge::Shape({4, 4}), FORMAT_ND, DT_FLOAT));

    outputs.push_back(opNode);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    const char* graph_name = "tc_ge_irrun_iou_v2";
    Graph graph(graph_name);
    std::vector<ge::Tensor> input;

    if (CheckOutputRejectsNaN() != SUCCESS) {
        printf("%s - ERROR - [XIR]: NaN output rejection check failed\n", GetTime().c_str());
        return FAILED;
    }

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    GeFinalizer finalizer;
    finalizer.active = true;
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<AscendString, AscendString> build_options = {};
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    std::unique_ptr<ge::Session> session(new (std::nothrow) ge::Session(build_options));
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graph_options = {};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: AddGraph failed\n", GetTime().c_str());
        return FAILED;
    }

    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string file_path = "./dump";
    aclgrphDumpGraph(graph, file_path.c_str(), file_path.length());
    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());
    if (output.size() != 1 || CheckOutput(output[0], 1.0f) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Check output failed\n", GetTime().c_str());
        return FAILED;
    }

    int output_num = output.size();
    for (int i = 0; i < output_num; i++) {
        std::cout << "output " << i << " dtype : " << output[i].GetTensorDesc().GetDataType() << std::endl;
        string output_file = "./tc_ge_irrun_iou_v2_output_" + std::to_string(i) + ".bin";
        uint8_t* output_data_i = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th output, shape size = " << output_shape << std::endl;
        uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(output_file.c_str(), data_size, output_data_i) != SUCCESS) {
            return FAILED;
        }
    }

    ge::AscendString error_msg = ge::GEGetErrorMsgV2();
    std::cout << "Error message: " << error_msg.GetString() << std::endl;
    ge::AscendString warning_msg = ge::GEGetWarningMsgV2();
    std::cout << "Warning message: " << warning_msg.GetString() << std::endl;

    session.reset();
    ret = ge::GEFinalize();
    finalizer.active = false;
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: GEFinalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());
    return SUCCESS;
}
