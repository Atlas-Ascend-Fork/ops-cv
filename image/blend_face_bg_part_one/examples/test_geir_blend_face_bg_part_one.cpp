/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// TE: Portions of this code were AI-generated and have been
// technically reviewed for functional accuracy and security

/*!
 * \file test_geir_blend_face_bg_part_one.cpp
 * \brief GEIR runner for BlendFaceBgPartOne (in-place operator).
 *
 * Builds a graph with six data inputs, the BlendFaceBgPartOne node and in-place
 * outputs, runs it, and dumps the three output tensors plus the inputs for the
 * out-of-process precision checker.
 *
 * Suggested invocation:
 *   ./test_geir_blend_face_bg_part_one [out_dir]
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/blend_face_bg_part_one_proto.h"

using namespace ge;
using std::map;
using std::string;
using std::vector;

namespace {
constexpr int64_t kH = 3;
constexpr int64_t kW = 5;
constexpr int64_t kHOut = 9;
constexpr int64_t kWOut = 11;
constexpr int64_t kLeft = 3;
constexpr int64_t kTop = 2;

uint32_t g_state = 0x9E3779B9u;

uint32_t NextU32()
{
    g_state ^= g_state << 13;
    g_state ^= g_state >> 17;
    g_state ^= g_state << 5;
    return g_state;
}

float NextFloat(float low, float high)
{
    const float unit = static_cast<float>(NextU32() >> 8) / static_cast<float>(1u << 24);
    return low + (high - low) * unit;
}

void WriteFile(const string& path, const void* data, size_t bytes)
{
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

void AppendMeta(const string& path)
{
    std::ofstream meta(path);
    meta << "name geir_fp32\nh " << kH << "\nw " << kW << "\nh_out " << kHOut << "\nw_out " << kWOut << "\nleft "
         << kLeft << "\ntop " << kTop << "\nimg_dtype float32\n";
}

ge::Operator MakeData(const char* name, const vector<int64_t>& shape, DataType dtype, ge::Tensor& tensor,
                      const void* data, size_t bytes)
{
    auto dataOp = op::Data(string(name)).set_attr_index(0);
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dtype);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetRealDimCnt(shape.size());
    tensor = Tensor(desc, static_cast<const uint8_t*>(data), bytes);
    dataOp.update_input_desc_x(desc);
    dataOp.update_output_desc_y(desc);
    return dataOp;
}

int Run(const string& outDir)
{
    vector<float> img(kH * kW * 3);
    vector<int32_t> rect = {kLeft, kTop, kLeft + static_cast<int32_t>(kW), kTop + static_cast<int32_t>(kH)};
    vector<float> mask(kH * kW);
    vector<float> accFace(kHOut * kWOut * 3);
    vector<float> accMask(kHOut * kWOut * 3);
    vector<float> maxMask(kHOut * kWOut * 3);
    for (auto& v : img) {
        v = NextFloat(-1.0f, 1.0f);
    }
    for (auto& v : mask) {
        v = NextFloat(0.0f, 1.0f);
    }
    for (auto& v : accFace) {
        v = NextFloat(-8.0f, 8.0f);
    }
    for (auto& v : accMask) {
        v = NextFloat(0.0f, 8.0f);
    }
    for (auto& v : maxMask) {
        v = NextFloat(0.0f, 2.0f);
    }

    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(globalOptions) != SUCCESS) {
        printf("GEInitialize failed\n");
        return -1;
    }

    Graph graph("tc_ge_blend_face_bg_part_one");
    vector<Operator> inputs;
    vector<ge::Tensor> inputTensors;

    ge::Tensor tImg;
    ge::Tensor tRect;
    ge::Tensor tMask;
    ge::Tensor tAccFace;
    ge::Tensor tAccMask;
    ge::Tensor tMaxMask;
    auto opImg = MakeData("face_img", {kH, kW, 3}, DT_FLOAT, tImg, img.data(), img.size() * sizeof(float));
    auto opRect = MakeData("face_rect", {4}, DT_INT32, tRect, rect.data(), rect.size() * sizeof(int32_t));
    auto opMask = MakeData("face_mask", {kH, kW, 1}, DT_FLOAT, tMask, mask.data(), mask.size() * sizeof(float));
    auto opAccFace = MakeData("acc_face", {kHOut, kWOut, 3}, DT_FLOAT, tAccFace, accFace.data(),
                              accFace.size() * sizeof(float));
    auto opAccMask = MakeData("acc_mask", {kHOut, kWOut, 3}, DT_FLOAT, tAccMask, accMask.data(),
                              accMask.size() * sizeof(float));
    auto opMaxMask = MakeData("max_mask", {kHOut, kWOut, 3}, DT_FLOAT, tMaxMask, maxMask.data(),
                              maxMask.size() * sizeof(float));

    graph.AddOp(opImg);
    graph.AddOp(opRect);
    graph.AddOp(opMask);
    graph.AddOp(opAccFace);
    graph.AddOp(opAccMask);
    graph.AddOp(opMaxMask);
    inputTensors = {tImg, tRect, tMask, tAccFace, tAccMask, tMaxMask};
    inputs = {opImg, opRect, opMask, opAccFace, opAccMask, opMaxMask};

    auto blend = op::BlendFaceBgPartOne("blend_face_bg_part_one");
    blend.set_input_face_img(opImg);
    blend.set_input_face_rect(opRect);
    blend.set_input_face_mask(opMask);
    blend.set_input_acc_face(opAccFace);
    blend.set_input_acc_mask(opAccMask);
    blend.set_input_max_mask(opMaxMask);
    graph.AddOp(blend);

    vector<Operator> outputs = {blend};
    graph.SetInputs(inputs).SetOutputs(outputs);

    Session session(map<AscendString, AscendString>{});
    uint32_t graphId = 0;
    if (session.AddGraph(graphId, graph, map<AscendString, AscendString>{}) != SUCCESS) {
        printf("AddGraph failed\n");
        GEFinalize();
        return -1;
    }
    vector<ge::Tensor> output;
    if (session.RunGraph(graphId, inputTensors, output) != SUCCESS) {
        printf("RunGraph failed\n");
        GEFinalize();
        return -1;
    }
    printf("RunGraph returned %zu tensors\n", output.size());
    if (output.size() != 3) {
        printf("unexpected output count\n");
        GEFinalize();
        return -1;
    }

    WriteFile(outDir + "/geir_fp32_img.bin", img.data(), img.size() * sizeof(float));
    WriteFile(outDir + "/geir_fp32_rect.bin", rect.data(), rect.size() * sizeof(int32_t));
    WriteFile(outDir + "/geir_fp32_mask.bin", mask.data(), mask.size() * sizeof(float));
    WriteFile(outDir + "/geir_fp32_acc_face.bin", accFace.data(), accFace.size() * sizeof(float));
    WriteFile(outDir + "/geir_fp32_acc_mask.bin", accMask.data(), accMask.size() * sizeof(float));
    WriteFile(outDir + "/geir_fp32_max_mask.bin", maxMask.data(), maxMask.size() * sizeof(float));
    const char* names[] = {"geir_fp32_out_face.bin", "geir_fp32_out_mask.bin", "geir_fp32_out_max.bin"};
    for (size_t i = 0; i < output.size(); ++i) {
        const auto desc = output[i].GetTensorDesc();
        const int64_t count = desc.GetShape().GetShapeSize();
        WriteFile(outDir + "/" + names[i], output[i].GetData(), count * sizeof(float));
        printf("output[%zu] shape_size=%ld\n", i, count);
    }
    AppendMeta(outDir + "/geir_fp32_meta.txt");
    GEFinalize();
    printf("GEIR CASE DONE\n");
    return 0;
}
} // namespace

int main(int argc, char* argv[])
{
    const string outDir = (argc > 1) ? argv[1] : "./blend_face_bg_part_one_geir_out";
    (void)mkdir(outDir.c_str(), 0755);
    return Run(outDir);
}
