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
 * \file test_geir_grid_sampler3_d_grad.cpp
 * \brief GE IR graph-mode calling example for the GridSampler3DGrad operator.
 *
 * The layout of grad and x depends on the product: regbase products (such as Ascend 950PR&950DT and Ascend 960DT
 * products) parse the ND tensors as (N, C, D, H, W), and the other products parse them as (N, D, H, W, C). This
 * example uses the same size for C, D, H and W, so the shapes are valid in both layouts.
 * The grid is an identity grid: with align_corners=true every output voxel samples the centre of one input voxel,
 * so each input voxel receives exactly one gradient with weight 1 and dx equals grad. Because x is a constant
 * tensor, dgrid is 0 at the interior grid points whose eight neighbours all lie inside x.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <map>
#include <new>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "graph.h"
#include "array_ops.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/grid_sampler3_d_grad_proto.h"

constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
constexpr float kTolerance = 1e-5f;
// C, D, H and W share the same size so that the tensors are valid both as (N, C, D, H, W) and as (N, D, H, W, C).
constexpr int64_t kSize = 3;
// Offset of grid point (d = 1, h = 1, w = 1) in dgrid, whose eight neighbours are all inside x.
constexpr size_t kInteriorOffset = static_cast<size_t>((((1 * kSize) + 1) * kSize + 1) * 3);

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t timep;
    time(&timep);
    struct tm tmPt;
    localtime_r(&timep, &tmPt);
    char buf[64] = {0};
    (void)snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d", tmPt.tm_year + 1900, tmPt.tm_mon + 1,
                   tmPt.tm_mday, tmPt.tm_hour, tmPt.tm_min, tmPt.tm_sec);
    return string(buf);
}

static Tensor MakeHostFloatTensor(const vector<int64_t>& shape, const vector<float>& data)
{
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    const size_t dataLen = data.size() * sizeof(float);
    return Tensor(desc, reinterpret_cast<const uint8_t*>(data.data()), dataLen);
}

// Copies an output tensor to a host vector and prints its values.
static bool ReadOutput(const string& name, const Tensor& output, int64_t expectedCount, vector<float>& values)
{
    const int64_t outputSize = output.GetTensorDesc().GetShape().GetShapeSize();
    if (output.GetData() == nullptr || outputSize != expectedCount) {
        printf("%s - ERROR - [GEIR]: %s output size is %ld and expected size is %ld, or the output data is null\n",
               GetTime().c_str(), name.c_str(), outputSize, expectedCount);
        return false;
    }
    const float* actual = reinterpret_cast<const float*>(output.GetData());
    values.assign(actual, actual + outputSize);
    for (int64_t i = 0; i < outputSize; ++i) {
        printf("  %s[%ld] = %.6f\n", name.c_str(), i, values[static_cast<size_t>(i)]);
    }
    return true;
}

static bool IsClose(float actual, float expected) { return std::fabs(actual - expected) <= kTolerance; }

static bool CheckDx(const vector<float>& dx)
{
    for (float value : dx) {
        if (!IsClose(value, 1.0f)) {
            printf("%s - ERROR - [GEIR]: dx is expected to equal grad (all 1.0)\n", GetTime().c_str());
            return false;
        }
    }
    return true;
}

static bool CheckDgrid(const vector<float>& dgrid)
{
    for (size_t i = kInteriorOffset; i < kInteriorOffset + 3; ++i) {
        if (!IsClose(dgrid[i], 0.0f)) {
            printf("%s - ERROR - [GEIR]: dgrid is expected to be 0 at interior grid points\n", GetTime().c_str());
            return false;
        }
    }
    return true;
}

int main()
{
    printf("%s - INFO - [GEIR]: Initialize GE\n", GetTime().c_str());
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != kSuccess) {
        printf("%s - ERROR - [GEIR]: GEInitialize failed\n", GetTime().c_str());
        return kFailed;
    }

    const vector<int64_t> tensorShape = {1, kSize, kSize, kSize, kSize};
    const vector<int64_t> gridShape = {1, kSize, kSize, kSize, 3};
    const vector<float> ones(static_cast<size_t>(kSize * kSize * kSize * kSize), 1.0f);
    // grid[d][h][w] = (x, y, z); with align_corners=true, -1, 0 and 1 are the centres of voxel 0, 1 and 2.
    vector<float> gridData;
    for (int64_t d = 0; d < kSize; ++d) {
        for (int64_t h = 0; h < kSize; ++h) {
            for (int64_t w = 0; w < kSize; ++w) {
                gridData.push_back(static_cast<float>(w - 1));
                gridData.push_back(static_cast<float>(h - 1));
                gridData.push_back(static_cast<float>(d - 1));
            }
        }
    }

    Graph graph("grid_sampler3_d_grad");
    auto grad = op::Data("grad").set_attr_index(0);
    auto x = op::Data("x").set_attr_index(1);
    auto grid = op::Data("grid").set_attr_index(2);
    TensorDesc gradDesc(ge::Shape(tensorShape), FORMAT_ND, DT_FLOAT);
    gradDesc.SetPlacement(ge::kPlacementHost);
    grad.update_input_desc_x(gradDesc);
    TensorDesc xDesc(ge::Shape(tensorShape), FORMAT_ND, DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    x.update_input_desc_x(xDesc);
    TensorDesc gridDesc(ge::Shape(gridShape), FORMAT_ND, DT_FLOAT);
    gridDesc.SetPlacement(ge::kPlacementHost);
    grid.update_input_desc_x(gridDesc);

    auto gridSampler3DGrad = op::GridSampler3DGrad("grid_sampler3_d_grad");
    gridSampler3DGrad.set_input_grad(grad);
    gridSampler3DGrad.set_input_x(x);
    gridSampler3DGrad.set_input_grid(grid);
    gridSampler3DGrad.update_input_desc_grad(gradDesc);
    gridSampler3DGrad.update_input_desc_x(xDesc);
    gridSampler3DGrad.update_input_desc_grid(gridDesc);
    gridSampler3DGrad.update_output_desc_dx(TensorDesc(ge::Shape(tensorShape), FORMAT_ND, DT_FLOAT));
    gridSampler3DGrad.update_output_desc_dgrid(TensorDesc(ge::Shape(gridShape), FORMAT_ND, DT_FLOAT));
    gridSampler3DGrad.set_attr_interpolation_mode("bilinear");
    gridSampler3DGrad.set_attr_padding_mode("zeros");
    gridSampler3DGrad.set_attr_align_corners(true);

    vector<Operator> graphInputs = {grad, x, grid};
    vector<Operator> graphOutputs = {gridSampler3DGrad};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    map<AscendString, AscendString> buildOptions;
    ge::Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        printf("%s - ERROR - [GEIR]: Create Session failed\n", GetTime().c_str());
        ge::GEFinalize();
        return kFailed;
    }

    const uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph, buildOptions);
    if (ret != kSuccess) {
        printf("%s - ERROR - [GEIR]: AddGraph failed, reason: %s\n", GetTime().c_str(),
               ge::GEGetErrorMsgV2().GetString());
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    vector<Tensor> inputs = {MakeHostFloatTensor(tensorShape, ones), MakeHostFloatTensor(tensorShape, ones),
                             MakeHostFloatTensor(gridShape, gridData)};
    vector<Tensor> outputs;
    ret = session->RunGraph(graphId, inputs, outputs);
    if (ret != kSuccess || outputs.size() != 2) {
        printf("%s - ERROR - [GEIR]: RunGraph failed, ret = %d, output count = %zu, reason: %s\n", GetTime().c_str(),
               ret, outputs.size(), ge::GEGetErrorMsgV2().GetString());
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    vector<float> dx;
    vector<float> dgrid;
    bool passed = ReadOutput("dx", outputs[0], static_cast<int64_t>(ones.size()), dx) && CheckDx(dx);
    passed = ReadOutput("dgrid", outputs[1], static_cast<int64_t>(gridData.size()), dgrid) && CheckDgrid(dgrid) &&
             passed;
    printf("%s - INFO - [GEIR]: GridSampler3DGrad graph-mode example %s\n", GetTime().c_str(),
           passed ? "PASSED" : "FAILED");

    (void)session->RemoveGraph(graphId);
    delete session;
    ret = ge::GEFinalize();
    if (ret != kSuccess) {
        printf("%s - ERROR - [GEIR]: GEFinalize failed\n", GetTime().c_str());
        return kFailed;
    }
    return passed ? kSuccess : kFailed;
}
