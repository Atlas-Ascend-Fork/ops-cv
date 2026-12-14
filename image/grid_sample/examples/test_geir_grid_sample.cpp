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
 * \file test_geir_grid_sample.cpp
 * \brief GE IR graph-mode calling example for the GridSample operator (2D and 3D scenarios).
 *
 * One single-node graph is built and executed for each scenario:
 * - 2D: x is (1, 2, 2, 2) and grid is (1, 2, 2, 2).
 * - 3D: x is (1, 1, 2, 2, 2) and grid is (1, 1, 2, 2, 3), only depth plane 0 is sampled.
 * x is laid out as (N, C, H, W) or (N, C, D, H, W), which means channel_last is false, so scheduler_mode is set to 0
 * because scheduler_mode=1 only takes effect when channel_last is true.
 * With align_corners=true, the grid coordinates -1 and 1 map to the centres of the first and last pixels, so every
 * output pixel samples exactly one input pixel and the expected output equals the sampled pixels.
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

#include "../op_graph/grid_sample_proto.h"

constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
constexpr float kTolerance = 1e-5f;

using namespace ge;
using std::map;
using std::string;
using std::vector;

struct GridSampleCase {
    string name;
    vector<int64_t> xShape;
    vector<int64_t> gridShape;
    vector<int64_t> yShape;
    vector<float> xData;
    vector<float> gridData;
    vector<float> expected;
};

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

static bool CheckOutput(const string& name, const Tensor& output, const vector<float>& expected)
{
    const int64_t outputSize = output.GetTensorDesc().GetShape().GetShapeSize();
    if (output.GetData() == nullptr || outputSize != static_cast<int64_t>(expected.size())) {
        printf("%s - ERROR - [GEIR]: %s output size is %ld and expected size is %zu, or the output data is null\n",
               GetTime().c_str(), name.c_str(), outputSize, expected.size());
        return false;
    }
    const float* actual = reinterpret_cast<const float*>(output.GetData());
    bool passed = true;
    for (size_t i = 0; i < expected.size(); ++i) {
        printf("  %s[%zu] = %.6f, expected = %.6f\n", name.c_str(), i, actual[i], expected[i]);
        if (std::fabs(actual[i] - expected[i]) > kTolerance) {
            passed = false;
        }
    }
    return passed;
}

static bool RunCase(ge::Session& session, uint32_t graphId, const GridSampleCase& testCase)
{
    Graph graph(testCase.name.c_str());
    auto x = op::Data("x").set_attr_index(0);
    auto grid = op::Data("grid").set_attr_index(1);
    TensorDesc xDesc(ge::Shape(testCase.xShape), FORMAT_ND, DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    x.update_input_desc_x(xDesc);
    TensorDesc gridDesc(ge::Shape(testCase.gridShape), FORMAT_ND, DT_FLOAT);
    gridDesc.SetPlacement(ge::kPlacementHost);
    grid.update_input_desc_x(gridDesc);

    auto gridSample = op::GridSample("grid_sample");
    gridSample.set_input_x(x);
    gridSample.set_input_grid(grid);
    gridSample.update_input_desc_x(xDesc);
    gridSample.update_input_desc_grid(gridDesc);
    gridSample.update_output_desc_y(TensorDesc(ge::Shape(testCase.yShape), FORMAT_ND, DT_FLOAT));
    gridSample.set_attr_interpolation_mode("bilinear");
    gridSample.set_attr_padding_mode("zeros");
    gridSample.set_attr_align_corners(true);
    // x is laid out as (N, C, ...), and scheduler_mode=1 is only available when channel_last is true.
    gridSample.set_attr_channel_last(false);
    gridSample.set_attr_scheduler_mode(0);

    vector<Operator> graphInputs = {x, grid};
    vector<Operator> graphOutputs = {gridSample};
    graph.SetInputs(graphInputs).SetOutputs(graphOutputs);

    map<AscendString, AscendString> options;
    Status ret = session.AddGraph(graphId, graph, options);
    if (ret != kSuccess) {
        printf("%s - ERROR - [GEIR]: AddGraph failed, reason: %s\n", GetTime().c_str(),
               ge::GEGetErrorMsgV2().GetString());
        return false;
    }

    vector<Tensor> inputs = {MakeHostFloatTensor(testCase.xShape, testCase.xData),
                             MakeHostFloatTensor(testCase.gridShape, testCase.gridData)};
    vector<Tensor> outputs;
    ret = session.RunGraph(graphId, inputs, outputs);
    (void)session.RemoveGraph(graphId);
    if (ret != kSuccess || outputs.size() != 1) {
        printf("%s - ERROR - [GEIR]: RunGraph failed, ret = %d, output count = %zu, reason: %s\n", GetTime().c_str(),
               ret, outputs.size(), ge::GEGetErrorMsgV2().GetString());
        return false;
    }
    return CheckOutput("y", outputs[0], testCase.expected);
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

    map<AscendString, AscendString> buildOptions;
    ge::Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        printf("%s - ERROR - [GEIR]: Create Session failed\n", GetTime().c_str());
        ge::GEFinalize();
        return kFailed;
    }

    // 2D: grid[h][w] = (x, y) takes the four corner coordinates, so y equals x.
    GridSampleCase case2D;
    case2D.name = "grid_sample_2d";
    case2D.xShape = {1, 2, 2, 2};
    case2D.gridShape = {1, 2, 2, 2};
    case2D.yShape = {1, 2, 2, 2};
    case2D.xData = {1, 2, 3, 4, 5, 6, 7, 8};
    case2D.gridData = {-1, -1, 1, -1, -1, 1, 1, 1};
    case2D.expected = case2D.xData;

    // 3D: grid[d][h][w] = (x, y, z) takes the corners of depth plane 0 (z = -1), so y equals plane 0 of x.
    GridSampleCase case3D;
    case3D.name = "grid_sample_3d";
    case3D.xShape = {1, 1, 2, 2, 2};
    case3D.gridShape = {1, 1, 2, 2, 3};
    case3D.yShape = {1, 1, 1, 2, 2};
    case3D.xData = {1, 2, 3, 4, 5, 6, 7, 8};
    case3D.gridData = {-1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1};
    case3D.expected = {1, 2, 3, 4};

    const vector<GridSampleCase> testCases = {case2D, case3D};

    int32_t totalPassed = 0;
    uint32_t graphId = 0;
    for (const auto& testCase : testCases) {
        const bool passed = RunCase(*session, graphId, testCase);
        printf("%s - INFO - [GEIR]: GridSample %s case %s\n", GetTime().c_str(), testCase.name.c_str(),
               passed ? "PASSED" : "FAILED");
        if (passed) {
            ++totalPassed;
        }
        ++graphId;
    }

    printf("%s - INFO - [GEIR]: Smoke test summary: %d passed, total %d\n", GetTime().c_str(), totalPassed,
           static_cast<int32_t>(testCases.size()));

    delete session;
    ret = ge::GEFinalize();
    if (ret != kSuccess) {
        printf("%s - ERROR - [GEIR]: GEFinalize failed\n", GetTime().c_str());
        return kFailed;
    }
    return (totalPassed == static_cast<int32_t>(testCases.size())) ? kSuccess : kFailed;
}
