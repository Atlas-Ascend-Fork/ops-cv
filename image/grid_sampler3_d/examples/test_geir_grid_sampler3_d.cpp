/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>

#include "ge_api.h"
#include "graph.h"
#include "array_ops.h"
#include "tensor.h"
#include "../op_graph/grid_sampler3_d_proto.h"

namespace {
using Sample = float;
constexpr auto kSampleType = ge::DT_FLOAT;

ge::op::Data MakeInput(const char* name, int64_t index, const ge::TensorDesc& desc)
{
    auto data = ge::op::Data(name).set_attr_index(index);
    data.update_input_desc_x(desc);
    data.update_output_desc_y(desc);
    return data;
}

ge::Tensor MakeTensor(const ge::TensorDesc& desc, const std::vector<Sample>& values)
{
    return ge::Tensor(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(Sample));
}

bool CheckOutput(const ge::Tensor& output, const ge::TensorDesc& desc, const std::vector<Sample>& expected)
{
    if (output.GetTensorDesc().GetDataType() != kSampleType ||
        output.GetTensorDesc().GetShape().GetDims() != desc.GetShape().GetDims() ||
        output.GetSize() != expected.size() * sizeof(Sample) || output.GetData() == nullptr) {
        std::cerr << "Unexpected output descriptor\n";
        return false;
    }
    const auto* data = reinterpret_cast<const Sample*>(output.GetData());
    bool match = true;
    for (size_t i = 0; i < expected.size(); ++i) {
        std::cout << "DT_FLOAT output[" << i << "] = " << data[i] << ", expected " << expected[i] << '\n';
        match &= std::isfinite(data[i]) && std::abs(data[i] - expected[i]) <= 1e-6F;
    }
    return match;
}

bool RunExample()
{
    ge::TensorDesc xDesc(ge::Shape({1, 1, 2, 2, 2}), ge::FORMAT_NCDHW, kSampleType);
    ge::TensorDesc gridDesc(ge::Shape({1, 1, 1, 1, 3}), ge::FORMAT_ND, kSampleType);
    ge::TensorDesc sampleDesc(ge::Shape({1, 1, 1, 1, 1}), ge::FORMAT_NCDHW, kSampleType);
    xDesc.SetPlacement(ge::kPlacementHost);
    gridDesc.SetPlacement(ge::kPlacementHost);
    sampleDesc.SetPlacement(ge::kPlacementHost);
    auto x = MakeInput("x", 0, xDesc);
    auto grid = MakeInput("grid", 1, gridDesc);
    const auto xTensor = MakeTensor(xDesc, {0, 1, 2, 3, 4, 5, 6, 7});
    const auto gridTensor = MakeTensor(gridDesc, {0, 0, 0});
    ge::op::GridSampler3D sampler("grid_sampler3_d");
    sampler.set_input_x(x).set_input_grid(grid).set_attr_data_format("NCDHW");
    sampler.update_output_desc_y(sampleDesc);
    sampler.set_attr_interpolation_mode("bilinear").set_attr_padding_mode("zeros").set_attr_align_corners(true);
    sampler.update_input_desc_x(xDesc);
    sampler.update_input_desc_grid(gridDesc);
    ge::Graph graph("grid_sampler3_d_graph");
    graph.SetInputs({x, grid}).SetOutputs({sampler});
    const std::vector<ge::Tensor> inputs{xTensor, gridTensor};
    const std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    constexpr uint32_t graphId = 0;
    std::vector<ge::Tensor> outputs;
    if (session.AddGraph(graphId, graph) != ge::SUCCESS || session.RunGraph(graphId, inputs, outputs) != ge::SUCCESS) {
        std::cerr << ge::GEGetErrorMsgV2().GetString() << '\n';
        return false;
    }
    return outputs.size() == 1 && CheckOutput(outputs[0], sampleDesc, {3.5});
}
} // namespace

int main()
{
    const std::map<ge::AscendString, ge::AscendString> options{{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << ge::GEGetErrorMsgV2().GetString() << '\n';
        return 1;
    }
    const bool success = RunExample();
    const auto finalize = ge::GEFinalize();
    return success && finalize == ge::SUCCESS ? 0 : 1;
}
