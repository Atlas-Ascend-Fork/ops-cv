/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_geir_sync_resize_bilinear_v2_grad.cpp
 * @brief Run a single-node GE graph and verify the 4x4 -> 2x2 FP32 gradient.
 */

#include <cmath>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <string>
#include <vector>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../../op_graph/sync_resize_bilinear_v2_grad_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

// Expected values are exactly representable in fp32, so a tight tolerance is sufficient.
static constexpr float EXPECT_TOLERANCE = 1e-6f;

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

// fp32 NCHW tensor with deterministic host data.
// IMPORTANT: caller must keep 'buffer' alive until RunGraph completes.
static Tensor MakeFp32Tensor(const vector<int64_t>& shape, float base, float step, TensorDesc& desc,
                             std::vector<float>& buffer)
{
    desc = TensorDesc(ge::Shape(shape), FORMAT_NCHW, DT_FLOAT);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_NCHW);
    desc.SetOriginFormat(FORMAT_NCHW);
    desc.SetRealDimCnt(shape.size());
    size_t n = 1;
    for (auto d : shape) {
        n *= static_cast<size_t>(d);
    }
    buffer.resize(n);
    for (size_t i = 0; i < n; ++i) {
        buffer[i] = base + step * static_cast<float>(i % 4); // cyclic, keeps values bounded
    }
    return Tensor(desc, reinterpret_cast<uint8_t*>(buffer.data()), n * sizeof(float));
}

static bool CheckOutput(const Tensor& output, const vector<float>& expected)
{
    if (output.GetSize() != expected.size() * sizeof(float) || output.GetData() == nullptr) {
        printf("%s - ERROR - [XIR]: output size/data invalid, size = %zu, expected = %zu\n", GetTime().c_str(),
               output.GetSize(), expected.size() * sizeof(float));
        return false;
    }
    const float* actual = reinterpret_cast<const float*>(output.GetData());
    for (size_t i = 0; i < expected.size(); ++i) {
        printf("  y[%zu] = %.6f, expected = %.6f\n", i, actual[i], expected[i]);
        if (std::fabs(actual[i] - expected[i]) > EXPECT_TOLERANCE) {
            printf("%s - ERROR - [XIR]: y[%zu] mismatch: %.6f vs expected %.6f\n", GetTime().c_str(), i, actual[i],
                   expected[i]);
            return false;
        }
    }
    return true;
}

static int CreateOppInGraph(std::vector<ge::Tensor>& feeds, std::vector<Operator>& inputs,
                            std::vector<Operator>& outputs, Graph& graph, std::vector<float>& bufGrads,
                            std::vector<float>& bufOriginalImage)
{
    auto op1 = op::SyncResizeBilinearV2Grad("SyncResizeBilinearV2Grad");
    op1.SetAttr("size", vector<int64_t>{4, 4});           // Spatial dimensions of grads (H1, W1).
    op1.SetAttr("ori_image_size", vector<int64_t>{2, 2}); // Spatial dimensions of original_image/y (H0, W0).
    op1.SetAttr("src_start_w", static_cast<int64_t>(0));
    op1.SetAttr("dst_start_w", static_cast<int64_t>(0));
    op1.SetAttr("align_corners", false);
    op1.SetAttr("half_pixel_centers", false);

    // input 0: grads (fp32 NCHW (1,1,4,4), all ones, data index 0)
    TensorDesc gradsDesc;
    Tensor gradsTensor = MakeFp32Tensor({1, 1, 4, 4}, 1.0f, 0.0f, gradsDesc, bufGrads);
    auto dataGrads = op::Data("grads").set_attr_index(0);
    dataGrads.update_input_desc_x(gradsDesc);
    dataGrads.update_output_desc_y(gradsDesc);
    graph.AddOp(dataGrads);
    op1.set_input_grads(dataGrads);
    op1.update_input_desc_grads(gradsDesc);
    feeds.push_back(gradsTensor);
    inputs.push_back(dataGrads);

    // input 1: original_image (fp32 NCHW (1,1,2,2), shape/dtype carrier, data index 1)
    TensorDesc originalImageDesc;
    Tensor originalImageTensor = MakeFp32Tensor({1, 1, 2, 2}, 0.0f, 0.0f, originalImageDesc, bufOriginalImage);
    auto dataOriginalImage = op::Data("original_image").set_attr_index(1);
    dataOriginalImage.update_input_desc_x(originalImageDesc);
    dataOriginalImage.update_output_desc_y(originalImageDesc);
    graph.AddOp(dataOriginalImage);
    op1.set_input_original_image(dataOriginalImage);
    op1.update_input_desc_original_image(originalImageDesc);
    feeds.push_back(originalImageTensor);
    inputs.push_back(dataOriginalImage);

    // output: y (fp32 NCHW (1,1,2,2), same shape/dtype as original_image)
    TensorDesc yDesc = TensorDesc(ge::Shape({1, 1, 2, 2}), FORMAT_NCHW, DT_FLOAT);
    op1.update_output_desc_y(yDesc);

    outputs.push_back(op1);
    return SUCCESS;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;
    const char* graphName = "sync_resize_bilinear_v2_grad_geir_example";
    Graph graph(graphName);

    printf("%s - INFO - [XIR]: Start to initialize ge\n", GetTime().c_str());
    std::map<AscendString, AscendString> globalOptions = {
        {"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}, {"ge.jit_compile", "0"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Initialize ge success\n", GetTime().c_str());

    std::vector<ge::Tensor> feeds{};
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    // Data buffers must outlive RunGraph call to avoid use-after-free
    std::vector<float> bufGrads, bufOriginalImage;

    ret = static_cast<Status>(CreateOppInGraph(feeds, inputs, outputs, graph, bufGrads, bufOriginalImage));
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create graph failed\n", GetTime().c_str());
        ge::GEFinalize(); // Pair the successful GEInitialize with GEFinalize before returning.
        return FAILED;
    }

    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> buildOptions = {};
    printf("%s - INFO - [XIR]: Start to create session\n", GetTime().c_str());
    ge::Session* session = new (std::nothrow) Session(buildOptions);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create session failed\n", GetTime().c_str());
        ge::GEFinalize(); // Pair the successful GEInitialize with GEFinalize before returning.
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Create session success\n", GetTime().c_str());

    std::map<AscendString, AscendString> graphOptions = {};
    uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        ge::AscendString errorMsg = ge::GEGetErrorMsgV2();
        std::cout << "Error message: " << errorMsg.GetString() << std::endl;
        delete session;
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Add graph success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: Start to run graph\n", GetTime().c_str());
    std::vector<ge::Tensor> output;
    ret = session->RunGraph(graphId, feeds, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        ge::AscendString errorMsg = ge::GEGetErrorMsgV2();
        std::cout << "Error message: " << errorMsg.GetString() << std::endl;
        delete session;
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Run graph success\n", GetTime().c_str());

    if (output.empty()) {
        printf("%s - ERROR - [XIR]: output tensor list is empty\n", GetTime().c_str());
        delete session;
        ge::GEFinalize();
        return FAILED;
    }

    auto d = output[0].GetTensorDesc().GetShape();
    printf("output 0 shape = [");
    for (size_t k = 0; k < d.GetDimNum(); ++k) {
        printf("%ld%s", static_cast<long>(d.GetDim(k)), (k + 1 < d.GetDimNum()) ? "," : "");
    }
    printf("], shapeSize = %zu, dtype = %d\n", d.GetShapeSize(),
           static_cast<int>(output[0].GetTensorDesc().GetDataType()));

    // Verify the exact scatter result for all-one gradients, 4x4 -> 2x2 in default mode (see above).
    const vector<float> expected = {2.25f, 3.75f, 3.75f, 6.25f};
    if (!CheckOutput(output[0], expected)) {
        printf("%s - ERROR - [XIR]: Output verification FAILED\n", GetTime().c_str());
        delete session;
        ge::GEFinalize();
        return FAILED;
    }

    printf("%s - INFO - [XIR]: GE IR pathway verification PASSED\n", GetTime().c_str());

    delete session;
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize success\n", GetTime().c_str());
    return SUCCESS;
}
