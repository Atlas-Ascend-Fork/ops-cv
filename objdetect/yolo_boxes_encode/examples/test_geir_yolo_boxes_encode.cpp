/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "graph/operator_reg.h"
#include "ops_proto_math.h"
#include "op_cv_proto_extend.h"

static void Check(ge::Status status, const char* phase, const std::string& name)
{
    if (status != ge::SUCCESS) {
        std::fprintf(stderr, "GE_FAIL %s %s %u\n", phase, name.c_str(), status);
        std::exit(3);
    }
}

static std::vector<uint8_t> Read(const std::string& path, size_t bytes)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in || in.tellg() != static_cast<std::streamoff>(bytes)) {
        std::fprintf(stderr, "GE_FAIL input bytes %s\n", path.c_str());
        std::exit(4);
    }
    in.seekg(0);
    std::vector<uint8_t> result(bytes);
    in.read(reinterpret_cast<char*>(result.data()), bytes);
    if (!in)
        std::exit(4);
    return result;
}

static ge::Graph MakeGraph(const std::string& name, const ge::TensorDesc& boxes, const ge::TensorDesc& scale,
                           const std::string& mode, const ge::TensorDesc* target_desc = nullptr)
{
    ge::op::Data anchors("anchor_boxes"), targets("gt_bboxes"), strides("stride");
    anchors.update_input_desc_x(boxes);
    anchors.update_output_desc_y(boxes);
    anchors.set_attr_index(0);
    targets.update_input_desc_x(target_desc ? *target_desc : boxes);
    targets.update_output_desc_y(target_desc ? *target_desc : boxes);
    targets.set_attr_index(1);
    strides.update_input_desc_x(scale);
    strides.update_output_desc_y(scale);
    strides.set_attr_index(2);
    ge::op::YoloBoxesEncode encode("yolo_boxes_encode");
    encode.set_input_anchor_boxes(anchors);
    encode.set_input_gt_bboxes(targets);
    encode.set_input_stride(strides);
    encode.update_input_desc_anchor_boxes(boxes);
    encode.update_input_desc_gt_bboxes(target_desc ? *target_desc : boxes);
    encode.update_input_desc_stride(scale);
    encode.set_attr_performance_mode(mode.c_str());
    ge::Graph graph(name.c_str());
    graph.AddOp(anchors);
    graph.AddOp(targets);
    graph.AddOp(strides);
    graph.AddOp(encode);
    graph.SetInputs({anchors, targets, strides});
    graph.SetOutputs({encode});
    return graph;
}

static int RunNegative(const char* device, const std::string& name)
{
    int64_t n = 17;
    int64_t width = 4;
    auto target_type = ge::DT_FLOAT;
    auto stride_type = ge::DT_INT32;
    std::string mode = "high_precision";
    if (name == "empty")
        n = 0;
    else if (name == "too_large")
        n = 20481;
    else if (name == "mixed_dtype")
        target_type = ge::DT_FLOAT16;
    else if (name == "stride_dtype")
        stride_type = ge::DT_FLOAT;
    else if (name == "invalid_mode")
        mode = "invalid";
    else if (name == "box_width")
        width = 5;
    else
        return 2;
    const std::map<ge::AscendString, ge::AscendString> init_options = {{"ge.exec.deviceId", device},
                                                                       {"ge.graphRunMode", "1"}};
    Check(ge::GEInitialize(init_options), "GEInitialize", name);
    const std::map<ge::AscendString, ge::AscendString> options = {{"ge.jit_compile", "0"}};
    auto session = std::make_unique<ge::Session>(options);
    ge::TensorDesc boxes(ge::Shape({n, width}), ge::FORMAT_ND, ge::DT_FLOAT);
    ge::TensorDesc targets(ge::Shape({n, width}), ge::FORMAT_ND, target_type);
    ge::TensorDesc stride(ge::Shape({n}), ge::FORMAT_ND, stride_type);
    auto graph = MakeGraph(name, boxes, stride, mode, &targets);
    const char* phase = "AddGraph";
    auto status = session->AddGraph(0, graph);
    if (status == ge::SUCCESS) {
        phase = "RunGraph";
        std::vector<uint8_t> a(n * width * 4, 0);
        std::vector<uint8_t> g(n * width * (target_type == ge::DT_FLOAT16 ? 2 : 4), 0);
        std::vector<uint8_t> s(n * 4, 0);
        std::vector<ge::Tensor> output;
        status = session->RunGraph(0,
                                   {ge::Tensor(boxes, a.data(), a.size()), ge::Tensor(targets, g.data(), g.size()),
                                    ge::Tensor(stride, s.data(), s.size())},
                                   output);
    }
    session.reset();
    Check(ge::GEFinalize(), "GEFinalize", name);
    if (status == ge::SUCCESS) {
        std::fprintf(stderr, "GE_NEGATIVE_UNEXPECTED_SUCCESS %s\n", name.c_str());
        return 7;
    }
    std::printf("GE_NEGATIVE_REJECT %s %s %u\n", name.c_str(), phase, status);
    std::fflush(stdout);
    const char* workaround = std::getenv("YOLO_GE_SDK_EXIT_WORKAROUND");
    if (workaround != nullptr && std::strcmp(workaround, "1") == 0)
        std::_Exit(0);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::fputs("usage: test_geir_yolo_boxes_encode device case-directory cases.txt\n       "
                   "test_geir_yolo_boxes_encode device --negative NAME\n",
                   stderr);
        return 2;
    }
    std::printf("GE_RUN_PID %ld\n", static_cast<long>(getpid()));
    std::fflush(stdout);
    if (std::strcmp(argv[2], "--negative") == 0)
        return RunNegative(argv[1], argv[3]);
    std::ifstream cases(argv[3]);
    if (!cases)
        return 2;
    const std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", argv[1]},
                                                                  {"ge.graphRunMode", "1"}};
    Check(ge::GEInitialize(options), "GEInitialize", "");
    const std::map<ge::AscendString, ge::AscendString> session_options = {{"ge.jit_compile", "0"}};
    auto session = std::make_unique<ge::Session>(session_options);
    std::string row;
    int case_count = 0;
    while (std::getline(cases, row)) {
        std::istringstream fields(row);
        std::string name, dtype, mode, extra;
        int64_t n = 0;
        if (!(fields >> name >> dtype >> mode >> n) || (fields >> extra) ||
            (dtype != "float32" && dtype != "float16") || (mode != "high_precision" && mode != "high_performance") ||
            n < 1 || n > 20480)
            return 4;
        const bool half = dtype == "float16";
        const auto type = half ? ge::DT_FLOAT16 : ge::DT_FLOAT;
        const size_t box_bytes = static_cast<size_t>(n) * 4 * (half ? 2 : 4);
        const size_t scale_bytes = static_cast<size_t>(n) * 4;
        const std::string prefix = std::string(argv[2]) + "/" + name;
        auto a = Read(prefix + ".anchors.bin", box_bytes);
        auto g = Read(prefix + ".targets.bin", box_bytes);
        auto s = Read(prefix + ".stride.bin", scale_bytes);
        ge::TensorDesc bd(ge::Shape({n, 4}), ge::FORMAT_ND, type);
        ge::TensorDesc sd(ge::Shape({n}), ge::FORMAT_ND, ge::DT_INT32);
        ge::Graph graph = MakeGraph(name, bd, sd, mode);
        ge::Tensor at(bd, a.data(), a.size()), gt(bd, g.data(), g.size()), st(sd, s.data(), s.size());
        Check(session->AddGraph(case_count, graph), "AddGraph", name);
        std::vector<ge::Tensor> outputs;
        Check(session->RunGraph(case_count, {at, gt, st}, outputs), "RunGraph", name);
        if (outputs.size() != 1 || outputs[0].GetTensorDesc().GetDataType() != type ||
            outputs[0].GetTensorDesc().GetShape().GetDimNum() != 2 ||
            outputs[0].GetTensorDesc().GetShape().GetDim(0) != n ||
            outputs[0].GetTensorDesc().GetShape().GetDim(1) != 4 || outputs[0].GetSize() != box_bytes)
            return 5;
        std::ofstream file(prefix + ".actual.bin", std::ios::binary);
        file.write(reinterpret_cast<const char*>(outputs[0].GetData()), outputs[0].GetSize());
        file.close();
        if (!file.good())
            return 5;
        std::printf("GE_CASE_OK %s %s %s %lld %zu\n", name.c_str(), dtype.c_str(), mode.c_str(),
                    static_cast<long long>(n), outputs[0].GetSize());
        std::fflush(stdout);
        ++case_count;
    }
    if (case_count == 0)
        return 6;
    session.reset();
    Check(ge::GEFinalize(), "GEFinalize", "");
    std::printf("GE_LIFECYCLE_DONE %d\n", case_count);
    std::fflush(stdout);
    const char* workaround = std::getenv("YOLO_GE_SDK_EXIT_WORKAROUND");
    if (workaround != nullptr && std::strcmp(workaround, "1") == 0)
        std::_Exit(0);
    return 0;
}
