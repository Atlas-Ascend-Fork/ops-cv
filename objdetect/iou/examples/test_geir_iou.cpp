/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Execute every installed GEIR specialization using runtime Data inputs.
#include <acl/acl.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "graph/operator_reg.h"
#include "ops_proto_math.h"
#include "iou_proto.h"
static ge::Graph RegisteredGraph(const std::string& case_name, const ge::TensorDesc& bd, const ge::TensorDesc& gd,
                                 const std::string& mode, float eps, bool aligned)
{
    ge::op::Data b("bboxes"), g("gtboxes");
    b.update_input_desc_x(bd);
    b.update_output_desc_y(bd);
    b.set_attr_index(0);
    g.update_input_desc_x(gd);
    g.update_output_desc_y(gd);
    g.set_attr_index(1);
    ge::op::Iou iou("iou");
    iou.set_input_bboxes(b);
    iou.set_input_gtboxes(g);
    iou.update_input_desc_bboxes(bd);
    iou.update_input_desc_gtboxes(gd);
    iou.set_attr_mode(mode.c_str());
    iou.set_attr_eps(eps);
    iou.set_attr_aligned(aligned);
    ge::Graph graph(case_name.c_str());
    graph.AddOp(b);
    graph.AddOp(g);
    graph.AddOp(iou);
    graph.SetInputs({b, g});
    graph.SetOutputs({iou});
    return graph;
}
static void Check(ge::Status status, const char* phase, const std::string& name)
{
    if (status != ge::SUCCESS) {
        std::fprintf(stderr, "GE_FAIL %s %s %u\n", phase, name.c_str(), status);
        std::exit(3);
    }
}
static void Box(int i, bool paired, bool second, float* q)
{
    float x, y, width, height;
    if (paired) {
        x = float(i % 5) * 1.5F - 2.0F + (second ? 0.75F : 0.0F);
        y = float(i % 4) * 1.25F - 1.5F + (second ? 0.5F : 0.0F);
        width = second ? 2.0F : 2.5F;
        height = second ? 2.75F : 2.25F;
    } else if (second) {
        x = float(i % 4) * 2.25F - 2.5F;
        y = float(i % 3) * 1.5F - 1.5F;
        width = 2.0F;
        height = 3.0F;
    } else {
        x = float(i % 9) * 1.5F - 3.0F;
        y = float(i % 4) * 1.25F - 2.0F;
        width = 2.5F;
        height = 2.25F;
    }
    q[0] = x;
    q[1] = y;
    q[2] = x + width;
    q[3] = y + height;
}
static std::vector<uint8_t> InputBytes(int count, bool paired, bool second, bool half)
{
    const size_t element = half ? 2 : 4;
    std::vector<uint8_t> result(size_t(count) * 4 * element);
    for (int i = 0; i < count; ++i) {
        float q[4];
        Box(i, paired, second, q);
        for (int j = 0; j < 4; ++j) {
            const size_t index = paired ? size_t(j) * count + i : size_t(i) * 4 + j;
            if (half) {
                aclFloat16 value = aclFloatToFloat16(q[j]);
                std::memcpy(result.data() + index * 2, &value, 2);
            } else {
                std::memcpy(result.data() + index * 4, &q[j], 4);
            }
        }
    }
    return result;
}
int main(int argc, char** argv)
{
    if (argc != 4) {
        std::fputs("usage: geir_probe_all24 device cases.txt output-dir\n", stderr);
        return 2;
    }
    std::ifstream cases(argv[2]);
    if (!cases)
        return 2;
    const std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", argv[1]},
                                                                  {"ge.graphRunMode", "1"}};
    Check(ge::GEInitialize(options), "GEInitialize", "");
    const std::map<ge::AscendString, ge::AscendString> session_options = {{"ge.jit_compile", "0"}};
    auto session = std::make_unique<ge::Session>(session_options);
    std::string row;
    int count = 0;
    while (std::getline(cases, row)) {
        std::istringstream fields(row);
        std::string op, dtype, aligned, mode, eps, extra;
        if (!(fields >> op >> dtype >> aligned >> mode >> eps) || (dtype != "float16" && dtype != "float32") ||
            (aligned != "true" && aligned != "false") || (mode != "iou" && mode != "iof"))
            return 4;
        const bool paired = aligned == "true", half = dtype == "float16";
        int n = paired ? 17 : 65, m = paired ? 17 : 7;
        if (fields >> n) {
            if (!(fields >> m) || n <= 0 || m <= 0 || fields >> extra || (paired && n != m))
                return 4;
        } else if (!fields.eof()) {
            return 4;
        }
        const ge::DataType type = half ? ge::DT_FLOAT16 : ge::DT_FLOAT;
        ge::TensorDesc bd(ge::Shape(paired ? std::vector<int64_t>{4, n} : std::vector<int64_t>{n, 4}), ge::FORMAT_ND,
                          type);
        ge::TensorDesc gd(ge::Shape(paired ? std::vector<int64_t>{4, m} : std::vector<int64_t>{m, 4}), ge::FORMAT_ND,
                          type);
        ge::Graph graph = RegisteredGraph(op, bd, gd, mode, std::stof(eps), paired);
        const auto bdata = InputBytes(n, paired, false, half), gdata = InputBytes(m, paired, true, half);
        ge::Tensor bt(bd, const_cast<uint8_t*>(bdata.data()), bdata.size());
        ge::Tensor gt(gd, const_cast<uint8_t*>(gdata.data()), gdata.size());
        Check(session->AddGraph(count, graph), "AddGraph", op);
        std::vector<ge::Tensor> output;
        Check(session->RunGraph(count, {bt, gt}, output), "RunGraph", op);
        if (output.size() != 1 || output[0].GetTensorDesc().GetDataType() != type ||
            output[0].GetTensorDesc().GetShape().GetDimNum() != 2 ||
            output[0].GetTensorDesc().GetShape().GetDim(0) != (paired ? n : m) ||
            output[0].GetTensorDesc().GetShape().GetDim(1) != (paired ? 1 : n) ||
            output[0].GetSize() != size_t(paired ? n : n * m) * (half ? 2 : 4)) {
            std::fprintf(stderr, "GE_FAIL output desc %s\n", op.c_str());
            return 5;
        }
        std::ofstream file(std::string(argv[3]) + "/" + op + ".bin", std::ios::binary);
        file.write(reinterpret_cast<const char*>(output[0].GetData()), output[0].GetSize());
        file.close();
        if (!file.good()) {
            std::fprintf(stderr, "GE_FAIL output save %s\n", op.c_str());
            return 5;
        }
        std::printf("GE_CASE_OK %s %s %s %s %s %zu\n", op.c_str(), dtype.c_str(), aligned.c_str(), mode.c_str(),
                    eps.c_str(), output[0].GetSize());
        std::fflush(stdout);
        ++count;
    }
    if (count == 0)
        return 6;
    session.reset();
    Check(ge::GEFinalize(), "GEFinalize", "");
    std::printf("GE_LIFECYCLE_DONE %d\n", count);
    std::fflush(stdout);
    std::fflush(stderr);
    const char* workaround = std::getenv("IOU_SDK_EXIT_WORKAROUND");
    if (workaround != nullptr && std::strcmp(workaround, "1") == 0)
        std::_Exit(0);
    return 0;
}
