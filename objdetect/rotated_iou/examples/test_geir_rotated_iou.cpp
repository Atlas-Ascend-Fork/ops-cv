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
#include <sstream>
#include <string>
#include <vector>
#include "ge/ge_api.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "graph/operator_reg.h"
#include "ops_proto_math.h"
#include "op_cv_proto_extend.h"
static ge::Graph RegisteredGraph(const std::string& case_name, const ge::TensorDesc& bd, const ge::TensorDesc& gd,
                                 bool trans, const std::string& mode, bool is_cross)
{
    ge::op::Data b("boxes"), g("query_boxes");
    b.update_input_desc_x(bd);
    b.update_output_desc_y(bd);
    b.set_attr_index(0);
    g.update_input_desc_x(gd);
    g.update_output_desc_y(gd);
    g.set_attr_index(1);
    ge::op::RotatedIou op("rotated_iou");
    op.set_input_boxes(b);
    op.set_input_query_boxes(g);
    op.update_input_desc_boxes(bd);
    op.update_input_desc_query_boxes(gd);
    op.set_attr_trans(trans);
    op.set_attr_mode(mode.c_str());
    op.set_attr_is_cross(is_cross);
    ge::Graph graph(case_name.c_str());
    graph.AddOp(b);
    graph.AddOp(g);
    graph.AddOp(op);
    graph.SetInputs({b, g});
    graph.SetOutputs({op});
    return graph;
}
static void Check(ge::Status status, const char* phase, const std::string& name)
{
    if (status != ge::SUCCESS) {
        std::fprintf(stderr, "GE_FAIL %s %s %u\n", phase, name.c_str(), status);
        std::exit(3);
    }
}
static void Box(int i, bool second, float* q)
{
    float cx, cy, w, h, theta;
    if (second) {
        cx = float(i % 8) * 1.75F - 5.5F;
        cy = float(i % 3) * 1.5F - 1.5F;
        w = 2.0F + 0.25F * float(i % 4);
        h = 3.0F + 0.125F * float(i % 6);
        theta = float(i % 5) * 15.0F - 30.0F;
    } else {
        cx = float(i % 9) * 1.5F - 6.0F;
        cy = float(i % 4) * 1.25F - 2.0F;
        w = 2.5F + 0.125F * float(i % 5);
        h = 2.25F + 0.1875F * float(i % 3);
        theta = float(i % 7) * 11.25F - 33.75F;
    }
    q[0] = cx;
    q[1] = cy;
    q[2] = w;
    q[3] = h;
    q[4] = theta;
}
// [B,5,L] field-major layout: element (b, f, i) at ((b*5+f)*L+i).
static std::vector<uint8_t> InputBytes(int batch, int count, bool second, bool trans)
{
    std::vector<uint8_t> result(size_t(batch) * 5 * size_t(count) * 4);
    auto* raw = reinterpret_cast<float*>(result.data());
    for (int b = 0; b < batch; ++b) {
        for (int i = 0; i < count; ++i) {
            float q[5];
            Box(i, second, q);
            if (trans) {
                const float x1 = q[0] - q[2] / 2.0F, y1 = q[1] - q[3] / 2.0F;
                const float x2 = q[0] + q[2] / 2.0F, y2 = q[1] + q[3] / 2.0F;
                for (int f = 0; f < 5; ++f)
                    raw[(size_t(b) * 5 + f) * count + i] = f == 0 ? x1 : f == 1 ? y1 : f == 2 ? x2 : f == 3 ? y2 : q[4];
            } else {
                for (int f = 0; f < 5; ++f)
                    raw[(size_t(b) * 5 + f) * count + i] = q[f];
            }
        }
    }
    return result;
}
int main(int argc, char** argv)
{
    if (argc != 4) {
        std::fputs("usage: test_geir_rotated_iou device cases.txt output-dir\n", stderr);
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
        std::string op, trans, mode, is_cross, extra;
        int b = 0, n = 0, k = 0;
        if (!(fields >> op >> trans >> mode >> is_cross >> b >> n >> k) || (trans != "true" && trans != "false") ||
            (mode != "iou" && mode != "iof") || (is_cross != "true" && is_cross != "false") || b <= 0 || n <= 0 ||
            k <= 0 || (fields >> extra) || (is_cross == "false" && n != k))
            return 4;
        const bool tr = trans == "true", cross = is_cross == "true";
        ge::TensorDesc bd(ge::Shape(std::vector<int64_t>{b, 5, n}), ge::FORMAT_ND, ge::DT_FLOAT);
        ge::TensorDesc gd(ge::Shape(std::vector<int64_t>{b, 5, k}), ge::FORMAT_ND, ge::DT_FLOAT);
        ge::Graph graph = RegisteredGraph(op, bd, gd, tr, mode, cross);
        const auto bdata = InputBytes(b, n, false, tr), gdata = InputBytes(b, k, true, tr);
        ge::Tensor bt(bd, const_cast<uint8_t*>(bdata.data()), bdata.size());
        ge::Tensor gt(gd, const_cast<uint8_t*>(gdata.data()), gdata.size());
        Check(session->AddGraph(count, graph), "AddGraph", op);
        std::vector<ge::Tensor> output;
        Check(session->RunGraph(count, {bt, gt}, output), "RunGraph", op);
        const int64_t outk = cross ? k : 1;
        if (output.size() != 1 || output[0].GetTensorDesc().GetDataType() != ge::DT_FLOAT ||
            output[0].GetTensorDesc().GetShape().GetDimNum() != 3 ||
            output[0].GetTensorDesc().GetShape().GetDim(0) != b ||
            output[0].GetTensorDesc().GetShape().GetDim(1) != n ||
            output[0].GetTensorDesc().GetShape().GetDim(2) != outk || output[0].GetSize() != size_t(b * n * outk) * 4) {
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
        std::printf("GE_CASE_OK %s %s %s %s %d %d %d %zu\n", op.c_str(), trans.c_str(), mode.c_str(), is_cross.c_str(),
                    b, n, k, output[0].GetSize());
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
