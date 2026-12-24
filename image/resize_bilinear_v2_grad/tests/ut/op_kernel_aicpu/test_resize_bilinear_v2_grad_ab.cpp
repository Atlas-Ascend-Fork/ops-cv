/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * A/B 对拍：同一输入分别运行迁移前 canndev 原始实现（ResizeBilinearV2GradOrigin）与迁移后实现
 * （ResizeBilinearV2Grad），逐字节比对输出与返回状态，证明迁移未引入精度/行为变化。
 */
#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Core"
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "resize_bilinear_v2_grad_origin_kernel.h"

using namespace std;
using namespace aicpu;

namespace {
struct AbRunResult {
    uint32_t status;
    bool init_ok;
};

AbRunResult RunAbKernel(const char* op_type, const vector<vector<int64_t>>& shapes, const vector<DataType>& dtypes,
                        const vector<void*>& datas, const function<void(NodeDefBuilder&)>& attrs)
{
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node_def.get(), "ab_rbv2g", op_type);
    builder.Input({"grads", dtypes[0], shapes[0], datas[0]})
        .Input({"original_image", dtypes[1], shapes[1], datas[1]})
        .Output({"y", dtypes[2], shapes[2], datas[2]});
    attrs(builder);
    AbRunResult r;
    r.status = KERNEL_STATUS_INNER_ERROR;
    r.init_ok = false;
    CpuKernelContext ctx(HOST);
    if (ctx.Init(node_def.get()) != KERNEL_STATUS_OK) {
        return r;
    }
    r.init_ok = true;
    r.status = CpuKernelRegister::Instance().RunCpuKernel(ctx);
    return r;
}

void ExpectAbEqual(const vector<vector<int64_t>>& shapes, const vector<DataType>& dtypes, const vector<void*>& datas,
                   size_t out_bytes, const string& dtype_tag, const function<void(NodeDefBuilder&)>& attrs,
                   const string& case_name)
{
    vector<uint8_t> origin_out(out_bytes > 0 ? out_bytes : 64, 0xCD);
    vector<void*> origin_datas = datas;
    origin_datas.push_back(origin_out.data());
    AbRunResult origin = RunAbKernel("ResizeBilinearV2GradOrigin", shapes, dtypes, origin_datas, attrs);

    vector<uint8_t> migrated_out(out_bytes > 0 ? out_bytes : 64, 0xCD);
    vector<void*> migrated_datas = datas;
    migrated_datas.push_back(migrated_out.data());
    AbRunResult migrated = RunAbKernel("ResizeBilinearV2Grad", shapes, dtypes, migrated_datas, attrs);

    EXPECT_EQ(origin.init_ok, migrated.init_ok) << case_name << ": ctx.Init mismatch";
    EXPECT_EQ(origin.status, migrated.status)
        << case_name << ": status mismatch, origin=" << origin.status << " migrated=" << migrated.status;
    if (origin.status == KERNEL_STATUS_OK && migrated.status == KERNEL_STATUS_OK && out_bytes > 0) {
        EXPECT_EQ(memcmp(origin_out.data(), migrated_out.data(), out_bytes), 0)
            << case_name << ": output bytes differ (" << dtype_tag << ")";
    }
}
} // namespace

class TEST_RBV2GRAD_AB_UT : public testing::Test {};

#define AB_RBV2G_BUFFERS(grads_shape, image_shape)                                                   \
    size_t g_count = static_cast<size_t>((grads_shape)[0]) * static_cast<size_t>((grads_shape)[1]) * \
                     static_cast<size_t>((grads_shape)[2]) * static_cast<size_t>((grads_shape)[3]);  \
    size_t o_count = static_cast<size_t>((image_shape)[0]) * static_cast<size_t>((image_shape)[1]) * \
                     static_cast<size_t>((image_shape)[2]) * static_cast<size_t>((image_shape)[3]);  \
    vector<float> grads_f(g_count, 1.5f);                                                            \
    vector<float> image_f(o_count, 0.0f);

namespace {
void AbRbv2gSuccess(const vector<int64_t>& grads_shape, const vector<int64_t>& image_shape, DataType dtype,
                    const string& dtype_tag, bool align_corners, const string& case_name)
{
    AB_RBV2G_BUFFERS(grads_shape, image_shape);
    size_t elem = 4;
    void* grads_ptr = grads_f.data();
    void* image_ptr = image_f.data();
    if (dtype == DT_FLOAT16) {
        // kernel 走 DoCompute<float> 路径（迁移前后行为一致），FP16 缓冲生命周期用静态容器保持
        static vector<Eigen::half> grads_h_keep;
        static vector<Eigen::half> image_h_keep;
        grads_h_keep.assign(static_cast<size_t>(g_count), Eigen::half(0.0f));
        for (size_t i = 0; i < static_cast<size_t>(g_count); ++i) {
            grads_h_keep[i] = Eigen::half(static_cast<float>(i % 7) + 1.0f);
        }
        image_h_keep.assign(static_cast<size_t>(o_count), Eigen::half(0.0f));
        grads_ptr = grads_h_keep.data();
        image_ptr = image_h_keep.data();
        elem = 2;
    }
    // FP16 路径 kernel 以 float 粒度写入 half 缓冲（迁移前后行为一致），需分配 float 粒度的超尺寸缓冲避免越界写破坏堆；
    // 缓冲先以 0xCD 预填充，双端写入序列一致，全量比对仍然确定。
    size_t out_bytes = (dtype == DT_FLOAT16) ? o_count * sizeof(float) : o_count * elem;

    vector<vector<int64_t>> shapes = {grads_shape, image_shape, image_shape};
    vector<DataType> dtypes = {dtype, dtype, dtype};
    vector<void*> datas = {grads_ptr, image_ptr};

    ExpectAbEqual(
        shapes, dtypes, datas, out_bytes, dtype_tag,
        [&](NodeDefBuilder& b) { b.Attr("align_corners", align_corners).Attr("half_pixel_centers", false); },
        case_name);
}

void AbRbv2gFail(const vector<vector<int64_t>>& shapes, const vector<DataType>& dtypes, const vector<void*>& datas,
                 const function<void(NodeDefBuilder&)>& attrs, const string& case_name)
{
    ExpectAbEqual(shapes, dtypes, datas, 0, "-", attrs, case_name);
}
} // namespace

TEST_F(TEST_RBV2GRAD_AB_UT, AbFloatDownsampleAlignFalse)
{
    AbRbv2gSuccess({1, 1, 4, 4}, {1, 1, 3, 3}, DT_FLOAT, "FP32", false, "float_down_align_false");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFloatDownsampleAlignTrue)
{
    AbRbv2gSuccess({1, 1, 4, 4}, {1, 1, 3, 3}, DT_FLOAT, "FP32", true, "float_down_align_true");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFloatUpsample)
{
    AbRbv2gSuccess({1, 1, 2, 2}, {1, 1, 5, 5}, DT_FLOAT, "FP32", false, "float_up");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFloatSameShape)
{
    AbRbv2gSuccess({1, 1, 4, 4}, {1, 1, 4, 4}, DT_FLOAT, "FP32", false, "float_same");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFloatBatch)
{
    AbRbv2gSuccess({2, 2, 4, 4}, {2, 2, 3, 3}, DT_FLOAT, "FP32", false, "float_batch");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFloat16KernelPath)
{
    AbRbv2gSuccess({1, 1, 4, 4}, {1, 1, 3, 3}, DT_FLOAT16, "FP16", false, "fp16_kernel_path");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFailGradDimNotFour)
{
    vector<float> g(4, 1.0f);
    vector<float> img(9, 0.0f);
    vector<float> out(9, 0.0f);
    vector<void*> datas = {g.data(), img.data()};
    AbRbv2gFail(
        {{1, 1, 4}, {1, 1, 3, 3}, {1, 1, 3, 3}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) { b.Attr("align_corners", false).Attr("half_pixel_centers", false); }, "fail_grads_dim3");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFailImageDimNotFour)
{
    vector<float> g(16, 1.0f);
    vector<float> img(9, 0.0f);
    vector<float> out(9, 0.0f);
    vector<void*> datas = {g.data(), img.data()};
    AbRbv2gFail(
        {{1, 1, 4, 4}, {1, 3, 3}, {1, 1, 3, 3}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) { b.Attr("align_corners", false).Attr("half_pixel_centers", false); }, "fail_image_dim3");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFailDtypeMismatch)
{
    vector<float> g(16, 1.0f);
    vector<int32_t> img(9, 0);
    vector<float> out(9, 0.0f);
    vector<void*> datas = {g.data(), img.data()};
    AbRbv2gFail(
        {{1, 1, 4, 4}, {1, 1, 3, 3}, {1, 1, 3, 3}}, {DT_FLOAT, DT_INT32, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) { b.Attr("align_corners", false).Attr("half_pixel_centers", false); },
        "fail_dtype_mismatch");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFailOutputHeightOutOfRange)
{
    vector<float> g(16, 1.0f);
    vector<float> img(100002, 0.0f);
    vector<float> out(100002, 0.0f);
    vector<void*> datas = {g.data(), img.data()};
    AbRbv2gFail(
        {{1, 1, 4, 4}, {1, 1, 100002, 1}, {1, 1, 100002, 1}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) { b.Attr("align_corners", false).Attr("half_pixel_centers", false); },
        "fail_out_height_range");
}

TEST_F(TEST_RBV2GRAD_AB_UT, AbFailUnsupportedDtype)
{
    vector<double> g(16, 1.0);
    vector<double> img(9, 0.0);
    vector<double> out(9, 0.0);
    vector<void*> datas = {g.data(), img.data()};
    AbRbv2gFail(
        {{1, 1, 4, 4}, {1, 1, 3, 3}, {1, 1, 3, 3}}, {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE}, datas,
        [](NodeDefBuilder& b) { b.Attr("align_corners", false).Attr("half_pixel_centers", false); },
        "fail_unsupported_dtype");
}
