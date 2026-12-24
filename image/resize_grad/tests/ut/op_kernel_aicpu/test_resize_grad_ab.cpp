/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * A/B 对拍：同一输入分别运行迁移前 canndev 原始实现（ResizeGradOrigin）与迁移后实现（ResizeGrad），
 * 逐字节比对输出与返回状态，证明迁移未引入精度/行为变化。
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

#include "resize_grad_origin_kernel.h"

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
    NodeDefBuilder builder(node_def.get(), "ab_resize_grad", op_type);
    builder.Input({"grads", dtypes[0], shapes[0], datas[0]})
        .Input({"roi", dtypes[1], shapes[1], datas[1]})
        .Input({"scales", dtypes[2], shapes[2], datas[2]})
        .Input({"original_size", dtypes[3], shapes[3], datas[3]})
        .Output({"y", dtypes[4], shapes[4], datas[4]});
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
    AbRunResult origin = RunAbKernel("ResizeGradOrigin", shapes, dtypes, origin_datas, attrs);

    vector<uint8_t> migrated_out(out_bytes > 0 ? out_bytes : 64, 0xCD);
    vector<void*> migrated_datas = datas;
    migrated_datas.push_back(migrated_out.data());
    AbRunResult migrated = RunAbKernel("ResizeGrad", shapes, dtypes, migrated_datas, attrs);

    EXPECT_EQ(origin.init_ok, migrated.init_ok) << case_name << ": ctx.Init mismatch";
    EXPECT_EQ(origin.status, migrated.status)
        << case_name << ": status mismatch, origin=" << origin.status << " migrated=" << migrated.status;
    if (origin.status == KERNEL_STATUS_OK && migrated.status == KERNEL_STATUS_OK && out_bytes > 0) {
        EXPECT_EQ(memcmp(origin_out.data(), migrated_out.data(), out_bytes), 0)
            << case_name << ": output bytes differ (" << dtype_tag << ")";
    }
}
} // namespace

class TEST_RESIZEGRAD_AB_UT : public testing::Test {};

namespace {
// scales 反推 original_size 用例的 scales 存储（单线程 UT，静态容器保证生命周期）
vector<float> derive_scales_storage;

void AbGradSuccess(const vector<int64_t>& grads_shape, const vector<int64_t>& orig_shape, DataType dtype,
                   const string& mode, const string& ctm, const string& nearest_mode, float cubic_a,
                   bool use_scales_derive, const string& case_name)
{
    size_t bc = static_cast<size_t>(orig_shape[0] * orig_shape[1]);
    size_t grads_count = bc * static_cast<size_t>(grads_shape[3]);
    size_t out_count = bc * static_cast<size_t>(orig_shape[3]);

    vector<float> roi(1, 0.0f);
    vector<float> scales(4, 0.0f);
    vector<int64_t> size_data = {orig_shape[0], orig_shape[1], orig_shape[2], orig_shape[3]};

    void* grads_ptr = nullptr;
    void* scales_ptr = scales.data();
    void* size_ptr = size_data.data();
    size_t elem = 8;
    vector<float> grads_f;
    vector<Eigen::half> grads_h;
    vector<double> grads_d;
    vector<int32_t> grads_i;
    vector<int8_t> grads_b;
    vector<uint8_t> grads_u8;
    if (dtype == DT_FLOAT) {
        for (size_t i = 0; i < grads_count; ++i) {
            grads_f.push_back(static_cast<float>(i % 7) + 1.0f);
        }
        grads_ptr = grads_f.data();
        elem = 4;
    } else if (dtype == DT_FLOAT16) {
        for (size_t i = 0; i < grads_count; ++i) {
            grads_h.push_back(Eigen::half(static_cast<float>(i % 7) + 1.0f));
        }
        grads_ptr = grads_h.data();
        elem = 2;
    } else if (dtype == DT_DOUBLE) {
        for (size_t i = 0; i < grads_count; ++i) {
            grads_d.push_back(static_cast<double>(i % 7) + 1.0);
        }
        grads_ptr = grads_d.data();
    } else if (dtype == DT_INT32) {
        for (size_t i = 0; i < grads_count; ++i) {
            grads_i.push_back(static_cast<int32_t>(i % 7) + 1);
        }
        grads_ptr = grads_i.data();
        elem = 4;
    } else if (dtype == DT_INT8) {
        for (size_t i = 0; i < grads_count; ++i) {
            grads_b.push_back(static_cast<int8_t>(i % 5) + 1);
        }
        grads_ptr = grads_b.data();
        elem = 1;
    } else if (dtype == DT_UINT8) {
        for (size_t i = 0; i < grads_count; ++i) {
            grads_u8.push_back(static_cast<uint8_t>(i % 5) + 1);
        }
        grads_ptr = grads_u8.data();
        elem = 1;
    } else {
        ADD_FAILURE() << case_name << ": unexpected dtype in AbGradSuccess";
        return;
    }

    if (use_scales_derive) {
        // original_size 不传数据，由 scales 反推：grads/scales = original_size
        size_ptr = nullptr;
        derive_scales_storage = {1.0f, 1.0f, 1.0f,
                                 static_cast<float>(grads_shape[3]) / static_cast<float>(orig_shape[3])};
        scales_ptr = derive_scales_storage.data();
    }
    size_t out_bytes = out_count * elem;

    vector<vector<int64_t>> shapes = {grads_shape, {1}, {4}, {4}, orig_shape};
    vector<DataType> dtypes = {dtype, DT_FLOAT, DT_FLOAT, DT_INT64, dtype};
    vector<void*> datas = {grads_ptr, roi.data(), scales_ptr, size_ptr};

    ExpectAbEqual(
        shapes, dtypes, datas, out_bytes, "dt",
        [&](NodeDefBuilder& b) {
            b.Attr("coordinate_transformation_mode", ctm)
                .Attr("mode", mode)
                .Attr("nearest_mode", nearest_mode)
                .Attr("cubic_coeff_a", cubic_a)
                .Attr("data_format", "NCHW");
        },
        case_name);
}

void AbGradFail(const vector<int64_t>& grads_shape, DataType grads_dtype, const vector<int64_t>& orig_shape,
                const vector<int64_t>& size_value, DataType size_dtype, const string& mode, const string& ctm,
                const string& nearest_mode, float cubic_a, const string& case_name)
{
    size_t grads_count = static_cast<size_t>(grads_shape[0] * grads_shape[1] * grads_shape[2] * grads_shape[3]);
    vector<float> roi(1, 0.0f);
    vector<float> scales(4, 0.0f);
    vector<int64_t> size_data = size_value;
    vector<float> g_f(grads_count, 1.0f);
    vector<int32_t> g_i(grads_count, 1);
    vector<uint32_t> g_u32(grads_count, 1);
    void* grads_ptr = g_f.data();
    if (grads_dtype == DT_INT32) {
        grads_ptr = g_i.data();
    } else if (grads_dtype == DT_UINT32) {
        grads_ptr = g_u32.data();
    }

    vector<vector<int64_t>> shapes = {grads_shape, {1}, {4}, {4}, orig_shape};
    vector<DataType> dtypes = {grads_dtype, DT_FLOAT, DT_FLOAT, size_dtype, grads_dtype};
    vector<void*> datas = {grads_ptr, roi.data(), scales.data(), size_data.data()};

    ExpectAbEqual(
        shapes, dtypes, datas, 0, "-",
        [&](NodeDefBuilder& b) {
            b.Attr("coordinate_transformation_mode", ctm)
                .Attr("mode", mode)
                .Attr("nearest_mode", nearest_mode)
                .Attr("cubic_coeff_a", cubic_a)
                .Attr("data_format", "NCHW");
        },
        case_name);
}
} // namespace

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestFloatDown)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_float_down");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestFloatUpFastPath)
{
    AbGradSuccess({1, 1, 1, 2}, {1, 1, 1, 4}, DT_FLOAT, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_float_up_2x");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestFloatCopy)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 4}, DT_FLOAT, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_float_copy");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestFloatBatch)
{
    AbGradSuccess({2, 1, 1, 6}, {2, 1, 1, 3}, DT_FLOAT, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_float_batch");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestFloatAlignCorners)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT, "nearest", "align_corners", "round_prefer_floor", -0.75f, false,
                  "nearest_float_align");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestFloat16)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT16, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_fp16");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestInt32)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_INT32, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_int32");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestInt8)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_INT8, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_int8");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestUint8)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_UINT8, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_uint8");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestDouble)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_DOUBLE, "nearest", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "nearest_double");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbLinearFloatPytorch)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT, "linear", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "linear_float_pytorch");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbLinearFloatAlignCorners)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT, "linear", "align_corners", "round_prefer_floor", -0.75f, false,
                  "linear_float_align");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbLinearFloat16)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT16, "linear", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "linear_fp16");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbLinearDouble)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_DOUBLE, "linear", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "linear_double");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbCubicFloatDown)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 3}, DT_FLOAT, "cubic", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "cubic_float_down");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbCubicFloatSameSize)
{
    AbGradSuccess({1, 1, 1, 3}, {1, 1, 1, 3}, DT_FLOAT, "cubic", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "cubic_float_same");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbCubicDouble)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 3}, DT_DOUBLE, "cubic", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "cubic_double");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbCubicFloatMultiChannel)
{
    // 覆盖 batch*channel>1 的 cubic 通道平面推进（迁移实现 vs canndev 原始实现逐字节对拍）
    AbGradSuccess({2, 3, 1, 4}, {2, 3, 1, 3}, DT_FLOAT, "cubic", "half_pixel", "round_prefer_floor", -0.75f, false,
                  "cubic_float_multi_channel");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbNearestScalesDeriveSize)
{
    AbGradSuccess({1, 1, 1, 4}, {1, 1, 1, 2}, DT_FLOAT, "nearest", "half_pixel", "round_prefer_floor", -0.75f, true,
                  "nearest_scales_derive");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailSizeDtypeInt16)
{
    AbGradFail({1, 1, 1, 4}, DT_FLOAT, {1, 1, 1, 2}, {1, 1, 1, 2}, DT_INT16, "nearest", "half_pixel",
               "round_prefer_floor", -0.75f, "fail_size_dtype_int16");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailModeBilinear)
{
    AbGradFail({1, 1, 1, 4}, DT_FLOAT, {1, 1, 1, 2}, {1, 1, 1, 2}, DT_INT64, "bilinear", "half_pixel",
               "round_prefer_floor", -0.75f, "fail_mode_bilinear");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailCubicCoeffA)
{
    AbGradFail({1, 1, 1, 4}, DT_FLOAT, {1, 1, 1, 3}, {1, 1, 1, 3}, DT_INT64, "cubic", "half_pixel",
               "round_prefer_floor", -0.6f, "fail_cubic_coeff_a");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailSizeZero)
{
    AbGradFail({1, 1, 1, 4}, DT_FLOAT, {1, 1, 1, 2}, {1, 1, 0, 2}, DT_INT64, "nearest", "half_pixel",
               "round_prefer_floor", -0.75f, "fail_size_zero");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailGradHeightNotOne)
{
    AbGradFail({1, 1, 2, 4}, DT_FLOAT, {1, 1, 1, 2}, {1, 1, 1, 2}, DT_INT64, "nearest", "half_pixel",
               "round_prefer_floor", -0.75f, "fail_grads_h_not_one");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailNearestUint32)
{
    AbGradFail({1, 1, 1, 4}, DT_UINT32, {1, 1, 1, 2}, {1, 1, 1, 2}, DT_INT64, "nearest", "half_pixel",
               "round_prefer_floor", -0.75f, "fail_nearest_uint32");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailLinearInt32)
{
    AbGradFail({1, 1, 1, 4}, DT_INT32, {1, 1, 1, 2}, {1, 1, 1, 2}, DT_INT64, "linear", "half_pixel",
               "round_prefer_floor", -0.75f, "fail_linear_int32");
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailNoSizeNoScales)
{
    vector<float> g(4, 1.0f);
    vector<float> roi(1, 0.0f);
    float out[2] = {0};
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ab", "ResizeGradOrigin")
        .Input({"grads", DT_FLOAT, {1, 1, 1, 4}, g.data()})
        .Input({"roi", DT_FLOAT, {1}, roi.data()})
        .Input({"scales", DT_FLOAT, {4}, nullptr})
        .Input({"original_size", DT_INT64, {4}, nullptr})
        .Output({"y", DT_FLOAT, {1, 1, 1, 2}, out})
        .Attr("coordinate_transformation_mode", string("half_pixel"))
        .Attr("mode", string("nearest"))
        .Attr("nearest_mode", string("round_prefer_floor"))
        .Attr("cubic_coeff_a", (float)(-0.75f))
        .Attr("data_format", string("NCHW"));
    CpuKernelContext ctx(HOST);
    ASSERT_EQ(ctx.Init(node_def.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEGRAD_AB_UT, AbFailAttrsMissing)
{
    vector<float> g(4, 1.0f);
    vector<float> roi(1, 0.0f);
    vector<float> scales(4, 0.0f);
    vector<int64_t> sd = {1, 1, 1, 2};
    float out[2] = {0};
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ab", "ResizeGradOrigin")
        .Input({"grads", DT_FLOAT, {1, 1, 1, 4}, g.data()})
        .Input({"roi", DT_FLOAT, {1}, roi.data()})
        .Input({"scales", DT_FLOAT, {4}, scales.data()})
        .Input({"original_size", DT_INT64, {4}, sd.data()})
        .Output({"y", DT_FLOAT, {1, 1, 1, 2}, out});
    CpuKernelContext ctx(HOST);
    ASSERT_EQ(ctx.Init(node_def.get()), KERNEL_STATUS_OK);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
}
