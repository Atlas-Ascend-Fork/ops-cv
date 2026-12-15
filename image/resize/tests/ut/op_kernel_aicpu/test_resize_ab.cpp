/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * A/B 对拍：同一输入分别运行迁移前 canndev 原始实现（ResizeOrigin）与迁移后实现（Resize），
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
#include <algorithm>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "resize_origin_kernel.h"

using namespace std;
using namespace aicpu;

namespace {
constexpr int kIdxH = 2;
constexpr int kIdxW = 3;

struct AbRunResult {
    uint32_t status;
    bool init_ok;
};

AbRunResult RunAbKernel(const char* op_type, const vector<vector<int64_t>>& shapes, const vector<DataType>& dtypes,
                        const vector<void*>& datas, const function<void(NodeDefBuilder&)>& attrs)
{
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node_def.get(), "ab_resize", op_type);
    builder.Input({"x", dtypes[0], shapes[0], datas[0]})
        .Input({"roi", dtypes[1], shapes[1], datas[1]})
        .Input({"scales", dtypes[2], shapes[2], datas[2]})
        .Input({"sizes", dtypes[3], shapes[3], datas[3]})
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

// 对同一输入分别跑迁移前/迁移后实现，成功路径要求输出逐字节一致、状态一致；
// 失败路径要求返回状态一致。
void ExpectAbEqual(const vector<vector<int64_t>>& shapes, const vector<DataType>& dtypes, const vector<void*>& datas,
                   size_t out_bytes, const string& dtype_tag, const function<void(NodeDefBuilder&)>& attrs,
                   const string& case_name)
{
    // 迁移前实现
    vector<uint8_t> origin_out(out_bytes > 0 ? out_bytes : 64, 0xCD);
    vector<void*> origin_datas = datas;
    origin_datas.push_back(origin_out.data());
    AbRunResult origin = RunAbKernel("ResizeOrigin", shapes, dtypes, origin_datas, attrs);

    // 迁移后实现
    vector<uint8_t> migrated_out(out_bytes > 0 ? out_bytes : 64, 0xCD);
    vector<void*> migrated_datas = datas;
    migrated_datas.push_back(migrated_out.data());
    AbRunResult migrated = RunAbKernel("Resize", shapes, dtypes, migrated_datas, attrs);

    EXPECT_EQ(origin.init_ok, migrated.init_ok) << case_name << ": ctx.Init mismatch";
    EXPECT_EQ(origin.status, migrated.status)
        << case_name << ": status mismatch, origin=" << origin.status << " migrated=" << migrated.status;
    if (origin.status == KERNEL_STATUS_OK && migrated.status == KERNEL_STATUS_OK && out_bytes > 0) {
        EXPECT_EQ(memcmp(origin_out.data(), migrated_out.data(), out_bytes), 0)
            << case_name << ": output bytes differ (" << dtype_tag << ")";
    }
}

float ResizeAbCaseData(size_t i) { return static_cast<float>(i % 7) + 0.5f; }
} // namespace

class TEST_RESIZE_AB_UT : public testing::Test {};

// 生成一套完整输入/输出缓冲（origin 与 migrated 各自独立一份，由 ExpectAbEqual 内部复制 datas 指针）
#define RESIZE_AB_COMMON_BUFFERS(in_shape, out_shape)                                                 \
    vector<float> x_f;                                                                                \
    vector<Eigen::half> x_h;                                                                          \
    vector<double> x_d;                                                                               \
    vector<int32_t> x_i;                                                                              \
    vector<int8_t> x_b;                                                                               \
    vector<uint16_t> x_u16;                                                                           \
    vector<uint32_t> x_u32;                                                                           \
    vector<float> roi(1, 0.0f);                                                                       \
    vector<float> scales(4, 0.0f);                                                                    \
    vector<int64_t> sizes = {(out_shape)[0], (out_shape)[1], (out_shape)[kIdxH], (out_shape)[kIdxW]}; \
    size_t in_count = 1;                                                                              \
    for (int64_t d : (in_shape)) {                                                                    \
        in_count *= d;                                                                                \
    }                                                                                                 \
    size_t out_count = 1;                                                                             \
    for (int64_t d : (out_shape)) {                                                                   \
        out_count *= d;                                                                               \
    }

#define RESIZE_AB_FILL(dtype_tag)                                    \
    if (string(dtype_tag) == "FP32") {                               \
        for (size_t i = 0; i < in_count; ++i)                        \
            x_f.push_back(ResizeAbCaseData(i));                      \
    } else if (string(dtype_tag) == "FP16") {                        \
        for (size_t i = 0; i < in_count; ++i)                        \
            x_h.push_back(Eigen::half(ResizeAbCaseData(i)));         \
    } else if (string(dtype_tag) == "DOUBLE") {                      \
        for (size_t i = 0; i < in_count; ++i)                        \
            x_d.push_back(static_cast<double>(ResizeAbCaseData(i))); \
    } else if (string(dtype_tag) == "INT32") {                       \
        for (size_t i = 0; i < in_count; ++i)                        \
            x_i.push_back(static_cast<int32_t>(i % 7) + 1);          \
    } else if (string(dtype_tag) == "INT8") {                        \
        for (size_t i = 0; i < in_count; ++i)                        \
            x_b.push_back(static_cast<int8_t>(i % 5) + 1);           \
    } else if (string(dtype_tag) == "UINT16") {                      \
        for (size_t i = 0; i < in_count; ++i)                        \
            x_u16.push_back(static_cast<uint16_t>(i % 5) + 1);       \
    } else if (string(dtype_tag) == "UINT32") {                      \
        for (size_t i = 0; i < in_count; ++i)                        \
            x_u32.push_back(static_cast<uint32_t>(i % 5) + 1);       \
    }

namespace {
// 快捷构造 + 对拍（成功路径）
void AbResizeSuccess(const vector<int64_t>& in_shape, const vector<int64_t>& out_shape, DataType dtype,
                     const string& dtype_tag, const string& mode, const string& ctm, const string& nearest_mode,
                     float cubic_a, const string& case_name)
{
    RESIZE_AB_COMMON_BUFFERS(in_shape, out_shape);
    RESIZE_AB_FILL(dtype_tag);

    void* x_ptr = nullptr;
    size_t elem = 8;
    if (dtype == DT_FLOAT) {
        x_ptr = x_f.data();
        elem = 4;
    } else if (dtype == DT_FLOAT16) {
        x_ptr = x_h.data();
        elem = 2;
    } else if (dtype == DT_DOUBLE) {
        x_ptr = x_d.data();
    } else if (dtype == DT_INT32) {
        x_ptr = x_i.data();
        elem = 4;
    } else if (dtype == DT_INT8) {
        x_ptr = x_b.data();
        elem = 1;
    } else if (dtype == DT_UINT16) {
        x_ptr = x_u16.data();
        elem = 2;
    } else if (dtype == DT_UINT32) {
        x_ptr = x_u32.data();
        elem = 4;
    }
    size_t out_bytes = out_count * elem;

    vector<vector<int64_t>> shapes = {in_shape, {1}, {4}, {4}, out_shape};
    vector<DataType> dtypes = {dtype, DT_FLOAT, DT_FLOAT, DT_INT64, dtype};
    vector<void*> datas = {x_ptr, roi.data(), scales.data(), sizes.data()};

    ExpectAbEqual(
        shapes, dtypes, datas, out_bytes, dtype_tag,
        [&](NodeDefBuilder& b) {
            b.Attr("mode", mode)
                .Attr("coordinate_transformation_mode", ctm)
                .Attr("cubic_coeff_a", cubic_a)
                .Attr("nearest_mode", nearest_mode);
        },
        case_name);
}

// 失败路径：仅比对返回状态
void AbResizeFail(const vector<vector<int64_t>>& shapes, const vector<DataType>& dtypes, const vector<void*>& datas,
                  const function<void(NodeDefBuilder&)>& attrs, const string& case_name)
{
    ExpectAbEqual(shapes, dtypes, datas, 0, "-", attrs, case_name);
}
} // namespace

TEST_F(TEST_RESIZE_AB_UT, AbNearestFloatDown)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, "FP32", "nearest", "pytorch_half_pixel", "floor", -0.75f,
                    "nearest_float_pytorch_down");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestFloatUp)
{
    AbResizeSuccess({1, 1, 4, 4}, {1, 1, 2, 5}, DT_FLOAT, "FP32", "nearest", "pytorch_half_pixel", "round_prefer_floor",
                    -0.75f, "nearest_float_pytorch_up");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestFloatSameSizeCopy)
{
    AbResizeSuccess({1, 1, 4, 4}, {1, 1, 4, 4}, DT_FLOAT, "FP32", "nearest", "pytorch_half_pixel", "floor", -0.75f,
                    "nearest_float_same_size");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestFloatAlignCorners)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, "FP32", "nearest", "align_corners", "floor", -0.75f,
                    "nearest_float_align_corners");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestFloatCeilMode)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, "FP32", "nearest", "pytorch_half_pixel", "ceil", -0.75f,
                    "nearest_float_ceil");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestFloat16)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT16, "FP16", "nearest", "pytorch_half_pixel", "floor", -0.75f,
                    "nearest_fp16");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestInt32)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_INT32, "INT32", "nearest", "pytorch_half_pixel", "floor", -0.75f,
                    "nearest_int32");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestInt8)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_INT8, "INT8", "nearest", "pytorch_half_pixel", "floor", -0.75f,
                    "nearest_int8");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestUint16)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_UINT16, "UINT16", "nearest", "pytorch_half_pixel", "floor", -0.75f,
                    "nearest_uint16");
}

TEST_F(TEST_RESIZE_AB_UT, AbNearestDoubleAlignCorners)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_DOUBLE, "DOUBLE", "nearest", "align_corners", "floor", -0.75f,
                    "nearest_double_align_corners");
}

TEST_F(TEST_RESIZE_AB_UT, AbLinearFloatPytorch)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, "FP32", "linear", "pytorch_half_pixel", "floor", -0.75f,
                    "linear_float_pytorch");
}

TEST_F(TEST_RESIZE_AB_UT, AbLinearFloatAlignCorners)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, "FP32", "linear", "align_corners", "floor", -0.75f,
                    "linear_float_align_corners");
}

TEST_F(TEST_RESIZE_AB_UT, AbLinearFloat16)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT16, "FP16", "linear", "pytorch_half_pixel", "floor", -0.75f,
                    "linear_fp16");
}

TEST_F(TEST_RESIZE_AB_UT, AbLinearDouble)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_DOUBLE, "DOUBLE", "linear", "pytorch_half_pixel", "floor", -0.75f,
                    "linear_double");
}

TEST_F(TEST_RESIZE_AB_UT, AbCubicFloatCoeffA1)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, "FP32", "cubic", "pytorch_half_pixel", "floor", -0.75f,
                    "cubic_float_a075");
}

TEST_F(TEST_RESIZE_AB_UT, AbCubicFloatCoeffA2AlignCorners)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT, "FP32", "cubic", "align_corners", "floor", -0.5f,
                    "cubic_float_a05_align");
}

TEST_F(TEST_RESIZE_AB_UT, AbCubicFloat16)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_FLOAT16, "FP16", "cubic", "pytorch_half_pixel", "floor", -0.75f,
                    "cubic_fp16");
}

TEST_F(TEST_RESIZE_AB_UT, AbCubicDouble)
{
    AbResizeSuccess({1, 1, 2, 5}, {1, 1, 4, 4}, DT_DOUBLE, "DOUBLE", "cubic", "pytorch_half_pixel", "floor", -0.75f,
                    "cubic_double");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailDimNotFour)
{
    float x[3] = {0.1f, 0.2f, 0.3f};
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 1, 3};
    float y[3] = {0};
    vector<void*> datas = {x, roi, scales, sizes};
    AbResizeFail(
        {{1, 3}, {1}, {4}, {4}, {1, 3}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "nearest")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_dim_not_four");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailSizesZero)
{
    vector<float> x(10, 0.5f);
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 0, 4};
    float y[16] = {0};
    vector<void*> datas = {x.data(), roi, scales, sizes};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "nearest")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_sizes_zero");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailDtypeMismatch)
{
    vector<float> x(10, 0.5f);
    Eigen::half y[16] = {Eigen::half(0.0f)};
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 4, 4};
    vector<void*> datas = {x.data(), roi, scales, sizes};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT16}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "nearest")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_dtype_mismatch");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailSizesDtypeInvalid)
{
    vector<float> x(10, 0.5f);
    int16_t sizes16[4] = {1, 1, 4, 4};
    float roi[1] = {0};
    float scales[4] = {0};
    float y[16] = {0};
    vector<void*> datas = {x.data(), roi, scales, sizes16};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT16, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "nearest")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_sizes_dtype");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailCtmHalfPixel)
{
    vector<float> x(10, 0.5f);
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 4, 4};
    float y[16] = {0};
    vector<void*> datas = {x.data(), roi, scales, sizes};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "nearest")
                .Attr("coordinate_transformation_mode", "half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_ctm_half_pixel");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailModeBilinear)
{
    vector<float> x(10, 0.5f);
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 4, 4};
    float y[16] = {0};
    vector<void*> datas = {x.data(), roi, scales, sizes};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "bilinear")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_mode_bilinear");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailCubicCoeffA)
{
    vector<float> x(10, 0.5f);
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 4, 4};
    float y[16] = {0};
    vector<void*> datas = {x.data(), roi, scales, sizes};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_INT64, DT_FLOAT}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "cubic")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("cubic_coeff_a", -0.6f)
                .Attr("nearest_mode", "floor");
        },
        "fail_cubic_coeff_a");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailLinearInt32)
{
    vector<int32_t> x(10, 1);
    int32_t y[16] = {0};
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 4, 4};
    vector<void*> datas = {x.data(), roi, scales, sizes};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_INT32, DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT32}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "linear")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_linear_int32");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailCubicInt8)
{
    vector<int8_t> x(10, 1);
    int8_t y[16] = {0};
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 4, 4};
    vector<void*> datas = {x.data(), roi, scales, sizes};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_INT8, DT_FLOAT, DT_FLOAT, DT_INT64, DT_INT8}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "cubic")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_cubic_int8");
}

TEST_F(TEST_RESIZE_AB_UT, AbFailNearestUint32)
{
    vector<uint32_t> x(10, 1);
    uint32_t y[16] = {0};
    float roi[1] = {0};
    float scales[4] = {0};
    int64_t sizes[4] = {1, 1, 4, 4};
    vector<void*> datas = {x.data(), roi, scales, sizes};
    AbResizeFail(
        {{1, 1, 2, 5}, {1}, {4}, {4}, {1, 1, 4, 4}}, {DT_UINT32, DT_FLOAT, DT_FLOAT, DT_INT64, DT_UINT32}, datas,
        [](NodeDefBuilder& b) {
            b.Attr("mode", "nearest")
                .Attr("coordinate_transformation_mode", "pytorch_half_pixel")
                .Attr("nearest_mode", "floor");
        },
        "fail_nearest_uint32");
}
