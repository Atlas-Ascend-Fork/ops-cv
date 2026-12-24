/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
#include <string>
#include <vector>

using namespace std;
using namespace aicpu;

namespace {
constexpr int kDimNumFour = 4;
constexpr int kIndexH = 2;
constexpr int kIndexW = 3;

// Independent reference for the ResizeBilinearV2Grad kernel: it accumulates the bilinear lambda products of every
// input pixel into the output plane (the kernel does not weight by grads values, so neither does the reference).
// The accumulation order follows the kernel (row-major over the input plane, then i00/i01/i10/i11) so the float
// additions stay bitwise identical.
float RefSourceIndex(float scale, int64_t dst_index, bool align_corners)
{
    if (align_corners) {
        return scale * dst_index;
    }
    float src_idx = static_cast<float>(scale * (static_cast<double>(dst_index) + 0.5) - 0.5);
    return (src_idx < 0) ? 0.0F : src_idx;
}

float RefScaling(size_t in_size, size_t out_size, bool align_corners)
{
    return (align_corners && out_size > 1) ? (in_size - 1) / static_cast<float>(out_size - 1) :
                                             in_size / static_cast<float>(out_size);
}

std::vector<float> RefResizeBilinearV2Grad(int64_t bc_size, int64_t in_h, int64_t in_w, int64_t out_h, int64_t out_w,
                                           bool align_corners)
{
    std::vector<float> output(static_cast<size_t>(bc_size * out_h * out_w), 0.0F);
    // The kernel computes ScalingV2Grad(out_h, in_h) i.e. out/in; keep the same order here.
    float h_scale = RefScaling(out_h, in_h, align_corners);
    float w_scale = RefScaling(out_w, in_w, align_corners);
    float* out_plane = output.data();
    for (int64_t b = 0; b < bc_size; ++b) {
        for (int64_t oh = 0; oh < in_h; ++oh) {
            float real_h = RefSourceIndex(h_scale, oh, align_corners);
            int64_t ih0 = static_cast<int64_t>(real_h);
            int64_t ih1 = ih0 + ((ih0 < out_h - 1) ? 1 : 0);
            float h1lambda = real_h - static_cast<float>(ih0);
            float h0lambda = 1.0F - h1lambda;
            for (int64_t ow = 0; ow < in_w; ++ow) {
                float real_w = RefSourceIndex(w_scale, ow, align_corners);
                int64_t iw0 = static_cast<int64_t>(real_w);
                int64_t iw1 = iw0 + ((iw0 < out_w - 1) ? 1 : 0);
                float w1lambda = real_w - static_cast<float>(iw0);
                float w0lambda = 1.0F - w1lambda;
                out_plane[ih0 * out_w + iw0] += h0lambda * w0lambda; /* i00 */
                out_plane[ih0 * out_w + iw1] += h0lambda * w1lambda; /* i01 */
                out_plane[ih1 * out_w + iw0] += h1lambda * w0lambda; /* i10 */
                out_plane[ih1 * out_w + iw1] += h1lambda * w1lambda; /* i11 */
            }
        }
        out_plane += out_h * out_w;
    }
    return output;
}
} // namespace

class TEST_RESIZEBILINEARV2GRAD_UT : public testing::Test {};

#define CREATE_RBV2G_NODEDEF(shapes, data_types, datas, align_corners_val)         \
    auto node_def = CpuKernelUtils::CreateNodeDef();                               \
    NodeDefBuilder(node_def.get(), "ResizeBilinearV2Grad", "ResizeBilinearV2Grad") \
        .Input({"grads", (data_types)[0], (shapes)[0], (datas)[0]})                \
        .Input({"original_image", (data_types)[1], (shapes)[1], (datas)[1]})       \
        .Output({"y", (data_types)[2], (shapes)[2], (datas)[2]})                   \
        .Attr("align_corners", (bool)(align_corners_val));

namespace {
void RunResizeBilinearV2GradSuccess(const vector<int64_t>& grads_shape, const vector<int64_t>& image_shape,
                                    bool align_corners)
{
    int64_t bc_size = grads_shape[0] * grads_shape[1];
    int64_t in_h = grads_shape[kIndexH];
    int64_t in_w = grads_shape[kIndexW];
    int64_t out_h = image_shape[kIndexH];
    int64_t out_w = image_shape[kIndexW];
    vector<float> expected = RefResizeBilinearV2Grad(bc_size, in_h, in_w, out_h, out_w, align_corners);

    vector<vector<int64_t>> shapes = {grads_shape, image_shape, image_shape};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<float> grads_data(grads_shape[0] * grads_shape[1] * in_h * in_w, 1.0F);
    vector<float> image_data(image_shape[0] * image_shape[1] * out_h * out_w, 0.0F);
    vector<float> output(expected.size(), 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)image_data.data(), (void*)output.data()};
    CREATE_RBV2G_NODEDEF(shapes, data_types, datas, align_corners);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(CompareResult(output.data(), expected.data(), expected.size()), true);
}
} // namespace

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, FloatDownsampleAlignFalseSuccess)
{
    RunResizeBilinearV2GradSuccess({1, 1, 4, 4}, {1, 1, 3, 3}, false);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, FloatDownsampleAlignTrueSuccess)
{
    RunResizeBilinearV2GradSuccess({1, 1, 4, 4}, {1, 1, 3, 3}, true);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, FloatUpsampleSuccess)
{
    RunResizeBilinearV2GradSuccess({1, 1, 2, 2}, {1, 1, 5, 5}, false);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, FloatBatchSuccess)
{
    RunResizeBilinearV2GradSuccess({2, 2, 4, 4}, {2, 2, 3, 3}, false);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, FloatSameShapeSuccess)
{
    RunResizeBilinearV2GradSuccess({1, 1, 4, 4}, {1, 1, 4, 4}, false);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, InputCountFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 4, 4}, {1, 1, 3, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    vector<float> grads_data(16, 1.0F);
    vector<float> image_data(9, 0.0F);
    vector<float> output(9, 0.0F);
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ResizeBilinearV2Grad", "ResizeBilinearV2Grad")
        .Input({"grads", data_types[0], shapes[0], grads_data.data()})
        .Output({"y", data_types[1], shapes[1], output.data()})
        .Attr("align_corners", false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, GradDimNotFourFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 4}, {1, 1, 3, 3}, {1, 1, 3, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<float> grads_data(4, 1.0F);
    vector<float> image_data(9, 0.0F);
    vector<float> output(9, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)image_data.data(), (void*)output.data()};
    CREATE_RBV2G_NODEDEF(shapes, data_types, datas, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, ImageDimNotFourFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 4, 4}, {1, 3, 3}, {1, 1, 3, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<float> grads_data(16, 1.0F);
    vector<float> image_data(9, 0.0F);
    vector<float> output(9, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)image_data.data(), (void*)output.data()};
    CREATE_RBV2G_NODEDEF(shapes, data_types, datas, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, DtypeMismatchFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 4, 4}, {1, 1, 3, 3}, {1, 1, 3, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT};
    vector<float> grads_data(16, 1.0F);
    vector<int32_t> image_data(9, 0);
    vector<float> output(9, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)image_data.data(), (void*)output.data()};
    CREATE_RBV2G_NODEDEF(shapes, data_types, datas, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, AlignCornersAttrMissingFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 4, 4}, {1, 1, 3, 3}, {1, 1, 3, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<float> grads_data(16, 1.0F);
    vector<float> image_data(9, 0.0F);
    vector<float> output(9, 0.0F);
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ResizeBilinearV2Grad", "ResizeBilinearV2Grad")
        .Input({"grads", data_types[0], shapes[0], grads_data.data()})
        .Input({"original_image", data_types[1], shapes[1], image_data.data()})
        .Output({"y", data_types[2], shapes[2], output.data()});
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, OutputHeightOutOfRangeFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 4, 4}, {1, 1, 100002, 1}, {1, 1, 100002, 1}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<float> grads_data(16, 1.0F);
    vector<float> image_data(100002, 0.0F);
    vector<float> output(100002, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)image_data.data(), (void*)output.data()};
    CREATE_RBV2G_NODEDEF(shapes, data_types, datas, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, UnsupportedDtypeFail)
{
    vector<vector<int64_t>> shapes = {{1, 1, 4, 4}, {1, 1, 3, 3}, {1, 1, 3, 3}};
    vector<DataType> data_types = {DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    vector<double> grads_data(16, 1.0);
    vector<double> image_data(9, 0.0);
    vector<double> output(9, 0.0);
    vector<void*> datas = {(void*)grads_data.data(), (void*)image_data.data(), (void*)output.data()};
    CREATE_RBV2G_NODEDEF(shapes, data_types, datas, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_RESIZEBILINEARV2GRAD_UT, GradDimsOutOfRangeFail)
{
    vector<vector<int64_t>> shapes = {{100002, 1, 1, 1}, {1, 1, 3, 3}, {1, 1, 3, 3}};
    vector<DataType> data_types = {DT_FLOAT, DT_FLOAT, DT_FLOAT};
    vector<float> grads_data(100002, 1.0F);
    vector<float> image_data(9, 0.0F);
    vector<float> output(9, 0.0F);
    vector<void*> datas = {(void*)grads_data.data(), (void*)image_data.data(), (void*)output.data()};
    CREATE_RBV2G_NODEDEF(shapes, data_types, datas, false);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
