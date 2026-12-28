/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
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
#include <cstdint>
#include <vector>

using namespace aicpu;

namespace {
const std::vector<int64_t> kEmptyOutputSize = {};
const std::vector<float> kEmptyScales = {};

#define CREATE_NODEDEF(shapes, data_types, datas, input_size, output_size, scales)   \
    auto node_def = CpuKernelUtils::CreateNodeDef();                                 \
    NodeDefBuilder(node_def.get(), "UpsampleNearest3dGrad", "UpsampleNearest3dGrad") \
        .Input({"grad_output", (data_types)[0], (shapes)[0], (datas)[0]})            \
        .Output({"y", (data_types)[1], (shapes)[1], (datas)[1]})                     \
        .Attr("input_size", std::vector<int64_t>(input_size))                        \
        .Attr("output_size", std::vector<int64_t>(output_size))                      \
        .Attr("scales", std::vector<float>(scales));
} // namespace

class TEST_UPSAMPLE_NEAREST3D_GRAD_UT : public testing::Test {};

// ===== backward of 2x upsample: grad_output [1,1,4,4,4] -> grad_input [1,1,2,2,2], output_size={4,4,4} =====
// forward src = dst >> 1; backward each input voxel accumulates the 2x2x2 output block mapped to it.
#define ADD_DOWNSAMPLE_CASE(base_type, aicpu_type)                                                     \
    TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, TestUpsampleNearest3dGrad_##aicpu_type)                    \
    {                                                                                                  \
        std::vector<DataType> data_types = {aicpu_type, aicpu_type};                                   \
        std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};                 \
        base_type grad_output[64];                                                                     \
        for (int i = 0; i < 64; ++i) {                                                                 \
            grad_output[i] = base_type(i);                                                             \
        }                                                                                              \
        base_type output[8] = {base_type(0)};                                                          \
        std::vector<void*> datas = {(void*)grad_output, (void*)output};                                \
        CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}),               \
                       std::vector<int64_t>({4, 4, 4}), kEmptyScales);                                 \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                                                  \
        for (int id = 0; id < 2; ++id) {                                                               \
            for (int ih = 0; ih < 2; ++ih) {                                                           \
                for (int iw = 0; iw < 2; ++iw) {                                                       \
                    double sum = 0;                                                                    \
                    for (int od = 0; od < 4; ++od) {                                                   \
                        for (int oh = 0; oh < 4; ++oh) {                                               \
                            for (int ow = 0; ow < 4; ++ow) {                                           \
                                if ((od >> 1) == id && (oh >> 1) == ih && (ow >> 1) == iw) {           \
                                    sum += static_cast<double>(grad_output[od * 16 + oh * 4 + ow]);    \
                                }                                                                      \
                            }                                                                          \
                        }                                                                              \
                    }                                                                                  \
                    /* uint8_t accumulation wraps modulo 256 (canndev semantics kept by the kernel) */ \
                    EXPECT_NEAR(static_cast<double>(output[id * 4 + ih * 2 + iw]),                     \
                                static_cast<double>(base_type(sum)), 1e-6);                            \
                }                                                                                      \
            }                                                                                          \
        }                                                                                              \
    }

ADD_DOWNSAMPLE_CASE(float, DT_FLOAT)
ADD_DOWNSAMPLE_CASE(double, DT_DOUBLE)
ADD_DOWNSAMPLE_CASE(uint8_t, DT_UINT8)

// float16: grad values 0..63, accumulated in a float buffer, sums up to 504 representable in half precision
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, TestUpsampleNearest3dGrad_DT_FLOAT16)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    Eigen::half grad_output[64];
    for (int i = 0; i < 64; ++i) {
        grad_output[i] = Eigen::half(static_cast<float>(i));
    }
    Eigen::half output[8];
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    // reference: sum of the 8 output voxels mapped to each input voxel, computed in float
    for (int id = 0; id < 2; ++id) {
        for (int ih = 0; ih < 2; ++ih) {
            for (int iw = 0; iw < 2; ++iw) {
                float sum = 0;
                for (int od = 0; od < 4; ++od) {
                    for (int oh = 0; oh < 4; ++oh) {
                        for (int ow = 0; ow < 4; ++ow) {
                            if ((od >> 1) == id && (oh >> 1) == ih && (ow >> 1) == iw) {
                                sum += static_cast<float>(grad_output[od * 16 + oh * 4 + ow]);
                            }
                        }
                    }
                }
                EXPECT_NEAR(static_cast<float>(output[id * 4 + ih * 2 + iw]), sum, 1e-2f);
            }
        }
    }
}

// ===== scales mode: scales={2,2,2} has the same mapping as output_size={4,4,4} =====
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, TestUpsampleNearest3dGrad_FLOAT_SCALES)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64];
    for (int i = 0; i < 64; ++i) {
        grad_output[i] = static_cast<float>(i);
    }
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), kEmptyOutputSize,
                   std::vector<float>({2.0f, 2.0f, 2.0f}));
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int id = 0; id < 2; ++id) {
        for (int ih = 0; ih < 2; ++ih) {
            for (int iw = 0; iw < 2; ++iw) {
                float sum = 0;
                for (int od = 0; od < 4; ++od) {
                    for (int oh = 0; oh < 4; ++oh) {
                        for (int ow = 0; ow < 4; ++ow) {
                            if ((od >> 1) == id && (oh >> 1) == ih && (ow >> 1) == iw) {
                                sum += grad_output[od * 16 + oh * 4 + ow];
                            }
                        }
                    }
                }
                EXPECT_NEAR(output[id * 4 + ih * 2 + iw], sum, 1e-6);
            }
        }
    }
}

// ===== batch=2 channel=2, non-integer mapping 4->3: src = floor(dst * 2 / 3), clamped to 1 =====
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, TestUpsampleNearest3DGrad_FLOAT_BATCH_CHANNEL)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{2, 2, 3, 3, 3}, {2, 2, 2, 2, 2}};
    float grad_output[2 * 2 * 27];
    for (int i = 0; i < 2 * 2 * 27; ++i) {
        grad_output[i] = static_cast<float>(i % 27) + static_cast<float>(i / 27) * 80.0f;
    }
    float output[2 * 2 * 8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({2, 2, 2, 2, 2}), std::vector<int64_t>({3, 3, 3}),
                   kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    const int srcIdx[3] = {0, 0, 1};
    for (int block = 0; block < 4; ++block) {
        for (int id = 0; id < 2; ++id) {
            for (int ih = 0; ih < 2; ++ih) {
                for (int iw = 0; iw < 2; ++iw) {
                    float sum = 0;
                    for (int od = 0; od < 3; ++od) {
                        for (int oh = 0; oh < 3; ++oh) {
                            for (int ow = 0; ow < 3; ++ow) {
                                if (srcIdx[od] == id && srcIdx[oh] == ih && srcIdx[ow] == iw) {
                                    sum += grad_output[block * 27 + od * 9 + oh * 3 + ow];
                                }
                            }
                        }
                    }
                    EXPECT_NEAR(output[block * 8 + id * 4 + ih * 2 + iw], sum, 1e-6);
                }
            }
        }
    }
}

// ===== scales mode with input_size != grad_output shape per scales rule: 3->6, scales={2,2,2} =====
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, TestUpsampleNearest3dGrad_FLOAT_SCALES_UPSAMPLE)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 6, 6, 6}, {1, 1, 3, 3, 3}};
    float grad_output[6 * 6 * 6];
    for (int i = 0; i < 6 * 6 * 6; ++i) {
        grad_output[i] = static_cast<float>(i);
    }
    float output[3 * 3 * 3] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 3, 3, 3}), kEmptyOutputSize,
                   std::vector<float>({2.0f, 2.0f, 2.0f}));
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (int id = 0; id < 3; ++id) {
        for (int ih = 0; ih < 3; ++ih) {
            for (int iw = 0; iw < 3; ++iw) {
                float sum = 0;
                for (int od = 2 * id; od < 2 * id + 2; ++od) {
                    for (int oh = 2 * ih; oh < 2 * ih + 2; ++oh) {
                        for (int ow = 2 * iw; ow < 2 * iw + 2; ++ow) {
                            sum += grad_output[od * 36 + oh * 6 + ow];
                        }
                    }
                }
                EXPECT_NEAR(output[id * 9 + ih * 3 + iw], sum, 1e-6);
            }
        }
    }
}

// ===== scales mode with non-2x ratio to cover ComputeScalesValue scale>0 path:
// input {1,1,2,2,2}, grad_output {1,1,3,3,3}, scales={1.5,1.5,1.5} (floor(2*1.5)=3 passes check).
// scale = 1/1.5, src = floor(od/1.5) -> od: 0,1->0, 2->1; so id=0 sums its 2x2x2 block, id=1 only od=oh=ow=2.
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, TestUpsampleNearest3dGrad_FLOAT_SCALES_NON2X)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 3, 3, 3}, {1, 1, 2, 2, 2}};
    float grad_output[27];
    for (int i = 0; i < 27; ++i) {
        grad_output[i] = static_cast<float>(i);
    }
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), kEmptyOutputSize,
                   std::vector<float>({1.5f, 1.5f, 1.5f}));
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    const int srcIdx[3] = {0, 0, 1};
    for (int id = 0; id < 2; ++id) {
        for (int ih = 0; ih < 2; ++ih) {
            for (int iw = 0; iw < 2; ++iw) {
                float sum = 0;
                for (int od = 0; od < 3; ++od) {
                    for (int oh = 0; oh < 3; ++oh) {
                        for (int ow = 0; ow < 3; ++ow) {
                            if (srcIdx[od] == id && srcIdx[oh] == ih && srcIdx[ow] == iw) {
                                sum += grad_output[od * 9 + oh * 3 + ow];
                            }
                        }
                    }
                }
                EXPECT_NEAR(output[id * 4 + ih * 2 + iw], sum, 1e-6);
            }
        }
    }
}

// ===== Exception cases =====

// both output_size and scales empty -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, BOTH_EMPTY_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64] = {0};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), kEmptyOutputSize, kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// both output_size and scales non-empty -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, BOTH_SET_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64] = {0};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   std::vector<float>({2.0f, 2.0f, 2.0f}));
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// input_size != grads_input(y) shape -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, INPUT_SIZE_MISMATCH_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64] = {0};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 3, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// output_size inconsistent with grads_output shape -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, OUTPUT_SIZE_MISMATCH_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64] = {0};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({3, 3, 3}),
                   kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// scales inconsistent with grads_output shape (input_size*scales != shape) -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, SCALES_MISMATCH_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    float grad_output[64] = {0};
    float output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), kEmptyOutputSize,
                   std::vector<float>({1.5f, 1.5f, 1.5f}));
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// input_size N/C != grad_output N/C (batch mismatch) -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, BATCH_CHANNEL_MISMATCH_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    // y shape [2,1,2,2,2] matches input_size [2,1,2,2,2], but grad_output N=1
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {2, 1, 2, 2, 2}};
    float grad_output[64] = {0};
    float output[16] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({2, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// unsupported dtype (int32) -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_GRAD_UT, INPUT_DTYPE_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}};
    int32_t grad_output[64] = {0};
    int32_t output[8] = {0};
    std::vector<void*> datas = {(void*)grad_output, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({1, 1, 2, 2, 2}), std::vector<int64_t>({4, 4, 4}),
                   kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
