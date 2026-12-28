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

#define CREATE_NODEDEF(shapes, data_types, datas, output_size, scales)       \
    auto node_def = CpuKernelUtils::CreateNodeDef();                         \
    NodeDefBuilder(node_def.get(), "UpsampleNearest3d", "UpsampleNearest3d") \
        .Input({"x", (data_types)[0], (shapes)[0], (datas)[0]})              \
        .Output({"y", (data_types)[1], (shapes)[1], (datas)[1]})             \
        .Attr("output_size", std::vector<int64_t>(output_size))              \
        .Attr("scales", std::vector<float>(scales));
} // namespace

class TEST_UPSAMPLE_NEAREST3D_UT : public testing::Test {};

// ===== upsample 2x (output_size mode): each output voxel copies the nearest input voxel =====
// x: [1, 1, 2, 2, 2] ramp 0..7, output_size={4,4,4}: out=src>>1 per axis, i.e. block 2x2x2 replication.
#define ADD_NEAREST_CASE(base_type, aicpu_type)                                                   \
    TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, TestUpsampleNearest3d_##aicpu_type)                        \
    {                                                                                             \
        std::vector<DataType> data_types = {aicpu_type, aicpu_type};                              \
        std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};            \
        base_type input[8] = {base_type(0), base_type(1), base_type(2), base_type(3),             \
                              base_type(4), base_type(5), base_type(6), base_type(7)};            \
        base_type output[64] = {base_type(0)};                                                    \
        std::vector<void*> datas = {(void*)input, (void*)output};                                 \
        CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales); \
        RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);                                             \
        for (size_t od = 0; od < 4; ++od) {                                                       \
            for (size_t oh = 0; oh < 4; ++oh) {                                                   \
                for (size_t ow = 0; ow < 4; ++ow) {                                               \
                    size_t idx = od * 16 + oh * 4 + ow;                                           \
                    size_t src = (od / 2) * 4 + (oh / 2) * 2 + ow / 2;                            \
                    EXPECT_EQ(static_cast<double>(output[idx]), static_cast<double>(input[src])); \
                }                                                                                 \
            }                                                                                     \
        }                                                                                         \
    }

ADD_NEAREST_CASE(float, DT_FLOAT)
ADD_NEAREST_CASE(double, DT_DOUBLE)
ADD_NEAREST_CASE(uint8_t, DT_UINT8)

// float16: values 0..7 representable in half precision
TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, TestUpsampleNearest3d_DT_FLOAT16)
{
    std::vector<DataType> data_types = {DT_FLOAT16, DT_FLOAT16};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    Eigen::half input[8];
    for (int i = 0; i < 8; ++i) {
        input[i] = Eigen::half(static_cast<float>(i));
    }
    Eigen::half output[64];
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t od = 0; od < 4; ++od) {
        for (size_t oh = 0; oh < 4; ++oh) {
            for (size_t ow = 0; ow < 4; ++ow) {
                size_t idx = od * 16 + oh * 4 + ow;
                size_t src = (od / 2) * 4 + (oh / 2) * 2 + ow / 2;
                EXPECT_EQ(static_cast<float>(output[idx]), static_cast<float>(input[src]));
            }
        }
    }
}

// ===== scales mode: scales={2,2,2} equals output_size={4,4,4} voxel values =====
TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, TestUpsampleNearest3d_FLOAT_SCALES)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    float input[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, kEmptyOutputSize, std::vector<float>({2.0f, 2.0f, 2.0f}));
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t od = 0; od < 4; ++od) {
        for (size_t oh = 0; oh < 4; ++oh) {
            for (size_t ow = 0; ow < 4; ++ow) {
                size_t idx = od * 16 + oh * 4 + ow;
                size_t src = (od / 2) * 4 + (oh / 2) * 2 + ow / 2;
                EXPECT_FLOAT_EQ(output[idx], static_cast<float>(input[src]));
            }
        }
    }
}

// ===== scales mode with non-2x ratio to cover ComputeScales scale>0 path:
// input {1,1,2,2,2}, scales={1.5,1.5,1.5} -> output {1,1,3,3,3} (floor(2*1.5)=3).
// scale = 1/1.5, src = floor(od/1.5) -> od: 0,1->0, 2->1; not the 2x fast path.
TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, TestUpsampleNearest3d_FLOAT_SCALES_NON2X)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 3, 3, 3}};
    float input[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float output[27] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, kEmptyOutputSize, std::vector<float>({1.5f, 1.5f, 1.5f}));
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    const size_t expect_src[3] = {0, 0, 1};
    for (size_t od = 0; od < 3; ++od) {
        for (size_t oh = 0; oh < 3; ++oh) {
            for (size_t ow = 0; ow < 3; ++ow) {
                size_t idx = od * 9 + oh * 3 + ow;
                size_t src = expect_src[od] * 4 + expect_src[oh] * 2 + expect_src[ow];
                EXPECT_FLOAT_EQ(output[idx], input[src]);
            }
        }
    }
}

// ===== non-integer scale: downscale 3->2 (floor(src_index*scale)=floor(3i/2)) =====
TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, TestUpsampleNearest3d_FLOAT_FRACTIONAL)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 3, 3, 3}, {1, 1, 2, 2, 2}};
    float input[27];
    for (int i = 0; i < 27; ++i) {
        input[i] = static_cast<float>(i);
    }
    float output[8] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({2, 2, 2}), kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    // scale = 3/2: src index = floor(i * 3 / 2) -> 0, 1 per axis
    const size_t expect_src[2] = {0, 1};
    for (size_t od = 0; od < 2; ++od) {
        for (size_t oh = 0; oh < 2; ++oh) {
            for (size_t ow = 0; ow < 2; ++ow) {
                size_t idx = od * 4 + oh * 2 + ow;
                size_t src = expect_src[od] * 9 + expect_src[oh] * 3 + expect_src[ow];
                EXPECT_FLOAT_EQ(output[idx], input[src]);
            }
        }
    }
}

// ===== batch=2 channel=2: flattened n*c slice must pick the right (n, c) block =====
TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, TestUpsampleNearest3d_FLOAT_BATCH_CHANNEL)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{2, 2, 2, 2, 2}, {2, 2, 4, 4, 4}};
    float input[2 * 2 * 8];
    for (size_t block = 0; block < 4; ++block) {
        for (size_t k = 0; k < 8; ++k) {
            input[block * 8 + k] = static_cast<float>(k) + static_cast<float>(block) * 80.0f;
        }
    }
    float output[2 * 2 * 64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    for (size_t block = 0; block < 4; ++block) {
        for (size_t od = 0; od < 4; ++od) {
            for (size_t oh = 0; oh < 4; ++oh) {
                for (size_t ow = 0; ow < 4; ++ow) {
                    size_t idx = block * 64 + od * 16 + oh * 4 + ow;
                    size_t src = block * 8 + (od / 2) * 4 + (oh / 2) * 2 + ow / 2;
                    EXPECT_FLOAT_EQ(output[idx], input[src]);
                }
            }
        }
    }
}

// ===== identity dims: memcpy fast path =====
TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, TestUpsampleNearest3d_FLOAT_IDENTITY)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}};
    float input[16];
    for (int i = 0; i < 16; ++i) {
        input[i] = static_cast<float>(i);
    }
    float output[16] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({2, 2, 2}), kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(0, std::memcmp(output, input, sizeof(input)));
}

// ===== Exception cases =====

// input rank != 5 -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, INPUT_RANK_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_FLOAT, DT_FLOAT};
    std::vector<std::vector<int64_t>> shapes = {{1, 2, 2, 2}, {1, 4, 4, 4}};
    float input[8] = {0};
    float output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

// unsupported dtype (int32) -> PARAM_INVALID
TEST_F(TEST_UPSAMPLE_NEAREST3D_UT, INPUT_DTYPE_EXCEPTION)
{
    std::vector<DataType> data_types = {DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{1, 1, 2, 2, 2}, {1, 1, 4, 4, 4}};
    int32_t input[8] = {0};
    int32_t output[64] = {0};
    std::vector<void*> datas = {(void*)input, (void*)output};
    CREATE_NODEDEF(shapes, data_types, datas, std::vector<int64_t>({4, 4, 4}), kEmptyScales);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
