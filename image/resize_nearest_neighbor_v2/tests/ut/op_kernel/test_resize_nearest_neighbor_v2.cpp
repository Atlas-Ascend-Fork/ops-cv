/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_resize_nearest_neighbor_v2.cpp
 * \brief resize_nearest_neighbor_v2 kernel UT test - direct Simt class invocation (bypass ASCENDC_TPL macros)
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "data_utils.h"
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

// Directly include ResizeNearestNeighborV2Simt class (bypass template function with ASCENDC_TPL macros)
#include "../../../op_kernel/arch35/resize_nearest_neighbor_v2_simt.h"
#include "../../../op_kernel/arch35/resize_nearest_neighbor_v2_data_copy_big_c.h"
#include "resize_nearest_neighbor_v2_tiling.h"

using namespace std;
using namespace AscendC;
using namespace ResizeNearestNeighborV2;

constexpr int TPL_SCH_MODE_SIMT_INPUT_EQ_OUTPUT = 4; // Input size == Output size

class resize_nearest_neighbor_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "resize_nearest_neighbor_v2 SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "resize_nearest_neighbor_v2 TearDown\n" << endl; }
};

TEST_F(resize_nearest_neighbor_v2_test, test_simt_input_eq_output_fp16)
{
    // Direct Simt class invocation (bypass ASCENDC_TPL template macros)
    // Test TPL_SCH_MODE_SIMT_INPUT_EQ_OUTPUT (mode=4) branch: input == output size

    size_t inputByteSize = 1 * 1 * 2 * 2 * sizeof(half);
    size_t sizeByteSize = 2 * sizeof(int32_t);
    size_t outputByteSize = 1 * 1 * 2 * 2 * sizeof(half);
    size_t tilingDataSize = sizeof(ResizeNearestNeighborV2TilingData);

    uint8_t* x = (uint8_t*)GmAlloc(inputByteSize);
    uint8_t* size_tensor = (uint8_t*)GmAlloc(sizeByteSize);
    uint8_t* y = (uint8_t*)GmAlloc(outputByteSize);

    uint8_t* tiling = (uint8_t*)GmAlloc(tilingDataSize);

    // Initialize input data to fixed value for reliability
    memset(x, 0, inputByteSize);

    // Prepare size data
    int32_t* sizeData = reinterpret_cast<int32_t*>(size_tensor);
    sizeData[0] = 2; // output H
    sizeData[1] = 2; // output W

    // Manually construct TilingData
    ResizeNearestNeighborV2TilingData* tilingData = reinterpret_cast<ResizeNearestNeighborV2TilingData*>(tiling);
    tilingData->realCoreNum = 1;
    tilingData->ubSize = 262144;
    tilingData->alignCorners = 0;
    tilingData->halfPixelCenters = 0;
    tilingData->lenN = 1;
    tilingData->lenC = 1;
    tilingData->lenSrcH = 2;
    tilingData->lenSrcW = 2;
    tilingData->lenDesH = 2;
    tilingData->lenDesW = 2;
    tilingData->condition = 0;
    tilingData->switchParams = 0;
    tilingData->splitBlockFactor = 4;
    tilingData->splitBlockTailFactor = 0;
    tilingData->lenCAlign = 1;
    tilingData->hwcNum = 4;
    tilingData->dstHwcNum = 4;
    tilingData->wcNum = 2;
    tilingData->dstWcNum = 2;
    tilingData->nLoop = 1;
    tilingData->nLoopTimesBefore = 1;
    tilingData->nLoopTimesLast = 1;
    tilingData->nLoopTailLast = 0;
    tilingData->wcLoop = 1;
    tilingData->wcLoopTimesBefore = 1;
    tilingData->wcLoopTailBefore = 0;
    tilingData->wcLoopTimesLast = 1;
    tilingData->wcLoopTailLast = 0;
    tilingData->splitBlockFullCount = 1;
    tilingData->splitFactorDesH = 1;
    tilingData->splitFactorTailDesH = 0;
    tilingData->splitCountDesH = 1;
    tilingData->splitFactorDesW = 1;
    tilingData->splitFactorTailDesW = 0;
    tilingData->splitCountDesW = 1;
    tilingData->scaleW = 1.0f;
    tilingData->scaleH = 1.0f;

    // Directly instantiate ResizeNearestNeighborV2Simt class (no ICPU_RUN_KF needed)
    // Template params: T=half, T_IDX=uint32_t, format=FORMAT_NCHW, mode=INPUT_EQ_OUTPUT, align_corner=false,
    // half_pixel=false
    ResizeNearestNeighborV2Simt<half, uint32_t, FORMAT_NCHW, TPL_SCH_MODE_SIMT_INPUT_EQ_OUTPUT, false, false> op;
    op.Init(x, size_tensor, y, tilingData);
    op.Process();

    GmFree(x);
    GmFree(size_tensor);
    GmFree(y);
    GmFree(tiling);
}

// Regression for BIG_C N-dim OOB: switchParams=1 splits N across cores, each core's N base is
// blockIdx*splitBlockFactor, so ComputeBigC must iterate the per-core count (nLoopTimesBefore/Last)
// instead of the global tilingData->lenN; otherwise cores with blockIdx>=1 access N indices
// blockIdx*splitBlockFactor + [0, lenN), out of the tensor's N bound.
// 双核在单进程内顺序模拟（set_block_dim 控制 GetBlockIdx），x/y 按逻辑大小精确分配，
// 按 NPUCHK Block 生命周期（AscendCBlockBegin/CheckGmValied/CheckSyncState）执行 kernel：
// MTE 仿真完整的环境（如 CI）中越界访问会触发 "not in any valid arg's GM range" 校验报错；
// 当前开发环境 Ascend950PR_9599 的 CPU 仿真缺 MTE 模型、DataCopyPad 写入不落地，故本用例
// 在此环境仅保障编译与执行路径回归。
TEST_F(resize_nearest_neighbor_v2_test, test_data_copy_big_c_n_split_per_core_loop_fp16)
{
    constexpr int64_t lenN = 4;
    constexpr int64_t splitBlockFactor = 2; // per-core N count, realCoreNum = 4/2 = 2
    constexpr int64_t lenC = 8;
    constexpr int64_t totalElems = lenN * lenC; // logical tensor elements
    constexpr size_t workspaceBytes = 16U * 1024U * 1024U;
    constexpr int32_t argNum = 5;

    uint8_t* x = (uint8_t*)GmAlloc(totalElems * sizeof(half));
    uint8_t* sizeTensor = (uint8_t*)GmAlloc(2 * sizeof(int32_t));
    uint8_t* y = (uint8_t*)GmAlloc(totalElems * sizeof(half));
    uint8_t* workspace = (uint8_t*)GmAlloc(workspaceBytes);
    uint8_t* tiling = (uint8_t*)GmAlloc(sizeof(ResizeNearestNeighborV2TilingData));

    auto* xHalf = reinterpret_cast<half*>(x);
    for (int64_t i = 0; i < totalElems; i++) {
        xHalf[i] = static_cast<half>(static_cast<float>(i));
    }
    int32_t* sizeData = reinterpret_cast<int32_t*>(sizeTensor);
    sizeData[0] = 1; // output H
    sizeData[1] = 1; // output W

    // NHWC {4,1,1,8} -> {4,1,1,8}, 1x identity resize; tiling mirrors DoTilingBigC with cutNd_=true
    auto* tilingData = reinterpret_cast<ResizeNearestNeighborV2TilingData*>(tiling);
    tilingData->realCoreNum = lenN / splitBlockFactor;
    tilingData->ubSize = 64;
    tilingData->alignCorners = 0;
    tilingData->halfPixelCenters = 0;
    tilingData->lenN = lenN;
    tilingData->lenC = lenC;
    tilingData->lenSrcH = 1;
    tilingData->lenSrcW = 1;
    tilingData->lenDesH = 1;
    tilingData->lenDesW = 1;
    tilingData->condition = 0;
    tilingData->switchParams = 1;
    tilingData->splitBlockFactor = splitBlockFactor;
    tilingData->splitBlockTailFactor = 0;
    tilingData->lenCAlign = lenC;
    tilingData->hwcNum = lenC; // srcH*srcW*C
    tilingData->dstHwcNum = lenC;
    tilingData->wcNum = lenC; // srcW*C
    tilingData->dstWcNum = lenC;
    tilingData->nLoop = 1;
    tilingData->nLoopTimesBefore = splitBlockFactor; // per-core N count, non-last cores
    tilingData->nLoopTimesLast = splitBlockFactor;   // lenN - splitBlockFactor, last core
    tilingData->nLoopTailLast = 0;
    tilingData->wcLoop = lenC;                             // elements per C-dim copy
    tilingData->wcLoopTimesBefore = 0;                     // CalTimes(lenC, wcLoop) = 0
    tilingData->wcLoopTailBefore = lenC;                   // tail copy covers whole C
    tilingData->wcLoopTimesLast = splitBlockFactor * lenC; // input N base stride of blockIdx
    tilingData->wcLoopTailLast = splitBlockFactor * lenC;  // output N base stride of blockIdx
    tilingData->splitBlockFullCount = 0;
    tilingData->splitFactorDesH = 0;
    tilingData->splitFactorTailDesH = 0;
    tilingData->splitCountDesH = 0;
    tilingData->splitFactorDesW = 0;
    tilingData->splitFactorTailDesW = 0;
    tilingData->splitCountDesW = 0;
    tilingData->scaleW = 1.0f;
    tilingData->scaleH = 1.0f;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    AscendC::StubInit();
    SetSysWorkspace(workspace);
    ICPU_SET_TILING_KEY(0);
    const char* kernelName = "resize_nn_v2_big_c_n_split";
    uint64_t kargs[argNum] = {(uint64_t)x, (uint64_t)sizeTensor, (uint64_t)y, (uint64_t)workspace, (uint64_t)tiling};
    AscendCKernelBegin(kernelName, argNum, kargs);
    for (int64_t blockIdx = 0; blockIdx < lenN / splitBlockFactor; blockIdx++) {
        set_block_dim(static_cast<int>(blockIdx));
        AscendCBlockBegin(static_cast<int32_t>(blockIdx), kernelName, argNum, kargs);
        AscendC::CheckGmValied(argNum, kargs);
        try {
            ResizeNearestNeighborV2::TILING_KEY_DATA_COPY_NHWC_BIG_C<half, int64_t> op;
            op.Init(x, sizeTensor, y, workspace, tilingData);
            op.Process();
            AscendC::CheckSyncState();
        } catch (std::logic_error& err) {
            AscendCBlockEnd(static_cast<int32_t>(blockIdx), kernelName, argNum, kargs);
            FAIL() << "BIG_C block " << blockIdx << " hits GM range violation: " << err.what();
        }
        AscendCBlockEnd(static_cast<int32_t>(blockIdx), kernelName, argNum, kargs);
    }
    AscendCKernelEnd(kernelName, argNum, kargs);

    GmFree(x);
    GmFree(sizeTensor);
    GmFree(y);
    GmFree(workspace);
    GmFree(tiling);
}
