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
 * \file test_grid_assign_positive.cpp
 * \brief GridAssignPositive kernel UT
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "data_utils.h"
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_tiling/kernel_tiling.h"

#include "../../../op_kernel/grid_assign_positive_apt.cpp"

namespace {
constexpr int64_t kN = 64;
constexpr int64_t kK = 1;
constexpr size_t kTilingSize = sizeof(GridAssignPositiveTilingData);
constexpr float kPosIouThr = 0.5f;
constexpr float kMinPosIou = 0.0f;

void FillTiling(uint8_t* tiling)
{
    auto* td = reinterpret_cast<GridAssignPositiveTilingData*>(tiling);
    std::memset(td, 0, kTilingSize);
    td->dim0 = kN;
    td->coreNum = 1;
    td->blockFormer = kN;
    td->blockNum = 1;
    td->ubFormer = kN;
    td->ubLoopOfFormerBlock = 1;
    td->ubTailOfFormerBlock = kN;
    td->ubLoopOfTailBlock = 1;
    td->ubTailOfTailBlock = kN;
    td->k = kK;
    td->posIouThr = kPosIouThr;
    td->minPosIou = kMinPosIou;
}

void RunGridAssignPositiveKernel(bool gtMaxAssignAll, uint8_t* assigned, uint8_t* overlaps, uint8_t* flags,
                                 uint8_t* maxOverlaps, uint8_t* argmax, uint8_t* gtMax, uint8_t* gtArgmax,
                                 uint8_t* numGts, uint8_t* out, uint8_t* workspace, uint8_t* tiling)
{
    constexpr uint32_t kBlockNum = 1;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    if (gtMaxAssignAll) {
        ICPU_SET_TILING_KEY(1);
        ICPU_RUN_KF(grid_assign_positive<true>, kBlockNum, assigned, overlaps, flags, maxOverlaps, argmax, gtMax,
                    gtArgmax, numGts, out, workspace, tiling);
    } else {
        ICPU_SET_TILING_KEY(0);
        ICPU_RUN_KF(grid_assign_positive<false>, kBlockNum, assigned, overlaps, flags, maxOverlaps, argmax, gtMax,
                    gtArgmax, numGts, out, workspace, tiling);
    }
}

void RunKernel(bool gtMaxAssignAll)
{
    const size_t mainBytes = static_cast<size_t>(kN) * sizeof(float);
    const size_t flagBytes = static_cast<size_t>(kN);
    const size_t idxBytes = static_cast<size_t>(kN) * sizeof(int32_t);
    const size_t gtMainBytes = static_cast<size_t>(kK) * sizeof(float);
    const size_t gtIdxBytes = static_cast<size_t>(kK) * sizeof(int32_t);

    uint8_t* assigned = (uint8_t*)AscendC::GmAlloc(mainBytes);
    uint8_t* overlaps = (uint8_t*)AscendC::GmAlloc(mainBytes * kK);
    uint8_t* flags = (uint8_t*)AscendC::GmAlloc(flagBytes);
    uint8_t* maxOverlaps = (uint8_t*)AscendC::GmAlloc(mainBytes);
    uint8_t* argmax = (uint8_t*)AscendC::GmAlloc(idxBytes);
    uint8_t* gtMax = (uint8_t*)AscendC::GmAlloc(gtMainBytes);
    uint8_t* gtArgmax = (uint8_t*)AscendC::GmAlloc(gtIdxBytes);
    uint8_t* numGts = (uint8_t*)AscendC::GmAlloc(sizeof(int32_t));
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(mainBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(kTilingSize);

    auto* assignedData = reinterpret_cast<float*>(assigned);
    auto* overlapsData = reinterpret_cast<float*>(overlaps);
    auto* maxData = reinterpret_cast<float*>(maxOverlaps);
    auto* argmaxData = reinterpret_cast<int32_t*>(argmax);
    auto* gtMaxData = reinterpret_cast<float*>(gtMax);
    auto* gtArgmaxData = reinterpret_cast<int32_t*>(gtArgmax);
    auto* outData = reinterpret_cast<float*>(out);

    for (int64_t i = 0; i < kN; ++i) {
        assignedData[i] = 0.0f;
        overlapsData[i] = 0.75f;
        flags[i] = 1;
        maxData[i] = 0.75f;
        argmaxData[i] = 0;
        outData[i] = 0.0f;
    }
    gtMaxData[0] = gtMaxAssignAll ? 0.75f : 0.9f;
    gtArgmaxData[0] = 0;
    *reinterpret_cast<int32_t*>(numGts) = kK;

    FillTiling(tiling);
    RunGridAssignPositiveKernel(gtMaxAssignAll, assigned, overlaps, flags, maxOverlaps, argmax, gtMax, gtArgmax, numGts,
                                out, workspace, tiling);

    AscendC::GmFree(assigned);
    AscendC::GmFree(overlaps);
    AscendC::GmFree(flags);
    AscendC::GmFree(maxOverlaps);
    AscendC::GmFree(argmax);
    AscendC::GmFree(gtMax);
    AscendC::GmFree(gtArgmax);
    AscendC::GmFree(numGts);
    AscendC::GmFree(out);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

} // namespace

TEST(GridAssignPositiveKernel, runs_mode1_and_mode0)
{
    RunKernel(true);
    RunKernel(false);
}
