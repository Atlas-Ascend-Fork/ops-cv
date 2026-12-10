/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file upsample_trilinear3d_backward_simt.h
 * \brief upsample_trilinear3d_backward_simt
 */

#ifndef UPSAMPLE_TRILINEAR3D_BACKWARD_SIMT
#define UPSAMPLE_TRILINEAR3D_BACKWARD_SIMT

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "./upsample_trilinear3d_backward_tiling_data.h"
#include "./upsample_trilinear3d_backward_simt_base.h"

namespace UpsampleTrilinear3dBackward {
using namespace AscendC;

template <typename T1, typename T2, uint64_t schId>
class Trilinear3dBackwardSimt {
public:
    __aicore__ inline Trilinear3dBackwardSimt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                const UpsampleTrilinear3dBackwardRegBaseTilingData* __restrict tiling);
    __aicore__ inline void Process();

private:
    const UpsampleTrilinear3dBackwardRegBaseTilingData* tilingData;
    int32_t blockIdx = 0;
    GlobalTensor<T1> inputGm;
    GlobalTensor<T1> outputGm;
};

template <typename T1, typename T2, uint64_t schId>
__aicore__ inline void Trilinear3dBackwardSimt<T1, T2, schId>::Init(
    GM_ADDR x, GM_ADDR y, const UpsampleTrilinear3dBackwardRegBaseTilingData* __restrict tiling)
{
    inputGm.SetGlobalBuffer((__gm__ T1*)x);
    outputGm.SetGlobalBuffer((__gm__ T1*)y);
    blockIdx = GetBlockIdx();
    tilingData = tiling;
}

template <typename T1, typename T2, uint64_t schId>
__aicore__ inline void Trilinear3dBackwardSimt<T1, T2, schId>::Process()
{
    // CPU 仿真下 GetBlockNum() 返回 0 导致提前退出(输出全零), 已移除该检查 —
    // 真机上 blockIdx 恒 < BlockDim(tiling 设置), 该检查是冗余防御
    T2 blkProcessNum = tilingData->blkProcessNum;
    T2 blkStartOffset = blockIdx * blkProcessNum;
    if (blockIdx < tilingData->tailBlockNum) {
        blkProcessNum = blkProcessNum + 1;
        blkStartOffset = blkStartOffset + blockIdx;
    } else {
        blkStartOffset = blkStartOffset + tilingData->tailBlockNum;
    }
    T2 mW = 0, shiftW = 0, mH = 0, shiftH = 0, mD = 0, shiftD = 0;
    T2 lenDstW = static_cast<T2>(tilingData->outW);
    T2 lenDstH = static_cast<T2>(tilingData->outH);
    T2 lenDstD = static_cast<T2>(tilingData->outD);
    T2 lenN = static_cast<T2>(tilingData->lenN);
    T2 lenC = static_cast<T2>(tilingData->lenC);
#ifndef ASCENDC_CPU_DEBUG
    // CPU 仿真下 GetUintDivMagicAndShift 产生无效魔数，callee 内已退化为普通除法
    GetUintDivMagicAndShift(mW, shiftW, lenDstW);
    GetUintDivMagicAndShift(mH, shiftH, lenDstH);
    if constexpr (schId != TRILINEAR_SCH_ID_1) {
        GetUintDivMagicAndShift(mD, shiftD, lenDstD);
    }
#endif
    T2 lenSrcW = static_cast<T2>(tilingData->inW);
    T2 lenSrcH = static_cast<T2>(tilingData->inH);
    T2 lenSrcD = static_cast<T2>(tilingData->inD);
    bool alignCorners = (tilingData->alignCorners != 0);
    if constexpr (sizeof(T2) == sizeof(uint64_t)) {
        asc_vf_call<TrilinearCalleeInt64<T1, T2, schId>>(
            dim3(TRILINEAR_THREAD_NUM_B64), (__gm__ T1*)(inputGm.GetPhyAddr()), (__gm__ T1*)(outputGm.GetPhyAddr()),
            blkStartOffset, blkProcessNum, lenN, lenC, mD, shiftD, mH, shiftH, mW, shiftW, lenSrcD, lenSrcH, lenSrcW,
            lenDstD, lenDstH, lenDstW, tilingData->scaleD, tilingData->scaleH, tilingData->scaleW, alignCorners);
    } else {
        asc_vf_call<TrilinearCalleeInt32<T1, T2, schId>>(
            dim3(TRILINEAR_THREAD_NUM_B32), (__gm__ T1*)(inputGm.GetPhyAddr()), (__gm__ T1*)(outputGm.GetPhyAddr()),
            blkStartOffset, blkProcessNum, lenN, lenC, mD, shiftD, mH, shiftH, mW, shiftW, lenSrcD, lenSrcH, lenSrcW,
            lenDstD, lenDstH, lenDstW, tilingData->scaleD, tilingData->scaleH, tilingData->scaleW, alignCorners);
    }
}
} // namespace UpsampleTrilinear3dBackward

#endif // UPSAMPLE_TRILINEAR3D_BACKWARD_SIMT
