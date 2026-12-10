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
 * \file upsample_trilinear3d_backward_apt.cpp
 * \brief upsample_trilinear3d_backward_apt
 */

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "./arch35/upsample_trilinear3d_backward_simt.h"
#include "./arch35/upsample_trilinear3d_backward_tiling_key.h"
#include "./arch35/upsample_trilinear3d_backward_tiling_data.h"

using namespace AscendC;
using namespace UpsampleTrilinear3dBackward;

/*
 * ascend950 regbase(SIMT) 入口。不设纯拷贝快路径：各维 scale 均为 1 时参考实现仍会
 * 累加 val*0 项（INF 输入时输出为 NAN），拷贝路径无法复现该语义，统一走 gather 路径
 * （恒等维的贡献区间仅 1 个源点，开销可忽略）。
 */
template <uint64_t schId, uint64_t isUint32>
__global__ __aicore__ void upsample_trilinear3d_backward(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(UpsampleTrilinear3dBackwardRegBaseTilingData);
    GET_TILING_DATA_WITH_STRUCT(UpsampleTrilinear3dBackwardRegBaseTilingData, tilingData, tiling);

    (void)workspace; // SIMT gather 直写输出 GM, 不使用用户 workspace
    if constexpr (isUint32 == 1) {
        Trilinear3dBackwardSimt<DTYPE_GRAD_OUTPUT, uint32_t, schId> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else {
        Trilinear3dBackwardSimt<DTYPE_GRAD_OUTPUT, uint64_t, schId> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
