/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "connected_components_with_stats.h"
#include "connected_components_with_stats_tiling_key.h"
using namespace AscendC;
template <uint64_t mode>
__global__ __aicore__ void connected_components_with_stats(GM_ADDR image, GM_ADDR numLabels, GM_ADDR labels,
                                                           GM_ADDR stats, GM_ADDR centroids, GM_ADDR workspace,
                                                           GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    REGISTER_TILING_DEFAULT(ConnectedComponentsWithStatsTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConnectedComponentsWithStatsTilingData, data, tiling);
    if constexpr (mode == 7) {
        CcStats::Kernel<0, 0, false, true> op;
        op.Init(image, numLabels, labels, stats, centroids, workspace, data);
        op.Process();
    } else {
        CcStats::Kernel<mode == 0 ? 4 : (mode == 5 ? 8 : (mode <= 2 ? 4 : 8)),
                        mode == 0 || mode == 5 ? 0 : (mode == 6 ? 32 : (mode % 2 ? 16 : 32)), mode == 6>
            op;
        op.Init(image, numLabels, labels, stats, centroids, workspace, data);
        op.Process();
    }
}
