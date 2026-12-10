/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DILATION2D_BACKPROP_FILTER_SUM_H_
#define DILATION2D_BACKPROP_FILTER_SUM_H_

#include "simt_api/device_warp_functions.h"

namespace NsDilation2DBackpropFilter {

// Preserve the rounding residual of each addition through both reduction
// levels. Rounding each core's partial to one float loses this information.
template <typename T>
__simt_callee__ inline void AddCompensated(T value, T& sum, T& correction)
{
    const T next = sum + value;
    const T virtualValue = next - sum;
    const T error = (sum - (next - virtualValue)) + (value - virtualValue);
    const T corrected = correction + error;
    // An infinite sum has no finite residual; retain its IEEE result rather
    // than letting inf - inf introduce a spurious NaN in the compensation.
    correction = corrected == corrected ? corrected : static_cast<T>(0);
    sum = next;
}

template <typename T>
__simt_callee__ inline void ReduceCompensatedWarp(T& sum, T& correction)
{
    for (int32_t offset = 16; offset > 0; offset >>= 1) {
        const T otherSum = asc_shfl_xor(sum, offset, 32);
        const T otherCorrection = asc_shfl_xor(correction, offset, 32);
        AddCompensated(otherSum, sum, correction);
        AddCompensated(otherCorrection, sum, correction);
    }
}

} // namespace NsDilation2DBackpropFilter

#endif // DILATION2D_BACKPROP_FILTER_SUM_H_
