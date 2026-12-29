/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CV_IMAGE_PSA_MASK_GRAD_AICPU_H
#define OPS_CV_IMAGE_PSA_MASK_GRAD_AICPU_H

#include <cstdint>

#include "cpu_kernel.h"

namespace aicpu {
class PsaMaskGradCpuKernel : public CpuKernel {
public:
    ~PsaMaskGradCpuKernel() = default;
    PsaMaskGradCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    struct PsaMaskGradAttrs {
        int64_t psaType = 0;
        int64_t num = 0;
        int64_t hFeature = 0;
        int64_t wFeature = 0;
        int64_t hMask = 0;
        int64_t wMask = 0;
        int64_t halfHMask = 0;
        int64_t halfWMask = 0;

        int64_t perFeatureNum = 0;
        int64_t perBatchMaskNum = 0;
        int64_t perBatchOutputNum = 0;
        int64_t totalNum = 0;
        int64_t taskNum = 0;
        int64_t perUnitSize = 0;

        bool computeByOneKernel = false;
    };

    uint32_t CheckParam(CpuKernelContext& ctx);
    template <typename T>
    uint32_t DoCompute(CpuKernelContext& ctx);
    template <typename T>
    uint32_t ComputeCollect(CpuKernelContext& ctx);
    template <typename T>
    uint32_t ComputeDistribute(CpuKernelContext& ctx);

    PsaMaskGradAttrs attrs;
};
} // namespace aicpu
#endif
