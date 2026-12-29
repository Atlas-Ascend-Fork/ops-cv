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
 * \file roi_pooling_with_arg_max_aicpu.h
 * \brief
 */
#ifndef ROI_POOLING_WITH_ARG_MAX_AICPU_H
#define ROI_POOLING_WITH_ARG_MAX_AICPU_H

#include "cpu_kernel.h"

namespace aicpu {
template <typename T>
struct RoiPoolArgs {
    const T* x;
    const T* rois;
    int32_t pooledH;
    int32_t pooledW;
    float spatialScaleH;
    float spatialScaleW;
    int32_t channels;
    T* y;
    int32_t* argmax;
};

class RoiPoolingWithArgMaxCpuKernel : public CpuKernel {
public:
    RoiPoolingWithArgMaxCpuKernel() = default;
    ~RoiPoolingWithArgMaxCpuKernel() override = default;

protected:
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t GetInputAndCheck(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoCompute(CpuKernelContext& ctx);

    template <typename T>
    void RoiPoolingWithArgMaxComputeCpu(const CpuKernelContext& ctx, int64_t start, int64_t end, RoiPoolArgs<T>& args);
};
} // namespace aicpu
#endif
