/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CV_IMAGE_MIN_AREA_POLYGONS_AICPU_H
#define OPS_CV_IMAGE_MIN_AREA_POLYGONS_AICPU_H

#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "log.h"
#include "securec.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
class MinAreaPolygonsCpuKernel : public CpuKernel {
public:
    ~MinAreaPolygonsCpuKernel() = default;
    MinAreaPolygonsCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    struct Point {
        float x;
        float y;
    };

    float Cross(const Point& o, const Point& a, const Point& b);

    float Dis(const Point& a, const Point& b);

    void Swap1(Point* a, Point* b);

    uint32_t CheckTensorShape(Tensor* x);

    void GetMinBox(float* minbox, int32_t nPoints, const float* uniqueAngles, int32_t nUnique,
                   const float (*convexPoints)[20]);

    void MinBoundingRect(Point* ps, int32_t nPoints, float* minbox);

    int32_t JarvisPoints(Point* inPoly, int32_t& nPoly, int32_t maxIndex, Point pMax);

    void Jarvis(Point* inPoly, int32_t& nPoly);

    template <typename T>
    void Findminbox(const T* const p, T* minpoints);

    template <typename T>
    uint32_t DoCompute(CpuKernelContext& ctx);
};
} // namespace aicpu
#endif
