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
 * \file roi_pooling_with_arg_max_aicpu.cpp
 * \brief
 */
#include "roi_pooling_with_arg_max_aicpu.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/kernel_util.h"
#include "Eigen/Core"

namespace {
const char* const kRoiPoolingWithArgMax = "RoiPoolingWithArgMax";

constexpr uint32_t kRoisInputIndex = 1;
constexpr uint32_t kArgmaxOutputIndex = 1;

constexpr int64_t kRoiCoordinateNum = 5;

constexpr int64_t kXDimNum = 4;
constexpr int64_t kRoisDimNum = 2;

constexpr int64_t kBatchAxis = 0;
constexpr int64_t kChannelAxis = 1;
constexpr int64_t kHeightAxis = 2;
constexpr int64_t kWidthAxis = 3;

constexpr int64_t kRoiCoordinateAxis = 1;

// ROI 坐标在 rois 张量中的偏移：[batch_idx, x1, y1, x2, y2]
constexpr int64_t kRoiBatchIndex = 0;
constexpr int64_t kRoiX1Index = 1;
constexpr int64_t kRoiY1Index = 2;
constexpr int64_t kRoiX2Index = 3;
constexpr int64_t kRoiY2Index = 4;

template <typename T>
bool IsRoiBatchIndexValid(const T* rois, int64_t roiNum, int64_t batch)
{
    for (int64_t i = 0; i < roiNum; ++i) {
        const int64_t roiBatchIndex = static_cast<int64_t>(rois[i * kRoiCoordinateNum + kRoiBatchIndex]);
        if (roiBatchIndex < 0 || roiBatchIndex >= batch) {
            KERNEL_LOG_ERROR("roi_batch_index of roi[%ld] is [%ld], which should be in range [0, %ld).", i,
                             roiBatchIndex, batch);
            return false;
        }
    }
    return true;
}
} // namespace

namespace aicpu {
uint32_t RoiPoolingWithArgMaxCpuKernel::Compute(CpuKernelContext& ctx)
{
    uint32_t res = GetInputAndCheck(ctx);
    if (res != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("RoiPoolingWithArgMax kernel GetInputAndCheck failed, KernelStatus is [%u]", res);
        return res;
    }
    DataType dataType = ctx.Input(0)->GetDataType();
    switch (dataType) {
        case DT_FLOAT16:
            KERNEL_LOG_DEBUG("RoiPoolingWithArgMax Compute DT_FLOAT16");
            res = DoCompute<Eigen::half>(ctx);
            break;
        case DT_FLOAT:
            KERNEL_LOG_DEBUG("RoiPoolingWithArgMax Compute DT_FLOAT");
            res = DoCompute<float>(ctx);
            break;
        default:
            KERNEL_LOG_ERROR("RoiPoolingWithArgMax input x only support type[DT_FLOAT16, DT_FLOAT], but got type[%s]",
                             DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (res != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("RoiPoolingWithArgMax kernel compute failed, KernelStatus is [%u]", res);
        return res;
    }
    return KERNEL_STATUS_OK;
}

uint32_t RoiPoolingWithArgMaxCpuKernel::GetInputAndCheck(CpuKernelContext& ctx)
{
    KERNEL_LOG_DEBUG("RoiPoolingWithArgMax GetInputAndCheck begin.");
    KERNEL_CHECK_NULLPTR(ctx.Input(0), KERNEL_STATUS_PARAM_INVALID, "Get input[0], name[x] failed");
    KERNEL_CHECK_NULLPTR(ctx.Input(kRoisInputIndex), KERNEL_STATUS_PARAM_INVALID, "Get input[1], name[rois] failed");
    KERNEL_CHECK_NULLPTR(ctx.Output(0), KERNEL_STATUS_PARAM_INVALID, "Get output[0], name[y] failed");
    KERNEL_CHECK_NULLPTR(ctx.Output(kArgmaxOutputIndex), KERNEL_STATUS_PARAM_INVALID,
                         "Get output[1], name[argmax] failed");

    auto xShape = ctx.Input(0)->GetTensorShape();
    auto roisShape = ctx.Input(kRoisInputIndex)->GetTensorShape();
    KERNEL_CHECK_NULLPTR(xShape, KERNEL_STATUS_PARAM_INVALID, "Get input[0], name[x] shape failed");
    KERNEL_CHECK_NULLPTR(roisShape, KERNEL_STATUS_PARAM_INVALID, "Get input[1], name[rois] shape failed");

    KERNEL_CHECK_FALSE(xShape->GetDims() == kXDimNum && roisShape->GetDims() == kRoisDimNum,
                       KERNEL_STATUS_PARAM_INVALID,
                       "dims of x should be [%ld], dims of rois should be [%ld], but got [%d], [%d].", kXDimNum,
                       kRoisDimNum, xShape->GetDims(), roisShape->GetDims());
    KERNEL_CHECK_FALSE(roisShape->GetDimSize(kRoiCoordinateAxis) == kRoiCoordinateNum, KERNEL_STATUS_PARAM_INVALID,
                       "second dim of rois should be [%ld], but got [%ld].", kRoiCoordinateNum,
                       roisShape->GetDimSize(kRoiCoordinateAxis));
    for (int64_t i = 0; i < kXDimNum; ++i) {
        KERNEL_CHECK_FALSE(xShape->GetDimSize(i) > 0, KERNEL_STATUS_PARAM_INVALID,
                           "each dim of x should be positive, but dim[%ld] of x is [%ld].", i, xShape->GetDimSize(i));
    }
    KERNEL_CHECK_FALSE(roisShape->GetDimSize(kBatchAxis) > 0, KERNEL_STATUS_PARAM_INVALID,
                       "first dim of rois should be positive, but got [%ld].", roisShape->GetDimSize(kBatchAxis));

    const int64_t batch = xShape->GetDimSize(kBatchAxis);
    const int64_t roiNum = roisShape->GetDimSize(kBatchAxis);
    const void* roisData = ctx.Input(kRoisInputIndex)->GetData();
    switch (ctx.Input(kRoisInputIndex)->GetDataType()) {
        case DT_FLOAT16:
            KERNEL_CHECK_FALSE(IsRoiBatchIndexValid(reinterpret_cast<const Eigen::half*>(roisData), roiNum, batch),
                               KERNEL_STATUS_PARAM_INVALID, "roi_batch_index of rois is out of range [0, %ld).", batch);
            break;
        case DT_FLOAT:
            KERNEL_CHECK_FALSE(IsRoiBatchIndexValid(reinterpret_cast<const float*>(roisData), roiNum, batch),
                               KERNEL_STATUS_PARAM_INVALID, "roi_batch_index of rois is out of range [0, %ld).", batch);
            break;
        default:
            // 不支持的 dtype 在 Compute 中统一报错
            break;
    }

    KERNEL_CHECK_NULLPTR(ctx.GetAttr("pooled_h"), KERNEL_STATUS_PARAM_INVALID, "Get attr, name[pooled_h] failed");
    KERNEL_CHECK_NULLPTR(ctx.GetAttr("pooled_w"), KERNEL_STATUS_PARAM_INVALID, "Get attr, name[pooled_w] failed");
    KERNEL_CHECK_NULLPTR(ctx.GetAttr("spatial_scale_h"), KERNEL_STATUS_PARAM_INVALID,
                         "Get attr, name[spatial_scale_h] failed");
    KERNEL_CHECK_NULLPTR(ctx.GetAttr("spatial_scale_w"), KERNEL_STATUS_PARAM_INVALID,
                         "Get attr, name[spatial_scale_w] failed");
    KERNEL_CHECK_NULLPTR(ctx.GetAttr("pool_channel"), KERNEL_STATUS_PARAM_INVALID,
                         "Get attr, name[pool_channel] failed");

    return KERNEL_STATUS_OK;
}

template <typename T>
void RoiPoolingWithArgMaxCpuKernel::RoiPoolingWithArgMaxComputeCpu(const CpuKernelContext& ctx, int64_t start,
                                                                   int64_t end, RoiPoolArgs<T>& args)
{
    const auto xShape = ctx.Input(0)->GetTensorShape();
    const int64_t channels = xShape->GetDimSize(kChannelAxis);
    const int64_t height = xShape->GetDimSize(kHeightAxis);
    const int64_t width = xShape->GetDimSize(kWidthAxis);
    for (int64_t index = start; index < end; ++index) {
        // calculate the index of current roi
        int64_t pw = index % args.pooledW;
        int64_t ph = (index / args.pooledW) % args.pooledH;
        int64_t c = (index / args.pooledW / args.pooledH) % channels;
        int64_t n = index / args.pooledW / args.pooledH / channels;

        const T* offsetRois = args.rois + n * kRoiCoordinateNum;
        int64_t roiBatchIndex = static_cast<int64_t>(offsetRois[kRoiBatchIndex]);
        const T offsetNumber = static_cast<T>(1.0);
        // calculate the roi region on feature maps
        float roiX1 = static_cast<float>(offsetRois[kRoiX1Index]) * args.spatialScaleW;
        float roiY1 = static_cast<float>(offsetRois[kRoiY1Index]) * args.spatialScaleH;
        float roiX2 = static_cast<float>(offsetRois[kRoiX2Index] + offsetNumber) * args.spatialScaleW;
        float roiY2 = static_cast<float>(offsetRois[kRoiY2Index] + offsetNumber) * args.spatialScaleH;

        // roi 宽或高不为正时，该 roi 的输出置 0、argmax 置 -1
        float roiW = roiX2 - roiX1;
        float roiH = roiY2 - roiY1;
        if (roiW <= 0 || roiH <= 0) {
            args.y[index] = static_cast<T>(0.0);
            if (args.argmax != nullptr) {
                args.argmax[index] = -1;
            }
            continue;
        }

        float binSizeW = roiW / static_cast<float>(args.pooledW);
        float binSizeH = roiH / static_cast<float>(args.pooledH);

        // the corresponding bin region
        int64_t binX1 = static_cast<int64_t>(std::floor(static_cast<float>(pw) * binSizeW + roiX1));
        int64_t binY1 = static_cast<int64_t>(std::floor(static_cast<float>(ph) * binSizeH + roiY1));
        int64_t binX2 = static_cast<int64_t>(std::ceil(static_cast<float>(pw + 1) * binSizeW + roiX1));
        int64_t binY2 = static_cast<int64_t>(std::ceil(static_cast<float>(ph + 1) * binSizeH + roiY1));

        // add roi offsets and clip to input boundaries
        binX1 = std::min(std::max(binX1, static_cast<int64_t>(0)), width);
        binY1 = std::min(std::max(binY1, static_cast<int64_t>(0)), height);
        binX2 = std::min(std::max(binX2, static_cast<int64_t>(0)), width);
        binY2 = std::min(std::max(binY2, static_cast<int64_t>(0)), height);
        bool isEmpty = (binY2 <= binY1) || (binX2 <= binX1);

        const T* offsetInput = args.x + (roiBatchIndex * channels + c) * height * width;
        // Define an empty pooling region to be zero
        T maxVal = isEmpty ? static_cast<T>(0.0) : std::numeric_limits<T>::lowest();
        // If nothing is pooled, argmax = -1 causes nothing to be backprop'd
        int64_t maxIndex = -1;
        for (int64_t h = binY1; h < binY2; ++h) {
            for (int64_t w = binX1; w < binX2; ++w) {
                int64_t offset = h * width + w;
                if (offsetInput[offset] > maxVal) {
                    maxVal = offsetInput[offset];
                    maxIndex = offset;
                }
            }
        }
        args.y[index] = maxVal;
        if (args.argmax != nullptr) {
            args.argmax[index] = static_cast<int32_t>(maxIndex);
        }
    }
}

template <typename T>
uint32_t RoiPoolingWithArgMaxCpuKernel::DoCompute(CpuKernelContext& ctx)
{
    int64_t roiNum = ctx.Input(kRoisInputIndex)->GetTensorShape()->GetDimSize(kBatchAxis);
    int64_t channels = ctx.Input(0)->GetTensorShape()->GetDimSize(kChannelAxis);
    int64_t pooledH = ctx.GetAttr("pooled_h")->GetInt();
    int64_t pooledW = ctx.GetAttr("pooled_w")->GetInt();
    int64_t outputNum = roiNum * channels * pooledH * pooledW;
    RoiPoolArgs<T> args = {reinterpret_cast<T*>(ctx.Input(0)->GetData()),
                           reinterpret_cast<T*>(ctx.Input(kRoisInputIndex)->GetData()),
                           static_cast<int32_t>(pooledH),
                           static_cast<int32_t>(pooledW),
                           ctx.GetAttr("spatial_scale_h")->GetFloat(),
                           ctx.GetAttr("spatial_scale_w")->GetFloat(),
                           static_cast<int32_t>(channels),
                           reinterpret_cast<T*>(ctx.Output(0)->GetData()),
                           reinterpret_cast<int32_t*>(ctx.Output(kArgmaxOutputIndex)->GetData())};
    if (outputNum == 0) {
        return KERNEL_STATUS_OK;
    }
    auto parallelRoiPool = [&](size_t start, size_t end) {
        RoiPoolingWithArgMaxComputeCpu(ctx, static_cast<int64_t>(start), static_cast<int64_t>(end), args);
    };
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, static_cast<size_t>(outputNum), 1, parallelRoiPool),
                        "RoiPoolingWithArgMaxCpuKernel Compute failed.");
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kRoiPoolingWithArgMax, RoiPoolingWithArgMaxCpuKernel);
} // namespace aicpu
