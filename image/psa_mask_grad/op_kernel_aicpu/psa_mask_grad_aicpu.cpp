/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "psa_mask_grad_aicpu.h"

#include <algorithm>
#include <cstdint>

#include "aicpu/cv_aicpu_register.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kPsaMaskGrad = "PSAMaskGrad";

constexpr uint32_t kInputs = 1;
constexpr uint32_t kOutputs = 1;
constexpr int64_t kMinCoreNum = 1;
constexpr int64_t kReservedCoreNum = 2;
constexpr int64_t kParallelNum = 500000;
constexpr int64_t kPsaTypeCollect = 0;
constexpr int64_t kZero = 0;

// 将 task id 拆成 batch、feature 行、feature 列三个下标
bool SplitTaskId(int64_t taskId, int64_t perFeatureNum, int64_t wFeature, int64_t& n, int64_t& h, int64_t& w)
{
    if (perFeatureNum == 0) {
        KERNEL_LOG_ERROR("[%s] per feature num must not be 0.", kPsaMaskGrad);
        return false;
    }
    n = taskId / perFeatureNum;
    const int64_t tailNum = taskId - n * perFeatureNum;
    if (wFeature == 0) {
        KERNEL_LOG_ERROR("[%s] feature width must not be 0.", kPsaMaskGrad);
        return false;
    }
    h = tailNum / wFeature;
    w = tailNum % wFeature;
    return true;
}
} // namespace

namespace aicpu {
uint32_t PsaMaskGradCpuKernel::CheckParam(CpuKernelContext& ctx)
{
    Tensor* yGrad = ctx.Input(0);
    KERNEL_CHECK_NULLPTR(yGrad, KERNEL_STATUS_PARAM_INVALID, "[%s] get input y_grad failed.", kPsaMaskGrad);
    KERNEL_CHECK_NULLPTR(yGrad->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get input y_grad data failed.",
                         kPsaMaskGrad);
    Tensor* xGrad = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(xGrad, KERNEL_STATUS_PARAM_INVALID, "[%s] get output x_grad failed.", kPsaMaskGrad);
    KERNEL_CHECK_NULLPTR(xGrad->GetData(), KERNEL_STATUS_PARAM_INVALID, "[%s] get output x_grad data failed.",
                         kPsaMaskGrad);

    // y_grad 与 x_grad 的数据类型必须一致
    KERNEL_CHECK_FALSE(yGrad->GetDataType() == xGrad->GetDataType(), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] data type of y_grad and x_grad requires same, but got [%s] and [%s].", kPsaMaskGrad,
                       DTypeStr(yGrad->GetDataType()).c_str(), DTypeStr(xGrad->GetDataType()).c_str());

    AttrValue* attrPsaType = ctx.GetAttr("psa_type");
    KERNEL_CHECK_NULLPTR(attrPsaType, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr psa_type failed.", kPsaMaskGrad);
    AttrValue* attrNum = ctx.GetAttr("num");
    KERNEL_CHECK_NULLPTR(attrNum, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr num failed.", kPsaMaskGrad);
    AttrValue* attrHFeature = ctx.GetAttr("h_feature");
    KERNEL_CHECK_NULLPTR(attrHFeature, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr h_feature failed.", kPsaMaskGrad);
    AttrValue* attrWFeature = ctx.GetAttr("w_feature");
    KERNEL_CHECK_NULLPTR(attrWFeature, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr w_feature failed.", kPsaMaskGrad);
    AttrValue* attrHMask = ctx.GetAttr("h_mask");
    KERNEL_CHECK_NULLPTR(attrHMask, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr h_mask failed.", kPsaMaskGrad);
    AttrValue* attrWMask = ctx.GetAttr("w_mask");
    KERNEL_CHECK_NULLPTR(attrWMask, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr w_mask failed.", kPsaMaskGrad);
    AttrValue* attrHalfHMask = ctx.GetAttr("half_h_mask");
    KERNEL_CHECK_NULLPTR(attrHalfHMask, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr half_h_mask failed.", kPsaMaskGrad);
    AttrValue* attrHalfWMask = ctx.GetAttr("half_w_mask");
    KERNEL_CHECK_NULLPTR(attrHalfWMask, KERNEL_STATUS_PARAM_INVALID, "[%s] get attr half_w_mask failed.", kPsaMaskGrad);

    attrs.psaType = attrPsaType->GetInt();
    attrs.num = attrNum->GetInt();
    attrs.hFeature = attrHFeature->GetInt();
    attrs.wFeature = attrWFeature->GetInt();
    attrs.hMask = attrHMask->GetInt();
    attrs.wMask = attrWMask->GetInt();
    attrs.halfHMask = attrHalfHMask->GetInt();
    attrs.halfWMask = attrHalfWMask->GetInt();

    KERNEL_CHECK_FALSE(attrs.hFeature > 0 && attrs.wFeature > 0, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] h_feature and w_feature must be greater than 0, but got [%ld] and [%ld].", kPsaMaskGrad,
                       attrs.hFeature, attrs.wFeature);

    attrs.perFeatureNum = attrs.hFeature * attrs.wFeature;
    attrs.perBatchMaskNum = attrs.hMask * attrs.wMask * attrs.perFeatureNum;
    attrs.perBatchOutputNum = attrs.perFeatureNum * attrs.perFeatureNum;
    attrs.totalNum = attrs.num * attrs.perBatchMaskNum;
    attrs.taskNum = attrs.num * attrs.perFeatureNum;

    // y_grad 需容纳完整的 feature 数据，x_grad 需容纳完整的 mask 数据
    const int64_t inputNum = attrs.num * attrs.perBatchOutputNum;
    KERNEL_CHECK_FALSE(yGrad->NumElements() >= inputNum, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] input y_grad element num [%ld] is less than [%ld].", kPsaMaskGrad, yGrad->NumElements(),
                       inputNum);
    KERNEL_CHECK_FALSE(xGrad->NumElements() >= attrs.totalNum, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] output x_grad element num [%ld] is less than [%ld].", kPsaMaskGrad, xGrad->NumElements(),
                       attrs.totalNum);

    const int64_t coreNum = std::min(
        std::max(kMinCoreNum, static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx)) - kReservedCoreNum), attrs.taskNum);
    if (coreNum == 0) {
        KERNEL_LOG_ERROR("[%s] core num must not be 0.", kPsaMaskGrad);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    attrs.perUnitSize = attrs.taskNum / coreNum;
    attrs.computeByOneKernel = attrs.totalNum < kParallelNum;
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PsaMaskGradCpuKernel::ComputeCollect(CpuKernelContext& ctx)
{
    T* yGrad = static_cast<T*>(ctx.Input(0)->GetData());
    T* xGrad = static_cast<T*>(ctx.Output(0)->GetData());

    auto workCollect = [&](int64_t start, int64_t end) {
        for (int64_t taskId = start; taskId < end; ++taskId) {
            int64_t n = 0;
            int64_t h = 0;
            int64_t w = 0;
            if (!SplitTaskId(taskId, attrs.perFeatureNum, attrs.wFeature, n, h, w)) {
                continue;
            }
            const int64_t hGap = h - attrs.halfHMask;
            const int64_t wGap = w - attrs.halfWMask;
            const int64_t passedW = h * attrs.wFeature + w;
            const int64_t xIdxTemp = n * attrs.perBatchMaskNum + passedW;
            const int64_t yIdxTemp = n * attrs.perBatchOutputNum + passedW;

            const int64_t hStart = std::max(kZero, -hGap);
            const int64_t hEnd = std::min(attrs.hMask, attrs.hFeature - hGap);
            const int64_t wStart = std::max(kZero, -wGap);
            const int64_t wEnd = std::min(attrs.wMask, attrs.wFeature - wGap);
            for (int64_t hIdx = hStart; hIdx < hEnd; ++hIdx) {
                const int64_t passedMaskRowNum = hIdx * attrs.wMask;
                const int64_t passedOutputNum = (hIdx + hGap) * attrs.wFeature + wGap;
                const int64_t offsetY = passedOutputNum * attrs.perFeatureNum + yIdxTemp;
                const int64_t offsetX = passedMaskRowNum * attrs.perFeatureNum + xIdxTemp;
                for (int64_t wIdx = wStart; wIdx < wEnd; ++wIdx) {
                    xGrad[offsetX + wIdx * attrs.perFeatureNum] = yGrad[offsetY + wIdx * attrs.perFeatureNum];
                }
            }
        }
    };

    if (attrs.computeByOneKernel) {
        workCollect(0, attrs.taskNum);
        return KERNEL_STATUS_OK;
    }
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, attrs.taskNum, attrs.perUnitSize, workCollect),
                        "[%s] parallel compute collect mode failed.", kPsaMaskGrad);
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PsaMaskGradCpuKernel::ComputeDistribute(CpuKernelContext& ctx)
{
    T* yGrad = static_cast<T*>(ctx.Input(0)->GetData());
    T* xGrad = static_cast<T*>(ctx.Output(0)->GetData());

    auto workDistribute = [&](int64_t start, int64_t end) {
        for (int64_t taskId = start; taskId < end; ++taskId) {
            int64_t n = 0;
            int64_t h = 0;
            int64_t w = 0;
            if (!SplitTaskId(taskId, attrs.perFeatureNum, attrs.wFeature, n, h, w)) {
                continue;
            }
            const int64_t hGap = h - attrs.halfHMask;
            const int64_t wGap = w - attrs.halfWMask;
            const int64_t passedW = h * attrs.wFeature + w;
            const int64_t xIdxTemp = n * attrs.perBatchMaskNum + passedW;
            const int64_t yIdxTemp = n * attrs.perBatchOutputNum + passedW * attrs.perFeatureNum;

            const int64_t hStart = std::max(kZero, -hGap);
            const int64_t hEnd = std::min(attrs.hMask, attrs.hFeature - hGap);
            const int64_t wStart = std::max(kZero, -wGap);
            const int64_t wEnd = std::min(attrs.wMask, attrs.wFeature - wGap);
            for (int64_t hIdx = hStart; hIdx < hEnd; ++hIdx) {
                const int64_t passedMaskRowNum = hIdx * attrs.wMask;
                const int64_t passedOutputNum = yIdxTemp + (hIdx + hGap) * attrs.wFeature + wGap;
                const int64_t offset = passedMaskRowNum * attrs.perFeatureNum + xIdxTemp;
                for (int64_t wIdx = wStart; wIdx < wEnd; ++wIdx) {
                    xGrad[offset + wIdx * attrs.perFeatureNum] = yGrad[passedOutputNum + wIdx];
                }
            }
        }
    };

    if (attrs.computeByOneKernel) {
        workDistribute(0, attrs.taskNum);
        return KERNEL_STATUS_OK;
    }
    KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, attrs.taskNum, attrs.perUnitSize, workDistribute),
                        "[%s] parallel compute distribute mode failed.", kPsaMaskGrad);
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PsaMaskGradCpuKernel::DoCompute(CpuKernelContext& ctx)
{
    if (attrs.psaType == kPsaTypeCollect) {
        return ComputeCollect<T>(ctx);
    }
    return ComputeDistribute<T>(ctx);
}

uint32_t PsaMaskGradCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputs, kOutputs), "[%s] check input and output number failed.",
                        kPsaMaskGrad);
    KERNEL_HANDLE_ERROR(CheckParam(ctx), "[%s] check params failed.", kPsaMaskGrad);

    const DataType dataType = ctx.Input(0)->GetDataType();
    uint32_t ret = KERNEL_STATUS_OK;
    switch (dataType) {
        case DT_FLOAT16:
            ret = DoCompute<Eigen::half>(ctx);
            break;
        case DT_FLOAT:
            ret = DoCompute<float>(ctx);
            break;
        case DT_DOUBLE:
            ret = DoCompute<double>(ctx);
            break;
        case DT_INT8:
            ret = DoCompute<int8_t>(ctx);
            break;
        case DT_INT16:
            ret = DoCompute<int16_t>(ctx);
            break;
        case DT_INT32:
            ret = DoCompute<int32_t>(ctx);
            break;
        case DT_INT64:
            ret = DoCompute<int64_t>(ctx);
            break;
        case DT_UINT8:
            ret = DoCompute<uint8_t>(ctx);
            break;
        case DT_UINT16:
            ret = DoCompute<uint16_t>(ctx);
            break;
        case DT_UINT32:
            ret = DoCompute<uint32_t>(ctx);
            break;
        case DT_UINT64:
            ret = DoCompute<uint64_t>(ctx);
            break;
        default:
            KERNEL_LOG_ERROR("[%s] data type of y_grad is not supported, got [%s].", kPsaMaskGrad,
                             DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (ret != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("[%s] kernel compute failed with data type [%s].", kPsaMaskGrad, DTypeStr(dataType).c_str());
    }
    return ret;
}

OPS_CV_REGISTER_CPU_KERNELV2(kPsaMaskGrad, PsaMaskGradCpuKernel);
} // namespace aicpu
