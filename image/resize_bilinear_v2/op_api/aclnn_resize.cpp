/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_resize.cpp
 * \brief aclnn_resize
 */

#include "aclnn_resize.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "op_api/aclnn_check.h"

#include <cmath>

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transdata.h"
#include "image/resize_nearest_neighbor_v2/op_api/resize_nearest_neighbor_v2.h"
#include "resize_bilinear_v2.h"
#include "acl/acl.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t NCHW_DIM_NUM = 4;

static constexpr size_t DIM_BATCH_NCHW = 0;
static constexpr size_t DIM_CHANNEL_NCHW = 1;
static constexpr size_t DIM_HEIGHT_NCHW = 2;
static constexpr size_t DIM_WIDTH_NCHW = 3;
static constexpr size_t DIM_BATCH_NHWC = 0;
static constexpr size_t DIM_HEIGHT_NHWC = 1;
static constexpr size_t DIM_WIDTH_NHWC = 2;
static constexpr size_t DIM_CHANNEL_NHWC = 3;
static constexpr size_t SCALES_SIZE = 2;
static constexpr double EPSILON = 1e-5;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_DATA = {op::DataType::DT_FLOAT16,
                                                                            op::DataType::DT_FLOAT};

// 950/960（RegBase）路径支持 BF16，910B 系列内置二进制不支持
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_DATA_REGBASE = {
    op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, op::DataType::DT_BF16};

static inline bool IsBf16SupportedSoc(const NpuArch curArch) { return IsRegBase(curArch); }

static bool CheckScalesSize(const aclFloatArray* scales)
{
    uint64_t size = 0;
    auto ret = aclGetFloatArraySize(scales, &size);
    if (ret != 0 || size != NCHW_DIM_NUM) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "aclGetFloatArraySize error, ret=%lu, size=%lu, NCHW_DIM_NUM=%zu.",
                static_cast<uint64_t>(ret), size, NCHW_DIM_NUM);
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* self, const aclTensor* out)
{
    auto selfShape = self->GetViewShape();
    auto outShape = out->GetViewShape();
    if (selfShape.GetDimNum() != NCHW_DIM_NUM || outShape.GetDimNum() != NCHW_DIM_NUM) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "The selfShape and outShape must be 4D, but selfShape dim num is %zu, outShape dim num is %zu.",
                selfShape.GetDimNum(), outShape.GetDimNum());
        return false;
    }

    // API定义不支持空Tensor，N/C/H/W任一维为0即拒绝
    for (size_t i = 0; i < NCHW_DIM_NUM; i++) {
        if (selfShape.GetDim(i) <= 0 || outShape.GetDim(i) <= 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "The dim of self or out must be greater than 0, self dim[%zu]=%ld, out dim[%zu]=%ld.", i,
                    selfShape.GetDim(i), i, outShape.GetDim(i));
            return false;
        }
    }

    return true;
}

static bool CheckInputElement(const aclTensor* self, const aclFloatArray* scales, const aclTensor* out, bool extendFlag)
{
    auto selfShape = self->GetViewShape();
    auto outShape = out->GetViewShape();

    size_t dimBatch = DIM_BATCH_NCHW;
    size_t dimChannel = DIM_CHANNEL_NCHW;
    size_t dimHeight = DIM_HEIGHT_NCHW;
    size_t dimWidth = DIM_WIDTH_NCHW;

    if (extendFlag && self->GetStorageFormat() == op::Format::FORMAT_NHWC) {
        dimBatch = DIM_BATCH_NHWC;
        dimChannel = DIM_CHANNEL_NHWC;
        dimHeight = DIM_HEIGHT_NHWC;
        dimWidth = DIM_WIDTH_NHWC;
    }

    if (selfShape.GetDim(dimBatch) != outShape.GetDim(dimBatch) ||
        selfShape.GetDim(dimChannel) != outShape.GetDim(dimChannel)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "The dim of batch or channel is not matched, self[N=%ld, C=%ld], out[N=%ld, C=%ld].",
                selfShape.GetDim(dimBatch), selfShape.GetDim(dimChannel), outShape.GetDim(dimBatch),
                outShape.GetDim(dimChannel));
        return false;
    }

    if (extendFlag) {
        int64_t dstDimHeightMax = static_cast<int64_t>(static_cast<double>(selfShape.GetDim(dimHeight)) *
                                                       (static_cast<double>((*scales)[dimHeight]) + EPSILON));
        int64_t dstDimHeightMin = static_cast<int64_t>(static_cast<double>(selfShape.GetDim(dimHeight)) *
                                                       (static_cast<double>((*scales)[dimHeight]) - EPSILON));
        if ((outShape.GetDim(dimHeight) < dstDimHeightMin) || (outShape.GetDim(dimHeight) > dstDimHeightMax)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "The dim of height is not matched, out height[%ld] is out of range [%ld, %ld].",
                    outShape.GetDim(dimHeight), dstDimHeightMin, dstDimHeightMax);
            return false;
        }

        int64_t dstDimWidthMax = static_cast<int64_t>(static_cast<double>(selfShape.GetDim(dimWidth)) *
                                                      (static_cast<double>((*scales)[dimWidth]) + EPSILON));
        int64_t dstDimWidthMin = static_cast<int64_t>(static_cast<double>(selfShape.GetDim(dimWidth)) *
                                                      (static_cast<double>((*scales)[dimWidth]) - EPSILON));
        if ((outShape.GetDim(dimWidth) < dstDimWidthMin) || (outShape.GetDim(dimWidth) > dstDimWidthMax)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "The dim of width is not matched, out width[%ld] is out of range [%ld, %ld].",
                    outShape.GetDim(dimWidth), dstDimWidthMin, dstDimWidthMax);
            return false;
        }
    }

    return true;
}

static bool CheckNotNull(const aclTensor* self, const aclFloatArray* scales, const char* mode, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(scales, return false);
    OP_CHECK_NULL(out, return false);
    if (mode == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "mode is null, please check input arguments");
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* out, bool extendFlag, NpuArch curArch)
{
    if (extendFlag) {
        OP_CHECK_DTYPE_NOT_SUPPORT(
            self, IsBf16SupportedSoc(curArch) ? DTYPE_SUPPORT_LIST_DATA_REGBASE : DTYPE_SUPPORT_LIST_DATA,
            return false);
    } else {
        OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST_DATA, return false);
    }
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
    return true;
}

static bool CheckModeStr(const char* mode)
{
    if (strcmp(mode, "nearest") == 0 || strcmp(mode, "bilinear") == 0) {
        return true;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckModeStr failed, mode:%s, allowed values are nearest and bilinear.", mode);
    return false;
}

static bool CheckFormat(const aclTensor* self, const aclTensor* out, bool extendFlag)
{
    if (extendFlag) {
        auto xFormat = self->GetStorageFormat();
        auto yFormat = out->GetStorageFormat();
        if (xFormat != yFormat) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "The format of self and out must be same, but self format is %s, out format is %s.",
                    op::ToString(xFormat).GetString(), op::ToString(yFormat).GetString());
            return false;
        }

        if (xFormat != op::Format::FORMAT_NCHW && xFormat != op::Format::FORMAT_NHWC) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The format of self must be NCHW or NHWC, but got %s.",
                    op::ToString(xFormat).GetString());
            return false;
        }

        return true;
    }

    if (self->GetStorageFormat() != op::Format::FORMAT_NCHW || out->GetStorageFormat() != op::Format::FORMAT_NCHW) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The storage format of self(%s) or out(%s) must be NCHW.",
                op::ToString(self->GetStorageFormat()).GetString(), op::ToString(out->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclFloatArray* scales, const char* mode,
                               const aclTensor* out, bool extendFlag, NpuArch curArch)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, scales, mode, out), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 检查scales长度是否为4，必须先于任何scales元素访问，避免越界读
    CHECK_RET(CheckScalesSize(scales), ACLNN_ERR_PARAM_INVALID);
    // 3. 检查mode是否支持
    CHECK_RET(CheckModeStr(mode), ACLNN_ERR_PARAM_INVALID);
    // 4. 检查参数的数据类型是否符合预期
    CHECK_RET(CheckDtypeValid(self, out, extendFlag, curArch), ACLNN_ERR_PARAM_INVALID);
    // 5. 检查输入格式是否为NCHW
    CHECK_RET(CheckFormat(self, out, extendFlag), ACLNN_ERR_PARAM_INVALID);
    // 6. 检查输入元素是否合法
    CHECK_RET(CheckInputElement(self, scales, out, extendFlag), ACLNN_ERR_PARAM_INVALID);
    // 7. 检查输入tensor的shape
    CHECK_RET(CheckShape(self, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static const aclTensor* CreateSizesV35(const aclTensor* out, aclOpExecutor* executor)
{
    auto outShape = op::ToShapeVector(out->GetViewShape());
    const aclIntArray* arr = executor->AllocIntArray(outShape.data(), outShape.size());
    auto sizes = executor->ConvertToTensor(arr, op::ToOpDataType(ACL_INT32));
    return sizes;
}

static const aclTensor* CreateSizesRegBase(const aclTensor* out, aclOpExecutor* executor)
{
    auto outShape = out->GetViewShape();
    std::vector<int64_t> sizesList(SCALES_SIZE);
    auto outFormat = out->GetStorageFormat();
    if (outFormat == op::Format::FORMAT_NCHW) {
        sizesList[0] = outShape.GetDim(DIM_HEIGHT_NCHW);
        sizesList[1] = outShape.GetDim(DIM_WIDTH_NCHW);
    } else {
        sizesList[0] = outShape.GetDim(DIM_HEIGHT_NHWC);
        sizesList[1] = outShape.GetDim(DIM_WIDTH_NHWC);
    }
    const aclIntArray* arr = executor->AllocIntArray(sizesList.data(), sizesList.size());
    auto sizes = executor->ConvertToTensor(arr, op::ToOpDataType(ACL_INT32));
    return sizes;
}

static bool GetExtendPathFlag()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (IsRegBase(curArch) || curArch == NpuArch::DAV_2201 || curArch == NpuArch::DAV_1001 ||
        curArch == NpuArch::DAV_2002) {
        return true;
    }
    return false;
}

aclnnStatus aclnnResizeGetWorkspaceSize(const aclTensor* self, const aclFloatArray* scales, const char* mode,
                                        aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnResize, DFX_IN(self, scales, mode), DFX_OUT(out));
    // 参数检查
    bool extendFlag = GetExtendPathFlag();
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();

    auto ret = CheckParams(self, scales, mode, out, extendFlag, curArch);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto outContiguous = l0op::Contiguous(out, uniqueExecutor.get());
    CHECK_RET(outContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (extendFlag && IsRegBase()) {
        auto sizes = CreateSizesRegBase(outContiguous, uniqueExecutor.get());
        CHECK_RET(sizes != nullptr, ACLNN_ERR_INNER_NULLPTR);
        // 不必转到5HD，直接执行L0算子 带scales参数
        const aclTensor* resizeRet = nullptr;
        if (strcmp(mode, "nearest") == 0) {
            resizeRet = l0op::ResizeNearestNeighborV2(selfContiguous, sizes, nullptr, false, false, outContiguous,
                                                      uniqueExecutor.get());
        } else {
            resizeRet = l0op::ResizeBilinearV2With4d(selfContiguous, sizes, false, nullptr, outContiguous,
                                                     uniqueExecutor.get());
        }
        CHECK_RET(resizeRet != nullptr, ACLNN_ERR_INNER_NULLPTR);

        // 将计算结果拷贝到输出输出上
        auto viewCopyResult = l0op::ViewCopy(resizeRet, out, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        auto sizes = CreateSizesV35(out, uniqueExecutor.get());
        CHECK_RET(sizes != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto selfData = l0op::TransDataSpecial(selfContiguous, Format::FORMAT_NC1HWC0, 0, uniqueExecutor.get());
        CHECK_RET(selfData != nullptr, ACLNN_ERR_INNER_NULLPTR);

        auto outData = l0op::TransDataSpecial(outContiguous, Format::FORMAT_NC1HWC0, 0, uniqueExecutor.get());
        CHECK_RET(outData != nullptr, ACLNN_ERR_INNER_NULLPTR);

        // 执行L0算子
        const aclTensor* resizeRet = nullptr;
        if (strcmp(mode, "nearest") == 0) {
            resizeRet = l0op::ResizeNearestNeighborV2(selfData, sizes, nullptr, false, false, outData,
                                                      uniqueExecutor.get());
        } else if (strcmp(mode, "bilinear") == 0) {
            resizeRet = l0op::ResizeBilinearV2(selfData, sizes, false, outData, uniqueExecutor.get());
        }

        CHECK_RET(resizeRet != nullptr, ACLNN_ERR_INNER_NULLPTR);

        // 输出转NCHW
        auto outRet = l0op::TransData(resizeRet, self->GetStorageFormat(), 0, uniqueExecutor.get());
        CHECK_RET(outRet != nullptr, ACLNN_ERR_INNER_NULLPTR);
        // 将计算结果拷贝到输出输出上
        auto viewCopyResult = l0op::ViewCopy(outRet, out, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnResize(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnResize);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
