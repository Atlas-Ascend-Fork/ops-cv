/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn/aclnn_base.h"
#include <cmath>
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#ifndef OP_LOG_LIBOPAPI_ONLY
#define OP_LOG_LIBOPAPI_ONLY
#endif
#include "log/log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "upsample_nearest_exact2d.h"
#include "aclnn_upsample_nearest_exact1d.h"
#include "image/resize_nearest_neighbor_v2/op_api/resize_nearest_neighbor_v2.h"
#include "op_api/aclnn_check.h"
#include "level0/squeeze.h"
#include "level0/unsqueeze.h"
#include "aclnn_kernels/transdata.h"
#include "opdev/platform.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

// 根据API定义，需要列出所能支持的所有dtype
// A2/A3（非 RegBase）支持 uint8
static const std::initializer_list<op::DataType> DTYPE_AICORE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16, op::DataType::DT_UINT8};
// 950（RegBase）不支持 uint8
static const std::initializer_list<op::DataType> DTYPE_AICORE_SUPPORT_LIST_REGBASE = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const int64_t DIM_LIMIT = 3;
static constexpr size_t DIM_ZERO = 0;
static constexpr size_t DIM_ONE = 1;
static constexpr size_t DIM_TWO = 2;
static constexpr size_t EXPECT_SIZE = 1;

static const aclTensor* View3dAs4d(const aclTensor* input, aclOpExecutor* executor)
{
    // NCL or ND -> contigious -> unsqueeze(2) -> reformat -> NCHW
    // contigious
    auto contiguousInput = l0op::Contiguous(input, executor);
    CHECK_RET(contiguousInput != nullptr, nullptr);

    // unsqeeze( 2 )
    const int64_t appendDim[] = {DIM_TWO};
    aclIntArray* dimUnsqueeze = executor->AllocIntArray(appendDim, DIM_ONE);
    CHECK_RET(dimUnsqueeze != nullptr, nullptr);
    auto unsqueezedInput = l0op::UnsqueezeNd(contiguousInput, dimUnsqueeze, executor);
    CHECK_RET(unsqueezedInput != nullptr, nullptr);

    // reformat to NCHW
    auto reformatInput = l0op::ReFormat(unsqueezedInput, op::Format::FORMAT_NCHW);
    CHECK_RET(reformatInput != nullptr, nullptr);

    return reformatInput;
}

static const aclTensor* View4dAs3d(const aclTensor* input, op::Format format, aclOpExecutor* executor)
{
    // NCHW -> squeeze -> reformat -> NCL or ND
    // squeeze out into 3D
    const int64_t removeDim[] = {DIM_TWO};
    aclIntArray* dimSqueeze = executor->AllocIntArray(removeDim, DIM_ONE);
    CHECK_RET(dimSqueeze != nullptr, nullptr);
    auto squeezedInput = l0op::SqueezeNd(input, dimSqueeze, executor);
    CHECK_RET(squeezedInput != nullptr, nullptr);

    // reformat to NCL or ND
    auto reformatInput = l0op::ReFormat(squeezedInput, format);
    CHECK_RET(reformatInput != nullptr, nullptr);

    return reformatInput;
}

static bool CheckNotNull(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(out, return false);
    OP_CHECK_NULL(outputSize, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* out)
{
    // 检查self的数据类型是否在UpsampleNearestExact1d算子的支持列表内（按 SoC 区分：950 不支持 uint8）
    // EZ码细化：dtype 非支持列表由泛化 EZ1001 细化为 EZ0020，校验条件保持不变
    if (IsRegBase()) {
        OP_CHECK(CheckType(self->GetDataType(), DTYPE_AICORE_SUPPORT_LIST_REGBASE),
                 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnUpsampleNearestExact1d", "self",
                                                       op::ToString(self->GetDataType()).GetString(),
                                                       (std::string("dtype should be in support list ") +
                                                        op::ToString(DTYPE_AICORE_SUPPORT_LIST_REGBASE).GetString())
                                                           .c_str()),
                 return false);
    } else {
        OP_CHECK(
            CheckType(self->GetDataType(), DTYPE_AICORE_SUPPORT_LIST),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                "aclnnUpsampleNearestExact1d", "self", op::ToString(self->GetDataType()).GetString(),
                (std::string("dtype should be in support list ") + op::ToString(DTYPE_AICORE_SUPPORT_LIST).GetString())
                    .c_str()),
            return false);
    }
    // 检查self的数据类型是否与out一致（EZ0021：多输入 dtype 关系错误）
    OP_CHECK(self->GetDataType() == out->GetDataType(),
             OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("aclnnUpsampleNearestExact1d", "self,out",
                                                    (std::string(op::ToString(self->GetDataType()).GetString()) + ", " +
                                                     std::string(op::ToString(out->GetDataType()).GetString()))
                                                        .c_str(),
                                                    "dtype of self and out should be equal"),
             return false);
    return true;
}

static bool CheckShape(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out)
{
    size_t outputSizeNum = outputSize->Size();
    // EZ码细化：rank 错误由泛化 EZ1001 细化为 EZ0011，校验条件保持不变
    OP_CHECK(self->GetViewShape().GetDimNum() == DIM_LIMIT,
             OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnUpsampleNearestExact1d", "self",
                                          (std::to_string(self->GetViewShape().GetDimNum()) + "D").c_str(), "3D"),
             return false);
    OP_CHECK(outputSizeNum == EXPECT_SIZE,
             OP_LOGE_FOR_INVALID_LISTSIZE("aclnnUpsampleNearestExact1d", "output_size",
                                          std::to_string(outputSizeNum).c_str(), "1"),
             return false);
    OP_CHECK(out->GetViewShape().GetDimNum() == DIM_LIMIT,
             OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnUpsampleNearestExact1d", "out",
                                          (std::to_string(out->GetViewShape().GetDimNum()) + "D").c_str(), "3D"),
             return false);

    // out 的 shape 应等于 (N, C, outputSize[0])（EZ0010：多输入 shape 关系错误）
    op::Shape inputShape = self->GetViewShape();
    op::Shape expectShape;
    expectShape.AppendDim(inputShape.GetDim(DIM_ZERO));
    expectShape.AppendDim(inputShape.GetDim(DIM_ONE));
    expectShape.AppendDim((*outputSize)[DIM_ZERO]);
    OP_CHECK(out->GetViewShape() == expectShape,
             OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                 "aclnnUpsampleNearestExact1d", "self,out", op::ToString(out->GetViewShape()).GetString(),
                 (std::string("out shape should be same as expected shape ") + op::ToString(expectShape).GetString())
                     .c_str()),
             return false);

    return true;
}

static constexpr double EPSILON = 1e-6;

static bool CheckInputElement(const aclTensor* self, const aclIntArray* outputSize, double scales)
{
    // size 前置检查：本函数按索引访问 outputSize，须先于解引用确认元素个数，
    // 与 CheckShape 中的 outputSize 数量校验保持同一上报方式（错误码分类不变）
    OP_CHECK(outputSize->Size() == EXPECT_SIZE,
             OP_LOGE_FOR_INVALID_LISTSIZE("aclnnUpsampleNearestExact1d", "output_size",
                                          std::to_string(outputSize->Size()).c_str(), "1"),
             return false);

    auto selfShape = self->GetViewShape();
    int64_t outN = selfShape.GetDim(DIM_ZERO);
    int64_t outC = selfShape.GetDim(DIM_ONE);
    int64_t inputL = selfShape.GetDim(DIM_TWO);
    int64_t outL = (*outputSize)[DIM_ZERO];

    // EZ码细化：input 维度 size 校验维持 EZ0015；outputSize 元素值域拆分为独立 EZ0026，校验条件保持不变
    OP_CHECK(outN > 0 && outC > 0 && inputL > 0,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 "aclnnUpsampleNearestExact1d", "input_n,input_c,input_l",
                 (std::to_string(outN) + ", " + std::to_string(outC) + ", " + std::to_string(inputL)).c_str(),
                 "all input dims must be greater than 0"),
             return false);
    OP_CHECK(outL > 0,
             OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnUpsampleNearestExact1d", "output_size",
                                                   std::to_string(outL).c_str(),
                                                   "output_size value should be greater than 0"),
             return false);
    if (scales > 0) {
        // 资料约束：outputSize = floor(inputSize_L * scales)，非整数乘积时合法值是 floor 而非 ceil；
        // 绝对容差仅覆盖乘积为整数时的浮点表示噪声，不随乘积放大，不放过 off-by-one 的非法组合
        double expectDimL = static_cast<double>(inputL) * scales;
        OP_CHECK(outL == static_cast<int64_t>(std::floor(expectDimL)) ||
                     fabs(static_cast<double>(outL) - expectDimL) <= EPSILON,
                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                     "aclnnUpsampleNearestExact1d", "scales", std::to_string(scales).c_str(),
                     ("scale conflicts with outputSize; expected outputSize_L = inputSize_L * scale_L = " +
                      std::to_string(expectDimL) + ", but actual outputSize_L = " + std::to_string(outL) +
                      " (inputSize_L = " + std::to_string(inputL) + ", scale_L = " + std::to_string(scales) + ")")
                         .c_str()),
                 return false);
    }
    return true;
}

static bool CheckFormat(const aclTensor* self, const aclTensor* out)
{
    auto selfFormat = self->GetStorageFormat();
    if (selfFormat != op::Format::FORMAT_NCL && selfFormat != op::Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON("aclnnUpsampleNearestExact1d", "self",
                                                op::ToString(selfFormat).GetString(),
                                                "format of self only supports [NCL, ND], but format is");
        return false;
    }
    auto outFormat = out->GetStorageFormat();
    if (outFormat != op::Format::FORMAT_NCL && outFormat != op::Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON("aclnnUpsampleNearestExact1d", "out",
                                                op::ToString(outFormat).GetString(),
                                                "format of out only supports [NCL, ND], but format is");
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclIntArray* outputSize, double scales,
                               const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, outputSize, out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(self, out), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入输出的数据格式是否支持（NCL/ND）
    CHECK_RET(CheckFormat(self, out), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查输入元素是否合法（含 scales 与 outputSize 的一致性）
    CHECK_RET(CheckInputElement(self, outputSize, scales), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查shape是否支持（含 out 期望形状）
    CHECK_RET(CheckShape(self, outputSize, out), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static const aclTensor* upsampleNearestExact1dCompute(const aclTensor* selfContiguous, const aclIntArray* outputSize,
                                                      float scales, float originScales, const aclTensor* outContiguous,
                                                      aclOpExecutor* executor)
{
    if (IsRegBase()) {
        // 仅支持NCL和ND格式的输入
        if (selfContiguous->GetStorageFormat() == op::Format::FORMAT_NCL ||
            selfContiguous->GetStorageFormat() == op::Format::FORMAT_ND) {
            auto self4d = View3dAs4d(selfContiguous, executor);
            CHECK_RET(self4d != nullptr, nullptr);

            auto out4d = View3dAs4d(outContiguous, executor);
            CHECK_RET(out4d != nullptr, nullptr);

            FVector<int64_t> outputSizeVector{1, outputSize->GetData()[0]};
            aclIntArray* outputSizeArray = executor->AllocIntArray(outputSizeVector.data(), DIM_TWO);
            CHECK_RET(outputSizeArray != nullptr, nullptr);

            auto size = executor->ConvertToTensor(outputSizeArray, op::ToOpDataType(ACL_INT32));
            CHECK_RET(size != nullptr, nullptr);

            vector<float> scalesList{1, originScales};
            const aclFloatArray* scalesArray = executor->AllocFloatArray(scalesList.data(), DIM_TWO);
            CHECK_RET(scalesArray != nullptr, nullptr);
            auto result = l0op::ResizeNearestNeighborV2(self4d, size, scalesArray, false, true, out4d, executor);
            CHECK_RET(result != nullptr, nullptr);
            // 输出视图格式跟随 out 声明（NCL/ND 同族），避免 NCL self + ND out 时 ViewCopy 格式不匹配返回 561103
            return View4dAs3d(result, outContiguous->GetStorageFormat(), executor);
        }
        return nullptr;
    } else {
        if (selfContiguous->GetStorageFormat() == op::Format::FORMAT_NCL ||
            selfContiguous->GetStorageFormat() == op::Format::FORMAT_ND) {
            const int64_t permuteNCLList[] = {DIM_ZERO, DIM_TWO, DIM_ONE};
            auto permuteNCLArray = executor->AllocIntArray(permuteNCLList, DIM_LIMIT);
            CHECK_RET(permuteNCLArray != nullptr, nullptr);

            auto selfTranspose = l0op::Transpose(selfContiguous, permuteNCLArray, executor);
            CHECK_RET(selfTranspose != nullptr, nullptr);

            auto selfUpsampleNearestExact = l0op::UpsampleNearestExact2d(selfTranspose, outputSize, scales, scales,
                                                                         true, executor);
            CHECK_RET(selfUpsampleNearestExact != nullptr, nullptr);

            const int64_t permuteNLCList[] = {DIM_ZERO, DIM_TWO, DIM_ONE};
            auto permuteNLCArray = executor->AllocIntArray(permuteNLCList, DIM_LIMIT);
            CHECK_RET(permuteNLCArray != nullptr, nullptr);

            auto selfUpsampleNearestExactTranspose = l0op::Transpose(selfUpsampleNearestExact, permuteNLCArray,
                                                                     executor);
            CHECK_RET(selfUpsampleNearestExactTranspose != nullptr, nullptr);

            // 输出视图格式跟随 out 声明（NCL/ND 同族），避免 NCL self + ND out 时 ViewCopy 格式不匹配返回 561103
            return l0op::ReFormat(selfUpsampleNearestExactTranspose, outContiguous->GetStorageFormat());
        }
        // NLC
        return l0op::UpsampleNearestExact2d(selfContiguous, outputSize, scales, scales, true, executor);
    }
}

aclnnStatus aclnnUpsampleNearestExact1dGetWorkspaceSize(const aclTensor* self, const aclIntArray* outputSize,
                                                        double scales, aclTensor* out, uint64_t* workspaceSize,
                                                        aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnUpsampleNearestExact1d, DFX_IN(self, outputSize, scales), DFX_OUT(out));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(self, outputSize, scales, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 空tensor支持
    if (self->IsEmpty()) {
        // 根据实际支持情况补充
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入self转换成连续的tensor
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto outContiguous = l0op::Contiguous(out, uniqueExecutor.get());
    CHECK_RET(outContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 使用double类型计算1/scale，避免tiling中用float计算造成精度损失
    float realScales = scales > 0 ? static_cast<float>(1.0 / scales) : 0;
    float originScales = scales > 0 ? static_cast<float>(scales) : 0;

    // 调用upsampleNearestExact1dCompute计算
    auto result = upsampleNearestExact1dCompute(selfContiguous, outputSize, realScales, originScales, outContiguous,
                                                uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出out上，out可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(result, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnUpsampleNearestExact1d(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnUpsampleNearestExact1d);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
