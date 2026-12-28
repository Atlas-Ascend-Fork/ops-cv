/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "upsample_nearest_3d.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/data_type_utils.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/make_op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "op_api/level2_base_cv.h"
#include "op_api/aclnn_check.h"
#include "aclnn_upsample_nearest_3d.h"
#ifndef OP_LOG_LIBOPAPI_ONLY
#define OP_LOG_LIBOPAPI_ONLY
#endif
#include "log/log.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                       op::DataType::DT_DOUBLE, op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_REGBASE = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_DOUBLE, op::DataType::DT_BF16,
    op::DataType::DT_UINT8};
static const std::initializer_list<op::DataType> ASCEND310P_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT,
                                                                                  op::DataType::DT_FLOAT16};

static bool CheckNotNull(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(out, return false);
    OP_CHECK_NULL(outputSize, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* out)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    // EZ码细化：dtype 非支持列表由泛化 EZ1001 细化为 EZ0020（reason 动态携带 SoC 对应支持列表），校验条件保持不变
    if (curArch == NpuArch::DAV_2002) {
        OP_CHECK(CheckType(self->GetDataType(), ASCEND310P_DTYPE_SUPPORT_LIST),
                 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON("aclnnUpsampleNearest3d", "self",
                                                       op::ToString(self->GetDataType()).GetString(),
                                                       (std::string("dtype should be in support list ") +
                                                        op::ToString(ASCEND310P_DTYPE_SUPPORT_LIST).GetString())
                                                           .c_str()),
                 return false);
    } else if (IsRegBase(curArch)) {
        OP_CHECK(
            CheckType(self->GetDataType(), DTYPE_SUPPORT_LIST_REGBASE),
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                "aclnnUpsampleNearest3d", "self", op::ToString(self->GetDataType()).GetString(),
                (std::string("dtype should be in support list ") + op::ToString(DTYPE_SUPPORT_LIST_REGBASE).GetString())
                    .c_str()),
            return false);
    } else {
        OP_CHECK(CheckType(self->GetDataType(), DTYPE_SUPPORT_LIST),
                 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                     "aclnnUpsampleNearest3d", "self", op::ToString(self->GetDataType()).GetString(),
                     (std::string("dtype should be in support list ") + op::ToString(DTYPE_SUPPORT_LIST).GetString())
                         .c_str()),
                 return false);
    }
    // 检查self的数据类型是否与out一致（EZ0021：多输入 dtype 关系错误）
    OP_CHECK(self->GetDataType() == out->GetDataType(),
             OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("aclnnUpsampleNearest3d", "self,out",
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
    OP_CHECK(self->GetViewShape().GetDimNum() == UPSAMPLE_DIM_LIMIT,
             OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnUpsampleNearest3d", "self",
                                          (std::to_string(self->GetViewShape().GetDimNum()) + "D").c_str(), "5D"),
             return false);
    OP_CHECK(out->GetViewShape().GetDimNum() == UPSAMPLE_DIM_LIMIT,
             OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnUpsampleNearest3d", "out",
                                          (std::to_string(out->GetViewShape().GetDimNum()) + "D").c_str(), "5D"),
             return false);
    OP_CHECK(outputSizeNum == UPSAMPLE_EXPECT_SIZE,
             OP_LOGE_FOR_INVALID_LISTSIZE("aclnnUpsampleNearest3d", "output_size",
                                          std::to_string(outputSizeNum).c_str(), "3"),
             return false);

    // out的shape应该等于推导后的shape（EZ0010：多输入 shape 关系错误）
    op::Shape selfShape = self->GetViewShape();
    op::Shape expectShape;
    if (self->GetStorageFormat() == op::Format::FORMAT_NDHWC) {
        expectShape.AppendDim(selfShape.GetDim(DIM_ZERO));
        expectShape.AppendDim((*outputSize)[DIM_ZERO]);
        expectShape.AppendDim((*outputSize)[DIM_ONE]);
        expectShape.AppendDim((*outputSize)[DIM_TWO]);
        expectShape.AppendDim(selfShape.GetDim(DIM_FOUR));
    } else {
        expectShape.AppendDim(selfShape.GetDim(DIM_ZERO));
        expectShape.AppendDim(selfShape.GetDim(DIM_ONE));
        expectShape.AppendDim((*outputSize)[DIM_ZERO]);
        expectShape.AppendDim((*outputSize)[DIM_ONE]);
        expectShape.AppendDim((*outputSize)[DIM_TWO]);
    }
    OP_CHECK(out->GetViewShape() == expectShape,
             OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                 "aclnnUpsampleNearest3d", "self,out", op::ToString(out->GetViewShape()).GetString(),
                 (std::string("out shape should be same as expected shape ") + op::ToString(expectShape).GetString())
                     .c_str()),
             return false);
    return true;
}

static bool CheckInputElement(const aclTensor* input, const aclIntArray* outputSize)
{
    auto selfShape = input->GetViewShape();
    int64_t outC = selfShape.GetDim(DIM_ONE);
    int64_t inputD = selfShape.GetDim(DIM_TWO);
    int64_t inputH = selfShape.GetDim(DIM_THREE);
    int64_t inputW = selfShape.GetDim(DIM_FOUR);
    int64_t outD = (*outputSize)[DIM_ZERO];
    int64_t outH = (*outputSize)[DIM_ONE];
    int64_t outW = (*outputSize)[DIM_TWO];
    if (input->GetStorageFormat() == op::Format::FORMAT_NDHWC) {
        outC = selfShape.GetDim(DIM_FOUR);
        inputD = selfShape.GetDim(DIM_ONE);
        inputH = selfShape.GetDim(DIM_TWO);
        inputW = selfShape.GetDim(DIM_THREE);
    }

    OP_CHECK(inputD > 0 && inputH > 0 && inputW > 0 && outD > 0 && outH > 0 && outW > 0,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 "aclnnUpsampleNearest3d", "self,outputSize",
                 (std::string("input_d is ") + std::to_string(inputD) + ", input_h is " + std::to_string(inputH) +
                  ", input_w is " + std::to_string(inputW) + ", output_d is " + std::to_string(outD) +
                  ", output_h is " + std::to_string(outH) + ", output_w is " + std::to_string(outW))
                     .c_str(),
                 "all input and output dims must be greater than 0"),
             return false);

    OP_CHECK(outC > 0,
             OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                 "aclnnUpsampleNearest3d", "self",
                 (std::string("channels dim is ") + std::to_string(outC) + ", self shape is " +
                  op::ToString(input->GetViewShape()).GetString())
                     .c_str(),
                 "a non-empty 5D data tensor is required, the channels dim must be greater than 0"),
             return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, outputSize, out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(self, out), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查shape是否支持（含outputSize数量校验，须先于CheckInputElement执行，
    //    避免空outputSize在CheckInputElement中按索引访问时越界）
    CHECK_RET(CheckShape(self, outputSize, out), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查输入元素是否合法
    CHECK_RET(CheckInputElement(self, outputSize), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static const aclTensor* upsampleNearest3dCompute(const aclTensor* selfContiguous, const aclIntArray* outputSize,
                                                 const aclFloatArray* scales, const aclFloatArray* castScales,
                                                 aclOpExecutor* executor)
{
    if (selfContiguous->GetStorageFormat() == op::Format::FORMAT_NDHWC) {
        const int64_t permuteNCDHWList[] = {DIM_ZERO, DIM_FOUR, DIM_ONE, DIM_TWO, DIM_THREE};
        auto permuteNCDHWArray = executor->AllocIntArray(permuteNCDHWList, UPSAMPLE_DIM_LIMIT);
        CHECK_RET(permuteNCDHWArray != nullptr, nullptr);

        auto selfTranspose = l0op::Transpose(selfContiguous, permuteNCDHWArray, executor);
        CHECK_RET(selfTranspose != nullptr, nullptr);

        auto selfUpsampleNearest = l0op::UpsampleNearest3dNcdhw(selfTranspose, outputSize, scales, castScales,
                                                                executor);
        CHECK_RET(selfUpsampleNearest != nullptr, nullptr);

        const int64_t permuteNDHWCList[] = {DIM_ZERO, DIM_TWO, DIM_THREE, DIM_FOUR, DIM_ONE};
        auto permuteNDHWCArray = executor->AllocIntArray(permuteNDHWCList, UPSAMPLE_DIM_LIMIT);
        CHECK_RET(permuteNDHWCArray != nullptr, nullptr);

        return l0op::Transpose(selfUpsampleNearest, permuteNDHWCArray, executor);
    }
    // NCDHW
    return l0op::UpsampleNearest3dNcdhw(selfContiguous, outputSize, scales, castScales, executor);
}

aclnnStatus aclnnUpsampleNearest3dGetWorkspaceSize(const aclTensor* self, const aclIntArray* outputSize, double scalesD,
                                                   double scalesH, double scalesW, aclTensor* out,
                                                   uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnUpsampleNearest3d, DFX_IN(self, outputSize, scalesD, scalesH, scalesW), DFX_OUT(out));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto checkNearest3dRet = CheckParams(self, outputSize, out);
    CHECK_RET(checkNearest3dRet == ACLNN_SUCCESS, checkNearest3dRet);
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

    // 调用upsampleNearest3dCompute计算
    const float scalesList[] = {float(scalesD), float(scalesH), float(scalesW)};
    const aclFloatArray* scales = uniqueExecutor->AllocFloatArray(scalesList, UPSAMPLE_EXPECT_SIZE);
    CHECK_RET(scales != nullptr, ACLNN_ERR_INNER_NULLPTR);

    vector<float> scalesCastList{};
    if (scalesD > 0 && scalesH > 0 && scalesW > 0) {
        scalesCastList.push_back(static_cast<float>(1.0 / scalesD));
        scalesCastList.push_back(static_cast<float>(1.0 / scalesH));
        scalesCastList.push_back(static_cast<float>(1.0 / scalesW));
    }
    const aclFloatArray* castScales = uniqueExecutor->AllocFloatArray(scalesCastList.data(), scalesCastList.size());
    CHECK_RET(castScales != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = upsampleNearest3dCompute(selfContiguous, outputSize, scales, castScales, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出out上，out可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(result, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnUpsampleNearest3d(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnUpsampleNearest3d);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
