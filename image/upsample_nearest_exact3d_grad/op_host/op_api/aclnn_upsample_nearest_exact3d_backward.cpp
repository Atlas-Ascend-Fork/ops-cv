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
#include "opdev/make_op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "upsample_nearest_exact3d_grad.h"
#include "aclnn_upsample_nearest_exact3d_backward.h"
#include "op_api/aclnn_check.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {
// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                       op::DataType::DT_BF16};

static const int64_t DIM_LIMIT = 5;
static const double MAX_SUPPORT_SCALE = 50;
static constexpr size_t DIM_ZERO = 0;
static constexpr size_t DIM_ONE = 1;
static constexpr size_t DIM_TWO = 2;
static constexpr size_t DIM_THREE = 3;
static constexpr size_t DIM_FOUR = 4;
static const int64_t EXPECT_SIZE = 3;

static bool CheckNotNull(const aclTensor* gradOut, const aclIntArray* outputSize, const aclIntArray* inputSize,
                         const aclTensor* gradInput)
{
    OP_CHECK_NULL(gradOut, return false);
    OP_CHECK_NULL(outputSize, return false);
    OP_CHECK_NULL(inputSize, return false);
    OP_CHECK_NULL(gradInput, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* gradOut, const aclTensor* gradInput)
{
    // 检查gradOut的数据类型是否在NearestExact3dGrad算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(gradOut, DTYPE_SUPPORT_LIST, return false);
    // 检查gradInput的数据类型是否与gradOut一致
    OP_CHECK_DTYPE_NOT_MATCH(gradOut, gradInput->GetDataType(), return false);
    return true;
}

static double ComputeNearestExact3dGradScales(int64_t input_size, int64_t output_size, double scale)
{
    if (scale > 0) {
        return scale;
    } else {
        return input_size != 0 ? (static_cast<double>(output_size) / input_size) : 0.0;
    }
}

static bool CheckShape(const aclTensor* gradOut, const aclIntArray* outputSize, const aclIntArray* inputSize,
                       const aclTensor* gradInput)
{
    const op::Format gradOutFormat = gradOut->GetStorageFormat();
    if (gradOutFormat != gradInput->GetStorageFormat()) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON("aclnnUpsampleNearestExact3dBackward", "gradOut,gradInput",
                                                (std::string(op::ToString(gradOutFormat).GetString()) + ", " +
                                                 op::ToString(gradInput->GetStorageFormat()).GetString())
                                                    .c_str(),
                                                "format of gradOut and gradInput must be the same");
        return false;
    }
    size_t outputSizeNum = outputSize->Size();
    size_t inputSizeNum = inputSize->Size();
    OP_CHECK_WRONG_DIMENSION(gradOut, DIM_LIMIT, return false);
    OP_CHECK(outputSizeNum == EXPECT_SIZE,
             OP_LOGE_FOR_INVALID_LISTSIZE("aclnnUpsampleNearestExact3dBackward", "output_size",
                                          std::to_string(outputSizeNum).c_str(), "3"),
             return false);

    OP_CHECK(inputSizeNum == DIM_LIMIT,
             OP_LOGE_FOR_INVALID_LISTSIZE("aclnnUpsampleNearestExact3dBackward", "input_size",
                                          std::to_string(inputSizeNum).c_str(), "5"),
             return false);
    return true;
}

static bool CheckInputElement(const aclTensor* gradOut, const aclTensor* gradInput, const aclIntArray* outputSize,
                              const aclIntArray* inputSize, double scalesD, double scalesH, double scalesW)
{
    int64_t outD = (*outputSize)[DIM_ZERO];
    int64_t outH = (*outputSize)[DIM_ONE];
    int64_t outW = (*outputSize)[DIM_TWO];
    int64_t batch = (*inputSize)[DIM_ZERO];
    int64_t channels = (*inputSize)[DIM_ONE];
    int64_t inputD = (*inputSize)[DIM_TWO];
    int64_t inputH = (*inputSize)[DIM_THREE];
    int64_t inputW = (*inputSize)[DIM_FOUR];
    FVector<int64_t> expectOutputSize = {batch, channels, outD, outH, outW};
    if (gradOut->GetStorageFormat() == op::Format::FORMAT_NDHWC) {
        expectOutputSize = {batch, outD, outH, outW, channels};
    }
    auto gradOutShape = gradOut->GetViewShape();
    size_t dimNum = gradOutShape.GetDimNum();

    OP_CHECK(inputD > 0 && inputH > 0 && inputW > 0 && outD > 0 && outH > 0 && outW > 0,
             OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON("aclnnUpsampleNearestExact3dBackward", "input",
                                                        (std::to_string(inputH) + ", " + std::to_string(inputW) + ", " +
                                                         std::to_string(outH) + ", " + std::to_string(outW))
                                                            .c_str(),
                                                        "input and output sizes should be greater than 0"),
             return false);

    for (size_t i = 0; i < dimNum; ++i) {
        if (gradOutShape.GetDim(i) != expectOutputSize[i]) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                "aclnnUpsampleNearestExact3dBackward", "grad_output",
                (std::to_string(i) + ", " + std::to_string(expectOutputSize[i]) + ", " + std::to_string(i)).c_str(),
                "expected grad_output to have the same shape as output; output.size() =");
            return false;
        }
    }

    op::Shape expectShape = op::Shape{batch, channels, inputD, inputH, inputW};
    if (gradInput->GetStorageFormat() == op::Format::FORMAT_NDHWC) {
        expectShape = op::Shape{batch, inputD, inputH, inputW, channels};
    }
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradInput, expectShape, return false);

    double realScalesD = ComputeNearestExact3dGradScales(inputD, outD, scalesD);
    double realScalesH = ComputeNearestExact3dGradScales(inputH, outH, scalesH);
    double realScalesW = ComputeNearestExact3dGradScales(inputW, outW, scalesW);
    OP_CHECK(realScalesD <= MAX_SUPPORT_SCALE && realScalesH <= MAX_SUPPORT_SCALE && realScalesW <= MAX_SUPPORT_SCALE,
             OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                 "aclnnUpsampleNearestExact3dBackward", "scales_d",
                 (std::to_string(realScalesD) + ", " + std::to_string(realScalesH) + ", " + std::to_string(realScalesW))
                     .c_str(),
                 "scalesD, scalesH and scalesW are too large, scalesD , scalesH , scalesW"),
             return false);

    static constexpr double EPSILON = 1e-6;
    // 资料约束：outputSize = floor(inputSize * scales)，非整数乘积时合法值是 floor 而非 ceil；
    // 绝对容差仅覆盖乘积为整数时的浮点表示噪声，不随乘积放大，不放过 off-by-one 的非法组合
    if (scalesD > 0) {
        double expectDimD = static_cast<double>(inputD) * scalesD;
        OP_CHECK(outD == static_cast<int64_t>(std::floor(expectDimD)) ||
                     fabs(static_cast<double>(outD) - expectDimD) <= EPSILON,
                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                     "aclnnUpsampleNearestExact3dBackward", "scalesD", std::to_string(scalesD).c_str(),
                     "scale conflicts with outputSize; outputSize_D should be equal to inputSize_D * scalesD"),
                 return false);
    }
    if (scalesH > 0) {
        double expectDimH = static_cast<double>(inputH) * scalesH;
        OP_CHECK(outH == static_cast<int64_t>(std::floor(expectDimH)) ||
                     fabs(static_cast<double>(outH) - expectDimH) <= EPSILON,
                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                     "aclnnUpsampleNearestExact3dBackward", "scalesH", std::to_string(scalesH).c_str(),
                     "scale conflicts with outputSize; outputSize_H should be equal to inputSize_H * scalesH"),
                 return false);
    }
    if (scalesW > 0) {
        double expectDimW = static_cast<double>(inputW) * scalesW;
        OP_CHECK(outW == static_cast<int64_t>(std::floor(expectDimW)) ||
                     fabs(static_cast<double>(outW) - expectDimW) <= EPSILON,
                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                     "aclnnUpsampleNearestExact3dBackward", "scalesW", std::to_string(scalesW).c_str(),
                     "scale conflicts with outputSize; outputSize_W should be equal to inputSize_W * scalesW"),
                 return false);
    }
    return true;
}

static bool CheckUplimit(const aclTensor* gradOut, const aclIntArray* inputSize, const aclTensor* gradInput)
{
    if (IsRegBase()) {
        return true;
    }
    int64_t gradOutN = gradOut->GetViewShape().GetDim(DIM_ZERO);
    int64_t gradOutC = gradOut->GetViewShape().GetDim(DIM_ONE);
    int64_t gradOutD = gradOut->GetViewShape().GetDim(DIM_TWO);
    int64_t gradOutH = gradOut->GetViewShape().GetDim(DIM_THREE);
    int64_t gradOutW = gradOut->GetViewShape().GetDim(DIM_FOUR);

    OP_CHECK(gradOutN <= INT32_MAX && gradOutC <= INT32_MAX && gradOutD <= INT32_MAX && gradOutH <= INT32_MAX &&
                 gradOutW <= INT32_MAX,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnUpsampleNearestExact3dBackward", "grad_out",
                                                      std::to_string(INT32_MAX).c_str(),
                                                      "all input and output dims must be greater than 0"),
             return false);

    int64_t inputN = (*inputSize)[DIM_ZERO];
    int64_t inputC = (*inputSize)[DIM_ONE];
    int64_t inputD = (*inputSize)[DIM_TWO];
    int64_t inputH = (*inputSize)[DIM_THREE];
    int64_t inputW = (*inputSize)[DIM_FOUR];
    OP_CHECK(
        inputN <= INT32_MAX && inputC <= INT32_MAX && inputD <= INT32_MAX && inputH <= INT32_MAX && inputW <= INT32_MAX,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnUpsampleNearestExact3dBackward", "input_size",
                                                 std::to_string(INT32_MAX).c_str(),
                                                 "all input and output dims must be greater than 0"),
        return false);

    op::Shape expectShape = op::Shape{inputN, inputC, inputD, inputH, inputW};
    if (gradInput->GetStorageFormat() == op::Format::FORMAT_NDHWC) {
        expectShape = op::Shape{inputN, inputD, inputH, inputW, inputC};
    }
    OP_CHECK(expectShape.GetDim(DIM_ZERO) <= INT32_MAX && expectShape.GetDim(DIM_ONE) <= INT32_MAX &&
                 expectShape.GetDim(DIM_TWO) <= INT32_MAX && expectShape.GetDim(DIM_THREE) <= INT32_MAX &&
                 expectShape.GetDim(DIM_FOUR) <= INT32_MAX,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnUpsampleNearestExact3dBackward", "grad_input",
                                                      std::to_string(INT32_MAX).c_str(),
                                                      "all input and output dims must be greater than 0"),
             return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* gradOut, const aclIntArray* outputSize, const aclIntArray* inputSize,
                               double scalesD, double scalesH, double scalesW, const aclTensor* gradInput)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(gradOut, outputSize, inputSize, gradInput), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(gradOut, gradInput), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查shape是否支持
    CHECK_RET(CheckShape(gradOut, outputSize, inputSize, gradInput), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查输入元素是否合法
    CHECK_RET(CheckInputElement(gradOut, gradInput, outputSize, inputSize, scalesD, scalesH, scalesW),
              ACLNN_ERR_PARAM_INVALID);

    // 5. 校验上边界
    CHECK_RET(CheckUplimit(gradOut, inputSize, gradInput), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnUpsampleNearestExact3dBackwardGetWorkspaceSize(const aclTensor* gradOut, const aclIntArray* outputSize,
                                                                const aclIntArray* inputSize, double scalesD,
                                                                double scalesH, double scalesW, aclTensor* gradInput,
                                                                uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnUpsampleNearestExact3dBackward,
                   DFX_IN(gradOut, outputSize, inputSize, scalesD, scalesH, scalesW), DFX_OUT(gradInput));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(gradOut, outputSize, inputSize, scalesD, scalesH, scalesW, gradInput);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空tensor支持
    if (gradOut->IsEmpty()) {
        // 根据实际支持情况补充
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入gradOut转换成连续的tensor
    auto gradOutContiguous = l0op::Contiguous(gradOut, uniqueExecutor.get());
    CHECK_RET(gradOutContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    vector<float> scalesList{};
    if (scalesD > 0 && scalesH > 0 && scalesW > 0) {
        scalesList.push_back(static_cast<float>(scalesD));
        scalesList.push_back(static_cast<float>(scalesH));
        scalesList.push_back(static_cast<float>(scalesW));
        outputSize = uniqueExecutor.get()->AllocIntArray({}, 0);
    } else {
        scalesList.push_back(0.0);
        scalesList.push_back(0.0);
        scalesList.push_back(0.0);
    }
    const aclFloatArray* scales = uniqueExecutor->AllocFloatArray(scalesList.data(), scalesList.size());
    CHECK_RET(scales != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto gradOutTranspose = gradOutContiguous;
    if (gradOutContiguous->GetStorageFormat() == op::Format::FORMAT_NDHWC) {
        const int64_t permuteNCDHWList[] = {DIM_ZERO, DIM_FOUR, DIM_ONE, DIM_TWO, DIM_THREE};
        auto permuteNCDHWArray = uniqueExecutor->AllocIntArray(permuteNCDHWList, DIM_LIMIT);
        CHECK_RET(permuteNCDHWArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
        gradOutTranspose = l0op::Transpose(gradOutContiguous, permuteNCDHWArray, uniqueExecutor.get());
        CHECK_RET(gradOutTranspose != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 调用UpsampleNearestExact3dGradNcdhw算子kernel, inputSize对应[N, C, D, H, W]
    auto result = l0op::UpsampleNearestExact3dGradNcdhw(gradOutTranspose, outputSize, inputSize, scales,
                                                        uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto resultTranspose = result;
    if (gradOutContiguous->GetStorageFormat() == op::Format::FORMAT_NDHWC) {
        const int64_t permuteNDHWCList[] = {DIM_ZERO, DIM_TWO, DIM_THREE, DIM_FOUR, DIM_ONE};
        auto permuteNDHWCArray = uniqueExecutor->AllocIntArray(permuteNDHWCList, DIM_LIMIT);
        CHECK_RET(permuteNDHWCArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
        resultTranspose = l0op::Transpose(result, permuteNDHWCArray, uniqueExecutor.get());
    }

    // 固定写法，将计算结果拷贝到输出gradInput上，gradInput可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(resultTranspose, gradInput, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnUpsampleNearestExact3dBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnUpsampleNearestExact3dBackward);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
