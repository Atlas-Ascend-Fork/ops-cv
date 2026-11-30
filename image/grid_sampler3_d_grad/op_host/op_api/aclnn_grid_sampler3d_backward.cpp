/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "op_common/op_host/util/op_const_def.h"
#ifndef OP_LOG_LIBOPAPI_ONLY
#define OP_LOG_LIBOPAPI_ONLY
#endif
#include "log/log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "level0/fill.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "acl/acl_rt.h"
#include "op_api/level2_base_cv.h"
#include "op_api/aclnn_check.h"
#include "grid_sampler3d_grad.h"
#include "aclnn_grid_sampler3d_backward.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const size_t SECOND_DIM = 1;
static const size_t FIRST_DIM = 0;
static const size_t THIRD_DIM = 2;
static const size_t FOURTH_DIM = 3;
static const size_t FIFTH_DIM = 4;

static const int64_t INTERPOLATION_MODE_MIN_VALUE = 0;
static const int64_t INTERPOLATION_MODE_MAX_VALUE = 1;
static const int64_t PADDING_MODE_MIN_VALUE = 0;
static const int64_t PADDING_MODE_MAX_VALUE = 2;
static const int64_t VOLUMETRIC_GRID_LAST_DIM_SIZE = 3;
static const int64_t VOLUMETRIC_DIM_NUM = 5;
static const int64_t GRAD_RESULT_SIZE = 2;
static const int64_t DIM_LIMIT = 5;
static const int64_t AICORE_CHANNEL_LIMIT = 2048;
static const int64_t OUTPUTMASK_MAX_SIZE = 2;
static const int64_t REGBASE_MAX_CHANNEL_NUM = 128;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                       op::DataType::DT_BF16, op::DataType::DT_DOUBLE};

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static bool CheckDtypeValid(const aclTensor* gradOutput, const aclTensor* input, const aclTensor* grid,
                            const aclTensor* inputGrad, const aclTensor* gridGrad)
{
    // 检查输入输出数据类型是否一致
    OP_CHECK_DTYPE_NOT_MATCH(grid, input->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(gradOutput, input->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(inputGrad, input->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(gridGrad, input->GetDataType(), return false);

    // 检查input的数据类型是否在GridSampler3DGrad算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(input, DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckAttrValid(int64_t interpolationModeVal, int64_t paddingModeVal)
{
    // 检查interpolationMode 、paddingMode是否在支持范围内
    if (paddingModeVal < PADDING_MODE_MIN_VALUE || paddingModeVal > PADDING_MODE_MAX_VALUE) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            "aclnnGridSampler3DBackward", "padding_mode",
            (std::to_string(paddingModeVal) + ", " + std::to_string(PADDING_MODE_MIN_VALUE) + ", " +
             std::to_string(PADDING_MODE_MAX_VALUE))
                .c_str(),
            "paddingMode should be within the supported range");
        return false;
    }

    if (interpolationModeVal < INTERPOLATION_MODE_MIN_VALUE || interpolationModeVal > INTERPOLATION_MODE_MAX_VALUE) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            "aclnnGridSampler3DBackward", "interpolation_mode",
            (std::to_string(interpolationModeVal) + ", " + std::to_string(INTERPOLATION_MODE_MIN_VALUE) + ", " +
             std::to_string(INTERPOLATION_MODE_MAX_VALUE))
                .c_str(),
            "interpolationMode should be within the supported range");
        return false;
    }
    return true;
}

// 检查tuple<inptGrad, gridGrad>里的元素是否为非null, true表示为非null，false表示为null
static bool CheckTupleNullptr(std::tuple<aclTensor*, aclTensor*> tensorTuple)
{
    if (std::tuple_size<decltype(tensorTuple)>::value != GRAD_RESULT_SIZE) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            "aclnnGridSampler3DBackward", "grad_result_size", std::to_string(GRAD_RESULT_SIZE).c_str(),
            "the length of the tuple returned by GridSampler3DGrad does not match the "
            "expected internal contract size");
        return false;
    }
    return (std::get<0>(tensorTuple) != nullptr) && (std::get<1>(tensorTuple) != nullptr);
}

static bool CheckOutputMask(const aclBoolArray* outputMask)
{
    if (outputMask->Size() != OUTPUTMASK_MAX_SIZE) {
        OP_LOGE_FOR_INVALID_SHAPESIZE("aclnnGridSampler3DBackward", "aclnn_grid_sampler3_d_backward",
                                      std::to_string(outputMask->Size()).c_str(),
                                      std::to_string(OUTPUTMASK_MAX_SIZE).c_str());
        return false;
    }
    return true;
}

static bool CheckFormat(const aclTensor* gradOutput, const aclTensor* input, const aclTensor* grid,
                        const aclTensor* inputGrad, const aclTensor* gridGrad)
{
    // 资料约束：gradOutput/input/inputGrad 的 format 一致且属于 {NCDHW, NDHWC}。
    // host 侧按 input 的 format 决定轴序与是否转置，NCDHW 与 ND 轴序语义等价（同族），
    // 混入不同族的 NDHWC 会读错轴，形状对称时静默算错、否则触发设备侧 AICPU 异常 507018
    const op::Format inputFormat = input->GetStorageFormat();
    OP_CHECK(inputFormat == op::Format::FORMAT_NCDHW || inputFormat == op::Format::FORMAT_ND ||
                 inputFormat == op::Format::FORMAT_NDHWC,
             OP_LOGE_FOR_INVALID_FORMAT("aclnnGridSampler3DBackward", "input", op::ToString(inputFormat).GetString(),
                                        "NCDHW, ND or NDHWC"),
             return false);
    bool inputIsNcdhwFamily = inputFormat == op::Format::FORMAT_NCDHW || inputFormat == op::Format::FORMAT_ND;
    OP_CHECK((gradOutput->GetStorageFormat() == op::Format::FORMAT_NCDHW ||
              gradOutput->GetStorageFormat() == op::Format::FORMAT_ND) == inputIsNcdhwFamily,
             OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                 "aclnnGridSampler3DBackward", "gradOutput and input",
                 (std::string(op::ToString(gradOutput->GetStorageFormat()).GetString()) + ", " +
                  std::string(op::ToString(inputFormat).GetString()))
                     .c_str(),
                 "gradOutput storage format should be in the same family (NCDHW/ND or NDHWC) as input storage format"),
             return false);
    OP_CHECK((inputGrad->GetStorageFormat() == op::Format::FORMAT_NCDHW ||
              inputGrad->GetStorageFormat() == op::Format::FORMAT_ND) == inputIsNcdhwFamily,
             OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                 "aclnnGridSampler3DBackward", "inputGrad and input",
                 (std::string(op::ToString(inputGrad->GetStorageFormat()).GetString()) + ", " +
                  std::string(op::ToString(inputFormat).GetString()))
                     .c_str(),
                 "inputGrad storage format should be in the same family (NCDHW/ND or NDHWC) as input storage format"),
             return false);
    // 资料约束：grid/gridGrad 仅支持 NDHWC；声明 NCDHW/ND 时按 (N, D, H, W, 3) 轴序解读，
    // 为兼容既有行为不拦截（同族 NCDHW/ND 视作合法）
    OP_CHECK(grid->GetStorageFormat() == op::Format::FORMAT_NDHWC ||
                 grid->GetStorageFormat() == op::Format::FORMAT_NCDHW ||
                 grid->GetStorageFormat() == op::Format::FORMAT_ND,
             OP_LOGE_FOR_INVALID_FORMAT("aclnnGridSampler3DBackward", "grid",
                                        op::ToString(grid->GetStorageFormat()).GetString(), "NDHWC, NCDHW or ND"),
             return false);
    OP_CHECK(gridGrad->GetStorageFormat() == op::Format::FORMAT_NDHWC ||
                 gridGrad->GetStorageFormat() == op::Format::FORMAT_NCDHW ||
                 gridGrad->GetStorageFormat() == op::Format::FORMAT_ND,
             OP_LOGE_FOR_INVALID_FORMAT("aclnnGridSampler3DBackward", "gridGrad",
                                        op::ToString(gridGrad->GetStorageFormat()).GetString(), "NDHWC, NCDHW or ND"),
             return false);
    // 资料约束：DOUBLE dtype 不支持 NDHWC，放行会下发 kernel 触发设备侧 AICPU 异常 507018
    if (input->GetDataType() == op::DataType::DT_DOUBLE) {
        OP_CHECK(
            input->GetStorageFormat() != op::Format::FORMAT_NDHWC,
            OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                "aclnnGridSampler3DBackward", "input dtype and format",
                (std::string("DOUBLE, ") + std::string(op::ToString(input->GetStorageFormat()).GetString())).c_str(),
                "DOUBLE dtype does not support NDHWC format"),
            return false);
        OP_CHECK(gradOutput->GetStorageFormat() != op::Format::FORMAT_NDHWC,
                 OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                     "aclnnGridSampler3DBackward", "gradOutput dtype and format",
                     (std::string("DOUBLE, ") + std::string(op::ToString(gradOutput->GetStorageFormat()).GetString()))
                         .c_str(),
                     "DOUBLE dtype does not support NDHWC format"),
                 return false);
        OP_CHECK(inputGrad->GetStorageFormat() != op::Format::FORMAT_NDHWC,
                 OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                     "aclnnGridSampler3DBackward", "inputGrad dtype and format",
                     (std::string("DOUBLE, ") + std::string(op::ToString(inputGrad->GetStorageFormat()).GetString()))
                         .c_str(),
                     "DOUBLE dtype does not support NDHWC format"),
                 return false);
    }
    return true;
}

static bool CheckShape(const aclTensor* gradOutput, const aclTensor* input, const aclTensor* grid,
                       const aclTensor* inputGrad, const aclTensor* gridGrad)
{
    const auto& gradOutputShape = gradOutput->GetViewShape();
    const auto& inputShape = input->GetViewShape();
    const auto& gridShape = grid->GetViewShape();

    OP_CHECK_WRONG_DIMENSION(input, VOLUMETRIC_DIM_NUM, return false);
    OP_CHECK_WRONG_DIMENSION(grid, VOLUMETRIC_DIM_NUM, return false);
    OP_CHECK_WRONG_DIMENSION(gradOutput, VOLUMETRIC_DIM_NUM, return false);

    bool formatNCDHW = input->GetStorageFormat() == op::Format::FORMAT_NDHWC ? false : true;
    int64_t inputC = formatNCDHW ? inputShape.GetDim(SECOND_DIM) : inputShape.GetDim(FIFTH_DIM);
    int64_t gradOutputC = formatNCDHW ? gradOutputShape.GetDim(SECOND_DIM) : gradOutputShape.GetDim(FIFTH_DIM);
    int64_t gradOutputD = formatNCDHW ? gradOutputShape.GetDim(THIRD_DIM) : gradOutputShape.GetDim(SECOND_DIM);
    int64_t gradOutputH = formatNCDHW ? gradOutputShape.GetDim(FOURTH_DIM) : gradOutputShape.GetDim(THIRD_DIM);
    int64_t gradOutputW = formatNCDHW ? gradOutputShape.GetDim(FIFTH_DIM) : gradOutputShape.GetDim(FOURTH_DIM);

    if (inputShape.GetDim(FIRST_DIM) != gridShape.GetDim(FIRST_DIM) ||
        inputShape.GetDim(FIRST_DIM) != gradOutputShape.GetDim(FIRST_DIM)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnGridSampler3DBackward", "input",
                                               (std::string(op::ToString(inputShape).GetString()) + ", " +
                                                std::string(op::ToString(gridShape).GetString()) + ", " +
                                                std::string(op::ToString(gradOutputShape).GetString()))
                                                   .c_str(),
                                               "expect input grid and gradOutput to have same batch size");
        return false;
    }
    if (inputC != gradOutputC) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnGridSampler3DBackward", "input",
                                               (std::string(op::ToString(inputShape).GetString()) + ", " +
                                                std::string(op::ToString(gradOutputShape).GetString()))
                                                   .c_str(),
                                               "expect input and gradOutput to have same channel size");
        return false;
    }
    // input 的 D/H/W 均不可为 0（与 2D 版本对齐，资料要求返回 161002）
    int64_t inputD = formatNCDHW ? inputShape.GetDim(THIRD_DIM) : inputShape.GetDim(SECOND_DIM);
    int64_t inputH = formatNCDHW ? inputShape.GetDim(FOURTH_DIM) : inputShape.GetDim(THIRD_DIM);
    int64_t inputW = formatNCDHW ? inputShape.GetDim(FIFTH_DIM) : inputShape.GetDim(FOURTH_DIM);
    if (inputD == 0 || inputH == 0 || inputW == 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnGridSampler3DBackward", "input",
                                              op::ToString(inputShape).GetString(),
                                              "expect input to have non-empty spatial dimensions");
        return false;
    }
    if (gridShape.GetDim(SECOND_DIM) != gradOutputD || gridShape.GetDim(THIRD_DIM) != gradOutputH ||
        gridShape.GetDim(FOURTH_DIM) != gradOutputW) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnGridSampler3DBackward", "grid",
                                               (std::string(op::ToString(gridShape).GetString()) + ", " +
                                                std::string(op::ToString(gradOutputShape).GetString()))
                                                   .c_str(),
                                               "expect grid and gradOutput to have same D, H and W size");
        return false;
    }
    if (gridShape.GetDim(FIFTH_DIM) != VOLUMETRIC_GRID_LAST_DIM_SIZE) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            "aclnnGridSampler3DBackward", "grid",
            (std::to_string(VOLUMETRIC_GRID_LAST_DIM_SIZE) + ", " + std::string(op::ToString(gridShape).GetString()))
                .c_str(),
            "expect grid to have size in last dimension");
        return false;
    }
    OP_CHECK_SHAPE_NOT_EQUAL(inputGrad, input, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(gridGrad, grid, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* gradOutput, const aclTensor* input, const aclTensor* grid,
                               int64_t interpolationMode, int64_t paddingMode, const aclTensor* inputGrad,
                               const aclTensor* gridGrad, const aclBoolArray* outputMask)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull2In1Out(gradOutput, input, grid, inputGrad, gridGrad), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 检查输入、输出的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    CHECK_RET(CheckDtypeValid(gradOutput, input, grid, inputGrad, gridGrad), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入、输出的 format 契约（gradOutput/input/inputGrad 同族且属于 {NCDHW, ND, NDHWC}，
    // grid/gridGrad 仅支持 NDHWC（NCDHW/ND 为既有兼容），DOUBLE 不支持 NDHWC）
    CHECK_RET(CheckFormat(gradOutput, input, grid, inputGrad, gridGrad), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查属性参数是否在支持范围内
    CHECK_RET(CheckAttrValid(interpolationMode, paddingMode), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查输入、输出的shape匹配关系
    CHECK_RET(CheckShape(gradOutput, input, grid, inputGrad, gridGrad), ACLNN_ERR_PARAM_INVALID);

    // 6. 检查outputMask长度
    CHECK_RET(CheckOutputMask(outputMask), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static bool CheckTranspose(const aclTensor* input, int64_t channel)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    int64_t deterministicValue = 0;
    aclError retRts = aclrtCtxGetSysParamOpt(ACL_OPT_DETERMINISTIC, &deterministicValue);
    if (retRts != ACL_SUCCESS) {
        deterministicValue = 0;
        OP_LOGD("Unable to get system param deterministic = %ld.", deterministicValue);
    }
    bool transposeArch = curArch != Ops::Base::DAV_1001 && !IsRegBase(curArch);
    bool regbaseTranspose = IsRegBase(curArch) && deterministicValue == 0 && channel >= REGBASE_MAX_CHANNEL_NUM;
    if ((input->GetStorageFormat() == op::Format::FORMAT_NCDHW || input->GetStorageFormat() == op::Format::FORMAT_ND) &&
        (channel <= AICORE_CHANNEL_LIMIT) && (transposeArch || regbaseTranspose)) {
        OP_CHECK_DTYPE_NOT_SUPPORT(input, ASCEND910B_DTYPE_SUPPORT_LIST, return false);
    } else {
        return false;
    }
    return true;
}

// 空tensor场景kernel不会写输出，用Fill生成全0值tensor，再ViewCopy到输出上（参考roi_align_v2_backward同款处理）
static const aclTensor* GetOutTensorWithValueZero(const aclTensor* output, aclOpExecutor* executor)
{
    aclScalar* scalar = executor->AllocScalar(0);
    CHECK_RET(scalar != nullptr, nullptr);
    auto valueTensor = executor->ConvertToTensor(scalar, output->GetDataType());
    auto outputDims = op::ToShapeVector(output->GetViewShape());
    aclIntArray* dimArray = executor->AllocIntArray(outputDims.data(), outputDims.size());
    CHECK_RET(dimArray != nullptr, nullptr);
    auto dimTensor = executor->ConvertToTensor(dimArray, op::DataType::DT_INT64);
    return l0op::Fill(dimTensor, valueTensor, dimArray, executor);
}

aclnnStatus aclnnGridSampler3DBackwardGetWorkspaceSize(const aclTensor* gradOutput, const aclTensor* input,
                                                       const aclTensor* grid, int64_t interpolationMode,
                                                       int64_t paddingMode, bool alignCorners,
                                                       const aclBoolArray* outputMask, aclTensor* inputGrad,
                                                       aclTensor* gridGrad, uint64_t* workspaceSize,
                                                       aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnGridSampler3DBackward,
                   DFX_IN(gradOutput, input, grid, interpolationMode, paddingMode, alignCorners, outputMask),
                   DFX_OUT(inputGrad, gridGrad));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 输出掩码校验
    auto outputMaskRet = ACLNN_SUCCESS;
    OP_CHECK_NULL(outputMask, outputMaskRet = ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(outputMaskRet == ACLNN_SUCCESS, outputMaskRet);

    // 固定写法，参数检查
    auto ret = CheckParams(gradOutput, input, grid, interpolationMode, paddingMode, inputGrad, gridGrad, outputMask);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // GridSampler3DGrad算子的空tensor场景kernel不会写任何输出（空grid时copyTimes=0），
    // 非空输出必须显式清零，否则调用方预分配的未初始化内存会被当作梯度返回（脏内存伪梯度）
    if (gradOutput->IsEmpty() || input->IsEmpty() || grid->IsEmpty() ||
        ((*outputMask)[0] == false && (*outputMask)[1] == false)) {
        // inputGrad非空时清零
        if ((*outputMask)[0] && !inputGrad->IsEmpty()) {
            auto fillDx = GetOutTensorWithValueZero(inputGrad, uniqueExecutor.get());
            CHECK_RET(fillDx != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto dxCopyResult = l0op::ViewCopy(fillDx, inputGrad, uniqueExecutor.get());
            CHECK_RET(dxCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        // gridGrad非空时清零
        if ((*outputMask)[1] && !gridGrad->IsEmpty()) {
            auto fillDgrid = GetOutTensorWithValueZero(gridGrad, uniqueExecutor.get());
            CHECK_RET(fillDgrid != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto dgridCopyResult = l0op::ViewCopy(fillDgrid, gridGrad, uniqueExecutor.get());
            CHECK_RET(dgridCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // NDHWC 且 C > 2048时调用AICPU，AICPU不支持NDHWC，进行拦截
    auto channel = input->GetStorageFormat() == op::Format::FORMAT_NDHWC ? input->GetViewShape().GetDim(FIFTH_DIM) :
                                                                           input->GetViewShape().GetDim(SECOND_DIM);
    OP_CHECK(!(input->GetStorageFormat() == op::Format::FORMAT_NDHWC && channel > AICORE_CHANNEL_LIMIT),
             OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                 "aclnnGridSampler3DBackward", "input format and shape",
                 (std::string("NDHWC, ") + std::string(op::ToString(input->GetViewShape()).GetString())).c_str(),
                 "channel of NDHWC input exceeds the AICore limit 2048, and the AICPU kernel does not support "
                 "NDHWC layout"),
             return ACLNN_ERR_PARAM_INVALID);

    // 固定写法，将输入gradOutput转换成连续的tensor
    auto gradOutputContiguous = l0op::Contiguous(gradOutput, uniqueExecutor.get());
    CHECK_RET(gradOutputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将输入input转换成连续的tensor
    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将输入grid转换成连续的tensor
    auto gridContiguous = l0op::Contiguous(grid, uniqueExecutor.get());
    CHECK_RET(gridContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    bool needTranspose = CheckTranspose(input, channel);

    // 进行计算
    std::tuple<aclTensor*, aclTensor*> gridSampler3DBackwardOut;
    if (needTranspose) {
        // transpose input
        const int64_t permuteNDHWCList[] = {0, 2, 3, 4, 1};
        auto permuteNDHWCArray = uniqueExecutor.get()->AllocIntArray(permuteNDHWCList, DIM_LIMIT);
        CHECK_RET(permuteNDHWCArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto gradOutTranspose = l0op::Transpose(gradOutputContiguous, permuteNDHWCArray, uniqueExecutor.get());
        CHECK_RET(gradOutTranspose != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto inputTranspose = l0op::Transpose(inputContiguous, permuteNDHWCArray, uniqueExecutor.get());
        CHECK_RET(inputTranspose != nullptr, ACLNN_ERR_INNER_NULLPTR);

        // cast input
        auto castDtype = inputContiguous->GetDataType();
        if (castDtype == op::DataType::DT_FLOAT16 || castDtype == op::DataType::DT_BF16) {
            gradOutTranspose = l0op::Cast(gradOutTranspose, op::DataType::DT_FLOAT, uniqueExecutor.get());
            CHECK_RET(gradOutTranspose != nullptr, ACLNN_ERR_INNER_NULLPTR);
            inputTranspose = l0op::Cast(inputTranspose, op::DataType::DT_FLOAT, uniqueExecutor.get());
            CHECK_RET(inputTranspose != nullptr, ACLNN_ERR_INNER_NULLPTR);
            gridContiguous = l0op::Cast(gridContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
            CHECK_RET(gridContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        // set tensor format
        aclTensor* gradOutTensor = const_cast<aclTensor*>(gradOutTranspose);
        aclTensor* inputTensor = const_cast<aclTensor*>(inputTranspose);
        gradOutTensor->SetStorageFormat(op::Format::FORMAT_NDHWC);
        inputTensor->SetStorageFormat(op::Format::FORMAT_NDHWC);

        gridSampler3DBackwardOut = l0op::GridSampler3DGrad(gradOutTensor, inputTensor, gridContiguous,
                                                           interpolationMode, paddingMode, alignCorners,
                                                           uniqueExecutor.get());
    } else {
        // 输入为float16/bfloat16类型时，将其转为float32
        auto castDtype = inputContiguous->GetDataType();
        auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
        bool dtypeCast = castDtype == op::DataType::DT_FLOAT16 || castDtype == op::DataType::DT_BF16;
        bool regBaseCast = !IsRegBase(curArch) || channel >= AICORE_CHANNEL_LIMIT;
        if (dtypeCast && regBaseCast) {
            gradOutputContiguous = l0op::Cast(gradOutputContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
            CHECK_RET(gradOutputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
            inputContiguous = l0op::Cast(inputContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
            CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
            gridContiguous = l0op::Cast(gridContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
            CHECK_RET(gridContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        gridSampler3DBackwardOut = l0op::GridSampler3DGrad(gradOutputContiguous, inputContiguous, gridContiguous,
                                                           interpolationMode, paddingMode, alignCorners,
                                                           uniqueExecutor.get());
    }
    CHECK_RET(CheckTupleNullptr(gridSampler3DBackwardOut), ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果转换成输出out的数据类型
    auto inputGradCal = std::get<0>(gridSampler3DBackwardOut);
    CHECK_RET(inputGradCal != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gridGradCal = std::get<1>(gridSampler3DBackwardOut);
    CHECK_RET(gridGradCal != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto inputGradCast = l0op::Cast(inputGradCal, input->GetDataType(), uniqueExecutor.get());
    CHECK_RET(inputGradCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gridGradCast = l0op::Cast(gridGradCal, grid->GetDataType(), uniqueExecutor.get());
    CHECK_RET(gridGradCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const int64_t permuteNCDHWList[] = {0, 4, 1, 2, 3};
    auto permuteNCDHWArray = uniqueExecutor.get()->AllocIntArray(permuteNCDHWList, DIM_LIMIT);
    CHECK_RET(permuteNCDHWArray != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出inputGrad上
    if ((*outputMask)[0]) {
        if (needTranspose) {
            // transpose inputGrad
            auto inputGradTranspose = l0op::Transpose(inputGradCast, permuteNCDHWArray, uniqueExecutor.get());
            // set tensor format
            aclTensor* inputGradTensor = const_cast<aclTensor*>(inputGradTranspose);
            if (inputGrad->GetStorageFormat() == op::Format::FORMAT_NCDHW) {
                inputGradTensor->SetStorageFormat(op::Format::FORMAT_NCDHW);
            } else {
                inputGradTensor->SetStorageFormat(op::Format::FORMAT_ND);
            }

            // copy output
            auto inputGradViewCopyResult = l0op::ViewCopy(inputGradTensor, inputGrad, uniqueExecutor.get());
            CHECK_RET(inputGradViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        } else {
            auto inputGradViewCopyResult = l0op::ViewCopy(inputGradCast, inputGrad, uniqueExecutor.get());
            CHECK_RET(inputGradViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }

    // 固定写法，将计算结果拷贝到输出gridGrad上
    if ((*outputMask)[1]) {
        auto gridGradViewCopyResult = l0op::ViewCopy(gridGradCast, gridGrad, uniqueExecutor.get());
        CHECK_RET(gridGradViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGridSampler3DBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGridSampler3DBackward);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}

#endif
