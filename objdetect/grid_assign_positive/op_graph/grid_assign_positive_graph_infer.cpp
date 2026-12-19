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
 * \file grid_assign_positive_graph_infer.cpp
 * \brief grid_assign_positive 算子图模式 dtype 推导（设计依据：design/InferShapeDtype.md）
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "graph/types.h"
#include "op_common/log/log.h"

namespace ops {

namespace {

constexpr size_t kInputNum = 8;
constexpr size_t kOutputIndex = 0;
constexpr size_t kSupportedCombinationNum = 2;

// 受支持 dtype 组合表（顺序：assigned_gt_inds, overlaps, box_responsible_flags, max_overlaps,
// argmax_overlaps, gt_max_overlaps, gt_argmax_overlaps, num_gts）
// 行 0 = float16 主数据组合，行 1 = float32 主数据组合（design/InferShapeDtype.md「受支持 dtype 组合」）
constexpr ge::DataType kSupportedDtypes[kSupportedCombinationNum][kInputNum] = {
    {
        ge::DT_FLOAT16,
        ge::DT_FLOAT16,
        ge::DT_UINT8,
        ge::DT_FLOAT16,
        ge::DT_INT32,
        ge::DT_FLOAT16,
        ge::DT_INT32,
        ge::DT_INT32,
    },
    {
        ge::DT_FLOAT,
        ge::DT_FLOAT,
        ge::DT_UINT8,
        ge::DT_FLOAT,
        ge::DT_INT32,
        ge::DT_FLOAT,
        ge::DT_INT32,
        ge::DT_INT32,
    },
};

bool MatchesSupportedCombination(const ge::DataType* inputDtypes, size_t* matchedRow)
{
    for (size_t row = 0; row < kSupportedCombinationNum; ++row) {
        bool matched = true;
        for (size_t i = 0; i < kInputNum; ++i) {
            if (inputDtypes[i] != kSupportedDtypes[row][i]) {
                matched = false;
                break;
            }
        }
        if (matched) {
            *matchedRow = row;
            return true;
        }
    }
    return false;
}

} // namespace

ge::graphStatus InferDataTypeForGridAssignPositive(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("GridAssignPositive", "InferDataType context is nullptr"),
                return ge::GRAPH_FAILED);

    ge::DataType inputDtypes[kInputNum];
    for (size_t i = 0; i < kInputNum; ++i) {
        inputDtypes[i] = context->GetInputDataType(i);
    }

    size_t matchedRow = 0;
    OP_CHECK_IF(!MatchesSupportedCombination(inputDtypes, &matchedRow),
                OP_LOGE(context->GetNodeName(),
                        "InferDataType D3 dtype_not_supported: input dtypes=(%d,%d,%d,%d,%d,%d,%d,%d) do not match any "
                        "supported combination (float16/float16/uint8/float16/int32/float16/int32/int32 or "
                        "float32/float32/uint8/float32/int32/float32/int32/int32)",
                        static_cast<int32_t>(inputDtypes[0]), static_cast<int32_t>(inputDtypes[1]),
                        static_cast<int32_t>(inputDtypes[2]), static_cast<int32_t>(inputDtypes[3]),
                        static_cast<int32_t>(inputDtypes[4]), static_cast<int32_t>(inputDtypes[5]),
                        static_cast<int32_t>(inputDtypes[6]), static_cast<int32_t>(inputDtypes[7])),
                return ge::GRAPH_FAILED);

    // 输出 dtype 跟随 assigned_gt_inds（组合表两行均等于第 0 个输入的 dtype）
    return context->SetOutputDataType(kOutputIndex, inputDtypes[0]);
}

IMPL_OP(GridAssignPositive).InferDataType(InferDataTypeForGridAssignPositive);

} // namespace ops
