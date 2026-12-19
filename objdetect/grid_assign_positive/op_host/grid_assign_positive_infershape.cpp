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
 * \file grid_assign_positive_infershape.cpp
 * \brief grid_assign_positive 算子形状推导实现（设计依据：design/InferShapeDtype.md）
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "graph/types.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

namespace {

constexpr size_t kInputNum = 8;
constexpr size_t kOutputIndex = 0;

constexpr size_t kInAssignedGtInds = 0;
constexpr size_t kInOverlaps = 1;
constexpr size_t kInBoxResponsibleFlags = 2;
constexpr size_t kInMaxOverlaps = 3;
constexpr size_t kInArgmaxOverlaps = 4;
constexpr size_t kInGtMaxOverlaps = 5;
constexpr size_t kInGtArgmaxOverlaps = 6;
constexpr size_t kInNumGts = 7;

// S1：rank 固定，overlaps 为 2 维，其余 7 个输入为 1 维
constexpr size_t kExpectedRanks[kInputNum] = {1, 2, 1, 1, 1, 1, 1, 1};
// S4：num_gts 形状为 (1,)
constexpr int64_t kNumGtsLength = 1;
// S5：k = overlaps.shape[0] <= 255
constexpr int64_t kMaxGtCount = 255;

struct DimRef {
    size_t input;
    size_t dim;
};

// 未知 rank 的输入在 gert::Shape 中表示为 (-2,)
bool IsUnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == ge::UNKNOWN_DIM_NUM;
}

// 仅当输入 rank 已知且该维长度已知（非负）时返回 true
bool GetKnownDim(const gert::Shape* const* inShapes, const DimRef& ref, int64_t* value)
{
    const gert::Shape& shape = *inShapes[ref.input];
    if (IsUnknownRank(shape) || ref.dim >= shape.GetDimNum()) {
        return false;
    }
    const int64_t dimValue = shape.GetDim(ref.dim);
    if (dimValue < 0) {
        return false;
    }
    *value = dimValue;
    return true;
}

// S2 / S3：已知维长之间必须相等；任意一侧为未知维时跳过该项校验
ge::graphStatus CheckEqualDims(gert::InferShapeContext* context, const gert::Shape* const* inShapes, const DimRef* refs,
                               size_t count, const char* checkId)
{
    bool hasRef = false;
    int64_t refValue = 0;
    size_t refInput = 0;
    size_t refDim = 0;
    for (size_t i = 0; i < count; ++i) {
        int64_t value = 0;
        if (!GetKnownDim(inShapes, refs[i], &value)) {
            continue;
        }
        if (!hasRef) {
            hasRef = true;
            refValue = value;
            refInput = refs[i].input;
            refDim = refs[i].dim;
            continue;
        }
        OP_CHECK_IF(value != refValue,
                    OP_LOGE(context->GetNodeName(),
                            "InferShape %s shape_mismatch: input[%zu].dim[%zu]=%ld != expected %ld "
                            "(reference input[%zu].dim[%zu])",
                            checkId, refs[i].input, refs[i].dim, value, refValue, refInput, refDim),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

// S6：已知的 n 侧 / k 侧维长必须不小于 1（不支持空 tensor）
ge::graphStatus CheckNonEmptyDims(gert::InferShapeContext* context, const gert::Shape* const* inShapes,
                                  const DimRef* refs, size_t count, const char* side)
{
    for (size_t i = 0; i < count; ++i) {
        int64_t value = 0;
        if (!GetKnownDim(inShapes, refs[i], &value)) {
            continue;
        }
        OP_CHECK_IF(value < 1,
                    OP_LOGE(context->GetNodeName(),
                            "InferShape S6 shape_mismatch: %s-side input[%zu].dim[%zu]=%ld must be >= 1", side,
                            refs[i].input, refs[i].dim, value),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace

static ge::graphStatus InferShapeGridAssignPositive(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("GridAssignPositive", "InferShape context is nullptr"),
                return ge::GRAPH_FAILED);

    const gert::Shape* inShapes[kInputNum];
    for (size_t i = 0; i < kInputNum; ++i) {
        inShapes[i] = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inShapes[i]);
    }

    gert::Shape* outputShape = context->GetOutputShape(kOutputIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    // assigned_gt_inds 的 rank 未知时，输出 shape 直接置为未知 rank（其余校验由 tiling 阶段完成）
    if (IsUnknownRank(*inShapes[kInAssignedGtInds])) {
        *outputShape = *inShapes[kInAssignedGtInds];
        return ge::GRAPH_SUCCESS;
    }

    // S1：rank 校验（rank 未知的输入跳过其 rank 校验）
    for (size_t i = 0; i < kInputNum; ++i) {
        if (IsUnknownRank(*inShapes[i])) {
            continue;
        }
        const size_t rank = inShapes[i]->GetDimNum();
        OP_CHECK_IF(rank != kExpectedRanks[i],
                    OP_LOGE(context->GetNodeName(), "InferShape S1 shape_mismatch: input[%zu] rank=%zu, expected %zu",
                            i, rank, kExpectedRanks[i]),
                    return ge::GRAPH_FAILED);
    }

    // S2：n 侧长度 in0[0] = in2[0] = in3[0] = in4[0] = in1[1]
    const DimRef nSideDims[] = {
        {kInAssignedGtInds, 0}, {kInBoxResponsibleFlags, 0}, {kInMaxOverlaps, 0}, {kInArgmaxOverlaps, 0},
        {kInOverlaps, 1},
    };
    ge::graphStatus status = CheckEqualDims(context, inShapes, nSideDims, sizeof(nSideDims) / sizeof(nSideDims[0]),
                                            "S2");
    if (status != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // S3：k 侧长度 in5[0] = in6[0] = in1[0]
    const DimRef kSideDims[] = {
        {kInGtMaxOverlaps, 0},
        {kInGtArgmaxOverlaps, 0},
        {kInOverlaps, 0},
    };
    status = CheckEqualDims(context, inShapes, kSideDims, sizeof(kSideDims) / sizeof(kSideDims[0]), "S3");
    if (status != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // S4：num_gts.shape == (1,)
    int64_t numGtsLength = 0;
    if (GetKnownDim(inShapes, {kInNumGts, 0}, &numGtsLength)) {
        OP_CHECK_IF(numGtsLength != kNumGtsLength,
                    OP_LOGE(context->GetNodeName(), "InferShape S4 shape_mismatch: num_gts.shape[0]=%ld, expected %ld",
                            numGtsLength, kNumGtsLength),
                    return ge::GRAPH_FAILED);
    }

    // S5：k = overlaps.shape[0] <= 255
    int64_t kDim = 0;
    if (GetKnownDim(inShapes, {kInOverlaps, 0}, &kDim)) {
        OP_CHECK_IF(
            kDim > kMaxGtCount,
            OP_LOGE(context->GetNodeName(),
                    "InferShape S5 shape_mismatch: overlaps.shape[0]=k=%ld exceeds upper bound %ld", kDim, kMaxGtCount),
            return ge::GRAPH_FAILED);
    }

    // S6：所有已知的 n 侧 / k 侧维长 >= 1
    status = CheckNonEmptyDims(context, inShapes, nSideDims, sizeof(nSideDims) / sizeof(nSideDims[0]), "n");
    if (status != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    status = CheckNonEmptyDims(context, inShapes, kSideDims, sizeof(kSideDims) / sizeof(kSideDims[0]), "k");
    if (status != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 输出 shape = assigned_gt_inds.shape（逐维照抄，未知维 -1 原样保留）
    *outputShape = *inShapes[kInAssignedGtInds];
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GridAssignPositive).InferShape(InferShapeGridAssignPositive);

} // namespace ops
