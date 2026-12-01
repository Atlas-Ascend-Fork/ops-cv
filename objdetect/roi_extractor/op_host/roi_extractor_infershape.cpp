/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_host/util/const_util.h"
#include "op_host/util/shape_util.h"
#include <cstring>
#include <string>

using namespace ge;
namespace ops {
static constexpr size_t INPUT_IDX_FEATURES = 0;
static constexpr size_t INPUT_IDX_ROIS = 1;
static constexpr size_t OUTPUT_IDX_Y = 0;
static constexpr int64_t UNKNOWN_DIM = -1;
// 属性序（def.cpp 声明顺序）：finest_scale(0) roi_scale_factor(1) spatial_scale(2)
// pooled_height(3) pooled_width(4) sample_num(5) pool_mode(6) aligned(7)
static constexpr int64_t ATTR_IDX_POOLED_HEIGHT = 3;
static constexpr int64_t ATTR_IDX_POOLED_WIDTH = 4;
static constexpr int64_t ATTR_IDX_POOL_MODE = 6;

static ge::graphStatus InferShape4RoiExtractor(gert::InferShapeContext* context)
{
    // ---- rois：(N, 5) 主形态 / (N, 4) legacy 兼容----
    const gert::Shape* roisShape = context->GetRequiredInputShape(INPUT_IDX_ROIS);
    OP_CHECK_NULL_WITH_CONTEXT(context, roisShape);
    OP_CHECK_IF(
        roisShape->GetDimNum() != 2,
        OP_LOGE_FOR_INVALID_SHAPEDIM("RoiExtractor", "rois", std::to_string(roisShape->GetDimNum()).c_str(), "2"),
        return ge::GRAPH_FAILED);
    const int64_t roisLastDim = roisShape->GetDim(1);
    OP_CHECK_IF(roisLastDim != UNKNOWN_DIM && roisLastDim != 4 && roisLastDim != 5,
                OP_LOGE_FOR_INVALID_SHAPEDIM("RoiExtractor", "rois", std::to_string(roisLastDim).c_str(), "4 or 5"),
                return ge::GRAPH_FAILED);
    const int64_t roiNum = roisShape->GetDim(0);

    // ---- features 第 0 层：取 C（接口契约 v3.0：ND + 逻辑 NCHW 4 维 [N,C,H,W]）----
    const gert::Shape* featShape = context->GetDynamicInputShape(INPUT_IDX_FEATURES, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, featShape);
    OP_CHECK_IF(
        featShape->GetDimNum() != 4,
        OP_LOGE_FOR_INVALID_SHAPEDIM("RoiExtractor", "features", std::to_string(featShape->GetDimNum()).c_str(), "4"),
        return ge::GRAPH_FAILED);
    const int64_t cOut = featShape->GetDim(1);

    // ---- pooled 属性 ----
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* pooledHPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_POOLED_HEIGHT);
    const int64_t* pooledWPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_POOLED_WIDTH);
    OP_CHECK_NULL_WITH_CONTEXT(context, pooledHPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, pooledWPtr);
    const int64_t pooledH = *pooledHPtr;
    const int64_t pooledW = *pooledWPtr;
    OP_CHECK_IF(
        pooledH < 1 || pooledH > 4096,
        OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "pooled_height", std::to_string(pooledH).c_str(), "in [1, 4096]"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        pooledW < 1 || pooledW > 4096,
        OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "pooled_width", std::to_string(pooledW).c_str(), "in [1, 4096]"),
        return ge::GRAPH_FAILED);

    // pool_mode 校验（仅 "avg"，非法报错不静默降级）
    const char* poolMode = attrs->GetAttrPointer<char>(ATTR_IDX_POOL_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, poolMode);
    OP_CHECK_IF(strcmp(poolMode, "avg") != 0, OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "pool_mode", poolMode, "avg"),
                return ge::GRAPH_FAILED);

    // ---- y：逻辑 NCHW (N, C, pooled_h, pooled_w)，与 TBE 老算子接口一致 ----
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    if (Ops::Base::IsUnknownRank(*featShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        OP_LOGI(context->GetNodeName(), "RoiExtractor output shape: unknown rank.");
        return ge::GRAPH_SUCCESS;
    }
    yShape->SetDimNum(0);
    yShape->AppendDim(roiNum);
    yShape->AppendDim(cOut);
    yShape->AppendDim(pooledH);
    yShape->AppendDim(pooledW);
    OP_LOGI(context->GetNodeName(), "RoiExtractor output shape: %s", Ops::Base::ToString(*yShape).c_str());
    return ge::GRAPH_SUCCESS;
}

// 注册 InferShape 回调：GE 图编译期推导输出 y 形状时调用。
// InferDataType 注册位于 op_graph/roi_extractor_graph_infer.cpp。
IMPL_OP_INFERSHAPE(RoiExtractor).InferShape(InferShape4RoiExtractor);
} // namespace ops
