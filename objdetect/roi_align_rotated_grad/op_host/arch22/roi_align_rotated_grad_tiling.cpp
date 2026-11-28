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
 * \file roi_align_rotated_grad_tiling.cpp
 * \brief
 */
#include "roi_align_rotated_grad_tiling_arch22.h"
#include <cmath>
#include <string>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "util/math_util.h"
#include "log/log.h"

using namespace ge;
using namespace std;

namespace {
const uint32_t INPUT_X_GRAD = 0;
const uint32_t INPUT_ROIS = 1;

const uint32_t INPUT_Y_GRAD_LIST = 0;
const uint32_t INPUT_POOLED_H = 1;
const uint32_t INPUT_POOLED_W = 2;
const uint32_t INPUT_SPATIAL_SCALE = 3;
const uint32_t INPUT_SAMPLING_RATIO = 4;
const uint32_t INPUT_ALIGNED = 5;
const uint32_t INPUT_CLOCKWISE = 6;

const uint32_t BOX_SIZE_DIM = 1;
const uint32_t BATCH_SIZE_DIM = 0;
const uint32_t HEIGHT_DIM = 1;
const uint32_t WIDTH_DIM = 2;
const uint32_t CHANNEL_DIM = 3;

const uint32_t OUTPUT_Y_GRAD = 0;

const uint32_t Y_GRAD_SHAPE_LEN = 4; // y_grad_shape 长度 4（[B,H,W,C]）

const uint32_t WORKSAPCE_16MBYTE_SIZE = 16 * 1024 * 1024;
} // namespace

namespace optiling {
template <typename Context>
static const char* OpNameOf(Context* context)
{
    if (context == nullptr || context->GetNodeName() == nullptr) {
        return "RoiAlignRotatedGrad";
    }
    return context->GetNodeName();
}

template <typename Context>
static bool RequireNotNull(Context* context, const void* ptr, const char* what)
{
    if (ptr != nullptr) {
        return true;
    }
    OP_LOGE_WITHOUT_REPORT(OpNameOf(context), "%s is nullptr", what);
    return false;
}

static ge::graphStatus TilingPrepareForRoiAlignRotatedGrad(gert::TilingParseContext* context)
{
    auto platform = context->GetPlatformInfo();
    if (platform == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto platform_info = platform_ascendc::PlatformAscendC(platform);
    uint64_t ub_total_size;
    platform_info.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_total_size);
    uint32_t coreNum = platform_info.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = context->GetCompiledInfo<RoiAlignRotatedGradCompileInfo>();
    if (!RequireNotNull(context, compileInfo, "compileInfo")) {
        return ge::GRAPH_FAILED;
    }
    compileInfo->totalCoreNum = coreNum;
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ub_total_size);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFuncForRoiAlignRotatedGrad(gert::TilingContext* context)
{
    RoiAlignRotatedGradTilingData tiling;
    auto roiTensorPtr = context->GetInputTensor(INPUT_ROIS);
    auto gradOutputTensorPtr = context->GetInputTensor(INPUT_X_GRAD);
    if (roiTensorPtr == nullptr || gradOutputTensorPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto roiShape = roiTensorPtr->GetStorageShape();

    auto platformInfoptr = context->GetPlatformInfo();
    if (platformInfoptr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendplatformInfo = platform_ascendc::PlatformAscendC(platformInfoptr);
    uint32_t coreNum = ascendplatformInfo.GetCoreNumAiv();
    context->SetBlockDim(coreNum);
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // y_grad_shape 为 ListInt 属性：缺失时 GetListInt 返回空指针，为空时 GetData 返回空指针，
    // 且其长度必须为 4，否则后续按 [B,H,W,C] 下标读会越界。arch35 与算子级 InferShape
    // 均已按“长度 == 4”契约校验，此处补齐守卫，避免主线 SoC 路径上空指针解引用/越界读。
    auto yGradShape = attrs->GetListInt(INPUT_Y_GRAD_LIST);
    if (!RequireNotNull(context, yGradShape, "yGradShape")) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* inputShape = yGradShape->GetData();
    if (!RequireNotNull(context, inputShape, "yGradShape data")) {
        return ge::GRAPH_FAILED;
    }
    if (yGradShape->GetSize() != Y_GRAD_SHAPE_LEN) {
        const std::string actual = std::to_string(yGradShape->GetSize());
        OP_LOGE_FOR_INVALID_LISTSIZE(OpNameOf(context), "y_grad_shape", actual.c_str(), "4");
        return ge::GRAPH_FAILED;
    }

    uint32_t boxSize = roiShape.GetDim(BOX_SIZE_DIM);
    const int64_t* pooledHeightPtr = attrs->GetAttrPointer<int64_t>(INPUT_POOLED_H);
    const int64_t* pooledWidthPtr = attrs->GetAttrPointer<int64_t>(INPUT_POOLED_W);
    const bool* alignedPtr = attrs->GetAttrPointer<bool>(INPUT_ALIGNED);
    const bool* clockwisePtr = attrs->GetAttrPointer<bool>(INPUT_CLOCKWISE);
    const int64_t* samplingRatioPtr = attrs->GetAttrPointer<int64_t>(INPUT_SAMPLING_RATIO);
    const float* spatialScalePtr = attrs->GetAttrPointer<float>(INPUT_SPATIAL_SCALE);
    if (!RequireNotNull(context, pooledHeightPtr, "pooled_h") || !RequireNotNull(context, pooledWidthPtr, "pooled_w") ||
        !RequireNotNull(context, alignedPtr, "aligned") || !RequireNotNull(context, clockwisePtr, "clockwise") ||
        !RequireNotNull(context, samplingRatioPtr, "sampling_ratio") ||
        !RequireNotNull(context, spatialScalePtr, "spatial_scale")) {
        return ge::GRAPH_FAILED;
    }
    int64_t pooledHeight = *pooledHeightPtr;
    int64_t pooledWidth = *pooledWidthPtr;

    uint32_t batchSize = inputShape[BATCH_SIZE_DIM];
    uint32_t channelNum = inputShape[CHANNEL_DIM];
    uint32_t height = inputShape[HEIGHT_DIM];
    uint32_t width = inputShape[WIDTH_DIM];

    bool aligned = *alignedPtr;
    bool clockwise = *clockwisePtr;
    int64_t samplingRatio = *samplingRatioPtr;
    float spatialScale = *spatialScalePtr;

    uint32_t coreRoisNums = boxSize / coreNum;
    uint32_t coreRoisTail = boxSize % coreNum;

    tiling.set_coreRoisNums(coreRoisNums);
    tiling.set_coreRoisTail(coreRoisTail);
    tiling.set_boxSize(boxSize);
    tiling.set_pooledHeight(pooledHeight);
    tiling.set_pooledWidth(pooledWidth);
    tiling.set_batchSize(batchSize);
    tiling.set_channelNum(channelNum);
    tiling.set_width(width);
    tiling.set_height(height);
    tiling.set_aligned(aligned);
    tiling.set_clockwise(clockwise);
    tiling.set_samplingRatio(samplingRatio);
    tiling.set_spatialScale(spatialScale);

    tiling.set_coreNum(coreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = WORKSAPCE_16MBYTE_SIZE;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RoiAlignRotatedGrad)
    .Tiling(TilingFuncForRoiAlignRotatedGrad)
    .TilingParse<RoiAlignRotatedGradCompileInfo>(TilingPrepareForRoiAlignRotatedGrad);
} // namespace optiling
