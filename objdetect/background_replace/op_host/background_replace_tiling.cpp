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
 * \file background_replace_tiling.cpp
 * \brief BackgroundReplace tiling entry.
 */
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "platform/platform_info.h"
#include "log/log.h"
#include "op_api/error_report_util.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "background_replace_tiling.h"
#include <limits>
#include <string>

namespace optiling {

static constexpr uint64_t TILING_KEY_HALF_C1 = 1;
static constexpr uint64_t TILING_KEY_UINT8_C1 = 2;
static constexpr uint64_t TILING_KEY_HALF_C3 = 3;
static constexpr uint64_t TILING_KEY_UINT8_C3 = 4;

static constexpr uint32_t ASCEND_310P_BLOCK_DIM = 8;
static constexpr size_t MIN_HW_RANK = 2;
static constexpr size_t HWC_RANK = 3;
static constexpr size_t CHANNEL_DIM = 2; // HWC layout: dim0=H, dim1=W, dim2=C
static constexpr int64_t CHANNEL_C1 = 1;
static constexpr int64_t CHANNEL_C3 = 3;

static bool IsSupportedImageDtype(ge::DataType dtype) { return dtype == ge::DT_FLOAT16 || dtype == ge::DT_UINT8; }

static bool IsSupportedRank(const gert::Shape& shape)
{
    const size_t rank = shape.GetDimNum();
    return rank >= MIN_HW_RANK && rank <= HWC_RANK;
}

static int64_t GetChannel(const gert::Shape& shape)
{
    return shape.GetDimNum() < HWC_RANK ? CHANNEL_C1 : shape.GetDim(CHANNEL_DIM);
}

static bool IsShapeContractValid(const gert::Shape& bkgShape, const gert::Shape& srcShape, const gert::Shape& maskShape,
                                 const gert::Shape& outShape)
{
    if (!IsSupportedRank(bkgShape) || !IsSupportedRank(srcShape) || !IsSupportedRank(maskShape) ||
        !IsSupportedRank(outShape)) {
        return false;
    }
    if (bkgShape.GetDim(0) < 0 || bkgShape.GetDim(1) < 0) {
        return false;
    }
    if (bkgShape.GetDim(0) != srcShape.GetDim(0) || bkgShape.GetDim(1) != srcShape.GetDim(1) ||
        bkgShape.GetDim(0) != maskShape.GetDim(0) || bkgShape.GetDim(1) != maskShape.GetDim(1) ||
        bkgShape.GetDim(0) != outShape.GetDim(0) || bkgShape.GetDim(1) != outShape.GetDim(1)) {
        return false;
    }
    const int64_t bkgChannel = GetChannel(bkgShape);
    if ((bkgChannel != CHANNEL_C1 && bkgChannel != CHANNEL_C3) || GetChannel(srcShape) != bkgChannel ||
        GetChannel(outShape) != bkgChannel) {
        return false;
    }
    return GetChannel(maskShape) == CHANNEL_C1;
}

static uint64_t ResolveBackgroundReplaceTilingKey(int64_t bkgChannel, ge::DataType bkgDataType)
{
    if (bkgChannel == CHANNEL_C1) {
        return bkgDataType == ge::DT_FLOAT16 ? TILING_KEY_HALF_C1 : TILING_KEY_UINT8_C1;
    }
    return bkgDataType == ge::DT_FLOAT16 ? TILING_KEY_HALF_C3 : TILING_KEY_UINT8_C3;
}

static ge::graphStatus TilingBackgroundReplace(gert::TilingContext* context)
{
    if (context == nullptr) {
        error_report::ReportInvalidArgument("BackgroundReplace", "context", "tiling context is null");
        return ge::GRAPH_FAILED;
    }
    TilingDataBackgroundReplace tiling;
    auto tensorBkg = context->GetInputTensor(0);
    auto tensorSrc = context->GetInputTensor(1);
    auto tensorMask = context->GetInputTensor(2);
    auto maskDesc = context->GetInputDesc(2);
    auto outDesc = context->GetOutputDesc(0);
    if (tensorBkg == nullptr || tensorSrc == nullptr || tensorMask == nullptr || maskDesc == nullptr ||
        outDesc == nullptr) {
        error_report::ReportInvalidArgument("BackgroundReplace", "bkg/src/mask/out",
                                            "bkg, src, mask or out tensor is null");
        return ge::GRAPH_FAILED;
    }
    auto bkgShape = context->GetInputShape(0);
    auto srcShape = context->GetInputShape(1);
    auto maskShape = context->GetInputShape(2);
    auto outShape = context->GetOutputShape(0);
    if (bkgShape == nullptr || srcShape == nullptr || maskShape == nullptr || outShape == nullptr) {
        error_report::ReportInvalidArgument("BackgroundReplace", "bkg/src/mask/out",
                                            "bkg, src, mask or out shape is null");
        return ge::GRAPH_FAILED;
    }
    if (!IsShapeContractValid(bkgShape->GetStorageShape(), srcShape->GetStorageShape(), maskShape->GetStorageShape(),
                              outShape->GetStorageShape())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("BackgroundReplace", "bkg/src/mask/out", "invalid",
                                              "bkg, src, mask or out shape is invalid");
        return ge::GRAPH_FAILED;
    }
    int64_t maskSize = tensorMask->GetShapeSize();
    int64_t bkgSize = tensorBkg->GetShapeSize();
    if (maskSize < 0 || bkgSize < 0 || maskSize > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON("BackgroundReplace", "mask,bkg",
                                                   (std::to_string(maskSize) + "," + std::to_string(bkgSize)).c_str(),
                                                   "mask or background shape size is invalid");
        return ge::GRAPH_FAILED;
    }
    auto bkgDataType = tensorBkg->GetDataType();
    if (!IsSupportedImageDtype(bkgDataType)) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("BackgroundReplace", "bkg", Ops::Base::ToString(bkgDataType).c_str(),
                                               "bkg dtype must be float16 or uint8");
        return ge::GRAPH_FAILED;
    }
    if (maskDesc->GetDataType() != ge::DT_FLOAT16) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("BackgroundReplace", "mask",
                                               Ops::Base::ToString(maskDesc->GetDataType()).c_str(),
                                               "mask dtype must be float16");
        return ge::GRAPH_FAILED;
    }
    if (tensorSrc->GetDataType() != bkgDataType || outDesc->GetDataType() != bkgDataType) {
        const std::string dtypeMsg = Ops::Base::ToString(bkgDataType) + "," +
                                     Ops::Base::ToString(tensorSrc->GetDataType()) + "," +
                                     Ops::Base::ToString(outDesc->GetDataType());
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("BackgroundReplace", "bkg,src,out", dtypeMsg.c_str(),
                                               "bkg, src and out dtype must be the same");
        return ge::GRAPH_FAILED;
    }
    const uint64_t tiling_key = ResolveBackgroundReplaceTilingKey(GetChannel(bkgShape->GetStorageShape()), bkgDataType);
    auto* rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr ||
        rawTilingData->GetCapacity() < tiling.GetDataSize()) {
        error_report::ReportInvalidArgument("BackgroundReplace", "rawTilingData",
                                            "rawTilingData buffer is null or insufficient");
        return ge::GRAPH_FAILED;
    }
    tiling.set_size(static_cast<uint32_t>(maskSize));
    context->SetTilingKey(tiling_key);
    context->SetBlockDim(ASCEND_310P_BLOCK_DIM);
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForBackgroundReplace(gert::TilingParseContext* context)
{
    OP_LOGD("BackgroundReplace", "TilingPrepareForBackgroundReplace start.");
    return ge::GRAPH_SUCCESS;
}
struct BackgroundReplaceCompileInfo {};
IMPL_OP_OPTILING(BackgroundReplace)
    .Tiling(TilingBackgroundReplace)
    .TilingParse<BackgroundReplaceCompileInfo>(TilingPrepareForBackgroundReplace);
} // namespace optiling
