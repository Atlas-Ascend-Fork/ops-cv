/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// TE: Portions of this code were AI-generated and have been
// technically reviewed for functional accuracy and security

/*!
 * \file blend_face_bg_part_one_tiling_arch35.cpp
 * \brief BlendFaceBgPartOne host tiling (ascend950 / DAV_3510, vector-only).
 *
 * The generated headers below come from op_kernel/blend_face_bg_part_one.py:
 *   BlendFaceBgPartOneTiling_tiling.h        — tiling struct shared with the kernel
 *   BlendFaceBgPartOneTilingKey_tilingkey.h  — ASCENDC_TPL tiling-key schema
 * enable_pypto_kernel() runs the codegen during configure and injects the
 * include directory through pypto_include_tiling_gen().
 */

#include <algorithm>
#include <cstring>

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "graph/utils/type_utils.h"
#include "BlendFaceBgPartOneTilingKey_tilingkey.h"
#include "BlendFaceBgPartOneTiling_tiling.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(BlendFaceBgPartOneTilingData)
TILING_DATA_FIELD_DEF(int64_t, h)
TILING_DATA_FIELD_DEF(int64_t, w)
TILING_DATA_FIELD_DEF(int64_t, h_out)
TILING_DATA_FIELD_DEF(int64_t, w_out)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(BlendFaceBgPartOne, BlendFaceBgPartOneTilingData)

// The PyPTO kernel carries no compile-time state beyond the tiling key.
struct BlendFaceBgPartOneCompileInfo {};

namespace {
constexpr size_t kIdxFaceImg = 0;
constexpr size_t kIdxFaceRect = 1;
constexpr size_t kIdxFaceMask = 2;
constexpr size_t kIdxAccFace = 3;
constexpr size_t kIdxAccMask = 4;
constexpr size_t kIdxMaxMask = 5;
constexpr size_t kOutAccFace = 0;
constexpr size_t kOutAccMask = 1;
constexpr size_t kOutMaxMask = 2;

constexpr int64_t kChannels = 3;
constexpr int64_t kMaskChannels = 1;
constexpr int64_t kRectSize = 4;
constexpr size_t kExpectRank = 3;
constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t WORKSPACE_NUM = 1;
constexpr int64_t kUnknownRankDim = -2;

// Must match BLOCK_CHOICES in op_kernel/blend_face_bg_part_one.py.
constexpr int64_t kBlockChoices[] = {512, 1024, 2048};
constexpr int64_t kBlockCount = 3;
// ImgDtype tiling-key values: 0 = float32, 1 = uint8.
constexpr uint64_t kImgDtypeFp32 = 0;
constexpr uint64_t kImgDtypeUint8 = 1;

bool IsUnknownRank(const gert::Shape& shape) { return shape.GetDimNum() == 1 && shape.GetDim(0) == kUnknownRankDim; }

ge::graphStatus CheckDtypes(gert::TilingContext* context)
{
    const size_t idx[] = {kIdxFaceImg, kIdxFaceRect, kIdxFaceMask, kIdxAccFace, kIdxAccMask, kIdxMaxMask};
    const char* names[] = {"face_img", "face_rect", "face_mask", "acc_face", "acc_mask", "max_mask"};
    for (size_t i = 0; i < 6; ++i) {
        auto desc = context->GetInputDesc(idx[i]);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        const ge::DataType dt = desc->GetDataType();
        if (i == kIdxFaceImg) {
            OP_CHECK_IF(dt != ge::DT_FLOAT && dt != ge::DT_UINT8,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), names[i],
                                                              std::to_string(static_cast<int>(dt)).c_str(),
                                                              "dtype must be FLOAT or UINT8"),
                        return ge::GRAPH_FAILED);
        } else if (i == kIdxFaceRect) {
            OP_CHECK_IF(dt != ge::DT_INT32,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), names[i],
                                                              std::to_string(static_cast<int>(dt)).c_str(),
                                                              "dtype must be INT32"),
                        return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF(dt != ge::DT_FLOAT,
                        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), names[i],
                                                              std::to_string(static_cast<int>(dt)).c_str(),
                                                              "dtype must be FLOAT"),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckShapes(gert::TilingContext* context, int64_t* h, int64_t* w, int64_t* hOut, int64_t* wOut)
{
    auto faceImg = context->GetInputShape(kIdxFaceImg);
    OP_CHECK_NULL_WITH_CONTEXT(context, faceImg);
    const auto& imgOrigin = faceImg->GetOriginShape();
    if (IsUnknownRank(imgOrigin)) {
        OP_LOGE(context->GetNodeName(), "face_img unknown rank is not supported");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(imgOrigin.GetDimNum() != kExpectRank,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "face_img",
                                                         std::to_string(imgOrigin.GetDimNum()).c_str(),
                                                         "face_img rank must be 3 (H,W,C)"),
                return ge::GRAPH_FAILED);
    *h = imgOrigin.GetDim(0);
    *w = imgOrigin.GetDim(1);
    OP_CHECK_IF(imgOrigin.GetDim(2) != kChannels,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "face_img",
                                                         std::to_string(imgOrigin.GetDim(2)).c_str(),
                                                         "face_img channel dim must be 3"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*h <= 0 || *w <= 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "face_img",
                                                         (std::to_string(*h) + ", " + std::to_string(*w)).c_str(),
                                                         "face_img H and W must be positive"),
                return ge::GRAPH_FAILED);

    auto faceMask = context->GetInputShape(kIdxFaceMask);
    OP_CHECK_NULL_WITH_CONTEXT(context, faceMask);
    const auto& maskOrigin = faceMask->GetOriginShape();
    OP_CHECK_IF(maskOrigin.GetDimNum() != kExpectRank,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "face_mask",
                                                         std::to_string(maskOrigin.GetDimNum()).c_str(),
                                                         "face_mask rank must be 3 (H,W,1)"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(maskOrigin.GetDim(0) != *h || maskOrigin.GetDim(1) != *w || maskOrigin.GetDim(2) != kMaskChannels,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "face_mask",
                    (std::to_string(maskOrigin.GetDim(0)) + ", " + std::to_string(maskOrigin.GetDim(1)) + ", " +
                     std::to_string(maskOrigin.GetDim(2)))
                        .c_str(),
                    "face_mask must be (H,W,1) matching face_img"),
                return ge::GRAPH_FAILED);

    auto faceRect = context->GetInputShape(kIdxFaceRect);
    OP_CHECK_NULL_WITH_CONTEXT(context, faceRect);
    const auto& rectOrigin = faceRect->GetOriginShape();
    OP_CHECK_IF(rectOrigin.GetDimNum() != 1 || rectOrigin.GetDim(0) != kRectSize,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "face_rect",
                    (std::to_string(rectOrigin.GetDimNum()) + ", " + std::to_string(rectOrigin.GetDim(0))).c_str(),
                    "face_rect must be a 1-D tensor with 4 elements"),
                return ge::GRAPH_FAILED);

    auto accFace = context->GetInputShape(kIdxAccFace);
    OP_CHECK_NULL_WITH_CONTEXT(context, accFace);
    const auto& accOrigin = accFace->GetOriginShape();
    OP_CHECK_IF(accOrigin.GetDimNum() != kExpectRank,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "acc_face",
                                                         std::to_string(accOrigin.GetDimNum()).c_str(),
                                                         "acc_face rank must be 3 (H_out,W_out,3)"),
                return ge::GRAPH_FAILED);
    *hOut = accOrigin.GetDim(0);
    *wOut = accOrigin.GetDim(1);
    OP_CHECK_IF(accOrigin.GetDim(2) != kChannels,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "acc_face",
                                                         std::to_string(accOrigin.GetDim(2)).c_str(),
                                                         "acc_face channel dim must be 3"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*hOut <= 0 || *wOut <= 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "acc_face",
                                                         (std::to_string(*hOut) + ", " + std::to_string(*wOut)).c_str(),
                                                         "acc_face H and W must be positive"),
                return ge::GRAPH_FAILED);

    const size_t otherIdx[] = {kIdxAccMask, kIdxMaxMask};
    const char* otherNames[] = {"acc_mask", "max_mask"};
    for (size_t i = 0; i < 2; ++i) {
        auto other = context->GetInputShape(otherIdx[i]);
        OP_CHECK_NULL_WITH_CONTEXT(context, other);
        const auto& otherOrigin = other->GetOriginShape();
        OP_CHECK_IF(
            otherOrigin.GetDimNum() != accOrigin.GetDimNum(),
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), otherNames[i],
                (std::to_string(otherOrigin.GetDimNum()) + ", " + std::to_string(accOrigin.GetDimNum())).c_str(),
                "rank must equal acc_face"),
            return ge::GRAPH_FAILED);
        for (size_t d = 0; d < accOrigin.GetDimNum(); ++d) {
            OP_CHECK_IF(otherOrigin.GetDim(d) != accOrigin.GetDim(d),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            context->GetNodeName(), otherNames[i],
                            (std::to_string(d) + ", " + std::to_string(otherOrigin.GetDim(d)) + ", " +
                             std::to_string(d) + ", " + std::to_string(accOrigin.GetDim(d)))
                                .c_str(),
                            "dim must equal acc_face"),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

int64_t PickBlock(int64_t w)
{
    // Smallest capacity that covers one row; wider rows split into several items.
    for (int64_t i = 0; i < kBlockCount; ++i) {
        if (w <= kBlockChoices[i]) {
            return kBlockChoices[i];
        }
    }
    return kBlockChoices[kBlockCount - 1];
}

ge::graphStatus BlendFaceBgPartOneTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter BlendFaceBgPartOneTilingFunc");

    OP_CHECK_IF(CheckDtypes(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "dtype check failed"),
                return ge::GRAPH_FAILED);

    int64_t h = 0;
    int64_t w = 0;
    int64_t hOut = 0;
    int64_t wOut = 0;
    OP_CHECK_IF(CheckShapes(context, &h, &w, &hOut, &wOut) != ge::GRAPH_SUCCESS, OP_LOGE(context, "shape check failed"),
                return ge::GRAPH_FAILED);

    auto faceImgDesc = context->GetInputDesc(kIdxFaceImg);
    OP_CHECK_NULL_WITH_CONTEXT(context, faceImgDesc);
    const uint64_t imgKey = (faceImgDesc->GetDataType() == ge::DT_UINT8) ? kImgDtypeUint8 : kImgDtypeFp32;
    const int64_t block = PickBlock(w);
    const int64_t chunks = (w + block - 1) / block;

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    const int64_t workItems = h * chunks;
    const int64_t blockDim = std::min(coreNum, workItems);
    OP_CHECK_IF(blockDim <= 0, OP_LOGE(context, "blockDim is 0"), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;

    BlendFaceBgPartOneTiling* tiling = context->GetTilingData<BlendFaceBgPartOneTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->h = h;
    tiling->w = w;
    tiling->h_out = hOut;
    tiling->w_out = wOut;

    const uint64_t tilingKey = GET_TPL_TILING_KEY(imgKey, static_cast<uint64_t>(block));
    OP_CHECK_IF(tilingKey == INVALID_TILING_KEY,
                OP_LOGE(context->GetNodeName(), "invalid tiling key (img dtype %lu, block %ld)", imgKey, block),
                return ge::GRAPH_FAILED);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);

    OP_LOGI(context->GetNodeName(),
            "Leave BlendFaceBgPartOneTilingFunc: h=%ld w=%ld h_out=%ld w_out=%ld block=%ld blockDim=%ld key=%lu", h, w,
            hOut, wOut, block, blockDim, tilingKey);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParseForBlendFaceBgPartOne([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(BlendFaceBgPartOne)
    .Tiling(BlendFaceBgPartOneTilingFunc)
    .TilingParse<BlendFaceBgPartOneCompileInfo>(TilingParseForBlendFaceBgPartOne);
} // namespace optiling
