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
 * \file diou_tiling.cpp
 * \brief Host tiling for the DIoU operator (PyPTO kernel host side).
 *
 * The tiling layout matches DIoUTiling in op_kernel/d_io_u.py. enable_pypto_kernel(d_io_u)
 * generates DIoUTiling_tiling.h and DIoUTilingKey_tilingkey.h during configure.
 */
#include <cstdint>
#include <cstring>
#include <string>

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "DIoUTilingKey_tilingkey.h"
#include "DIoUTiling_tiling.h"

namespace optiling {

constexpr int64_t BOX_COORD_DIM = 4;
constexpr int64_t SHAPE_DIM_2D = 2;

// Mirrors the DIoUTiling dataclass fields, order, and types in op_kernel/d_io_u.py.
BEGIN_TILING_DATA_DEF(DIoUTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalNum)
TILING_DATA_FIELD_DEF(int64_t, perCore)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(DIoU, DIoUTilingData)

struct DIoUCompileInfo {};

static int64_t CeilDiv(int64_t a, int64_t b) { return (b == 0) ? 0 : (a + b - 1) / b; }

/*!
 * \brief DIoU tiling entry.
 */
static ge::graphStatus DIoUTilingFunc(gert::TilingContext* context)
{
    const char* opName = context->GetNodeName();
    OP_LOGD(opName, "Enter DIoUTilingFunc");

    // Attribute validation follows the op definition order: trans, is_cross, mode.
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* transPtr = attrs->GetBool(0);
    const bool* isCrossPtr = attrs->GetBool(1);
    const char* modeStr = attrs->GetStr(2);
    const bool trans = (transPtr != nullptr) ? *transPtr : false;
    const bool isCross = (isCrossPtr != nullptr) ? *isCrossPtr : true;
    const char* mode = (modeStr != nullptr) ? modeStr : "iou";

    if (isCross) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "is_cross", "true", "only is_cross=false is supported");
        return ge::GRAPH_FAILED;
    }
    bool isIof = false;
    if (strcmp(mode, "iou") == 0) {
        isIof = false;
    } else if (strcmp(mode, "iof") == 0) {
        isIof = true;
    } else {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "mode", mode, "expected 'iou' or 'iof'");
        return ge::GRAPH_FAILED;
    }

    // Shape validation.
    auto bboxesShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesShapePtr);
    auto gtboxesShapePtr = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, gtboxesShapePtr);
    const gert::Shape& bboxesShape = bboxesShapePtr->GetStorageShape();
    const gert::Shape& gtboxesShape = gtboxesShapePtr->GetStorageShape();

    if (bboxesShape.GetDimNum() != SHAPE_DIM_2D) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "bboxes", std::to_string(bboxesShape.GetDimNum()).c_str(),
                                     std::to_string(SHAPE_DIM_2D).c_str());
        return ge::GRAPH_FAILED;
    }
    if (gtboxesShape.GetDimNum() != SHAPE_DIM_2D) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName, "gtboxes", std::to_string(gtboxesShape.GetDimNum()).c_str(),
                                     std::to_string(SHAPE_DIM_2D).c_str());
        return ge::GRAPH_FAILED;
    }
    if (bboxesShape.GetDim(0) != BOX_COORD_DIM) {
        const std::string expected = "expected " + std::to_string(BOX_COORD_DIM);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "bboxes.shape[0]", std::to_string(bboxesShape.GetDim(0)).c_str(),
                                              expected.c_str());
        return ge::GRAPH_FAILED;
    }
    if (gtboxesShape.GetDim(0) != BOX_COORD_DIM) {
        const std::string expected = "expected " + std::to_string(BOX_COORD_DIM);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "gtboxes.shape[0]",
                                              std::to_string(gtboxesShape.GetDim(0)).c_str(), expected.c_str());
        return ge::GRAPH_FAILED;
    }
    const int64_t totalNum = bboxesShape.GetDim(1);
    const int64_t gtNum = gtboxesShape.GetDim(1);
    if (totalNum != gtNum) {
        const std::string shapeMsg = "bboxes.N=" + std::to_string(totalNum) + ", gtboxes.N=" + std::to_string(gtNum);
        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(opName, "bboxes, gtboxes", shapeMsg.c_str(),
                                                   "bboxes.N must equal gtboxes.N");
        return ge::GRAPH_FAILED;
    }
    if (totalNum < 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "bboxes", std::to_string(totalNum).c_str(), "N must be >= 0");
        return ge::GRAPH_FAILED;
    }

    // Dtype validation: both inputs must be float16/float32 and match.
    auto bboxesDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesDesc);
    auto gtboxesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, gtboxesDesc);
    const ge::DataType bboxesDtype = bboxesDesc->GetDataType();
    const ge::DataType gtboxesDtype = gtboxesDesc->GetDataType();
    if (bboxesDtype != ge::DT_FLOAT16 && bboxesDtype != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(opName, "bboxes", std::to_string(static_cast<int32_t>(bboxesDtype)).c_str(),
                                  "float16 or float32");
        return ge::GRAPH_FAILED;
    }
    if (bboxesDtype != gtboxesDtype) {
        const std::string dtypeMsg = "bboxes=" + std::to_string(static_cast<int32_t>(bboxesDtype)) +
                                     ", gtboxes=" + std::to_string(static_cast<int32_t>(gtboxesDtype));
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "bboxes, gtboxes", dtypeMsg.c_str(),
                                               "bboxes and gtboxes dtype must be equal");
        return ge::GRAPH_FAILED;
    }

    // Multi-core split.
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    if (coreNum <= 0) {
        OP_LOGE(opName, "DIoU: invalid coreNum %ld, should be greater than 0", coreNum);
        return ge::GRAPH_FAILED;
    }
    // Align perCore to the kernel tile (TILE = 512 in d_io_u.py) so every block
    // starts on a tile boundary and never processes columns outside its range.
    constexpr int64_t tileSize = 512;
    int64_t perCore = (totalNum > 0) ? CeilDiv(totalNum, coreNum) : 0;
    if (perCore > 0) {
        perCore = CeilDiv(perCore, tileSize) * tileSize;
    }
    int64_t needCoreNum = (totalNum > 0) ? CeilDiv(totalNum, perCore) : 1;
    if (needCoreNum < 1) {
        needCoreNum = 1;
    }
    if (needCoreNum > coreNum) {
        needCoreNum = coreNum;
    }

    // No extra workspace is required.
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    // Fill tiling data from the PyPTO codegen header.
    DIoUTiling* tilingData = context->GetTilingData<DIoUTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->totalNum = totalNum;
    tilingData->perCore = perCore;

    // Block dim and tiling key.
    context->SetBlockDim(static_cast<uint32_t>(needCoreNum));
    // Field order: trans, mode; mode: 0=iou, 1=iof.
    context->SetTilingKey(GET_TPL_TILING_KEY(trans ? 1U : 0U, isIof ? 1U : 0U));

    OP_LOGD(opName, "Exit DIoUTilingFunc: totalNum=%ld perCore=%ld blockDim=%ld", totalNum, perCore, needCoreNum);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForDIoU([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DIoU).Tiling(DIoUTilingFunc).TilingParse<DIoUCompileInfo>(TilingParseForDIoU);
} // namespace optiling
