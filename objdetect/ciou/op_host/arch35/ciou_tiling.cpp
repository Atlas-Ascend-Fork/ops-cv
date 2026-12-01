/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <climits>
#include <cstring>
#include <string>

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "util/math_util.h"
#include "../../op_kernel/arch35/ciou_tiling_data.h"
#include "../../op_kernel/arch35/ciou_tiling_key.h"

namespace optiling {

constexpr uint32_t DCACHE_SIZE = 128 * 1024;
// dav_3510 VL_F = GetVecLen()/sizeof(float) == 64; keep in sync with kernel.
constexpr int64_t ELEM_ALIGN = 64;
constexpr int64_t IN_CH = 8;
constexpr int64_t PHYS_BUF = 3;
constexpr int64_t BOX_DIM0 = 4;
constexpr int64_t SHAPE_DIM_NUM = 2;
constexpr size_t IDX_BBOXES = 0;
constexpr size_t IDX_GTBOXES = 1;
constexpr size_t ATTR_IDX_TRANS = 0;
constexpr size_t ATTR_IDX_IS_CROSS = 1;
constexpr size_t ATTR_IDX_MODE = 2;
constexpr size_t ATTR_IDX_ATAN_SUB_FLAG = 3;
constexpr int32_t FP16_BYTES = 2;
constexpr int32_t FP32_BYTES = 4;
constexpr int64_t MIN_CORE_NUM = 1;
constexpr uint32_t SCHEDULE_MODE_NORMAL = 0;
constexpr size_t WORKSPACE_NUM = 1;

struct CIoUCompileInfo {};

static ge::graphStatus TilingParseForCIoU([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateInputDtypes(gert::TilingContext* context)
{
    const auto* bboxesDesc = context->GetInputDesc(IDX_BBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesDesc);
    const auto* gtboxesDesc = context->GetInputDesc(IDX_GTBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, gtboxesDesc);

    const ge::DataType bboxesDtype = bboxesDesc->GetDataType();
    const ge::DataType gtboxesDtype = gtboxesDesc->GetDataType();
    if (bboxesDtype != ge::DT_FLOAT16 && bboxesDtype != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "bboxes",
                                              std::to_string(static_cast<int32_t>(bboxesDtype)).c_str(),
                                              "allowed dtypes are {DT_FLOAT16, DT_FLOAT}");
        return ge::GRAPH_FAILED;
    }
    if (gtboxesDtype != ge::DT_FLOAT16 && gtboxesDtype != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "gtboxes",
                                              std::to_string(static_cast<int32_t>(gtboxesDtype)).c_str(),
                                              "allowed dtypes are {DT_FLOAT16, DT_FLOAT}");
        return ge::GRAPH_FAILED;
    }
    if (bboxesDtype != gtboxesDtype) {
        const std::string dtypeMsg = "bboxes=" + std::to_string(static_cast<int32_t>(bboxesDtype)) +
                                     ", gtboxes=" + std::to_string(static_cast<int32_t>(gtboxesDtype));
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "bboxes, gtboxes", dtypeMsg.c_str(),
                                               "bboxes and gtboxes dtype must be equal");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateAttrs(gert::TilingContext* context, bool& trans, bool& isCross, const char*& modeStr,
                                     bool& atanSubFlag)
{
    const gert::RuntimeAttrs* runtimeAttrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, runtimeAttrs);
    const bool* transPtr = runtimeAttrs->GetBool(ATTR_IDX_TRANS);
    OP_CHECK_NULL_WITH_CONTEXT(context, transPtr);
    const bool* isCrossPtr = runtimeAttrs->GetBool(ATTR_IDX_IS_CROSS);
    OP_CHECK_NULL_WITH_CONTEXT(context, isCrossPtr);
    modeStr = runtimeAttrs->GetStr(ATTR_IDX_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context, modeStr);
    const bool* atanSubFlagPtr = runtimeAttrs->GetBool(ATTR_IDX_ATAN_SUB_FLAG);
    OP_CHECK_NULL_WITH_CONTEXT(context, atanSubFlagPtr);

    trans = *transPtr;
    isCross = *isCrossPtr;
    atanSubFlag = *atanSubFlagPtr;

    if (isCross) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "is_cross", "true",
                                              "only is_cross=false is supported");
        return ge::GRAPH_FAILED;
    }
    if (!atanSubFlag) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "atan_sub_flag", "false",
                                              "only atan_sub_flag=true is supported");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateShapes(gert::TilingContext* context, const gert::Shape& bboxesShape,
                                      const gert::Shape& gtboxesShape, int64_t& totalNum)
{
    if (bboxesShape.GetDimNum() != SHAPE_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "bboxes", std::to_string(bboxesShape.GetDimNum()).c_str(),
                                     "2");
        return ge::GRAPH_FAILED;
    }
    if (gtboxesShape.GetDimNum() != SHAPE_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "gtboxes",
                                     std::to_string(gtboxesShape.GetDimNum()).c_str(), "2");
        return ge::GRAPH_FAILED;
    }
    if (bboxesShape.GetDim(0) != BOX_DIM0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "bboxes.shape[0]",
                                              std::to_string(bboxesShape.GetDim(0)).c_str(), "expected 4");
        return ge::GRAPH_FAILED;
    }
    if (gtboxesShape.GetDim(0) != BOX_DIM0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "gtboxes.shape[0]",
                                              std::to_string(gtboxesShape.GetDim(0)).c_str(), "expected 4");
        return ge::GRAPH_FAILED;
    }

    totalNum = bboxesShape.GetDim(1);
    const int64_t gtNum = gtboxesShape.GetDim(1);
    if (totalNum != gtNum) {
        const std::string shapeMsg = "bboxes=[4," + std::to_string(totalNum) + "], gtboxes=[4," +
                                     std::to_string(gtNum) + "]";
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "bboxes, gtboxes", shapeMsg.c_str(),
                                               "bboxes.N and gtboxes.N must be equal when is_cross=false");
        return ge::GRAPH_FAILED;
    }
    if (totalNum < 0 || totalNum > static_cast<int64_t>(INT32_MAX)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "bboxes.shape[1]",
                                              std::to_string(totalNum).c_str(), "N must be in [0, INT32_MAX]");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseMode(gert::TilingContext* context, const char* modeStr, int32_t& modeEnum)
{
    if (strcmp(modeStr, "iou") == 0) {
        modeEnum = static_cast<int32_t>(CIOU_TPL_KEY_MODE_IOU);
        return ge::GRAPH_SUCCESS;
    }
    if (strcmp(modeStr, "iof") == 0) {
        modeEnum = static_cast<int32_t>(CIOU_TPL_KEY_MODE_IOF);
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "mode", modeStr, "expected 'iou' or 'iof'");
    return ge::GRAPH_FAILED;
}

static int64_t CalcMaxTileN(int64_t usableUb, int32_t dtypeBytes)
{
    int64_t perBuf = usableUb / PHYS_BUF;
    int64_t maxTile = perBuf / (IN_CH * dtypeBytes);
    maxTile = (maxTile / ELEM_ALIGN) * ELEM_ALIGN;
    if (maxTile < ELEM_ALIGN) {
        maxTile = ELEM_ALIGN;
    }
    return maxTile;
}

static void FillEmptyTileParams(CIoUTilingData* tiling, int32_t dtypeBytes)
{
    tiling->tileN = 0;
    tiling->tileNTail = 0;
    tiling->numTiles = 0;
    tiling->numCores = static_cast<int32_t>(MIN_CORE_NUM);
    tiling->tilesMain = 0;
    tiling->coresTail = 0;
    tiling->perBufBytes = static_cast<int32_t>(IN_CH * ELEM_ALIGN * dtypeBytes);
}

static void FillRegbaseTileParams(CIoUTilingData* tiling, int64_t totalNum, int64_t physicalCoreNum, uint64_t ubSize,
                                  int32_t dtypeBytes)
{
    // UB: 3 physical buffers. Capacity uses input footprint: 8 * tileN * dtypeBytes per buffer.
    int64_t usableUb = static_cast<int64_t>(ubSize);
    if (usableUb > static_cast<int64_t>(DCACHE_SIZE)) {
        usableUb -= static_cast<int64_t>(DCACHE_SIZE);
    }
    if (totalNum <= 0) {
        FillEmptyTileParams(tiling, dtypeBytes);
        return;
    }

    int64_t tileN = CalcMaxTileN(usableUb, dtypeBytes);
    if (tileN > totalNum) {
        tileN = ((totalNum + ELEM_ALIGN - 1) / ELEM_ALIGN) * ELEM_ALIGN;
        if (tileN < ELEM_ALIGN) {
            tileN = ELEM_ALIGN;
        }
    }
    int64_t numTiles = Ops::Base::CeilDiv(totalNum, tileN);
    int64_t numCores = (numTiles < physicalCoreNum) ? numTiles : physicalCoreNum;
    if (numCores < MIN_CORE_NUM) {
        numCores = MIN_CORE_NUM;
    }
    int64_t tilesMain = numTiles / numCores;
    int64_t coresTail = numTiles % numCores;
    int64_t tileNTail = totalNum - (numTiles - 1) * tileN;
    if (tileNTail <= 0) {
        tileNTail = tileN;
    }

    tiling->tileN = static_cast<int32_t>(tileN);
    tiling->tileNTail = static_cast<int32_t>(tileNTail);
    tiling->numTiles = static_cast<int32_t>(numTiles);
    tiling->numCores = static_cast<int32_t>(numCores);
    tiling->tilesMain = static_cast<int32_t>(tilesMain);
    tiling->coresTail = static_cast<int32_t>(coresTail);
    tiling->perBufBytes = static_cast<int32_t>(IN_CH * tileN * dtypeBytes);
}

static ge::graphStatus FetchCoreNumAndUb(gert::TilingContext* context,
                                         platform_ascendc::PlatformAscendC& ascendcPlatform, int64_t& physicalCoreNum,
                                         uint64_t& ubSize)
{
    physicalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(physicalCoreNum == 0, OP_LOGE(context, "CIoU: physicalCoreNum is 0"), return ge::GRAPH_FAILED);

    ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "CIoU: ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ApplyTilingOutputs(gert::TilingContext* context, CIoUTilingData* tiling, uint64_t tilingKey)
{
    const int32_t blockDim = (tiling->numCores > 0) ? tiling->numCores : static_cast<int32_t>(MIN_CORE_NUM);
    OP_CHECK_IF(context->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CIoU: SetBlockDim failed, blockDim=%d", blockDim), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetScheduleMode(SCHEDULE_MODE_NORMAL) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CIoU: SetScheduleMode failed"), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;
    OP_CHECK_IF(context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "CIoU: SetTilingKey failed, key=%lu", tilingKey), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseTilingInputs(gert::TilingContext* context, bool& trans, int32_t& modeEnum,
                                         int64_t& totalNum, int32_t& dtypeBytes)
{
    auto bboxesShapePtr = context->GetInputShape(IDX_BBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesShapePtr);
    auto gtboxesShapePtr = context->GetInputShape(IDX_GTBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, gtboxesShapePtr);

    bool isCross = false;
    bool atanSubFlag = true;
    const char* modeStr = nullptr;
    if (ValidateAttrs(context, trans, isCross, modeStr, atanSubFlag) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateShapes(context, bboxesShapePtr->GetStorageShape(), gtboxesShapePtr->GetStorageShape(), totalNum) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ParseMode(context, modeStr, modeEnum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const auto* bboxesDesc = context->GetInputDesc(IDX_BBOXES);
    OP_CHECK_NULL_WITH_CONTEXT(context, bboxesDesc);
    dtypeBytes = (bboxesDesc->GetDataType() == ge::DT_FLOAT16) ? FP16_BYTES : FP32_BYTES;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CIoUTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context, "Enter TilingCIoU");
    if (ValidateInputDtypes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t physicalCoreNum = 0;
    uint64_t ubSize = 0;
    if (FetchCoreNumAndUb(context, ascendcPlatform, physicalCoreNum, ubSize) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    bool trans = false;
    int32_t modeEnum = 0;
    int64_t totalNum = 0;
    int32_t dtypeBytes = FP32_BYTES;
    if (ParseTilingInputs(context, trans, modeEnum, totalNum, dtypeBytes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    CIoUTilingData* tiling = context->GetTilingData<CIoUTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(CIoUTilingData), 0, sizeof(CIoUTilingData)) != EOK,
                OP_LOGE(context, "CIoU: Failed to memset tiling data"), return ge::GRAPH_FAILED);

    tiling->totalNum = static_cast<int32_t>(totalNum);
    FillRegbaseTileParams(tiling, totalNum, physicalCoreNum, ubSize, dtypeBytes);

    const uint32_t transKey = trans ? CIOU_TPL_KEY_TRANS_XYWH : CIOU_TPL_KEY_TRANS_XYXY;
    const uint32_t modeKey = (modeEnum == static_cast<int32_t>(CIOU_TPL_KEY_MODE_IOU)) ? CIOU_TPL_KEY_MODE_IOU :
                                                                                         CIOU_TPL_KEY_MODE_IOF;
    if (ApplyTilingOutputs(context, tiling, GET_TPL_TILING_KEY(transKey, modeKey)) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGI(context, "CIoU tiling: totalNum=%ld blockDim=%d", totalNum, tiling->numCores);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CIoU).Tiling(CIoUTilingFunc).TilingParse<CIoUCompileInfo>(TilingParseForCIoU);
} // namespace optiling
