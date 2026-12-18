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
 * \file yolo_tiling.cpp
 * \brief Tiling implementation for yolo operator
 */

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "objdetect/yolo/op_kernel/arch35/yolo_tiling_data.h"
#include "objdetect/yolo/op_kernel/arch35/yolo_tiling_key.h"
#include <cstring>
#include <limits>
#include <string>

namespace optiling {

constexpr int64_t PER_CORE_MIN = 1024;
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr uint32_t STATIC_UB_ESTIMATE = 0;

struct YoloCompileInfo {
    std::string _pattern;
};

static int64_t CeilDiv(int64_t a, int64_t b) { return a / b + ((a % b) != 0 ? 1 : 0); }

static bool SafeAdd(int64_t a, int64_t b, int64_t& out)
{
    if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

static bool SafeMul(int64_t a, int64_t b, int64_t& out)
{
    if (a < 0 || b < 0) {
        return false;
    }
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

// Compute CeilX(count * 2 + 32, 32) / 2 without overflowing int64.
static bool AlignedOutputWidth(int64_t count, int64_t& out)
{
    int64_t doubled = 0;
    int64_t padded = 0;
    int64_t rounded = 0;
    if (!SafeMul(count, 2, doubled) || !SafeAdd(doubled, 32, padded) || !SafeAdd(padded, 31, rounded)) {
        return false;
    }
    return SafeMul(rounded / 32, 16, out);
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    const char* opName = context->GetNodeName();
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(opName, "tiling", "coreNum", "0", "coreNum is 0"),
                return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(opName, "tiling", "ubSize", "0", "ubSize is 0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// Extract and validate input shape and attributes
static ge::graphStatus ExtractAndValidate(gert::TilingContext* context, int64_t& N, int64_t& HW, int64_t& boxes,
                                          int64_t& classes)
{
    const char* opName = context->GetNodeName();
    auto xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_IF(
        xShape->GetStorageShape().GetDimNum() < 4,
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName, "x", std::to_string(xShape->GetStorageShape().GetDimNum()).c_str(), "input dim num must be >= 4"),
        return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* boxesPtr = attrs->GetInt(0);
    const int64_t* coordsPtr = attrs->GetInt(1);
    const int64_t* classesPtr = attrs->GetInt(2);
    boxes = (boxesPtr != nullptr) ? *boxesPtr : 3;
    int64_t coords = (coordsPtr != nullptr) ? *coordsPtr : 4;
    classes = (classesPtr != nullptr) ? *classesPtr : 80;

    OP_CHECK_IF(coords != 4, OP_LOGE_FOR_INVALID_VALUE(opName, "coords", std::to_string(coords).c_str(), "4"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        boxes <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "boxes", std::to_string(boxes).c_str(), "boxes must be > 0"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(classes <= 0 || classes > 1024,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "classes", std::to_string(classes).c_str(),
                                                      "classes must be in [1, 1024]"),
                return ge::GRAPH_FAILED);

    N = xShape->GetStorageShape().GetDim(0);
    int64_t C = xShape->GetStorageShape().GetDim(1);
    int64_t H = xShape->GetStorageShape().GetDim(2);
    int64_t W = xShape->GetStorageShape().GetDim(3);
    OP_CHECK_IF(N <= 0, OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "N", std::to_string(N).c_str(), "N must be >= 1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(H <= 0 || W <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName, "H, W", (std::to_string(H) + ", " + std::to_string(W)).c_str(), "H and W must be > 0"),
                return ge::GRAPH_FAILED);
    // The tiling data stores N and boxes as int32 and the kernel consumes them as int32;
    // reject values that cannot be represented instead of silently narrowing.
    OP_CHECK_IF(N > static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "N", std::to_string(N).c_str(), "N must fit in int32"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(boxes > static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "boxes", std::to_string(boxes).c_str(),
                                                      "boxes must fit in int32"),
                return ge::GRAPH_FAILED);
    int64_t expectedC = 0;
    OP_CHECK_IF(!SafeMul(boxes, coords + 1 + classes, expectedC),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "boxes*(coords+1+classes)", "overflow",
                                                      "boxes*(coords+1+classes) must fit in int64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(C != expectedC,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName, "C", std::to_string(C).c_str(),
                    ("expected boxes*(coords+1+classes)=" + std::to_string(expectedC)).c_str()),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SafeMul(H, W, HW),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "H*W", "overflow", "H*W must fit in int64"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// Validate input and output dtypes: all tensors must use the same float16 or float32 dtype.
static ge::graphStatus ValidateDtype(gert::TilingContext* context)
{
    const char* opName = context->GetNodeName();
    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::DataType xDataType = xDesc->GetDataType();
    OP_CHECK_IF(
        xDataType != ge::DT_FLOAT16 && xDataType != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "x", std::to_string(static_cast<int32_t>(xDataType)).c_str(),
                                               "x dtype must be float16/float32"),
        return ge::GRAPH_FAILED);

    auto coordDataDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, coordDataDesc);
    const ge::DataType coordDataType = coordDataDesc->GetDataType();
    OP_CHECK_IF(coordDataType != ge::DT_FLOAT16 && coordDataType != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "coord_data",
                                                       std::to_string(static_cast<int32_t>(coordDataType)).c_str(),
                                                       "coord_data dtype must be float16/float32"),
                return ge::GRAPH_FAILED);

    auto objProbDesc = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, objProbDesc);
    const ge::DataType objProbDataType = objProbDesc->GetDataType();
    OP_CHECK_IF(objProbDataType != ge::DT_FLOAT16 && objProbDataType != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "obj_prob",
                                                       std::to_string(static_cast<int32_t>(objProbDataType)).c_str(),
                                                       "obj_prob dtype must be float16/float32"),
                return ge::GRAPH_FAILED);

    auto classesProbDesc = context->GetOutputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, classesProbDesc);
    const ge::DataType classesProbDataType = classesProbDesc->GetDataType();
    OP_CHECK_IF(classesProbDataType != ge::DT_FLOAT16 && classesProbDataType != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    opName, "classes_prob", std::to_string(static_cast<int32_t>(classesProbDataType)).c_str(),
                    "classes_prob dtype must be float16/float32"),
                return ge::GRAPH_FAILED);

    const std::string actualDtypes = std::to_string(static_cast<int32_t>(xDataType)) + ", " +
                                     std::to_string(static_cast<int32_t>(coordDataType)) + ", " +
                                     std::to_string(static_cast<int32_t>(objProbDataType)) + ", " +
                                     std::to_string(static_cast<int32_t>(classesProbDataType));
    OP_CHECK_IF(
        coordDataType != xDataType || objProbDataType != xDataType || classesProbDataType != xDataType,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "x, coord_data, obj_prob, classes_prob", actualDtypes.c_str(),
                                               "x and all outputs must have the same dtype"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// Validate input and output storage formats: accept ND and NCHW, both of which carry the
// linear NCHW layout (N, C, H, W) the kernel reads/writes. Other layouts (e.g. NHWC) are
// rejected explicitly so the channel dimension is never silently misinterpreted.
static bool IsNchwOrNdFormat(const ge::Format format) { return format == ge::FORMAT_ND || format == ge::FORMAT_NCHW; }

static ge::graphStatus ValidateFormat(gert::TilingContext* context)
{
    const char* opName = context->GetNodeName();
    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::Format xFormat = xDesc->GetStorageFormat();
    OP_CHECK_IF(!IsNchwOrNdFormat(xFormat),
                OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                    opName, "x", std::to_string(static_cast<int32_t>(xFormat)).c_str(), "x format must be ND or NCHW"),
                return ge::GRAPH_FAILED);

    auto coordDataDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, coordDataDesc);
    const ge::Format coordDataFormat = coordDataDesc->GetStorageFormat();
    OP_CHECK_IF(!IsNchwOrNdFormat(coordDataFormat),
                OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(opName, "coord_data",
                                                        std::to_string(static_cast<int32_t>(coordDataFormat)).c_str(),
                                                        "coord_data format must be ND or NCHW"),
                return ge::GRAPH_FAILED);

    auto objProbDesc = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, objProbDesc);
    const ge::Format objProbFormat = objProbDesc->GetStorageFormat();
    OP_CHECK_IF(!IsNchwOrNdFormat(objProbFormat),
                OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(opName, "obj_prob",
                                                        std::to_string(static_cast<int32_t>(objProbFormat)).c_str(),
                                                        "obj_prob format must be ND or NCHW"),
                return ge::GRAPH_FAILED);

    auto classesProbDesc = context->GetOutputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, classesProbDesc);
    const ge::Format classesProbFormat = classesProbDesc->GetStorageFormat();
    OP_CHECK_IF(!IsNchwOrNdFormat(classesProbFormat),
                OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(opName, "classes_prob",
                                                        std::to_string(static_cast<int32_t>(classesProbFormat)).c_str(),
                                                        "classes_prob format must be ND or NCHW"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// Determine yolo_mode from yolo_version, softmax, background attributes
static int32_t DetermineYoloMode(gert::TilingContext* context)
{
    const char* opName = context->GetNodeName();
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const char* version = attrs->GetStr(3);
    const bool* softmaxPtr = attrs->GetBool(4);
    const bool* backgroundPtr = attrs->GetBool(5);
    bool softmax = (softmaxPtr != nullptr) ? *softmaxPtr : false;
    bool background = (backgroundPtr != nullptr) ? *backgroundPtr : false;

    if (version != nullptr && strcmp(version, "V3") == 0) {
        return YOLO_MODE_1;
    }
    if (version != nullptr && strcmp(version, "V2") == 0) {
        if (!softmax && !background)
            return YOLO_MODE_1;
        if (softmax && !background)
            return YOLO_MODE_2;
        if (!softmax && background)
            return YOLO_MODE_3;
        return YOLO_MODE_4;
    }
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "yolo_version", (version != nullptr) ? version : "null",
                                          "yolo_version must be \"V2\" or \"V3\"");
    return -1;
}

static ge::graphStatus YoloTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context, "Enter TilingYolo");
    const char* opName = context->GetNodeName();
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(ValidateDtype(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ValidateDtype failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateFormat(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ValidateFormat failed"),
                return ge::GRAPH_FAILED);

    int64_t N = 0, HW = 0, boxes = 0, classes = 0;
    OP_CHECK_IF(ExtractAndValidate(context, N, HW, boxes, classes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ExtractAndValidate error"), return ge::GRAPH_FAILED);

    int32_t yoloMode = DetermineYoloMode(context);
    OP_CHECK_IF(yoloMode < 0, OP_LOGE(context, "DetermineYoloMode error"), return ge::GRAPH_FAILED);

    // Ascend950PR channel-permute path: the DMA-through-UB kernel only exists for this generation.
    // Its queues + ones buffer need CHANNEL_PERMUTE_UB_BYTES of dynamic UB, which is only what is
    // left after the DCache/static reservation below, so gate on that budget instead of raw ubSize.
    constexpr uint64_t CHANNEL_PERMUTE_UB_BYTES = 122880; // measured TPipe budget of the kernel
    constexpr uint64_t CHANNEL_PERMUTE_MIN_UB = DCACHE_SIZE + STATIC_UB_ESTIMATE + CHANNEL_PERMUTE_UB_BYTES;
    constexpr int64_t CHANNEL_PERMUTE_PAD_MIN = 16;
    constexpr int64_t CHANNEL_PERMUTE_PAD_MAX = 32;
    constexpr int64_t CHANNEL_PERMUTE_UNIT_FLOATS = 25080; // boxes * HW of the frozen geometry
    constexpr int64_t CHANNEL_PERMUTE_ROW_FLOATS = 640;    // kernel ROW_STAGE_FLOATS (coord row stage)
    // Dynamic UB budget of the general vector path (queues + 6 float tile buffers at
    // YOLO_SIMD_BLOCK points, measured ~80 KiB for fp32).
    constexpr uint64_t GENERAL_SIMD_UB_BYTES = 96 * 1024;
    bool socIs950 = false;
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
        socIs950 = (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950);
    }
    auto xDesc = context->GetInputDesc(0);
    const bool isFloat32 = (xDesc != nullptr && xDesc->GetDataType() == ge::DT_FLOAT);
    bool useChannelPermute = (yoloMode == YOLO_MODE_1 && socIs950 && ubSize >= CHANNEL_PERMUTE_MIN_UB && isFloat32);

    // Core splitting: two-step method
    int64_t totalPoints = 0;
    OP_CHECK_IF(!SafeMul(N, boxes, totalPoints) || !SafeMul(totalPoints, HW, totalPoints),
                OP_LOGE(context, "N*boxes*H*W overflows int64"), return ge::GRAPH_FAILED);
    int64_t perCoreElements = CeilDiv(totalPoints, coreNum);
    if (perCoreElements < PER_CORE_MIN) {
        perCoreElements = PER_CORE_MIN;
    }
    int64_t needCoreNum = CeilDiv(totalPoints, perCoreElements);

    // Compute CeilX-aligned output dimensions (must match yolo_infershape.cpp)
    // CeilX(size, 32) = (size + 31) / 32 * 32
    // ceilHW = CeilX(HW * 2 + 32, 32) / 2
    // ceilBoxesHw = CeilX(boxes * HW * 2 + 32, 32) / 2
    int64_t boxesHw = 0;
    int64_t ceilHW = 0;
    int64_t ceilBoxesHw = 0;
    OP_CHECK_IF(
        !SafeMul(boxes, HW, boxesHw) || !AlignedOutputWidth(HW, ceilHW) || !AlignedOutputWidth(boxesHw, ceilBoxesHw),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x", "overflow",
                                              "The aligned output dimension overflows int64"),
        return ge::GRAPH_FAILED);

    // Validate that every element count the kernel will compute fits in int64. The kernel
    // uses the same evaluation order to select a 32/64-bit index width, so accepting only
    // non-overflowing shapes keeps that dispatch decision well defined.
    int64_t expectedC = 0;
    OP_CHECK_IF(!SafeMul(boxes, 5 + classes, expectedC), OP_LOGE(context, "boxes*(coords+1+classes) overflows int64"),
                return ge::GRAPH_FAILED);
    int64_t inputElements = 0;
    int64_t coordElements = 0;
    int64_t objElements = 0;
    int64_t clsElements = 0;
    int64_t tmp = 0;
    OP_CHECK_IF(!SafeMul(N, expectedC, inputElements) || !SafeMul(inputElements, HW, inputElements),
                OP_LOGE(context, "input element count overflows int64"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SafeMul(N, 4, tmp) || !SafeMul(tmp, boxes, tmp) || !SafeMul(tmp, ceilHW, coordElements),
                OP_LOGE(context, "coord_data element count overflows int64"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SafeMul(N, ceilBoxesHw, objElements), OP_LOGE(context, "obj_prob element count overflows int64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SafeMul(N, classes, tmp) || !SafeMul(tmp, ceilBoxesHw, clsElements),
                OP_LOGE(context, "classes_prob element count overflows int64"), return ge::GRAPH_FAILED);
    (void)inputElements;
    (void)coordElements;
    (void)objElements;
    (void)clsElements;

    // Fill TilingData
    YoloTilingData* tiling = context->GetTilingData<YoloTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->N = static_cast<int32_t>(N);
    tiling->boxes = static_cast<int32_t>(boxes);
    tiling->classes = static_cast<int32_t>(classes);
    tiling->HW = HW;
    tiling->ceilHW = ceilHW;
    tiling->ceilBoxesHw = ceilBoxesHw;

    // The channel-permute path owns every AIV core and requires the kernel's frozen geometry:
    // boxes * HW == UNIT_FLOATS, the coord row stage fits ROW_STAGE_FLOATS, and both pads fit the
    // Duplicate band. Keep this in sync with the gate in yolo_simd_channel_permute.h.
    if (useChannelPermute) {
        const int64_t unitFloats = boxesHw;
        const int64_t padCls = ceilBoxesHw - unitFloats;
        const int64_t padCoord = ceilHW - HW;
        useChannelPermute = (unitFloats == CHANNEL_PERMUTE_UNIT_FLOATS && ceilHW <= CHANNEL_PERMUTE_ROW_FLOATS &&
                             padCls >= CHANNEL_PERMUTE_PAD_MIN && padCls <= CHANNEL_PERMUTE_PAD_MAX &&
                             padCoord >= CHANNEL_PERMUTE_PAD_MIN && padCoord <= CHANNEL_PERMUTE_PAD_MAX);
    }

    // General vector path: all modes / dtypes / geometries on Ascend950 when UB allows.
    bool useSimd = (!useChannelPermute && socIs950 &&
                    ubSize >= DCACHE_SIZE + STATIC_UB_ESTIMATE + GENERAL_SIMD_UB_BYTES);
    tiling->useSimd = useSimd ? 1 : 0;

    int64_t simdBlocksPerImg = 0;
    int64_t simdTotalBlocks = 0;
    int64_t simdCoreNum = needCoreNum;
    if (useSimd) {
        simdBlocksPerImg = CeilDiv(boxesHw, static_cast<int64_t>(YOLO_SIMD_BLOCK));
        OP_CHECK_IF(!SafeMul(N, simdBlocksPerImg, simdTotalBlocks),
                    OP_LOGE(context, "N * ceil(boxes*HW/BLOCK) overflows int64"), return ge::GRAPH_FAILED);
        simdCoreNum = (simdTotalBlocks < coreNum) ? simdTotalBlocks : coreNum;
        if (simdCoreNum < 1) {
            simdCoreNum = 1;
        }
    }
    context->SetBlockDim(static_cast<uint32_t>(useChannelPermute ? coreNum : (useSimd ? simdCoreNum : needCoreNum)));
    context->SetTilingKey(
        GET_TPL_TILING_KEY(static_cast<uint64_t>(useChannelPermute ? YOLO_MODE_1_CHANNEL_PERMUTE : yoloMode)));

    // Workspace
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;

    // LocalMemory (DCache + dynamic UB)
    OP_CHECK_IF(ubSize <= DCACHE_SIZE + STATIC_UB_ESTIMATE,
                OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(
                    opName, "tiling", "ubSize", std::to_string(ubSize).c_str(),
                    ("ubSize must be greater than DCACHE_SIZE + STATIC_UB_ESTIMATE (threshold " +
                     std::to_string(DCACHE_SIZE + STATIC_UB_ESTIMATE) + ")")
                        .c_str()),
                return ge::GRAPH_FAILED);
    context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForYolo(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<YoloCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    compileInfo->_pattern = "ElemWise";
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Yolo).Tiling(YoloTilingFunc).TilingParse<YoloCompileInfo>(TilingParseForYolo);

} // namespace optiling
