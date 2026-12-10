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
 * \file sync_resize_bilinear_v2_grad_tiling.cpp
 * \brief 校验输入并生成PyPTO-Pro kernel的有理坐标与路由参数。
 */

#include <cstdint>
#include <cmath>
#include <numeric>
#include <limits>

#include "SyncResizeBilinearV2GradTilingKey_tilingkey.h"
#include "SyncResizeBilinearV2GradTiling_tiling.h"

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "util/math_util.h"

namespace optiling {

// 输入输出索引
constexpr size_t INPUT_GRADS_IDX = 0;
constexpr size_t INPUT_ORIGINAL_IMAGE_IDX = 1;
constexpr size_t OUTPUT_Y_IDX = 0;
// 属性索引（与def.cpp声明顺序一致）
constexpr size_t ATTR_SIZE_IDX = 0;
constexpr size_t ATTR_ORI_IMAGE_SIZE_IDX = 1;
constexpr size_t ATTR_SRC_START_W_IDX = 2;
constexpr size_t ATTR_DST_START_W_IDX = 3;
constexpr size_t ATTR_ALIGN_CORNERS_IDX = 4;
constexpr size_t ATTR_HALF_PIXEL_CENTERS_IDX = 5;
constexpr size_t SIZE_LIST_NUM = 2;
// 维度
constexpr size_t DIM_LEN_4D = 4;
constexpr size_t N_DIM_IDX = 0;
constexpr size_t C_DIM_IDX_NCHW = 1;
constexpr size_t H_DIM_IDX_NCHW = 2;
constexpr size_t W_DIM_IDX_NCHW = 3;
constexpr size_t H_DIM_IDX_NHWC = 1;
constexpr size_t W_DIM_IDX_NHWC = 2;
constexpr size_t C_DIM_IDX_NHWC = 3;
constexpr uint64_t DETERMINISTIC_GATHER = 1;
constexpr uint64_t DETERMINISTIC_SEPARABLE = 2;
constexpr int64_t MIN_DIM_SIZE = 1;

// Tiny 路径用输出数、tap数和总工作量限制标量扫描，最小行数/输入数用于摊薄启动开销。
constexpr int64_t TINY_MAX_OUTPUT_ELEMS = 4096;
constexpr int64_t TINY_MAX_TAPS = 48;
constexpr int64_t TINY_MAX_WORK = 60000;
constexpr int64_t TINY_MIN_ROWS = 64;
constexpr int64_t TINY_MIN_GRADS_ELEMS = 4096;
// Form-X 限制输出宽度和指令组数，避免单核扫描开销过大。
constexpr int64_t FORM_X_MAX_OUTPUT_WIDTH = 1024;
constexpr int64_t FORM_X_MAX_WORK_GROUPS = 4096;
constexpr int64_t FORM_X_MIN_UPSAMPLE_RATIO = 4;
// Form-X/Y 成本模型沿用已有 A5 拟合，扫描成本保留 4 倍余量。
constexpr double FORM_XY_SCAN_COST_MARGIN = 4.0;
// H 稀疏性判定要求活跃行不超过总行数的四分之一。
constexpr int64_t SPARSE_ROW_REDUCTION_FACTOR = 4;
// Form-G 需要足够行组提供并行度，并将逐列收缩限制在窄输出宽度。
constexpr int64_t FORM_G_MIN_GROUPS = 8;
constexpr int64_t FORM_G_MAX_OUTPUT_WIDTH = 16;
// Form-Z/T 均加载完整的 [8,128] 窗口，输入下限保证加载不越界。
constexpr int64_t FORM_ZT_MIN_GRADS_ELEMS = 1024;
// Form-T 的 H 范围限制窗口覆盖与重复扫描成本。
constexpr int64_t FORM_T_MIN_INPUT_HEIGHT = 128;
constexpr int64_t FORM_T_MAX_INPUT_HEIGHT = 1000;
constexpr int64_t FP32_EXACT_INTEGER_LIMIT = int64_t(1) << 24;
// Form-W 限制宽度扩展比和输入规模，控制收缩收益与扫描工作量。
constexpr int64_t FORM_W_MIN_UPSAMPLE_RATIO = 4;
constexpr int64_t FORM_W_MIN_GRADS_ELEMS = 1024;
constexpr int64_t FORM_W_MAX_GRADS_ELEMS = int64_t(1) << 26;
// 多核可分离路径限制 partial 数量和 FP32 staging 容量，避免工作区膨胀。
constexpr int64_t MC_MAX_PARTIAL_ITEMS = 224;
constexpr int64_t MC_MAX_WORKSPACE_ELEMS = 4194304; // 16 MiB FP32 staging
constexpr double MC_MIN_NONEMPTY_FRACTION = 0.5;

BEGIN_TILING_DATA_DEF(SyncResizeBilinearV2GradTilingData)
TILING_DATA_FIELD_DEF(int64_t, lenN)
TILING_DATA_FIELD_DEF(int64_t, lenC)
TILING_DATA_FIELD_DEF(int64_t, lenSrcH)
TILING_DATA_FIELD_DEF(int64_t, lenSrcW)
TILING_DATA_FIELD_DEF(int64_t, lenDesH)
TILING_DATA_FIELD_DEF(int64_t, lenDesW)
TILING_DATA_FIELD_DEF(float, overflowInvScale)
TILING_DATA_FIELD_DEF(float, overflowScale)
TILING_DATA_FIELD_DEF(int64_t, isNHWC)
TILING_DATA_FIELD_DEF(int64_t, numBaseH)
TILING_DATA_FIELD_DEF(int64_t, numStepH)
TILING_DATA_FIELD_DEF(int64_t, denH)
TILING_DATA_FIELD_DEF(int64_t, numBaseW)
TILING_DATA_FIELD_DEF(int64_t, numStepW)
TILING_DATA_FIELD_DEF(int64_t, denW)
TILING_DATA_FIELD_DEF(int64_t, rowElems)
TILING_DATA_FIELD_DEF(int64_t, rowsTotal)
TILING_DATA_FIELD_DEF(int64_t, groupRows)
TILING_DATA_FIELD_DEF(int64_t, wExt)
TILING_DATA_FIELD_DEF(int64_t, mcP)
TILING_DATA_FIELD_DEF(int64_t, mcWPerSeg)
TILING_DATA_FIELD_DEF(int64_t, mcWSegs)
TILING_DATA_FIELD_DEF(int64_t, spPath)
TILING_DATA_FIELD_DEF(int64_t, hLo)
TILING_DATA_FIELD_DEF(int64_t, hHi)
TILING_DATA_FIELD_DEF(int64_t, rowZeroFill)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(SyncResizeBilinearV2Grad, SyncResizeBilinearV2GradTilingData)

// 编译信息结构体
struct SyncResizeBilinearV2GradCompileInfo {
    int32_t coreNum = 0;
};

// 精确映射 srcPos(i)=(numBase+i*numStep)/den；退化轴映射到0，超出int64范围时失败。
static bool GetRational(int64_t srcSize, int64_t desSize, bool alignCorners, bool halfPixel, int64_t shift, int64_t off,
                        int64_t& numBase, int64_t& numStep, int64_t& den)
{
    __int128 step = srcSize;
    __int128 denominator = desSize;
    __int128 bias = 0;
    if (desSize < MIN_DIM_SIZE * 2) {
        step = 0;
        denominator = 1;
    } else if (halfPixel) {
        step *= 2;
        denominator *= 2;
        bias = static_cast<__int128>(srcSize) - desSize;
    } else if (alignCorners) {
        --step;
        --denominator;
    }
    const auto fitsInt64 = [](__int128 value) {
        return value >= std::numeric_limits<int64_t>::min() && value <= std::numeric_limits<int64_t>::max();
    };
    if (!fitsInt64(step) || !fitsInt64(denominator)) {
        return false;
    }
    const __int128 base = desSize < MIN_DIM_SIZE * 2 ?
                              0 :
                              static_cast<__int128>(off) * step - static_cast<__int128>(shift) * denominator + bias;
    if (!fitsInt64(base)) {
        return false;
    }
    const __int128 span = (static_cast<__int128>(desSize) - 1) * step;
    const __int128 guardedStep = std::max(step, static_cast<__int128>(1));
    const __int128 minDiff = -denominator - base;
    const __int128 maxDiff = (static_cast<__int128>(srcSize) - 2) * denominator - base;
    constexpr int64_t WINDOW_PADDING = 127;
    const __int128 windowEnd = (static_cast<__int128>(srcSize) + WINDOW_PADDING) * denominator;
    if (!fitsInt64(span) || !fitsInt64(base + span) || !fitsInt64(minDiff) || !fitsInt64(maxDiff) ||
        !fitsInt64(minDiff + guardedStep) || !fitsInt64(maxDiff + guardedStep) || !fitsInt64(windowEnd)) {
        return false;
    }
    numBase = static_cast<int64_t>(base);
    numStep = static_cast<int64_t>(step);
    den = static_cast<int64_t>(denominator);
    return true;
}

// Valid Form-T lanes form numH in FP32 before clamping it through capH.
// Bound the product, its offset and the clamp bound separately. Padding lanes
// are zero-masked before multiplication, so they need not restrict this range.
static bool IsFormTCoordinateRangeExact(int64_t srcHeight, int64_t desHeight, int64_t base, int64_t step,
                                        int64_t denominator)
{
    const auto exactInteger = [](__int128 value) {
        return value > -FP32_EXACT_INTEGER_LIMIT && value < FP32_EXACT_INTEGER_LIMIT;
    };
    const __int128 span = static_cast<__int128>(desHeight - 1) * step;
    const __int128 cap = static_cast<__int128>(srcHeight - 1) * denominator;
    return exactInteger(denominator) && exactInteger(span) && exactInteger(base) &&
           exactInteger(static_cast<__int128>(base) + span) && exactInteger(cap);
}

/*!
 * \brief SyncResizeBilinearV2Grad算子的tiling入口
 */
static ge::graphStatus SyncResizeBilinearV2GradTilingFunc(gert::TilingContext* context)
{
    auto platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "get aiv core num failed, coreNum is %ld", coreNum),
                return ge::GRAPH_FAILED);

    auto gradsShapePtr = context->GetInputShape(INPUT_GRADS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradsShapePtr);
    auto gradsDescPtr = context->GetInputDesc(INPUT_GRADS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradsDescPtr);
    const auto& gradsShape = gradsShapePtr->GetStorageShape();
    auto gradsDtype = gradsDescPtr->GetDataType();
    auto gradsFormat = gradsDescPtr->GetFormat().GetStorageFormat();

    auto originalImageShapePtr = context->GetInputShape(INPUT_ORIGINAL_IMAGE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, originalImageShapePtr);
    auto originalImageDescPtr = context->GetInputDesc(INPUT_ORIGINAL_IMAGE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, originalImageDescPtr);
    const auto& originalImageShape = originalImageShapePtr->GetStorageShape();
    auto imageDtype = originalImageDescPtr->GetDataType();
    auto imageFormat = originalImageDescPtr->GetFormat().GetStorageFormat();

    auto yShapePtr = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShapePtr);
    auto yDescPtr = context->GetOutputDesc(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yDescPtr);
    const auto& yShape = yShapePtr->GetStorageShape();
    auto yDtype = yDescPtr->GetDataType();
    auto yFormat = yDescPtr->GetFormat().GetStorageFormat();

    OP_CHECK_IF(
        gradsDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "grads", Ops::Base::ToString(gradsDtype).c_str(), "DT_FLOAT"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(imageDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "original_image",
                                          Ops::Base::ToString(imageDtype).c_str(), "DT_FLOAT"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yDtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "y", Ops::Base::ToString(yDtype).c_str(), "DT_FLOAT"),
                return ge::GRAPH_FAILED);

    // format约束：三者一致，且仅支持NCHW/NHWC
    OP_CHECK_IF(gradsFormat != imageFormat || gradsFormat != yFormat,
                OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
                    context->GetNodeName(), "grads, original_image and y",
                    (Ops::Base::ToString(gradsFormat) + ", " + Ops::Base::ToString(imageFormat) + " and " +
                     Ops::Base::ToString(yFormat))
                        .c_str(),
                    "The formats of inputs grads, original_image and output y must be the same"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        yFormat != ge::FORMAT_NCHW && yFormat != ge::FORMAT_NHWC,
        OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "y", Ops::Base::ToString(yFormat).c_str(), "NCHW or NHWC"),
        return ge::GRAPH_FAILED);
    const bool isNHWC = (yFormat == ge::FORMAT_NHWC);
    const size_t cIdx = isNHWC ? C_DIM_IDX_NHWC : C_DIM_IDX_NCHW;
    const size_t hIdx = isNHWC ? H_DIM_IDX_NHWC : H_DIM_IDX_NCHW;
    const size_t wIdx = isNHWC ? W_DIM_IDX_NHWC : W_DIM_IDX_NCHW;

    // shape约束：4D；y与original_image同形（autograd语义）；grads与y的N/C维一致
    OP_CHECK_IF(gradsShape.GetDimNum() != DIM_LEN_4D || yShape.GetDimNum() != DIM_LEN_4D,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                    context->GetNodeName(), "grads and y",
                    (std::to_string(gradsShape.GetDimNum()) + " and " + std::to_string(yShape.GetDimNum())).c_str(),
                    "The shapes of input grads and output y must be 4D"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(originalImageShape != yShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "original_image and y",
                    (Ops::Base::ToString(originalImageShape) + " and " + Ops::Base::ToString(yShape)).c_str(),
                    "The shapes of original_image and y must be the same"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gradsShape.GetDim(N_DIM_IDX) != yShape.GetDim(N_DIM_IDX),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and y",
                    (Ops::Base::ToString(gradsShape) + " and " + Ops::Base::ToString(yShape)).c_str(),
                    "The N-dimension of input grads and output y must be the same"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gradsShape.GetDim(cIdx) != yShape.GetDim(cIdx),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and y",
                    (Ops::Base::ToString(gradsShape) + " and " + Ops::Base::ToString(yShape)).c_str(),
                    "The C-dimension of input grads and output y must be the same"),
                return ge::GRAPH_FAILED);

    const int64_t lenN = yShape.GetDim(N_DIM_IDX);
    int64_t lenC = 0;
    int64_t lenSrcH = 0;
    int64_t lenSrcW = 0;
    int64_t lenDesH = 0;
    int64_t lenDesW = 0;
    if (isNHWC) {
        lenC = yShape.GetDim(C_DIM_IDX_NHWC);
        lenSrcH = yShape.GetDim(H_DIM_IDX_NHWC);
        lenSrcW = yShape.GetDim(W_DIM_IDX_NHWC);
        lenDesH = gradsShape.GetDim(H_DIM_IDX_NHWC);
        lenDesW = gradsShape.GetDim(W_DIM_IDX_NHWC);
    } else {
        lenC = yShape.GetDim(C_DIM_IDX_NCHW);
        lenSrcH = yShape.GetDim(H_DIM_IDX_NCHW);
        lenSrcW = yShape.GetDim(W_DIM_IDX_NCHW);
        lenDesH = gradsShape.GetDim(H_DIM_IDX_NCHW);
        lenDesW = gradsShape.GetDim(W_DIM_IDX_NCHW);
    }
    OP_CHECK_IF(lenN < MIN_DIM_SIZE || lenC < MIN_DIM_SIZE || lenSrcH < MIN_DIM_SIZE || lenSrcW < MIN_DIM_SIZE ||
                    lenDesH < MIN_DIM_SIZE || lenDesW < MIN_DIM_SIZE,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and y",
                    (Ops::Base::ToString(gradsShape) + " and " + Ops::Base::ToString(yShape)).c_str(),
                    "The N, C, H, W dimensions of grads and y must be greater than or equal to 1"),
                return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    bool alignCorners = false;
    bool halfPixelCenters = false;
    int64_t srcStartW = 0;
    int64_t dstStartW = 0;
    if (attrs->GetAttrNum() > ATTR_ALIGN_CORNERS_IDX) {
        alignCorners = *(attrs->GetAttrPointer<bool>(ATTR_ALIGN_CORNERS_IDX));
    }
    if (attrs->GetAttrNum() > ATTR_HALF_PIXEL_CENTERS_IDX) {
        halfPixelCenters = *(attrs->GetAttrPointer<bool>(ATTR_HALF_PIXEL_CENTERS_IDX));
    }
    OP_CHECK_IF(alignCorners && halfPixelCenters,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    context->GetNodeName(), "align_corners and half_pixel_centers", "true and true",
                    "The values of attributes align_corners and half_pixel_centers cannot be true at the same time"),
                return ge::GRAPH_FAILED);
    if (attrs->GetAttrNum() > ATTR_SRC_START_W_IDX) {
        srcStartW = *(attrs->GetAttrPointer<int64_t>(ATTR_SRC_START_W_IDX));
    }
    if (attrs->GetAttrNum() > ATTR_DST_START_W_IDX) {
        dstStartW = *(attrs->GetAttrPointer<int64_t>(ATTR_DST_START_W_IDX));
    }
    if (attrs->GetAttrNum() > ATTR_ORI_IMAGE_SIZE_IDX) {
        auto oriImageSize = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_ORI_IMAGE_SIZE_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(context, oriImageSize);
        if (oriImageSize->GetSize() != 0) {
            OP_CHECK_IF(oriImageSize->GetSize() != SIZE_LIST_NUM,
                        OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "ori_image_size",
                                                     std::to_string(oriImageSize->GetSize()).c_str(), "2"),
                        return ge::GRAPH_FAILED);
            const int64_t* oriSizeData = reinterpret_cast<const int64_t*>(oriImageSize->GetData());
            OP_CHECK_NULL_WITH_CONTEXT(context, oriSizeData);
            OP_CHECK_IF(oriSizeData[0] != lenSrcH || oriSizeData[1] != lenSrcW,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            context->GetNodeName(), "ori_image_size",
                            (std::to_string(oriSizeData[0]) + ", " + std::to_string(oriSizeData[1])).c_str(),
                            "The values of attribute ori_image_size must be the same as the spatial dims (H, W) of "
                            "original_image"),
                        return ge::GRAPH_FAILED);
        }
    }
    if (attrs->GetAttrNum() > ATTR_SIZE_IDX) {
        auto size = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_SIZE_IDX);
        OP_CHECK_NULL_WITH_CONTEXT(context, size);
        if (size->GetSize() != 0) {
            OP_CHECK_IF(size->GetSize() != SIZE_LIST_NUM,
                        OP_LOGE_FOR_INVALID_LISTSIZE(context->GetNodeName(), "size",
                                                     std::to_string(size->GetSize()).c_str(), "2"),
                        return ge::GRAPH_FAILED);
            const int64_t* sizeData = reinterpret_cast<const int64_t*>(size->GetData());
            OP_CHECK_NULL_WITH_CONTEXT(context, sizeData);
            OP_CHECK_IF(sizeData[0] != lenDesH || sizeData[1] != lenDesW,
                        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                            context->GetNodeName(), "size",
                            (std::to_string(sizeData[0]) + ", " + std::to_string(sizeData[1])).c_str(),
                            "The values of attribute size must be the same as the spatial dims (H, W) of grads"),
                        return ge::GRAPH_FAILED);
        }
    }

    // 计算精确有理映射与溢出防护因子，填充tiling data。
    // H轴无Sync偏移（shift=off=0）；W轴off=dstStartW、shift=srcStartW。
    int64_t numBaseH = 0;
    int64_t numStepH = 0;
    int64_t denH = 1;
    int64_t numBaseW = 0;
    int64_t numStepW = 0;
    int64_t denW = 1;
    OP_CHECK_IF(!GetRational(lenSrcH, lenDesH, alignCorners, halfPixelCenters, 0, 0, numBaseH, numStepH, denH),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "grads and original_image",
                    (Ops::Base::ToString(gradsShape) + " and " + Ops::Base::ToString(originalImageShape)).c_str(),
                    "The height coordinate arithmetic must fit in int64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !GetRational(lenSrcW, lenDesW, alignCorners, halfPixelCenters, srcStartW, dstStartW, numBaseW, numStepW, denW),
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context->GetNodeName(), "src_start_w and dst_start_w",
            (std::to_string(srcStartW) + " and " + std::to_string(dstStartW)).c_str(),
            "The crop offsets and width dimensions must allow coordinate arithmetic to fit in int64"),
        return ge::GRAPH_FAILED);

    // 扫描窗上界（成本模型与溢出防护共用）：gather/separable的H/W覆盖项数上界。
    const int64_t yTotal = lenN * lenC * lenSrcH * lenSrcW;
    const int64_t gradsTotalAll = lenN * lenC * lenDesH * lenDesW;
    const int64_t hScan = std::min(lenDesH, 2 * lenDesH / lenSrcH + 3);
    const int64_t wScan = std::min(lenDesW, 2 * lenDesW / lenSrcW + 3);

    const int64_t nMax = hScan * wScan;
    int64_t overflowScaleExp = 0;
    if (nMax > 1) {
        overflowScaleExp = static_cast<int64_t>(64 - __builtin_clzll(static_cast<uint64_t>(nMax - 1))) + 1;
    }
    const float overflowInvScale = ::ldexpf(1.0f, static_cast<int>(-overflowScaleExp));
    const float overflowScale = ::ldexpf(1.0f, static_cast<int>(overflowScaleExp));

    int64_t rowElems = 0;
    int64_t rowsTotal = 0;
    int64_t wExt = 0;
    if (isNHWC) {
        rowElems = lenSrcW * lenC;
        rowsTotal = lenN * lenSrcH;
        wExt = lenDesW * lenC;
    } else {
        rowElems = lenSrcW;
        rowsTotal = lenN * lenC * lenSrcH;
        wExt = lenDesW;
    }
    const int64_t groupRows = 32 / std::gcd(rowElems, 32);
    const int64_t sepChunks = (wExt + 2047) / 2048;
    const bool sepFeasible = sepChunks <= 9 && (!isNHWC || lenC <= 128);
    const int64_t gCores = std::min(yTotal, coreNum);
    const int64_t nonEmptyW = std::min(lenSrcW, 2 * lenDesW + 2);
    const double nonEmptyFrac = static_cast<double>(nonEmptyW) / static_cast<double>(lenSrcW);
    const double gatherCost = (static_cast<double>(yTotal) / static_cast<double>(gCores)) * static_cast<double>(hScan) *
                              (nonEmptyFrac * static_cast<double>(wScan) * 0.6 + 0.001);
    const double wInstr = isNHWC ? static_cast<double>(lenSrcW) * static_cast<double>(lenDesW) * 11.0 :
                                   static_cast<double>(lenDesW) * static_cast<double>((rowElems + 127) / 128) * 10.0;
    const int64_t sCores = std::min((rowsTotal + groupRows - 1) / groupRows, coreNum);
    const double sepCost = (static_cast<double>(rowsTotal) / static_cast<double>(sCores)) *
                           (static_cast<double>(hScan) * static_cast<double>(sepChunks) * 0.5 + wInstr * 0.002);
    const bool useSepGroup = sepFeasible && (sepCost < gatherCost);

    const int64_t numGroups = (rowsTotal + groupRows - 1) / groupRows;
    int64_t mcP = 0;
    int64_t mcWPerSeg = 0;
    int64_t mcWSegs = 0;
    int64_t mcWsElems = 0;
    bool useSepMC = false;
    if (sepFeasible && numGroups < coreNum) {
        int64_t P = std::min<int64_t>(coreNum, (hScan + 7) / 8);
        P = std::max<int64_t>(P, 1);
        P = std::min<int64_t>(P, std::max<int64_t>(MC_MAX_PARTIAL_ITEMS / std::max(rowsTotal, int64_t(1)), 1));
        const int64_t wPerSeg = isNHWC ? 32 / std::gcd(lenC, 32) : 128;
        const int64_t wSegs = (lenSrcW + wPerSeg - 1) / wPerSeg;
        const int64_t slotT = sepChunks * 2176;
        const int64_t wsStride = ((rowElems + 31) / 32) * 32;
        const int64_t wsElems = (rowsTotal * P + rowsTotal) * slotT + rowsTotal * wsStride + 64;
        if (wsElems <= MC_MAX_WORKSPACE_ELEMS) { // 16MB fp32 staging cap
            const int64_t itemsA = rowsTotal * P;
            const int64_t itemsB = rowsTotal * wSegs;
            const int64_t blocks = (yTotal + 31) / 32;
            const int64_t mcCores = std::max(std::max(std::max(itemsA, rowsTotal), std::max(itemsB, blocks)),
                                             int64_t(1));
            const double perWrkA = std::ceil(static_cast<double>(itemsA) / static_cast<double>(mcCores));
            const double perWrkB0 = std::ceil(static_cast<double>(rowsTotal) / static_cast<double>(mcCores));
            const double perWrkB1 = std::ceil(static_cast<double>(itemsB) / static_cast<double>(mcCores));
            const double costA = perWrkA * std::ceil(static_cast<double>(hScan) / static_cast<double>(P)) * 0.5;
            const double costB0 = perWrkB0 * static_cast<double>(P) * 0.5;
            const double costB1 = isNHWC ? perWrkB1 * static_cast<double>(wPerSeg) * 0.35 :
                                           perWrkB1 * static_cast<double>(lenDesW) * 0.1;
            const double mcCost = std::max(costA, std::max(costB0, costB1)) + 10.0;
            const bool gatherSide = !useSepGroup && nonEmptyFrac > MC_MIN_NONEMPTY_FRACTION;
            if ((useSepGroup || gatherSide) && mcCost < gatherCost) {
                useSepMC = true;
                mcP = P;
                mcWPerSeg = wPerSeg;
                mcWSegs = wSegs;
                mcWsElems = wsElems;
            }
        }
    }

    int64_t spPath = 0;
    int64_t hLo = 0;
    int64_t hHi = 0;
    int64_t activeRowsOut = -1;
    {
        const int64_t capH = (lenSrcH - 1) * denH;
        int64_t lo = lenSrcH;
        int64_t hi = -1;
        for (int64_t inY = 0; inY < lenDesH; ++inY) {
            const int64_t numH = numBaseH + inY * numStepH;
            const int64_t cnum = std::min(std::max(numH, int64_t(0)), capH);
            const int64_t f = cnum / denH;
            lo = std::min(lo, f);
            hi = std::max(hi, f);
            if (cnum % denH != 0 && f + 1 <= lenSrcH - 1) {
                hi = std::max(hi, f + 1);
            }
        }
        if (hi < 0) {
            lo = 0;
            hi = 0;
        }
        hLo = lo;
        hHi = hi;
        const int64_t stepHGuard = std::max(numStepH, int64_t(1));
        auto hRowActive = [&](int64_t h) {
            const int64_t diffH = (h - 1) * denH - numBaseH;
            const int64_t inYStart = std::max((diffH + stepHGuard) / stepHGuard, int64_t(0));
            if (inYStart >= lenDesH) {
                return false;
            }
            const int64_t numH = numBaseH + inYStart * numStepH;
            if (numH > (h + 1) * denH) {
                return false;
            }
            const int64_t cnumH = std::min(std::max(numH, int64_t(0)), capH);
            const int64_t distH = std::max(cnumH - h * denH, h * denH - cnumH);
            return distH < denH;
        };
        int64_t activeH = 0;
        for (int64_t h = hLo; h <= hHi; ++h) {
            if (hRowActive(h)) {
                ++activeH;
            }
        }
        const int64_t activeRows = (isNHWC ? lenN : lenN * lenC) * activeH;
        activeRowsOut = activeRows;
        const bool sparseEnough = activeRows * SPARSE_ROW_REDUCTION_FACTOR <= rowsTotal;
        const bool exactDomain = static_cast<__int128>(numBaseW) + (static_cast<__int128>(lenDesW) + 127) * numStepW <
                                     (int64_t(1) << 24) &&
                                 numBaseW > -(int64_t(1) << 24);
        const bool laneExact = (lenSrcW - 1) * denW < (int64_t(1) << 24);
        const int64_t fxG = (lenSrcW <= 8) ? 8 : 32;
        const int64_t fxGroups = (lenSrcW + fxG - 1) / fxG;
        const int64_t fxWBlocks = (lenDesW + 127) / 128;
        const bool formXBounded = fxGroups * fxWBlocks <= FORM_X_MAX_WORK_GROUPS;
        const double cLoad = 0.024 + 0.166 * (1.0 - static_cast<double>(std::min(lenDesW, int64_t(128))) / 128.0);
        const double cVec = 0.060 * static_cast<double>(fxG) / 32.0;
        const double scanCost = static_cast<double>(fxGroups * fxWBlocks) * static_cast<double>(hScan) * cLoad;
        const double frontCost = static_cast<double>(fxGroups * fxWBlocks) * 18.0 * cVec +
                                 static_cast<double>(rowElems) * 0.02;
        const bool formXScanOk = scanCost <= FORM_XY_SCAN_COST_MARGIN * frontCost;
        const bool wStepOk = numStepW > 0;
        // Form-X用于H稀疏、长W上采样区间或NHWC布局。
        const int64_t wRatioNum = denW;
        const int64_t wRatioDen = std::max(numStepW, int64_t(1));
        const bool wUpLong = wRatioNum >= FORM_X_MIN_UPSAMPLE_RATIO * wRatioDen;
        const bool formXStruct = isNHWC || sparseEnough || wUpLong;
        const bool formXOk = (!isNHWC || lenC == 1) && lenSrcW <= FORM_X_MAX_OUTPUT_WIDTH && exactDomain && laneExact &&
                             formXBounded && formXScanOk && wStepOk && formXStruct;
        // Form-Y 的 H 收缩同样是每个 inX 块各扫一遍（wBlocks 次重复）。
        const int64_t fyWBlocks = (wExt + 127) / 128;
        const double scanCostY = static_cast<double>(fyWBlocks) * static_cast<double>(hScan) * cLoad;
        const double frontCostY = static_cast<double>(fyWBlocks) * 2.0 * 0.015 + static_cast<double>(rowElems) * 0.02;
        const bool formYScanOk = scanCostY <= FORM_XY_SCAN_COST_MARGIN * frontCostY;
        const bool formYOk = isNHWC && lenSrcW == 1 && lenC <= 32 && exactDomain && formYScanOk;
        // Form-G按行组处理窄W的NHWC多通道输出，避免归约混入其他通道。
        // 限制宽度并保留足够行组以提供并行度。
        const bool formGParallel = numGroups >= FORM_G_MIN_GROUPS;
        const bool formGOk = isNHWC && lenC > 1 && lenC <= 128 && lenSrcW <= FORM_G_MAX_OUTPUT_WIDTH && sparseEnough &&
                             sepFeasible && formGParallel;
        // Form-Z/T分别处理单输出列与单grads列；窗口覆盖和对齐约束由下列门控保证。
        const bool formTOk = lenDesW == 1 && (!isNHWC || lenC == 1) && gradsTotalAll >= FORM_ZT_MIN_GRADS_ELEMS &&
                             lenDesH >= FORM_T_MIN_INPUT_HEIGHT && lenDesH <= FORM_T_MAX_INPUT_HEIGHT &&
                             IsFormTCoordinateRangeExact(lenSrcH, lenDesH, numBaseH, numStepH, denH);
        const bool formZOk = lenSrcW == 1 && (!isNHWC || lenC == 1) && gradsTotalAll >= FORM_ZT_MIN_GRADS_ELEMS &&
                             lenDesW >= 128 && lenDesW <= 896;
        // Tiny路径用于少输出、少tap场景；保留最小规模门槛以摊薄启动开销。
        const bool tinyOk = yTotal <= TINY_MAX_OUTPUT_ELEMS && nMax <= TINY_MAX_TAPS &&
                            yTotal * nMax <= TINY_MAX_WORK &&
                            (rowsTotal >= TINY_MIN_ROWS || gradsTotalAll >= TINY_MIN_GRADS_ELEMS);
        // Form-W在NHWC输出列间复用H收缩结果，避免重复扫描。
        const bool formWOk = (isNHWC != 0) && lenSrcH == 1 && lenC == 4 && lenDesW * lenC <= 128 &&
                             lenSrcW >= FORM_W_MIN_UPSAMPLE_RATIO * lenDesW &&
                             gradsTotalAll >= FORM_W_MIN_GRADS_ELEMS && gradsTotalAll <= FORM_W_MAX_GRADS_ELEMS;
        if (tinyOk) {
            spPath = 7;
        } else if (formWOk) {
            spPath = 6;
        } else if (formTOk) {
            spPath = 5;
        } else if (formZOk) {
            spPath = 4;
        } else if (formXOk) {
            spPath = 1;
        } else if (formYOk) {
            spPath = 2;
        } else if (formGOk) {
            spPath = 3;
        }
    }
    const bool useSep = (spPath == 0) && (useSepGroup || useSepMC);
    // Group稀疏行路径先整块清零并同步，再仅更新活跃行。
    // 单通道且行宽不超过128；MC路径使用独立workspace。
    const bool rowZeroFillOk = spPath == 0 && useSepGroup && !useSepMC && activeRowsOut >= 0 &&
                               activeRowsOut * SPARSE_ROW_REDUCTION_FACTOR <= rowsTotal && rowElems <= 128 &&
                               (!isNHWC || lenC == 1);
    if (spPath > 0) {
        // 稀疏路径接管：清掉同 shape 可能选出的 mc 字段（kernel 按 spPath 优先
        // 分发，但 blockDim/workspace 逻辑与日志需保持一致语义）。
        useSepMC = false;
        mcP = 0;
        mcWPerSeg = 0;
        mcWSegs = 0;
        mcWsElems = 0;
    }

    SyncResizeBilinearV2GradTilingData tilingData;
    tilingData.set_lenN(lenN);
    tilingData.set_lenC(lenC);
    tilingData.set_lenSrcH(lenSrcH);
    tilingData.set_lenSrcW(lenSrcW);
    tilingData.set_lenDesH(lenDesH);
    tilingData.set_lenDesW(lenDesW);
    tilingData.set_overflowInvScale(overflowInvScale);
    tilingData.set_overflowScale(overflowScale);
    tilingData.set_isNHWC(isNHWC ? 1 : 0);
    tilingData.set_numBaseH(numBaseH);
    tilingData.set_numStepH(numStepH);
    tilingData.set_denH(denH);
    tilingData.set_numBaseW(numBaseW);
    tilingData.set_numStepW(numStepW);
    tilingData.set_denW(denW);
    tilingData.set_rowElems(rowElems);
    tilingData.set_rowsTotal(rowsTotal);
    tilingData.set_groupRows(groupRows);
    tilingData.set_wExt(wExt);
    tilingData.set_mcP(mcP);
    tilingData.set_mcWPerSeg(mcWPerSeg);
    tilingData.set_mcWSegs(mcWSegs);
    tilingData.set_spPath(spPath);
    tilingData.set_hLo(hLo);
    tilingData.set_hHi(hHi);
    tilingData.set_rowZeroFill(rowZeroFillOk ? 1 : 0);

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_IF(rawTilingData->GetCapacity() < tilingData.GetDataSize(),
                OP_LOGE(context, "tiling capacity %zu is less than tiling data size %zu", rawTilingData->GetCapacity(),
                        tilingData.GetDataSize()),
                return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());

    // 按路径分配输出块或行组；MC的所有worker均须到达三道屏障。
    int64_t realCoreNum;
    if (spPath == 7) {
        // tiny 标量 gather：与 Deterministic=1 的 gather 路径同一实现，按元素/32 元素块分核。
        realCoreNum = std::min(yTotal, coreNum);
    } else if (spPath == 6) {
        // Form-W：lenN 个 n 各切 segs 段（每段为 8 个输出列的整数倍，32B 对齐）。
        const int64_t segs = std::max<int64_t>(1, std::min<int64_t>(8, coreNum / std::max<int64_t>(lenN, 1)));
        realCoreNum = std::min(lenN * segs, coreNum);
    } else if (spPath == 5) {
        // Form-T：rowElems==1 时按 8 行(32B)分核，否则按 32 元素块（块内其余列为 0）。
        const int64_t units = (rowElems == 1) ? (rowsTotal + 7) / 8 : (yTotal + 31) / 32;
        realCoreNum = std::min(units, coreNum);
    } else if (spPath == 4) {
        // Form-Z：8 行（32B）一个分核单元，行内计算完全独立。
        realCoreNum = std::min((rowsTotal + 7) / 8, coreNum);
    } else if (spPath == 3) {
        // spPath=3：行组粒度（groupRows 行）连续划分，blockDim 不超过行组数。
        realCoreNum = std::min(numGroups, coreNum);
    } else if (spPath > 0) {
        // 稀疏路径：blockDim = min(coreNum, y的32块数)。phase A 按核条带清零，
        // phase B 按连续块区段划分，均无跨核数据流。
        const int64_t blocks = (yTotal + 31) / 32;
        realCoreNum = std::min(std::max(blocks, int64_t(1)), coreNum);
    } else if (useSepMC) {
        const int64_t itemsA = rowsTotal * mcP;
        const int64_t itemsB = rowsTotal * mcWSegs;
        const int64_t blocks = (yTotal + 31) / 32;
        int64_t mcBlock = std::max(std::max(std::max(itemsA, rowsTotal), std::max(itemsB, blocks)), int64_t(1));
        realCoreNum = std::min(mcBlock, coreNum);
    } else if (useSepGroup) {
        realCoreNum = std::min(numGroups, coreNum);
    } else {
        realCoreNum = std::min(yTotal, coreNum);
    }
    OP_CHECK_IF(realCoreNum <= 0, OP_LOGE(context, "realCoreNum %ld is invalid, must be greater than 0", realCoreNum),
                return ge::GRAPH_FAILED);
    context->SetBlockDim(realCoreNum);
    // spPath=7 reuses gather; the generated macro encodes the semantic field value.
    const uint64_t deterministic = ((useSep || spPath > 0) && spPath != 7) ? DETERMINISTIC_SEPARABLE :
                                                                             DETERMINISTIC_GATHER;
    context->SetTilingKey(GET_TPL_TILING_KEY(deterministic));
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    // 多核可分离路径的GM staging：partials + combined-T + padded wsY（fp32）。
    currentWorkspace[0] = useSepMC ? static_cast<size_t>(mcWsElems) * 4U : 0U;

    OP_LOGI(context,
            "tiling: coreNum %ld, realCoreNum %ld, sep %d, mc %d, sp %ld, hLo %ld, hHi %ld,"
            " P %ld, wSegs %ld, shape [N%ld C%ld H%ld W%ld]->[H%ld W%ld], halfPixel %d, srcStartW %ld, dstStartW %ld,"
            " isNHWC %ld, scaleExpBits %ld, wsBytes %zu",
            coreNum, realCoreNum, static_cast<int>(useSep), static_cast<int>(useSepMC), spPath, hLo, hHi, mcP, mcWSegs,
            lenN, lenC, lenSrcH, lenSrcW, lenDesH, lenDesW, static_cast<int>(halfPixelCenters), srcStartW, dstStartW,
            tilingData.get_isNHWC(), overflowScaleExp, currentWorkspace[0]);
    return ge::GRAPH_SUCCESS;
}

/*!
 * \brief 解析SyncResizeBilinearV2Grad算子的编译信息（AIV核数）
 */
static ge::graphStatus TilingParseForSyncResizeBilinearV2Grad(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<SyncResizeBilinearV2GradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(compileInfo->coreNum <= 0,
                OP_LOGE(context, "get aiv core num failed, coreNum %d is invalid, must be greater than 0",
                        compileInfo->coreNum),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(SyncResizeBilinearV2Grad)
    .Tiling(SyncResizeBilinearV2GradTilingFunc)
    .TilingParse<SyncResizeBilinearV2GradCompileInfo>(TilingParseForSyncResizeBilinearV2Grad);
} // namespace optiling
