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
 * \file grid_assign_positive_tiling.cpp
 * \brief GridAssignPositive host-side TilingFunc (Ascend 950, arch35).
 *
 * Transcribed from design/HostTiling.md (sections 3, 4, 5, 7, 8, 9), design/TilingData.md,
 * design/TilingKey.md, design/BranchRoute.md and the 「具体切分计算」 sections of
 * design/branches/DESIGN-BRANCH-0.md / DESIGN-BRANCH-1.md.
 */

#include <algorithm>
#include <securec.h>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "graph/types.h"
#include "tiling/platform/platform_ascendc.h"

#include "../../op_kernel/arch35/grid_assign_positive_tiling_data.h"
#include "../../op_kernel/arch35/grid_assign_positive_tiling_key.h"

namespace optiling {

// ============================================================================
// 平台常量与来源（HostTiling.md 7.4 / DESIGN-BRANCH-0 §2 / DESIGN-BRANCH-1 §2）
//   MIN_CORE_SLICE_BYTES = 4096 字节（EleWise base capability-mapping §1 minCoreSliceBytes）
//   ELEM_ALIGN_FACTOR    = 512 个元素（coreSliceAlignElems）
//   ALIGN_256            = 256 字节（ubAlignBytes）
//   k 上界               = 255（spec.yaml shape_constraints K in [1, 255]）
// ============================================================================
constexpr int64_t MIN_CORE_SLICE_BYTES = 4096; // 单核最小切片数据量，单位字节
constexpr int64_t ELEM_ALIGN_FACTOR = 512;     // 多核切分的元素对齐因子，单位为元素个数
constexpr int64_t ALIGN_256 = 256;             // UB 对齐粒度，单位字节
constexpr int64_t MAX_K = 255;                 // GT 维长度上界
constexpr int64_t I32_BYTES = 4;               // sizeof(int32_t)
constexpr int64_t U8_BYTES = 1;                // sizeof(uint8_t)
constexpr size_t WORKSPACE_NUM = 1;            // workspace slot 数：仅声明 slot 0，值为 0

constexpr size_t INPUT_NUM = 8;
constexpr size_t OUTPUT_NUM = 1;

enum InputIndex : size_t {
    kInAssignedGtInds = 0,
    kInOverlaps = 1,
    kInBoxResponsibleFlags = 2,
    kInMaxOverlaps = 3,
    kInArgmaxOverlaps = 4,
    kInGtMaxOverlaps = 5,
    kInGtArgmaxOverlaps = 6,
    kInNumGts = 7,
};

static const char* const kInputNames[INPUT_NUM] = {
    "assigned_gt_inds", "overlaps",        "box_responsible_flags", "max_overlaps",
    "argmax_overlaps",  "gt_max_overlaps", "gt_argmax_overlaps",    "num_gts",
};
static const char* const kOutputName = "assigned_gt_inds_pos";

// ============================================================================
// 基础工具（HostTiling.md 4.2 的不溢出写法）
// ============================================================================
// 不溢出的向上取整（a、b 均为正数）：不计算 a + b - 1，dim0 接近 int64 上界时也安全
static inline int64_t CeilDivSafe(int64_t a, int64_t b) { return a / b + ((a % b != 0) ? 1 : 0); }

static inline int64_t AlignUp(int64_t x, int64_t align) { return CeilDivSafe(x, align) * align; }

// 日志中的 dtype 名称（HostTiling.md 3.2：每条失败日志记录检查编号、输入名与实际取值）
static const char* DtypeName(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
            return "float16";
        case ge::DT_FLOAT:
            return "float32";
        case ge::DT_BF16:
            return "bfloat16";
        case ge::DT_INT32:
            return "int32";
        case ge::DT_INT64:
            return "int64";
        case ge::DT_UINT8:
            return "uint8";
        default:
            return "unsupported_dtype";
    }
}

// ============================================================================
// 平台信息（HostTiling.md 3.1 step 4 / 9 step 1）
// ============================================================================
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubCapacity, int64_t* availableCoreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context, "platformInfo is nullptr: GetPlatformInfo returned null");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfoPtr);
    *availableCoreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    OP_CHECK_IF(*availableCoreNum == 0, OP_LOGE(context, "coreNum is 0: platform Info: available AIV coreNum is 0"),
                return ge::GRAPH_FAILED);
    *ubCapacity = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubCapacity);
    OP_CHECK_IF(*ubCapacity == 0, OP_LOGE(context, "ubCapacity is 0: platform Info: ubSize is 0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ============================================================================
// 异常值校验 C1：dtype 组合（HostTiling.md 3.2；Interface.md 算子规格）
// ============================================================================
static bool CheckDtypes(gert::TilingContext* context, ge::DataType* primaryOut)
{
    ge::DataType dtypes[INPUT_NUM + OUTPUT_NUM];
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        const gert::CompileTimeTensorDesc* desc = context->GetInputDesc(i);
        if (desc == nullptr) {
            OP_LOGE(context, "C1 input %s dtype descriptor is null", kInputNames[i]);
            return false;
        }
        dtypes[i] = desc->GetDataType();
    }
    const gert::CompileTimeTensorDesc* outDesc = context->GetOutputDesc(0);
    if (outDesc == nullptr) {
        OP_LOGE(context, "C1 output %s dtype descriptor is null", kOutputName);
        return false;
    }
    dtypes[INPUT_NUM] = outDesc->GetDataType();

    // 主数据 dtype 取自 assigned_gt_inds：必须是 float16 或 float32
    const ge::DataType primary = dtypes[kInAssignedGtInds];
    if (primary != ge::DT_FLOAT16 && primary != ge::DT_FLOAT) {
        OP_LOGE(context, "C1 dtype_not_supported: assigned_gt_inds dtype=%s (supported: float16, float32)",
                DtypeName(primary));
        return false;
    }

    // 5 个主数据张量（4 个输入 + 输出）的 dtype 必须一致且等于 primary
    const size_t mainDataInputs[] = {kInAssignedGtInds, kInOverlaps, kInMaxOverlaps, kInGtMaxOverlaps};
    for (size_t idx : mainDataInputs) {
        if (dtypes[idx] != primary) {
            OP_LOGE(context, "C1 dtype_not_supported: %s dtype=%s expected %s (must match assigned_gt_inds dtype=%s)",
                    kInputNames[idx], DtypeName(dtypes[idx]), DtypeName(primary), DtypeName(primary));
            return false;
        }
    }
    // 固定 dtype：box_responsible_flags 为 uint8
    if (dtypes[kInBoxResponsibleFlags] != ge::DT_UINT8) {
        OP_LOGE(context, "C1 dtype_not_supported: box_responsible_flags dtype=%s expected uint8",
                DtypeName(dtypes[kInBoxResponsibleFlags]));
        return false;
    }
    // 固定 dtype：argmax_overlaps / gt_argmax_overlaps / num_gts 为 int32
    const size_t indexInputs[] = {kInArgmaxOverlaps, kInGtArgmaxOverlaps, kInNumGts};
    for (size_t idx : indexInputs) {
        if (dtypes[idx] != ge::DT_INT32) {
            OP_LOGE(context, "C1 dtype_not_supported: %s dtype=%s expected int32", kInputNames[idx],
                    DtypeName(dtypes[idx]));
            return false;
        }
    }
    // 输出 dtype 跟随 assigned_gt_inds
    if (dtypes[INPUT_NUM] != primary) {
        OP_LOGE(context, "C1 dtype_not_supported: %s dtype=%s expected %s (must match assigned_gt_inds dtype=%s)",
                kOutputName, DtypeName(dtypes[INPUT_NUM]), DtypeName(primary), DtypeName(primary));
        return false;
    }

    *primaryOut = primary;
    return true;
}

// ============================================================================
// 异常值校验 C3：rank（HostTiling.md 3.2 S1）
// ============================================================================
static bool CheckRanks(gert::TilingContext* context)
{
    for (size_t i = 0; i < INPUT_NUM; ++i) {
        const gert::StorageShape* shape = context->GetInputShape(i);
        if (shape == nullptr) {
            OP_LOGE(context, "C3 shape_mismatch: input %s shape is null", kInputNames[i]);
            return false;
        }
        const size_t rank = shape->GetStorageShape().GetDimNum();
        const size_t expectedRank = (i == kInOverlaps) ? 2U : 1U;
        if (rank != expectedRank) {
            OP_LOGE(context, "C3 shape_mismatch: %s rank=%zu expected rank=%zu", kInputNames[i], rank, expectedRank);
            return false;
        }
    }
    return true;
}

// ============================================================================
// 异常值校验 C4：3 个必选属性指针（HostTiling.md 3.2）
// ============================================================================
static bool CheckAttrs(gert::TilingContext* context, float* posIouThr, float* minPosIou, bool* gtMaxAssignAll)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context, "C4 required attribute table pointer is null");
        return false;
    }
    const size_t attrNum = attrs->GetAttrNum();

    const float* posPtr = (attrNum > 0) ? attrs->GetAttrPointer<float>(0) : nullptr;
    if (posPtr == nullptr) {
        OP_LOGE(context, "C4 required attribute pos_iou_thr pointer is null");
        return false;
    }
    const float* minPtr = (attrNum > 1) ? attrs->GetAttrPointer<float>(1) : nullptr;
    if (minPtr == nullptr) {
        OP_LOGE(context, "C4 required attribute min_pos_iou pointer is null");
        return false;
    }
    const bool* gtPtr = (attrNum > 2) ? attrs->GetAttrPointer<bool>(2) : nullptr;
    if (gtPtr == nullptr) {
        OP_LOGE(context, "C4 required attribute gt_max_assign_all pointer is null");
        return false;
    }

    *posIouThr = *posPtr;
    *minPosIou = *minPtr;
    *gtMaxAssignAll = *gtPtr;
    return true;
}

// ============================================================================
// 异常值校验 C5：shape 一致性与取值范围（HostTiling.md 3.2 S2..S6）
// ============================================================================
static bool CheckShapes(gert::TilingContext* context, int64_t n, int64_t k)
{
    // S2：n 侧 4 个输入的长度都等于 n = overlaps.shape[1]
    const size_t nSideInputs[] = {kInAssignedGtInds, kInBoxResponsibleFlags, kInMaxOverlaps, kInArgmaxOverlaps};
    for (size_t idx : nSideInputs) {
        const int64_t len = context->GetInputShape(idx)->GetStorageShape().GetDim(0);
        if (len != n) {
            OP_LOGE(context, "C5 shape_mismatch S2: %s length=%ld != n=%ld (overlaps.shape[1])", kInputNames[idx], len,
                    n);
            return false;
        }
    }
    // S3：k 侧 2 个输入的长度都等于 k = overlaps.shape[0]
    const size_t kSideInputs[] = {kInGtMaxOverlaps, kInGtArgmaxOverlaps};
    for (size_t idx : kSideInputs) {
        const int64_t len = context->GetInputShape(idx)->GetStorageShape().GetDim(0);
        if (len != k) {
            OP_LOGE(context, "C5 shape_mismatch S3: %s length=%ld != k=%ld (overlaps.shape[0])", kInputNames[idx], len,
                    k);
            return false;
        }
    }
    // S4：num_gts 的形状为 (1,)
    const int64_t numGtsLen = context->GetInputShape(kInNumGts)->GetStorageShape().GetDim(0);
    if (numGtsLen != 1) {
        OP_LOGE(context, "C5 shape_mismatch S4: num_gts length=%ld expected 1 (shape (1,))", numGtsLen);
        return false;
    }
    // S5：k 不大于 255
    if (k > MAX_K) {
        OP_LOGE(context, "C5 shape_mismatch S5: overlaps.shape[0]=k=%ld exceeds upper bound %ld", k, MAX_K);
        return false;
    }
    // S6：n 不小于 1 且 k 不小于 1（不支持空 tensor / 负维长）
    if (n < 1 || k < 1) {
        OP_LOGE(context,
                "C5 shape_mismatch S6: empty tensor / illegal shape overlaps=[%ld, %ld] (n=%ld, k=%ld); "
                "n>=1 and k>=1 required",
                k, n, n, k);
        return false;
    }
    return true;
}

// ============================================================================
// 多核切分（HostTiling.md 5.1 / 5.2；DESIGN-BRANCH-0 §2.2 公式 4..8）
// ============================================================================
static bool ComputeBlockSplit(int64_t dim0, int64_t dBytes, int64_t availableCoreNum, int64_t& coreNum,
                              int64_t& blockFormer, int64_t& blockNum)
{
    if (dim0 < 1 || dBytes <= 0 || availableCoreNum <= 0) {
        return false;
    }
    // 每个 anchor 经手的 n 侧字节数：assigned_gt_inds、max_overlaps、输出各 dBytes，
    // argmax_overlaps 为 4，box_responsible_flags 为 1
    const int64_t bytesPerAnchor = 3 * dBytes + I32_BYTES + U8_BYTES;
    // 规划核数：每个核约 4KB 数据。先比较再相乘，避免 dim0 * bytesPerAnchor 溢出
    const int64_t bytesLimit = availableCoreNum * MIN_CORE_SLICE_BYTES;
    if (dim0 > bytesLimit / bytesPerAnchor) {
        coreNum = availableCoreNum; // dim0 * bytesPerAnchor 必然超过核数 * 4KB，直接取满核数
    } else {
        coreNum = std::min(CeilDivSafe(dim0 * bytesPerAnchor, MIN_CORE_SLICE_BYTES), availableCoreNum);
    }
    // 每个 block 的基础 anchor 数，对齐到 512 个元素
    blockFormer = AlignUp(CeilDivSafe(dim0, coreNum), ELEM_ALIGN_FACTOR);
    // block 数即实际发起核数
    blockNum = CeilDivSafe(dim0, blockFormer);
    return blockNum >= 1 && blockNum <= coreNum;
}

// ============================================================================
// UB 切分（HostTiling.md 4.1 / 4.2；DESIGN-BRANCH-1 (2.1)..(2.4)；DESIGN-BRANCH-0 (2.1)..(2.3)）
// ============================================================================
// 固定开销：Init 阶段产出、整个 Process 期间驻留的保留区，不随 ubFormer 缩放，单位字节
static inline int64_t FixedUbBytes(int64_t k, int64_t dBytes)
{
    return AlignUp(k * dBytes, ALIGN_256)      // gt_max_overlaps[0..k)
           + AlignUp(k * I32_BYTES, ALIGN_256) // gt_argmax_overlaps[0..k)
           + AlignUp(k * I32_BYTES, ALIGN_256) // GT 有效性 v[0..k)，按 int32 计上界
           + ALIGN_256;                        // num_gts 等标量读入的中转区
}

// 每个 tile 每个 anchor 占用的槽位池字节数（按 tilingKey 区分）
static inline int64_t TileBytesPerElement(bool gtMaxAssignAll, int64_t dBytes)
{
    // tilingKey 1：bytesPerElement = 3 * dBytes + 2 * 4
    // tilingKey 0：bytesPerElement = 3 * 4 + 2 * dBytes + 1
    return gtMaxAssignAll ? (3 * dBytes + 2 * I32_BYTES) : (3 * I32_BYTES + 2 * dBytes + U8_BYTES);
}

// UB 切分。返回 false 表示 Tiling 失败（UB 放不下一个对齐块，或平台参数非法）
static bool ComputeUbFormer(int64_t k, int64_t dBytes, bool gtMaxAssignAll, uint64_t ubCapacity, int64_t fixedBytes,
                            int64_t bytesPerElement, int64_t& ubFormer)
{
    ubFormer = 0;
    // 按 tile 分配的预算 = 平台 UB 容量 - 固定开销
    const int64_t ubSize = static_cast<int64_t>(ubCapacity) - fixedBytes;
    if (k < 1 || dBytes <= 0 || ubSize <= 0) {
        return false;
    }
    // 对齐因子 = ALIGN_256 / sizeof(uint8_t)：槽位池含 1 字节的 uint8 缓冲与 1 字节槽位
    constexpr int64_t alignFactor = ALIGN_256 / static_cast<int64_t>(sizeof(uint8_t));
    const int64_t maxElemNum = ubSize / bytesPerElement;
    ubFormer = maxElemNum / alignFactor * alignFactor;
    return ubFormer > 0; // 连一个对齐块都放不下时失败，不把 ubFormer 向上钳制
}

// ============================================================================
// Tiling 入口（HostTiling.md 8 / 9）
// ============================================================================
static ge::graphStatus GridAssignPositiveTilingFunc(gert::TilingContext* context)
{
    // 0、空上下文守卫（HostTiling.md 2 空值语义）
    if (context == nullptr) {
        OP_LOGE(context, "context is nullptr");
        return ge::GRAPH_FAILED;
    }

    // 1、读取平台信息：availableCoreNum = GetCoreNumAiv()，ubCapacity = GetCoreMemSize(UB)
    uint64_t ubCapacity = 0;
    int64_t availableCoreNum = 0;
    if (GetPlatformInfo(context, &ubCapacity, &availableCoreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // 2、异常值校验 C1（dtype 组合）→ C3（rank）→ C4（属性指针）→ C5（shape 一致性与范围）
    ge::DataType primaryDtype = ge::DT_FLOAT;
    if (!CheckDtypes(context, &primaryDtype)) {
        return ge::GRAPH_FAILED;
    }
    if (!CheckRanks(context)) {
        return ge::GRAPH_FAILED;
    }
    // 读取 shape 并合轴：k = overlaps.shape[0]，n = overlaps.shape[1]，dim0 = n
    const gert::Shape& overlapsShape = context->GetInputShape(kInOverlaps)->GetStorageShape();
    const int64_t k = overlapsShape.GetDim(0);
    const int64_t dim0 = overlapsShape.GetDim(1);

    float posIouThr = 0.0f;
    float minPosIou = 0.0f;
    bool gtMaxAssignAll = false;
    if (!CheckAttrs(context, &posIouThr, &minPosIou, &gtMaxAssignAll)) {
        return ge::GRAPH_FAILED;
    }
    if (!CheckShapes(context, dim0, k)) {
        return ge::GRAPH_FAILED;
    }

    // 主数据 dtype 字节数：float16 为 2，float32 为 4
    const int64_t dBytes = (primaryDtype == ge::DT_FLOAT16) ? 2 : 4;
    const int64_t fixedBytes = FixedUbBytes(k, dBytes);
    const int64_t bytesPerElement = TileBytesPerElement(gtMaxAssignAll, dBytes);

    // 3、多核切分：coreNum、blockFormer、blockNum
    int64_t coreNum = 0;
    int64_t blockFormer = 0;
    int64_t blockNum = 0;
    if (!ComputeBlockSplit(dim0, dBytes, availableCoreNum, coreNum, blockFormer, blockNum)) {
        OP_LOGE(context,
                "block split failed: dim0=%ld k=%ld ubCapacity=%llu bytesPerElement=%ld fixedBytes=%ld "
                "coreNum=%ld blockFormer=%ld blockNum=%ld",
                dim0, k, static_cast<unsigned long long>(ubCapacity), bytesPerElement, fixedBytes, coreNum, blockFormer,
                blockNum);
        return ge::GRAPH_FAILED;
    }

    // 4、UB 切分：ubFormer = ComputeUbFormer(k, dBytes, gt_max_assign_all, ubCapacity)
    int64_t ubFormer = 0;
    if (!ComputeUbFormer(k, dBytes, gtMaxAssignAll, ubCapacity, fixedBytes, bytesPerElement, ubFormer)) {
        OP_LOGE(context,
                "UB split failed: dim0=%ld k=%ld ubCapacity=%llu bytesPerElement=%ld fixedBytes=%ld ubFormer=%ld", dim0,
                k, static_cast<unsigned long long>(ubCapacity), bytesPerElement, fixedBytes, ubFormer);
        return ge::GRAPH_FAILED;
    }

    // 5、取 TilingData 存储区并清零
    GridAssignPositiveTilingData* tiling = context->GetTilingData<GridAssignPositiveTilingData>();
    if (tiling == nullptr) {
        OP_LOGE(context, "TilingData storage is null (GetTilingData returned null)");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(memset_s(tiling, sizeof(GridAssignPositiveTilingData), 0, sizeof(GridAssignPositiveTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error: memset_s failed"), return ge::GRAPH_FAILED);

    // 6、填写 12 个字段（HostTiling.md 7.1）
    const int64_t blockTail = dim0 - (blockNum - 1) * blockFormer;
    const int64_t ubLoopOfFormerBlock = CeilDivSafe(blockFormer, ubFormer);
    const int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;
    const int64_t ubLoopOfTailBlock = CeilDivSafe(blockTail, ubFormer);
    const int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;

    tiling->dim0 = dim0;
    tiling->coreNum = coreNum;
    tiling->blockFormer = blockFormer;
    tiling->blockNum = blockNum;
    tiling->ubFormer = ubFormer;
    tiling->ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    tiling->ubTailOfFormerBlock = ubTailOfFormerBlock;
    tiling->ubLoopOfTailBlock = ubLoopOfTailBlock;
    tiling->ubTailOfTailBlock = ubTailOfTailBlock;
    tiling->k = k;
    tiling->posIouThr = posIouThr;
    tiling->minPosIou = minPosIou;

    // 7、声明 workspace slot 并置 0（HostTiling.md 2 / 7.3 / 9 step 8）
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context, "workspace storage is null (GetWorkspaceSizes returned null)");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;

    // 8、SetBlockDim(blockNum)（HostTiling.md 7.3）
    OP_CHECK_IF(context->SetBlockDim(static_cast<uint32_t>(blockNum)) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetBlockDim failed, blockNum=%ld", blockNum), return ge::GRAPH_FAILED);

    // 9、设 TilingKey：必选属性 gt_max_assign_all（TilingKey.md / BranchRoute.md 2）
    ASCENDC_TPL_SEL_PARAM(context, static_cast<uint64_t>(gtMaxAssignAll ? 1 : 0));

    // 10、记录调试日志（HostTiling.md 9 step 11）
    OP_LOGD(context,
            "dtype=%s dim0=%ld k=%ld coreNum=%ld blockFormer=%ld blockNum=%ld ubFormer=%ld bytesPerElement=%ld "
            "fixedBytes=%ld tilingKey=%d posIouThr=%f minPosIou=%f",
            DtypeName(primaryDtype), dim0, k, coreNum, blockFormer, blockNum, ubFormer, bytesPerElement, fixedBytes,
            gtMaxAssignAll ? 1 : 0, posIouThr, minPosIou);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGridAssignPositive([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct GridAssignPositiveCompileInfo {}; // 必须定义, 入图场景依赖

// tiling注册入口.
IMPL_OP_OPTILING(GridAssignPositive)
    .Tiling(GridAssignPositiveTilingFunc)
    .TilingParse<GridAssignPositiveCompileInfo>(TilingParseForGridAssignPositive);

} // namespace optiling
