/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <string>
#include "register/op_impl_registry.h"
// 相对路径 include（ops-cv 8 个同族算子先例）：从 op_host/arch35/ 回溯 op_kernel/arch35/，
// 与仓布局解耦（ops-math conversion/ 与 ops-cv objdetect/ 均可解析）
#include "../../op_kernel/arch35/roi_extractor_tiling_data.h"
#include "../../op_kernel/arch35/roi_extractor_tiling_key.h"
#include "platform/platform_ascendc.h"
#include "op_host/util/platform_util.h"
#include "op_host/util/math_util.h"
#include "op_host/util/const_util.h"

namespace optiling {

static constexpr size_t INPUT_IDX_FEATURES = 0;
static constexpr size_t INPUT_IDX_ROIS = 1;
// 属性序：finest_scale(0) roi_scale_factor(1) spatial_scale(2) pooled_height(3)
//         pooled_width(4) sample_num(5) pool_mode(6) aligned(7)
static constexpr int64_t ATTR_IDX_FINEST_SCALE = 0;
static constexpr int64_t ATTR_IDX_ROI_SCALE_FACTOR = 1;
static constexpr int64_t ATTR_IDX_SPATIAL_SCALE = 2;
static constexpr int64_t ATTR_IDX_POOLED_HEIGHT = 3;
static constexpr int64_t ATTR_IDX_POOLED_WIDTH = 4;
static constexpr int64_t ATTR_IDX_SAMPLE_NUM = 5;
static constexpr int64_t ATTR_IDX_POOL_MODE = 6;
static constexpr int64_t ATTR_IDX_ALIGNED = 7;
// SIMT 线程栈/DCache 预留（deformable_roi_pool 同款）
static constexpr uint32_t DCACHE_SIZE = 128 * 1024;
static constexpr uint32_t STATIC_UB_ESTIMATE = 0;
// sample_num 上限：46340^2 < INT32_MAX，保证网格乘法 int32 安全（kernel 侧另有 int64 兜底）
constexpr int64_t MAX_SAMPLE_NUM = 46340;
// 元素总量上限（int32 寻址保护，deformable_roi_pool 同款）
static constexpr int64_t MAX_TOTAL_FEATURE_ELEMENTS = 500000000LL;
static constexpr int64_t MAX_TOTAL_OUTPUT_ELEMENTS = 200000000LL;

class RoiExtractorTiling {
public:
    explicit RoiExtractorTiling(gert::TilingContext* context) : context_(context) {};
    ~RoiExtractorTiling() = default;

    ge::graphStatus DoTiling();

private:
    ge::graphStatus ParamCheck();
    ge::graphStatus ComputeTiling();

    // features 各层（逻辑 NCHW [N, C, H, W]，接口契约 v3.0）
    int32_t levelNum_{0};
    int32_t batchNum_{0};
    int32_t channel_{0}; // C
    int32_t featH_[ROI_MAX_LEVELS]{};
    int32_t featW_[ROI_MAX_LEVELS]{};
    int32_t planeSize_[ROI_MAX_LEVELS]{};   // H*W
    int32_t batchStride_[ROI_MAX_LEVELS]{}; // C*H*W

    // rois
    int32_t roiNum_{0};
    int32_t roiCols_{5};

    // attrs
    float finestScale_{56.0f};
    float spatialScale_[ROI_MAX_LEVELS]{};
    int64_t pooledH_{7};
    int64_t pooledW_{7};
    int64_t sampleNum_{0};
    bool aligned_{true};

    // soc
    uint64_t ubSize_{0};
    int64_t coreNum_{0};

    ge::DataType featDtype_{ge::DT_FLOAT};
    gert::TilingContext* context_;
};

ge::graphStatus RoiExtractorTiling::ParamCheck()
{
    // ---- features（DYNAMIC_INPUT，各层 N/C/dtype 一致性校验；DYNAMIC 后续输入用 GetRequiredInputXxx）----
    auto computeNodeInfo = context_->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, computeNodeInfo);
    auto anchorInstanceInfo = computeNodeInfo->GetInputInstanceInfo(INPUT_IDX_FEATURES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, anchorInstanceInfo);
    const int64_t instanceNum = anchorInstanceInfo->GetInstanceNum();
    OP_CHECK_IF(instanceNum < 1 || instanceNum > static_cast<int64_t>(ROI_MAX_LEVELS),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("RoiExtractor", "features", std::to_string(instanceNum).c_str(),
                                                      "features level num must be in [1, 4]"),
                return ge::GRAPH_FAILED);
    levelNum_ = static_cast<int32_t>(instanceNum);

    auto featDesc = context_->GetDynamicInputDesc(INPUT_IDX_FEATURES, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, featDesc);
    featDtype_ = featDesc->GetDataType();
    OP_CHECK_IF(featDtype_ != ge::DT_FLOAT16 && featDtype_ != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE("RoiExtractor", "features",
                                          std::to_string(static_cast<int64_t>(featDtype_)).c_str(), "float16/float32"),
                return ge::GRAPH_FAILED);

    for (int32_t l = 0; l < levelNum_; ++l) {
        auto shapePtr = context_->GetDynamicInputShape(INPUT_IDX_FEATURES, l);
        OP_CHECK_NULL_WITH_CONTEXT(context_, shapePtr);
        const gert::Shape storage = shapePtr->GetStorageShape();
        // 接口契约 v3.0（对齐 TBE 老算子）：ND + 逻辑 NCHW 4 维 [N,C,H,W]
        OP_CHECK_IF(storage.GetDimNum() != 4,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        "RoiExtractor", "features", std::to_string(storage.GetDimNum()).c_str(),
                        ("features level " + std::to_string(l) + " must be NCHW (4D)").c_str()),
                    return ge::GRAPH_FAILED);
        // 逐层 dtype 一致性：混 dtype 层按第 0 层解释是静默错误
        auto levelDesc = context_->GetDynamicInputDesc(INPUT_IDX_FEATURES, l);
        OP_CHECK_NULL_WITH_CONTEXT(context_, levelDesc);
        OP_CHECK_IF(
            levelDesc->GetDataType() != featDtype_,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                "RoiExtractor", "features", std::to_string(static_cast<int64_t>(levelDesc->GetDataType())).c_str(),
                ("features level " + std::to_string(l) + " dtype must be identical to level 0").c_str()),
            return ge::GRAPH_FAILED);
        const int64_t n = storage.GetDim(0);
        const int64_t c = storage.GetDim(1);
        const int64_t h = storage.GetDim(2);
        const int64_t w = storage.GetDim(3);
        // int32 范围校验：先 int64 校验后窄化，杜绝静默回绕
        OP_CHECK_IF(
            n < 0 || c < 0 || h < 0 || w < 0 || n > INT32_MAX || c > INT32_MAX || h > INT32_MAX || w > INT32_MAX,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                "RoiExtractor", "features", "dims out of int32 range",
                ("features level " + std::to_string(l) + " dims must be within [0, INT32_MAX]").c_str()),
            return ge::GRAPH_FAILED);
        if (l == 0) {
            batchNum_ = static_cast<int32_t>(n);
            channel_ = static_cast<int32_t>(c);
            featH_[0] = static_cast<int32_t>(h);
            featW_[0] = static_cast<int32_t>(w);
        } else {
            OP_CHECK_IF(n != static_cast<int64_t>(batchNum_) || c != static_cast<int64_t>(channel_),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            "RoiExtractor", "features", ("N=" + std::to_string(n) + ", C=" + std::to_string(c)).c_str(),
                            ("features level " + std::to_string(l) + " N/C dims must be identical to level 0").c_str()),
                        return ge::GRAPH_FAILED);
            featH_[l] = static_cast<int32_t>(h);
            featW_[l] = static_cast<int32_t>(w);
        }
        const int64_t plane = static_cast<int64_t>(h) * w;
        const int64_t batchStride = plane * c;
        OP_CHECK_IF(
            plane > INT32_MAX || batchStride > INT32_MAX,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                "RoiExtractor", "features", ("plane=" + std::to_string(plane)).c_str(),
                ("features level " + std::to_string(l) + " plane/batch stride must be within int32 range").c_str()),
            return ge::GRAPH_FAILED);
        planeSize_[l] = static_cast<int32_t>(plane);
        batchStride_[l] = static_cast<int32_t>(batchStride);
    }
    // ---- rois（DYNAMIC 后续输入：GetRequiredInputXxx，踩坑总结 §4.2）----
    auto roisDesc = context_->GetRequiredInputDesc(INPUT_IDX_ROIS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, roisDesc);
    OP_CHECK_IF(roisDesc->GetDataType() != featDtype_,
                OP_LOGE_FOR_INVALID_DTYPE("RoiExtractor", "rois",
                                          std::to_string(static_cast<int64_t>(roisDesc->GetDataType())).c_str(),
                                          "identical to features"),
                return ge::GRAPH_FAILED);
    auto roisShapePtr = context_->GetRequiredInputShape(INPUT_IDX_ROIS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, roisShapePtr);
    const gert::Shape roisShape = roisShapePtr->GetStorageShape();
    OP_CHECK_IF(
        roisShape.GetDimNum() != 2,
        OP_LOGE_FOR_INVALID_SHAPEDIM("RoiExtractor", "rois", std::to_string(roisShape.GetDimNum()).c_str(), "2"),
        return ge::GRAPH_FAILED);
    const int64_t roisN = roisShape.GetDim(0);
    const int64_t roisLast = roisShape.GetDim(1);
    OP_CHECK_IF(roisLast != 4 && roisLast != 5,
                OP_LOGE_FOR_INVALID_SHAPEDIM("RoiExtractor", "rois", std::to_string(roisLast).c_str(), "4 or 5"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(roisN < 0 || roisN > INT32_MAX,
                OP_LOGE_FOR_INVALID_VALUE("RoiExtractor", "rois", std::to_string(roisN).c_str(), "in [0, INT32_MAX]"),
                return ge::GRAPH_FAILED);
    roiNum_ = static_cast<int32_t>(roisN);
    roiCols_ = static_cast<int32_t>(roisLast);
    // features N=0 且 rois>0：kernel 侧 batchIdx clamp 上界为 batchNum-1=-1，
    // 会以负 batch 偏移读 GM，直接拒绝（N=0 输出仅配合 rois N=0 合法）
    OP_CHECK_IF(roiNum_ > 0 && batchNum_ == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    "RoiExtractor", "features", "N=0",
                    ("features batch num is 0 but roi num is " + std::to_string(roiNum_)).c_str()),
                return ge::GRAPH_FAILED);

    // ---- 属性 ----
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const int64_t* finestPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_FINEST_SCALE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, finestPtr);
    finestScale_ = static_cast<float>(*finestPtr);
    OP_CHECK_IF(finestScale_ < 1.0f,
                OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "finest_scale", std::to_string(finestScale_).c_str(), ">= 1"),
                return ge::GRAPH_FAILED);

    // roi_scale_factor：IR 保留属性，仅解析不参与计算（CP1 锁定，legacy 行为）
    const float* rsfPtr = attrs->GetAttrPointer<float>(ATTR_IDX_ROI_SCALE_FACTOR);
    OP_CHECK_NULL_WITH_CONTEXT(context_, rsfPtr);
    (void)rsfPtr;

    const auto* ssAttr = attrs->GetListFloat(ATTR_IDX_SPATIAL_SCALE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ssAttr);
    const int64_t ssLen = ssAttr->GetCapacity();
    OP_CHECK_IF(ssLen != static_cast<int64_t>(levelNum_),
                OP_LOGE_WITH_INVALID_ATTR_SIZE("RoiExtractor", "spatial_scale", std::to_string(ssLen).c_str(),
                                               std::to_string(levelNum_).c_str()),
                return ge::GRAPH_FAILED);
    const float* ssData = ssAttr->GetData();
    for (int64_t l = 0; l < ssLen; ++l) {
        const float s = ssData[l];
        OP_CHECK_IF(!(s > 0.0f),
                    OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "spatial_scale",
                                              ("[" + std::to_string(l) + "]=" + std::to_string(s)).c_str(),
                                              "positive (NaN rejected)"),
                    return ge::GRAPH_FAILED);
        spatialScale_[l] = s;
    }

    const int64_t* phPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_POOLED_HEIGHT);
    const int64_t* pwPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_POOLED_WIDTH);
    OP_CHECK_NULL_WITH_CONTEXT(context_, phPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, pwPtr);
    pooledH_ = *phPtr;
    pooledW_ = *pwPtr;
    OP_CHECK_IF(
        pooledH_ < 1 || pooledH_ > 4096,
        OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "pooled_height", std::to_string(pooledH_).c_str(), "in [1, 4096]"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        pooledW_ < 1 || pooledW_ > 4096,
        OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "pooled_width", std::to_string(pooledW_).c_str(), "in [1, 4096]"),
        return ge::GRAPH_FAILED);

    const int64_t* snPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_SAMPLE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, snPtr);
    sampleNum_ = *snPtr;
    OP_CHECK_IF(sampleNum_ < 0 || sampleNum_ > MAX_SAMPLE_NUM,
                OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "sample_num", std::to_string(sampleNum_).c_str(),
                                          ("in [0, " + std::to_string(MAX_SAMPLE_NUM) + "]").c_str()),
                return ge::GRAPH_FAILED);

    const char* poolMode = attrs->GetAttrPointer<char>(ATTR_IDX_POOL_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, poolMode);
    OP_CHECK_IF(strcmp(poolMode, "avg") != 0, OP_LOGE_WITH_INVALID_ATTR("RoiExtractor", "pool_mode", poolMode, "avg"),
                return ge::GRAPH_FAILED);

    const bool* alignedPtr = attrs->GetAttrPointer<bool>(ATTR_IDX_ALIGNED);
    OP_CHECK_NULL_WITH_CONTEXT(context_, alignedPtr);
    aligned_ = *alignedPtr;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RoiExtractorTiling::ComputeTiling()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum_ == 0, OP_LOGE(context_, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    OP_CHECK_IF(ubSize_ == 0, OP_LOGE(context_, "ubSize is 0"), return ge::GRAPH_FAILED);
    // 前置防无符号下溢：ubSize_ <= 预留和时 SetLocalMemorySize 的差值在无符号域回绕
    OP_CHECK_IF(ubSize_ <= DCACHE_SIZE + STATIC_UB_ESTIMATE,
                OP_LOGE(context_, "ubSize %lu <= DCACHE_SIZE + STATIC_UB_ESTIMATE %u",
                        static_cast<unsigned long>(ubSize_), DCACHE_SIZE + STATIC_UB_ESTIMATE),
                return ge::GRAPH_FAILED);

    // 核间 RoI 均衡切分：needCoreNum/perCoreRois（deformable_roi_pool 模式）
    int64_t perCoreRois = (roiNum_ > 0) ? Ops::Base::CeilDiv(static_cast<int64_t>(roiNum_), coreNum_) : 1;
    if (perCoreRois < 1) {
        perCoreRois = 1;
    }
    int64_t needCoreNum = (roiNum_ > 0) ? Ops::Base::CeilDiv(static_cast<int64_t>(roiNum_), perCoreRois) : 1;
    if (needCoreNum < 1) {
        needCoreNum = 1;
    }

    // 元素总量校验（int32 寻址保护）——各因子单独可达 int32 上限，
    // int64 四因子直乘会回绕绕过比较，用 __int128 比较、因子进日志
    const __int128 totalOut = static_cast<__int128>(roiNum_) * channel_ * pooledH_ * pooledW_;
    OP_CHECK_IF(
        totalOut > static_cast<__int128>(MAX_TOTAL_OUTPUT_ELEMENTS),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("RoiExtractor", "y",
                                              (std::to_string(roiNum_) + "x" + std::to_string(channel_) + "x" +
                                               std::to_string(pooledH_) + "x" + std::to_string(pooledW_))
                                                  .c_str(),
                                              "output element count exceeds 200000000 (int32 addressing limit)"),
        return ge::GRAPH_FAILED);
    for (int32_t l = 0; l < levelNum_; ++l) {
        const __int128 totalFeat = static_cast<__int128>(batchNum_) * channel_ * featH_[l] * featW_[l];
        OP_CHECK_IF(
            totalFeat > static_cast<__int128>(MAX_TOTAL_FEATURE_ELEMENTS),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                "RoiExtractor", "features",
                (std::to_string(batchNum_) + "x" + std::to_string(channel_) + "x" + std::to_string(featH_[l]) + "x" +
                 std::to_string(featW_[l]))
                    .c_str(),
                ("features level " + std::to_string(l) + " element count exceeds 500000000 (int32 addressing limit)")
                    .c_str()),
            return ge::GRAPH_FAILED);
    }

    // ---- 填充 TilingData ----
    auto tilingData = context_->GetTilingData<RoiExtractorTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
    OP_CHECK_IF(memset_s(tilingData, sizeof(RoiExtractorTilingData), 0, sizeof(RoiExtractorTilingData)) != EOK,
                OP_LOGE(context_, "memset_s tiling data error"), return ge::GRAPH_FAILED);

    tilingData->numRois = roiNum_;
    tilingData->batchNum = batchNum_;
    tilingData->levelNum = levelNum_;
    tilingData->channel = channel_;
    for (int32_t l = 0; l < levelNum_; ++l) {
        tilingData->inPlaneSize[l] = planeSize_[l];
        tilingData->inBatchStride[l] = batchStride_[l];
    }
    for (int32_t l = 0; l < levelNum_; ++l) {
        tilingData->featH[l] = featH_[l];
        tilingData->featW[l] = featW_[l];
        tilingData->spatialScale[l] = spatialScale_[l];
    }
    // powTable[k] = 2^k · finest_scale（k = 0..L，层级区间比较语义）
    float pw = 1.0f;
    for (int32_t k = 0; k <= levelNum_; ++k) {
        tilingData->powTable[k] = pw * finestScale_;
        pw *= 2.0f;
    }
    tilingData->pooledHeight = static_cast<int32_t>(pooledH_);
    tilingData->pooledWidth = static_cast<int32_t>(pooledW_);
    tilingData->sampleNum = static_cast<int32_t>(sampleNum_);
    tilingData->aligned = aligned_ ? 1 : 0;
    tilingData->needCoreNum = static_cast<int32_t>(needCoreNum);
    tilingData->perCoreRois = static_cast<int32_t>(perCoreRois);

    // TPL 模板参数选择（v3.1：仅 dtype；roiCols 改 TilingData 运行期字段）
    // dtype 由 Host 显式决策为整型模式（不再透传 ge 枚举值）
    const uint32_t dTypeSel = (featDtype_ == ge::DT_FLOAT) ? TPL_DTYPE_FP32 : TPL_DTYPE_FP16;
    ASCENDC_TPL_SEL_PARAM(context_, dTypeSel);
    tilingData->roiCols = roiCols_;

    OP_CHECK_IF(context_->SetBlockDim(static_cast<int32_t>(needCoreNum)) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_, "SetBlockDim failed"), return ge::GRAPH_FAILED);

    // SIMT 必需：预留线程栈/DCache LocalMemory（deformable_roi_pool 同款）
    auto res = context_->SetLocalMemorySize(static_cast<uint32_t>(ubSize_ - DCACHE_SIZE - STATIC_UB_ESTIMATE));
    OP_CHECK_IF(res != ge::GRAPH_SUCCESS, OP_LOGE(context_, "SetLocalMemorySize failed"), return ge::GRAPH_FAILED);

    // workspace 0 字节（原位写回），但必须声明 slot
    size_t* workSpaceSize = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workSpaceSize);
    workSpaceSize[0] = 0;

    OP_LOGI(context_,
            "SIMT tiling: dTypeSel=%u, roiCols=%d, numRois=%d, levelNum=%d, C=%d, needCoreNum=%d, "
            "perCoreRois=%d, pooled=%ldx%ld, localMem=%lu",
            dTypeSel, roiCols_, roiNum_, levelNum_, channel_, tilingData->needCoreNum, tilingData->perCoreRois,
            pooledH_, pooledW_, static_cast<unsigned long>(ubSize_ - DCACHE_SIZE - STATIC_UB_ESTIMATE));

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RoiExtractorTiling::DoTiling()
{
    auto ret = ParamCheck();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "ParamCheck failed"), return ret);
    ret = ComputeTiling();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "ComputeTiling failed"), return ret);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4RoiExtractor(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 SIMT");
    RoiExtractorTiling tiling{context};
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForRoiExtractor([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RoiExtractor)
    .Tiling(Tiling4RoiExtractor)
    .TilingParse<RoiExtractorCompileInfo>(TilingPrepareForRoiExtractor);

} // namespace optiling
