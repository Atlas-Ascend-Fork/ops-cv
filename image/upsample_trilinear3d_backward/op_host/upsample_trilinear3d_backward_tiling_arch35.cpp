/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file upsample_trilinear3d_backward_tiling_arch35.cpp
 * \brief ascend950 regbase tiling for upsample_trilinear3d_backward(SIMT kernel)
 */

#include <iostream>
#include <cmath>
#include "tiling/platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "upsample_trilinear3d_backward_tiling.h"
#include "image/upsample_trilinear3d_backward/op_kernel/arch35/upsample_trilinear3d_backward_tiling_data.h"
#include "image/upsample_trilinear3d_backward/op_kernel/arch35/upsample_trilinear3d_backward_tiling_key.h"
#include "op_api/error_report_util.h"

namespace {
constexpr int32_t TRILINEAR_CONST_0 = 0;
constexpr int32_t TRILINEAR_CONST_1 = 1;
constexpr int32_t TRILINEAR_CONST_2 = 2;
constexpr int32_t TRILINEAR_CONST_3 = 3;
constexpr int32_t TRILINEAR_CONST_4 = 4;
constexpr int32_t TRILINEAR_CONST_5 = 5;
constexpr int64_t TRILINEAR_INPUT_DIMS = 5;
constexpr int64_t TRILINEAR_THREAD_NUM = 2048;        // simt开的线程数
constexpr int64_t TRILINEAR_MAX_DIM_SIZE = 1LL << 20; // 各维上界(aclnn 文档约束)
// 与 910b 路径(upsample_trilinear3d_backward_tiling_func.cpp)的 MIN_SUPPORT_SCALE 保持一致，
// 限制放大倍数不超过 50 倍，避免 SIMT gather 单点求和区间过大
constexpr const float TRILINEAR_MIN_SUPPORT_SCALE = 0.02f;

// 端口视角：input = gradOut(上采样后)，output = gradInput(原始输入)
// inD/inH/inW 为 gradOut 维度(求和源侧)，outD/outH/outW 为 gradInput 维度
struct UpsampleTrilinear3dBackwardRegBaseTilingInfo {
    int64_t dimN = 0;
    int64_t dimC = 0;
    int64_t inD = 0;
    int64_t outD = 0;
    int64_t inH = 0;
    int64_t outH = 0;
    int64_t inW = 0;
    int64_t outW = 0;
    int64_t outSize = 0;
    int64_t blkProcessNum = 0;
    float scaleD = 0.0;
    float scaleH = 0.0;
    float scaleW = 0.0;
    bool alignCorners = false;
    int32_t isUint32 = 1;
    int32_t coreNum = 0;
    int32_t schId = 0;
    int32_t realCoreNum = 0;
    int32_t tailBlockNum = 0;
};

static const std::map<ge::DataType, int32_t> trilinearInputDtypeList = {
    {ge::DT_FLOAT, 4}, {ge::DT_FLOAT16, 2}, {ge::DT_BF16, 2}};

} // namespace

namespace optiling {
using namespace Ops::Cv::OpTiling;

class UpsampleTrilinear3dBackwardRegbaseTiling {
public:
    explicit UpsampleTrilinear3dBackwardRegbaseTiling(gert::TilingContext* context) : tilingContext(context) {};

    ge::graphStatus Init();
    ge::graphStatus DoTiling();

private:
    ge::graphStatus CheckInputParams();
    ge::graphStatus CheckInputShapeAndAttr();
    void ComputeScales(float scaleD, float scaleH, float scaleW);
    void CalTilingData();
    void FillTilingData();
    void PrintTilingData();

private:
    UpsampleTrilinear3dBackwardRegBaseTilingInfo baseTiling;
    gert::TilingContext* tilingContext = nullptr;
    UpsampleTrilinear3dBackwardRegBaseTilingData* tilingData{nullptr};
};

void UpsampleTrilinear3dBackwardRegbaseTiling::CalTilingData()
{
    int64_t outDHW = baseTiling.outD * baseTiling.outH * baseTiling.outW;
    int64_t outCDHW = baseTiling.dimC * outDHW;
    int64_t outNCDHW = baseTiling.dimN * outCDHW;
    int64_t maxNum = static_cast<int64_t>(baseTiling.coreNum) * TRILINEAR_THREAD_NUM;
    int64_t allNum = 0;
    baseTiling.realCoreNum = baseTiling.coreNum;
    // 不设纯拷贝模板：各维 scale 均为 1 时参考实现仍累加 val*0 项（INF 输入输出为 NAN），
    // 拷贝无法复现该语义，恒等 shape 统一走 SIMT gather 路径
    if (outDHW >= maxNum) {
        OP_LOGI(tilingContext, "enter simt dhw");
        baseTiling.schId = 1; // dhw 分线程， nc拉成一维
        baseTiling.dimN = baseTiling.dimN * baseTiling.dimC;
        allNum = outDHW;
    } else if (outCDHW >= maxNum) {
        OP_LOGI(tilingContext, "enter simt cdhw");
        baseTiling.schId = TRILINEAR_CONST_2; // cdhw 分线程
        allNum = outCDHW;
    } else {
        OP_LOGI(tilingContext, "enter simt ncdhw");
        int64_t coreNum = static_cast<int64_t>(baseTiling.coreNum);
        if (outNCDHW < coreNum) {
            baseTiling.realCoreNum = static_cast<int32_t>(outNCDHW);
        }
        allNum = outNCDHW;
        baseTiling.schId = TRILINEAR_CONST_3; // ncdhw 分线程
    }
    baseTiling.blkProcessNum = allNum / static_cast<int64_t>(baseTiling.realCoreNum);
    baseTiling.tailBlockNum = static_cast<int32_t>(allNum % static_cast<int64_t>(baseTiling.realCoreNum));
    return;
}

ge::graphStatus UpsampleTrilinear3dBackwardRegbaseTiling::CheckInputParams()
{
    auto input = tilingContext->GetInputDesc(TRILINEAR_CONST_0);
    OP_CHECK_IF(input == nullptr,
                error_report::ReportTilingStageError(
                    tilingContext->GetNodeName(),
                    "input desc is null in the tiling context; check the TilingContext construction"),
                return ge::GRAPH_FAILED);
    auto inputDtype = input->GetDataType();
    OP_CHECK_IF(trilinearInputDtypeList.count(inputDtype) == 0,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(tilingContext->GetNodeName(), "grad_output",
                                                      std::to_string(inputDtype).c_str(),
                                                      "input dtype must be float16, float32 or bfloat16"),
                return ge::GRAPH_FAILED);
    auto outDescPtr0 = tilingContext->GetOutputDesc(TRILINEAR_CONST_0);
    OP_CHECK_IF(outDescPtr0 == nullptr,
                error_report::ReportTilingStageError(
                    tilingContext->GetNodeName(),
                    "output desc is null in the tiling context; check the TilingContext construction"),
                return ge::GRAPH_FAILED);
    auto outDtype = outDescPtr0->GetDataType();
    OP_CHECK_IF(outDtype != inputDtype,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(tilingContext->GetNodeName(), "grad_input",
                                                      std::to_string(outDtype).c_str(),
                                                      "input and output dtype must be the same"),
                return ge::GRAPH_FAILED);
    auto inputX = tilingContext->GetInputShape(TRILINEAR_CONST_0);
    auto outY = tilingContext->GetOutputShape(TRILINEAR_CONST_0);
    OP_CHECK_IF(inputX == nullptr || outY == nullptr,
                error_report::ReportTilingStageError(
                    tilingContext->GetNodeName(),
                    "input/output shape is null in the tiling context; check the TilingContext construction"),
                return ge::GRAPH_FAILED);
    auto inputShape = EnsureNotScalar(inputX->GetStorageShape());
    auto outShape = EnsureNotScalar(outY->GetStorageShape());
    OP_CHECK_IF((inputShape.GetDimNum() != TRILINEAR_INPUT_DIMS) || (outShape.GetDimNum() != TRILINEAR_INPUT_DIMS),
                error_report::ReportInvalidArgument(tilingContext->GetNodeName(), "dim",
                                                    "the dim of grad_output and grad_input should be 5, but got " +
                                                        std::to_string(inputShape.GetDimNum()) + " and " +
                                                        std::to_string(outShape.GetDimNum())),
                return ge::GRAPH_FAILED);
    int64_t inputSize = inputShape.GetShapeSize();
    int64_t outputSize = outShape.GetShapeSize();
    baseTiling.dimN = inputShape.GetDim(TRILINEAR_CONST_0);
    baseTiling.dimC = inputShape.GetDim(TRILINEAR_CONST_1);
    baseTiling.inD = inputShape.GetDim(TRILINEAR_CONST_2);
    baseTiling.inH = inputShape.GetDim(TRILINEAR_CONST_3);
    baseTiling.inW = inputShape.GetDim(TRILINEAR_CONST_4);
    baseTiling.outD = outShape.GetDim(TRILINEAR_CONST_2);
    baseTiling.outH = outShape.GetDim(TRILINEAR_CONST_3);
    baseTiling.outW = outShape.GetDim(TRILINEAR_CONST_4);
    baseTiling.outSize = outputSize;
    OP_CHECK_IF(inputSize == 0 || outputSize == 0,
                OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                    tilingContext->GetNodeName(), "input_size",
                    (std::to_string(inputSize) + ", " + std::to_string(outputSize)).c_str(),
                    "empty grad_output or grad_input is not supported"),
                return ge::GRAPH_FAILED);
    // 各维上界校验(aclnn 文档约束: 每维 ≤2^20), 防止 CalTilingData 中 int64 乘法溢出。
    // D=H=W=2^20 且 C≥8 时 outCDHW = C*D*H*W 达 2^63 超过 INT64_MAX;
    // 图模式直接构节点仅传 shape 元数据即可触发, 无需物化大张量。
    // N/C 同样纳入 2^20 上界(文档约束"每个维度"): 否则 dimN*dimC 乘法自身可先溢出
    // (N=2^31*C=2^32 → 2^63 越界变负, 守卫失效), 使下方总量保护形同虚设。
    OP_CHECK_IF(baseTiling.dimN > TRILINEAR_MAX_DIM_SIZE || baseTiling.dimC > TRILINEAR_MAX_DIM_SIZE ||
                    baseTiling.inD > TRILINEAR_MAX_DIM_SIZE || baseTiling.inH > TRILINEAR_MAX_DIM_SIZE ||
                    baseTiling.inW > TRILINEAR_MAX_DIM_SIZE || baseTiling.outD > TRILINEAR_MAX_DIM_SIZE ||
                    baseTiling.outH > TRILINEAR_MAX_DIM_SIZE || baseTiling.outW > TRILINEAR_MAX_DIM_SIZE,
                error_report::ReportInvalidArgument(
                    tilingContext->GetNodeName(), "input/output shape",
                    "each dimension must be <= 2^20, got N:" + std::to_string(baseTiling.dimN) +
                        " C:" + std::to_string(baseTiling.dimC) + " input(D:" + std::to_string(baseTiling.inD) +
                        ",H:" + std::to_string(baseTiling.inH) + ",W:" + std::to_string(baseTiling.inW) +
                        ") output(D:" + std::to_string(baseTiling.outD) + ",H:" + std::to_string(baseTiling.outH) +
                        ",W:" + std::to_string(baseTiling.outW) + ")"),
                return ge::GRAPH_FAILED);
    // 总量溢出保护: N*C*D*H*W 不超过 int64 安全线(2^62)
    OP_CHECK_IF(
        baseTiling.dimN > 0 && baseTiling.dimC > 0 && baseTiling.outD > 0 && baseTiling.outH > 0 &&
            baseTiling.outW > 0 &&
            (baseTiling.dimN * baseTiling.dimC > (1LL << 62) / (baseTiling.outD * baseTiling.outH * baseTiling.outW)),
        error_report::ReportInvalidArgument(
            tilingContext->GetNodeName(), "input/output shape",
            "total element count N*C*D*H*W would overflow int64, got N:" + std::to_string(baseTiling.dimN) +
                " C:" + std::to_string(baseTiling.dimC) + " outD:" + std::to_string(baseTiling.outD) +
                " outH:" + std::to_string(baseTiling.outH) + " outW:" + std::to_string(baseTiling.outW)),
        return ge::GRAPH_FAILED);
    int64_t uint32Max = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
    int32_t isUint32 = static_cast<int32_t>((inputSize <= uint32Max) && (outputSize <= uint32Max));
    baseTiling.isUint32 = isUint32;
    return ge::GRAPH_SUCCESS;
}

// 与 910b 路径 AreaPixelComputeScale 语义一致：
// scale = gradInput 维度 / gradOut 维度(alignCorners 时 (gradInput-1)/(gradOut-1))，
// attrScale(l0op 传入的 castScales，即 1/用户scales)大于 0 时优先使用
void UpsampleTrilinear3dBackwardRegbaseTiling::ComputeScales(float scaleD, float scaleH, float scaleW)
{
    auto computeSingleScale = [](int64_t inSize, int64_t outSize, float attrScale, bool alignCorners) -> float {
        if (outSize == inSize) {
            return 1.0f;
        }
        if (alignCorners) {
            return inSize > 1 ? (static_cast<float>(outSize - 1) / static_cast<float>(inSize - 1)) : 0.0f;
        }
        if (attrScale > 0.0f) {
            return attrScale;
        }
        return inSize != 0 ? (static_cast<float>(outSize) / static_cast<float>(inSize)) : 0.0f;
    };
    baseTiling.scaleD = computeSingleScale(baseTiling.inD, baseTiling.outD, scaleD, baseTiling.alignCorners);
    baseTiling.scaleH = computeSingleScale(baseTiling.inH, baseTiling.outH, scaleH, baseTiling.alignCorners);
    baseTiling.scaleW = computeSingleScale(baseTiling.inW, baseTiling.outW, scaleW, baseTiling.alignCorners);
    return;
}

ge::graphStatus UpsampleTrilinear3dBackwardRegbaseTiling::CheckInputShapeAndAttr()
{
    auto outDescPtr0 = tilingContext->GetOutputShape(TRILINEAR_CONST_0);
    OP_CHECK_IF(outDescPtr0 == nullptr,
                error_report::ReportTilingStageError(
                    tilingContext->GetNodeName(),
                    "output shape is null in the tiling context; check the TilingContext construction"),
                return ge::GRAPH_FAILED);
    auto outShape = outDescPtr0->GetStorageShape();
    int64_t outN = outShape.GetDim(TRILINEAR_CONST_0);
    int64_t outC = outShape.GetDim(TRILINEAR_CONST_1);
    OP_CHECK_IF((outN != baseTiling.dimN) || (outC != baseTiling.dimC),
                OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                    tilingContext->GetNodeName(), "grad_input",
                    (std::to_string(outN) + ", " + std::to_string(outC) + ", " + std::to_string(baseTiling.dimN) +
                     ", " + std::to_string(baseTiling.dimC))
                        .c_str(),
                    "The N and C dimensions of grad_output and grad_input need to be the same."),
                return ge::GRAPH_FAILED);
    auto* attrs = tilingContext->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                error_report::ReportTilingStageError(tilingContext->GetNodeName(),
                                                     "attrs is null in the tiling context; check the op registration"),
                return ge::GRAPH_FAILED);

    // def 属性顺序：output_size(0), input_size(1), align_corners(2), scale_d(3), scale_h(4), scale_w(5)
    auto outputSizeAttr = attrs->GetAttrPointer<gert::ContinuousVector>(TRILINEAR_CONST_0);
    OP_CHECK_IF(outputSizeAttr == nullptr,
                error_report::ReportTilingStageError(tilingContext->GetNodeName(),
                                                     "attr output_size is missing in the tiling context"),
                return ge::GRAPH_FAILED);
    auto inputSizeAttr = attrs->GetAttrPointer<gert::ContinuousVector>(TRILINEAR_CONST_1);
    OP_CHECK_IF(inputSizeAttr == nullptr,
                error_report::ReportTilingStageError(tilingContext->GetNodeName(),
                                                     "attr input_size is missing in the tiling context"),
                return ge::GRAPH_FAILED);
    const bool* alignCornersPtr = attrs->GetAttrPointer<bool>(TRILINEAR_CONST_2);
    OP_CHECK_IF(alignCornersPtr == nullptr,
                error_report::ReportTilingStageError(tilingContext->GetNodeName(),
                                                     "attr align_corners is missing in the tiling context"),
                return ge::GRAPH_FAILED);
    const float* scaleDPtr = attrs->GetAttrPointer<float>(TRILINEAR_CONST_3);
    OP_CHECK_IF(scaleDPtr == nullptr,
                error_report::ReportTilingStageError(tilingContext->GetNodeName(),
                                                     "attr scale_d is missing in the tiling context"),
                return ge::GRAPH_FAILED);
    const float* scaleHPtr = attrs->GetAttrPointer<float>(TRILINEAR_CONST_4);
    OP_CHECK_IF(scaleHPtr == nullptr,
                error_report::ReportTilingStageError(tilingContext->GetNodeName(),
                                                     "attr scale_h is missing in the tiling context"),
                return ge::GRAPH_FAILED);
    const float* scaleWPtr = attrs->GetAttrPointer<float>(TRILINEAR_CONST_5);
    OP_CHECK_IF(scaleWPtr == nullptr,
                error_report::ReportTilingStageError(tilingContext->GetNodeName(),
                                                     "attr scale_w is missing in the tiling context"),
                return ge::GRAPH_FAILED);
    baseTiling.alignCorners = *alignCornersPtr;
    float scaleD = *scaleDPtr;
    float scaleH = *scaleHPtr;
    float scaleW = *scaleWPtr;

    // INF/NAN 防御：非有限 scale 会导致 kernel 侧坐标截断未定义，直接拦截
    OP_CHECK_IF(!std::isfinite(scaleD) || !std::isfinite(scaleH) || !std::isfinite(scaleW),
                error_report::ReportInvalidArgument(tilingContext->GetNodeName(), "scales",
                                                    "scales_d, scales_h and scales_w must be finite, but got " +
                                                        std::to_string(scaleD) + ", " + std::to_string(scaleH) + ", " +
                                                        std::to_string(scaleW)),
                return ge::GRAPH_FAILED);

    // input_size 描述 gradInput(N,C,D,H,W)，需与 output 端口 shape 一致
    size_t inputSizeNum = inputSizeAttr->GetSize();
    OP_CHECK_IF(inputSizeNum != static_cast<size_t>(TRILINEAR_INPUT_DIMS),
                error_report::ReportInvalidArgument(
                    tilingContext->GetNodeName(), "input_size",
                    "the num of input_size is " + std::to_string(inputSizeNum) + ", invalid, must be 5"),
                return ge::GRAPH_FAILED);
    const int64_t* inData = reinterpret_cast<const int64_t*>(inputSizeAttr->GetData());
    OP_CHECK_IF((baseTiling.outD != inData[TRILINEAR_CONST_2]) || (baseTiling.outH != inData[TRILINEAR_CONST_3]) ||
                    (baseTiling.outW != inData[TRILINEAR_CONST_4]),
                OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                    tilingContext->GetNodeName(), "grad_input",
                    (std::to_string(baseTiling.outD) + ", " + std::to_string(baseTiling.outH) + ", " +
                     std::to_string(baseTiling.outW) + ", " + std::to_string(inData[TRILINEAR_CONST_2]) + ", " +
                     std::to_string(inData[TRILINEAR_CONST_3]) + ", " + std::to_string(inData[TRILINEAR_CONST_4]))
                        .c_str(),
                    "The grad_input D H W dimensions must be the same as the attribute input_size."),
                return ge::GRAPH_FAILED);
    // output_size 描述 gradOut 的 D/H/W(非空时)，需与 input 端口 shape 一致。
    // op 定义对 output_size 无长度约束(def.cpp: REQUIRED ListInt), 图侧直接构节点时
    // 可能传入 1 或 2 个元素; 公共 API 通路因 aclnn 层已校验 size==3 不受影响。
    // 此处补齐长度校验, 防止越界读取 outData[0..2]。
    if (outputSizeAttr->GetSize() > 0) {
        OP_CHECK_IF(
            outputSizeAttr->GetSize() != TRILINEAR_CONST_3,
            error_report::ReportInvalidArgument(
                tilingContext->GetNodeName(), "output_size",
                "the num of output_size is " + std::to_string(outputSizeAttr->GetSize()) + ", invalid, must be 3"),
            return ge::GRAPH_FAILED);
        const int64_t* outData = reinterpret_cast<const int64_t*>(outputSizeAttr->GetData());
        OP_CHECK_IF((baseTiling.inD != outData[TRILINEAR_CONST_0]) || (baseTiling.inH != outData[TRILINEAR_CONST_1]) ||
                        (baseTiling.inW != outData[TRILINEAR_CONST_2]),
                    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                        tilingContext->GetNodeName(), "grad_output",
                        (std::to_string(baseTiling.inD) + ", " + std::to_string(baseTiling.inH) + ", " +
                         std::to_string(baseTiling.inW) + ", " + std::to_string(outData[TRILINEAR_CONST_0]) + ", " +
                         std::to_string(outData[TRILINEAR_CONST_1]) + ", " + std::to_string(outData[TRILINEAR_CONST_2]))
                            .c_str(),
                        "The grad_output D H W dimensions must be the same as the attribute output_size."),
                    return ge::GRAPH_FAILED);
    }
    ComputeScales(scaleD, scaleH, scaleW);
    // 与 910b 路径 CheckScales 一致的下限保护，避免放大倍数超过 50 倍。
    // scale==0 不拦截：仅出现在 alignCorners 且 gradOut 维长为 1 的退化场景
    // （computeSingleScale 的 inSize>1 分支，torch 语义为所有源点映射到 0），
    // kernel 已支持（ComputeSrcRange 的 scale<=0 分支 + ComputeDimCoord real=src*0），见 03 S1h。
    OP_CHECK_IF((baseTiling.scaleD > 0.0f && baseTiling.scaleD < TRILINEAR_MIN_SUPPORT_SCALE) ||
                    (baseTiling.scaleH > 0.0f && baseTiling.scaleH < TRILINEAR_MIN_SUPPORT_SCALE) ||
                    (baseTiling.scaleW > 0.0f && baseTiling.scaleW < TRILINEAR_MIN_SUPPORT_SCALE),
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    tilingContext->GetNodeName(), "scales",
                    (std::to_string(baseTiling.scaleD) + ", " + std::to_string(baseTiling.scaleH) + ", " +
                     std::to_string(baseTiling.scaleW))
                        .c_str(),
                    "scalesD, scalesH and scalesW are too small"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void UpsampleTrilinear3dBackwardRegbaseTiling::FillTilingData()
{
    tilingData->tailBlockNum = baseTiling.tailBlockNum;
    tilingData->blkProcessNum = baseTiling.blkProcessNum;
    tilingData->lenN = baseTiling.dimN;
    tilingData->lenC = baseTiling.dimC;
    tilingData->inD = baseTiling.inD;
    tilingData->inH = baseTiling.inH;
    tilingData->inW = baseTiling.inW;
    tilingData->outD = baseTiling.outD;
    tilingData->outH = baseTiling.outH;
    tilingData->outW = baseTiling.outW;
    tilingData->alignCorners = baseTiling.alignCorners ? 1 : 0;
    tilingData->scaleD = baseTiling.scaleD;
    tilingData->scaleH = baseTiling.scaleH;
    tilingData->scaleW = baseTiling.scaleW;
}

void UpsampleTrilinear3dBackwardRegbaseTiling::PrintTilingData()
{
    OP_LOGD(tilingContext,
            "tailBlockNum %d, blkProcessNum %ld, lenN %ld, lenC %ld, inD %ld, inH %ld, inW %ld, outD %ld, "
            "outH %ld, outW %ld, alignCorners %d, scaleD %f, scaleH %f, scaleW %f",
            tilingData->tailBlockNum, tilingData->blkProcessNum, tilingData->lenN, tilingData->lenC, tilingData->inD,
            tilingData->inH, tilingData->inW, tilingData->outD, tilingData->outH, tilingData->outW,
            tilingData->alignCorners, tilingData->scaleD, tilingData->scaleH, tilingData->scaleW);
}

ge::graphStatus UpsampleTrilinear3dBackwardRegbaseTiling::Init()
{
    fe::PlatFormInfos* platformInfoPtr = tilingContext->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr,
                error_report::ReportTilingStageError(
                    tilingContext->GetNodeName(),
                    "platform info is null in the tiling context; check the TilingContext construction"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        coreNum <= 0,
        error_report::ReportInvalidArgument(tilingContext->GetNodeName(), "core_num",
                                            "coreNum must be greater than 0, but got " + std::to_string(coreNum)),
        return ge::GRAPH_FAILED);
    baseTiling.coreNum = coreNum;
    if (tilingData == nullptr) {
        tilingData = tilingContext->GetTilingData<UpsampleTrilinear3dBackwardRegBaseTilingData>();
        OP_CHECK_IF(tilingData == nullptr,
                    error_report::ReportTilingStageError(tilingContext->GetNodeName(), "get tilingdata ptr failed"),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF((memset_s(tilingData, sizeof(UpsampleTrilinear3dBackwardRegBaseTilingData), 0,
                          sizeof(UpsampleTrilinear3dBackwardRegBaseTilingData)) != EOK),
                error_report::ReportTilingStageError(tilingContext->GetNodeName(), "memset tilingdata failed"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UpsampleTrilinear3dBackwardRegbaseTiling::DoTiling()
{
    OP_CHECK_IF(CheckInputParams() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(
                    tilingContext, "CheckInputParams failed; propagate the first error reported by the failing stage"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckInputShapeAndAttr() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(
                    tilingContext, "CheckInputShapes failed; propagate the first error reported by the failing stage"),
                return ge::GRAPH_FAILED);
    CalTilingData();
    FillTilingData();
    PrintTilingData();
    uint64_t schId = static_cast<uint64_t>(baseTiling.schId);
    uint64_t isUint32 = static_cast<uint64_t>(baseTiling.isUint32);
    const uint64_t tilingKey = GET_TPL_TILING_KEY(schId, isUint32);
    OP_LOGI(tilingContext, "tilingKey %lu, schId %lu, isUint32 %lu, realCoreNum %d", tilingKey, schId, isUint32,
            baseTiling.realCoreNum);
    tilingContext->SetTilingKey(tilingKey);
    tilingContext->SetBlockDim(baseTiling.realCoreNum);

    size_t* workspaces = tilingContext->GetWorkspaceSizes(TRILINEAR_CONST_1);
    OP_CHECK_IF(workspaces == nullptr,
                error_report::ReportTilingStageError(
                    tilingContext->GetNodeName(),
                    "workspaces is null in the tiling context; check the TilingContext construction"),
                return ge::GRAPH_FAILED);
    // SIMT gather 直写输出 GM, kernel 不使用用户 workspace(apt 入口仅 (void)workspace), 显式置 0
    workspaces[TRILINEAR_CONST_0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4UpsampleTrilinear3dBackwardRegbase(gert::TilingContext* context)
{
    UpsampleTrilinear3dBackwardRegbaseTiling tilingImpl = UpsampleTrilinear3dBackwardRegbaseTiling(context);
    if (tilingImpl.Init() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context,
                               "Tiling4UpsampleTrilinear3dBackwardRegbase init failed; propagate the first error "
                               "reported by the failing stage");
        return ge::GRAPH_FAILED;
    }

    if (tilingImpl.DoTiling() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context,
                               "Tiling4UpsampleTrilinear3dBackwardRegbase do tiling failed; propagate the first error "
                               "reported by the failing stage");
        return ge::GRAPH_FAILED;
    }
    OP_LOGI(context, "End Tiling4UpsampleTrilinear3dBackwardRegbase");
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
