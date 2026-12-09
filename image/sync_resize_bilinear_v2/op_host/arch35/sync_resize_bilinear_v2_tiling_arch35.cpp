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
 * \file sync_resize_bilinear_v2_tiling_arch35.cpp
 * \brief sync_resize_bilinear_v2_tiling_arch35
 */
#include <cmath>
#include "sync_resize_bilinear_v2_tiling_arch35.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"

namespace optiling {
// 属性索引顺序须与 def/旧版 REG_OP 属性序一致：
// [ori_image_size, split_size, src_start_w, dst_start_w, align_corners, half_pixel_centers]
constexpr size_t ATTR_ALIGN_CORNERS_IDX = 4;      // align_corners 第 5 个属性
constexpr size_t ATTR_HALF_PIXEL_CENTERS_IDX = 5; // half_pixel_centers 第 6 个属性
constexpr size_t ATTR_ORI_IMAGE_SIZE_IDX = 0;     // ori_image_size 第 1 个属性
constexpr size_t ATTR_SPLIT_SIZE_IDX = 1;         // split_size 第 2 个属性
constexpr size_t ATTR_SRC_START_W_IDX = 2;        // src_start_w 第 3 个属性
constexpr size_t ATTR_DST_START_W_IDX = 3;        // dst_start_w 第 4 个属性
constexpr size_t INPUT_X_IDX = 0;
constexpr size_t IN_SIZE_IDX = 1;
constexpr size_t OUTPUT_Y_IDX = 0;
constexpr size_t DIM_LEN_4D = 4;
constexpr size_t C_DIM_IDX_NHWC = 3;
constexpr size_t C_DIM_IDX_NCHW = 1;
constexpr size_t N_DIM_IDX = 0;
constexpr size_t H_DIM_IDX_NCHW = 2;
constexpr size_t H_DIM_IDX_NHWC = 1;
constexpr size_t WORKSPACE_SIZE = 32;
constexpr int64_t TILING_KEY_C_PARALLEL = 10000;
constexpr int64_t TILING_KEY_SIMT_NHWC = 30000;
constexpr int64_t TILING_KEY_SIMT_NCHW = 30001;
constexpr int64_t TILING_KEY_SIMT_NHWC_IDX64 = 30002;
constexpr int64_t TILING_KEY_SIMT_NCHW_IDX64 = 30003;
constexpr int64_t TILING_KEY_SIMT_HW = 30004;
constexpr int64_t TILING_KEY_SIMT_HW_IDX64 = 30005;
constexpr int64_t TILING_KEY_ALL_COPY = 40000;
constexpr int64_t TILING_KEY_POINT_COPY = 40001;
constexpr int64_t TILING_KEY_NCHW_BROADCAST = 40002;
constexpr int64_t TILING_KEY_NHWC_BROADCAST = 40003;

constexpr int64_t ONE_BLOCK_SIZE = 32;
constexpr int64_t RSV_BLOCK_NUM = 8;
constexpr int64_t DB_BUFF_NUM = 2;
// UB 保守 cap（216 KB = 221184 B）：本 kernel 同时含 SIMD 风格模板（DataCopyPad/RegBase）与 SIMT VF
// （asc_vf_call），属「SIMD 与 SIMT 混合」形态，运行期可用 UB 上限降为 216 KB。设备侧 GetRuntimeUBSize()
// 为 __aicore__ API，host tiling 无法求值，故 host 统一采用该保守上限常量 cap（DESIGN §3.10 / §5.4-1）。
constexpr int64_t UB_MIXED_CAP = 221184;
constexpr int64_t EVEN_FACTOR = 2;
constexpr float C_PARALLEL_SCALE_THRES = 2.0f;
constexpr int64_t C_PARALLEL_X_TENSOR_NUM = 4;
constexpr int64_t C_PARALLEL_Y_TENSOR_NUM = 1;
constexpr int64_t MIN_C_SIZE = 128;
constexpr int64_t SIMT_DEFAULT_THREAD_NUM = 1024;
constexpr int64_t SIMT_DEFAULT_THREAD_NUM_IDX64 = 512;
// POINT_COPY 的整数步长由 float→int64 取整得到；超过该上限时取整/整数步长乘加会越界（UB），
// 故限幅内才允许进入 POINT_COPY，否则回退通用插值。1e15 远小于 2^53（float 整数可精确表示）与 2^63。
constexpr float MAX_POINT_COPY_SCALE = 1.0e15f;

class SyncResizeBilinearV2AscendCTilingImpl {
public:
    explicit SyncResizeBilinearV2AscendCTilingImpl(gert::TilingContext* context) : context_(context) {};

    ge::graphStatus Init();
    ge::graphStatus DoTiling();

private:
    ge::graphStatus CheckFormatMatchDims();
    ge::graphStatus CheckSyncContract();
    void MatchTilingStrategyAndSetTilingKey();

    int64_t FindBest2DTiling(int64_t lenM, int64_t lenN);
    void TilingStrategy();
    void SetDimsByFormat();
    ge::graphStatus CheckDimsValid();

    void DoTilingAllCopy();
    void DoTilingPointCopy();
    void DoTilingBroadCastNCHW();
    void DoTilingBroadCastNHWC();
    void DoTilingCParallel();
    void DoTilingSIMT_HW();
    void DoTilingSIMT();
    bool IsMatchCParallel();
    bool IsMatchAllCopy();
    bool IsMatchPointCopy();
    bool IsMatchBroadCastNCHW();
    bool IsMatchBroadCastNHWC();
    void FillTilingData();
    void PrintTilingData();
    void SetGlobalSize();
    ge::graphStatus CheckDtypeAndFormat();
    ge::graphStatus SetShape();
    inline int64_t Min(int64_t x, int64_t y);
    bool MatchPointCopyCondition();

private:
    int32_t dtypeSizeX_ = 0;
    int32_t dtypeSizeY_ = 0;
    int64_t coreNum_ = 0;
    int64_t ubSize_ = 0;
    int64_t ubBlockNum_ = 0;
    int64_t tilingKey_ = 0;
    int64_t realCoreNum_ = 0;
    int64_t lenC_ = 0;
    int64_t lenN_ = 0;
    int64_t lenSrcH_ = 0;
    int64_t lenSrcW_ = 0;
    int64_t lenDesH_ = 0;
    int64_t lenDesW_ = 0;

    int64_t nFactor_ = 0;
    int64_t hFactor_ = 0;
    int64_t wFactor_ = 0;
    int64_t cFactor_ = 0;
    int64_t hwFactor_ = 0;

    int64_t ubNFactor_ = 0;
    int64_t ubHFactor_ = 0;
    int64_t ubWFactor_ = 0;
    int64_t ubCFactor_ = 0;
    int64_t ubHWFactor_ = 0;

    int64_t splitBlockFactor_ = 0;
    int64_t splitBlockTailFactor_ = 0;
    int64_t alignCorners_ = 0;
    int64_t halfPixelCenters_ = 0;
    float scaleW_ = 0.0f;
    float scaleH_ = 0.0f;

    // sync attributes: W window offsets and global image/size for scale computation
    int64_t srcStartW_ = 0;
    int64_t dstStartW_ = 0;
    int64_t oriH_ = 0;
    int64_t oriW_ = 0;
    int64_t sizeH_ = 0;
    int64_t sizeW_ = 0;
    bool oriValid_ = false;
    bool sizeValid_ = false;
    bool splitValid_ = false;

    ge::DataType dtypeX_ = ge::DT_MAX;
    ge::DataType dtypeY_ = ge::DT_MAX;
    ge::Format format_ = ge::FORMAT_MAX;
    gert::Shape xShape_;
    gert::Shape yShape_;
    gert::TilingContext* context_ = nullptr;
    SyncResizeBilinearV2TilingData tilingData_;
};

inline int64_t SyncResizeBilinearV2AscendCTilingImpl::Min(int64_t x, int64_t y) { return (x < y) ? x : y; }

ge::graphStatus SyncResizeBilinearV2AscendCTilingImpl::CheckFormatMatchDims()
{
    OP_CHECK_IF(alignCorners_ && halfPixelCenters_,
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                    context_->GetNodeName(), "align_corners and half_pixel_centers", "true and true",
                    "The values of attributes align_corners and half_pixel_centers cannot be true at the same time"),
                return ge::GRAPH_FAILED);

    if (xShape_.GetDimNum() != DIM_LEN_4D || yShape_.GetDimNum() != DIM_LEN_4D) {
        std::string dimMsg = std::to_string(xShape_.GetDimNum()) + " and " + std::to_string(yShape_.GetDimNum());
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context_->GetNodeName(), "x and y", dimMsg.c_str(),
                                                  "The shape of input x and output y must be 4D");
        return ge::GRAPH_FAILED;
    }

    const int64_t inputSize = xShape_.GetShapeSize();
    const int64_t outSize = yShape_.GetShapeSize();
    // 对齐内置旧版语义：输出 y 为空张量（outSize == 0）仅当由 size 某维为 0 引起时合法（退化输出，
    // DoTiling 走空输出快路径）；由输入 x 含 0 维引起仍失败。x 非空时其 N/C > 0，y 的 N/C 与 x 一致，
    // 故 outSize == 0 只可能来自 lenDesH/lenDesW 之一为 0（即 size 含 0），无需另行区分。
    // <= 0 同时覆盖含单个 -1 的乘积（负）与 GetShapeSize 溢出返回的 kInvalidDimValue（INT64_MIN）；
    // 含偶数个 -1 时乘积可能为正，其完整逐维校验在 SetDimsByFormat 之后的 CheckDimsValid 中完成。
    if (inputSize <= 0) {
        std::string shapesizeMsg = std::to_string(inputSize) + " and " + std::to_string(outSize);
        OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
            context_->GetNodeName(), "x", shapesizeMsg.c_str(),
            "Input x shape size must be positive; empty tensors, unknown dims and overflowing shapes are not "
            "supported");
        return ge::GRAPH_FAILED;
    }

    // N、C 维不参与缩放，x 与 y 必须一致（与 SetDimsByFormat 中 lenN_/lenC_ 的取值维度相同）
    const size_t cDimIdx = (format_ == ge::FORMAT_NHWC) ? C_DIM_IDX_NHWC : C_DIM_IDX_NCHW;
    if (xShape_.GetDim(N_DIM_IDX) != yShape_.GetDim(N_DIM_IDX) || xShape_.GetDim(cDimIdx) != yShape_.GetDim(cDimIdx)) {
        std::string ncDimMsg = std::to_string(xShape_.GetDim(N_DIM_IDX)) + "," +
                               std::to_string(xShape_.GetDim(cDimIdx)) + " and " +
                               std::to_string(yShape_.GetDim(N_DIM_IDX)) + "," +
                               std::to_string(yShape_.GetDim(cDimIdx));
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context_->GetNodeName(), "x and y", ncDimMsg.c_str(),
                                                  "The N and C dims of input x and output y must be the same");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncResizeBilinearV2AscendCTilingImpl::CheckSyncContract()
{
    // split_size 有效时输出形状由 split_size 决定，Infershape 不再读取 size 张量；若 size 非常量，
    // tiling 也拿不到全局输出尺寸，effDes 会退回本地 lenDes 并与全局 effSrc 混算，得到错误的全局
    // scale。全局 scale 是 sync 契约的前提，此时必须明确失败而非静默降级。
    if (splitValid_ && !sizeValid_) {
        std::string sizeConstMsg = "size is not Const and split_size is set";
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "size and split_size", sizeConstMsg.c_str(),
            "The size input must be a Const tensor when split_size is set because the global output size is "
            "required to compute the global scale");
        return ge::GRAPH_FAILED;
    }
    // sync 契约校验：ori/size 缺省回退（valid=false）时跳过对应校验
    if (oriValid_ && (oriH_ <= 0 || oriW_ <= 0)) {
        std::string oriMsg = std::to_string(oriH_) + " and " + std::to_string(oriW_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "ori_image_size", oriMsg.c_str(),
                                               "The values of attribute ori_image_size must be greater than zero");
        return ge::GRAPH_FAILED;
    }
    if (sizeValid_ && (sizeH_ < 0 || sizeW_ < 0)) {
        std::string sizeMsg = std::to_string(sizeH_) + " and " + std::to_string(sizeW_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "size", sizeMsg.c_str(),
                                               "The values of input size must not be less than zero");
        return ge::GRAPH_FAILED;
    }
    if (oriValid_ && oriH_ != lenSrcH_) {
        std::string oriHMsg = std::to_string(oriH_) + " and " + std::to_string(lenSrcH_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "ori_image_size H and input H", oriHMsg.c_str(),
                                               "The H of attribute ori_image_size must be equal to input H because the "
                                               "H direction is not sharded in sync scenario");
        return ge::GRAPH_FAILED;
    }
    if (sizeValid_ && sizeH_ != lenDesH_) {
        std::string sizeHMsg = std::to_string(sizeH_) + " and " + std::to_string(lenDesH_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "size H and output H", sizeHMsg.c_str(),
                                               "The H of input size must be equal to output H because the H direction "
                                               "is not sharded in sync scenario");
        return ge::GRAPH_FAILED;
    }
    if (srcStartW_ < 0 || dstStartW_ < 0) {
        std::string startWMsg = std::to_string(srcStartW_) + " and " + std::to_string(dstStartW_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "src_start_w and dst_start_w",
                                               startWMsg.c_str(),
                                               "The values of attributes src_start_w and dst_start_w must not be "
                                               "less than zero");
        return ge::GRAPH_FAILED;
    }
    // 仅当 size 有效（输出宽 == 全局 sizeW，即全宽输出）且 split_size 缺省时，dst_start_w>0 矛盾必须为 0。
    // size 无效（size 非常量、输出形状由直调/本地注入给出）时，dst_start_w 是对已给出本地窗口的偏移，合法。
    if (sizeValid_ && !splitValid_ && dstStartW_ > 0) {
        std::string splitMsg = std::to_string(dstStartW_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "dst_start_w and split_size", splitMsg.c_str(),
            "dst_start_w must be 0 when split_size is absent because the output is full width (W equals size); "
            "set split_size to the local W window to express a sharded output");
        return ge::GRAPH_FAILED;
    }
    // 上界校验用无溢出的等价比较：srcStartW_ + lenSrcW_ > oriW_ ⟺ srcStartW_ > oriW_ - lenSrcW_。
    // 三者均为 int64，属性接近 INT64_MAX 时直接相加会符号溢出（UB）。oriW_ 已校验 >0、sizeW_ >=0、
    // lenSrcW_/lenDesW_ >=0，故右侧减法不会下溢。
    if (oriValid_ && srcStartW_ > oriW_ - lenSrcW_) {
        std::string srcRangeMsg = std::to_string(srcStartW_) + " and " + std::to_string(oriW_ - lenSrcW_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "src_start_w and ori W - src W",
                                               srcRangeMsg.c_str(),
                                               "src_start_w plus the W of input x must not exceed the W of "
                                               "ori_image_size");
        return ge::GRAPH_FAILED;
    }
    if (sizeValid_ && dstStartW_ > sizeW_ - lenDesW_) {
        std::string dstRangeMsg = std::to_string(dstStartW_) + " and " + std::to_string(sizeW_ - lenDesW_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "dst_start_w and size W - dst W", dstRangeMsg.c_str(),
            "dst_start_w plus the W of output y must not exceed the W of input size");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void SyncResizeBilinearV2AscendCTilingImpl::SetDimsByFormat()
{
    lenN_ = xShape_.GetDim(N_DIM_IDX);

    if (format_ == ge::FORMAT_NCHW) {
        lenC_ = xShape_.GetDim(C_DIM_IDX_NCHW);
    } else if (format_ == ge::FORMAT_NHWC) {
        lenC_ = xShape_.GetDim(C_DIM_IDX_NHWC);
    }

    if (format_ == ge::FORMAT_NCHW) {
        lenSrcH_ = xShape_.GetDim(H_DIM_IDX_NCHW);
        lenDesH_ = yShape_.GetDim(H_DIM_IDX_NCHW);
        lenSrcW_ = xShape_.GetDim(H_DIM_IDX_NCHW + 1);
        lenDesW_ = yShape_.GetDim(H_DIM_IDX_NCHW + 1);
    } else if (format_ == ge::FORMAT_NHWC) {
        lenSrcH_ = xShape_.GetDim(H_DIM_IDX_NHWC);
        lenDesH_ = yShape_.GetDim(H_DIM_IDX_NHWC);
        lenSrcW_ = xShape_.GetDim(H_DIM_IDX_NHWC + 1);
        lenDesW_ = yShape_.GetDim(H_DIM_IDX_NHWC + 1);
    }

    nFactor_ = lenN_;
    hFactor_ = lenDesH_;
    wFactor_ = lenDesW_;
    cFactor_ = lenC_;
    hwFactor_ = lenDesH_ * lenDesW_;
    ubNFactor_ = nFactor_;
    ubHFactor_ = hFactor_;
    ubWFactor_ = wFactor_;
    ubCFactor_ = cFactor_;
    ubHWFactor_ = hwFactor_;

    OP_LOGI(context_->GetNodeName(), "lenN_:%ld , lenC_: %ld, srcH:%ld, srcW:%ld, dstH:%ld, dstW:%ld", lenN_, lenC_,
            lenSrcH_, lenSrcW_, lenDesH_, lenDesW_);

    // sync 语义：scale 用全局尺寸计算。ori 来自 ori_image_size 属性（缺省回退本地 lenSrc），
    // 全局 size 来自 const size 张量（缺省回退本地 lenDes）。H 方向不分片，本地即全局。
    const int64_t effSrcH = oriValid_ ? oriH_ : lenSrcH_;
    const int64_t effSrcW = oriValid_ ? oriW_ : lenSrcW_;
    const int64_t effDesH = sizeValid_ ? sizeH_ : lenDesH_;
    const int64_t effDesW = sizeValid_ ? sizeW_ : lenDesW_;
    OP_LOGI(context_->GetNodeName(),
            "global size for scale: oriValid=%d(oriH %ld, oriW %ld), sizeValid=%d(sizeH %ld, sizeW %ld), "
            "fallback to local when invalid",
            static_cast<int32_t>(oriValid_), oriH_, oriW_, static_cast<int32_t>(sizeValid_), sizeH_, sizeW_);

    if (effDesH > 0 && effDesW > 0) {
        if (alignCorners_ == 0) {
            scaleH_ = static_cast<float>(effSrcH) / static_cast<float>(effDesH);
            scaleW_ = static_cast<float>(effSrcW) / static_cast<float>(effDesW);
            OP_LOGI(context_->GetNodeName(), "attr new scaleH is %f, scaleW is %f", scaleH_, scaleW_);
        } else {
            scaleH_ = static_cast<float>(effSrcH) / static_cast<float>(effDesH);
            scaleW_ = static_cast<float>(effSrcW) / static_cast<float>(effDesW);
            if (effDesH > 1) {
                scaleH_ = static_cast<float>(effSrcH - 1) / static_cast<float>(effDesH - 1);
            }
            if (effDesW > 1) {
                scaleW_ = static_cast<float>(effSrcW - 1) / (static_cast<float>(effDesW - 1));
            }
            OP_LOGI(context_->GetNodeName(), "compute scaleH is %f, scaleW is %f", scaleH_, scaleW_);
        }
    } else {
        // 空输出（size 含 0）：全局输出尺寸为 0，scale 分母为 0 → 置 1 避免除零/NaN。
        // 该退化情形由 DoTiling 空输出快路径接管，不进入正常分核/坐标计算。
        scaleH_ = 1.0f;
        scaleW_ = 1.0f;
        OP_LOGI(context_->GetNodeName(), "empty output (size contains 0): effDesH %ld, effDesW %ld, scale set to 1.0",
                effDesH, effDesW);
    }
}

ge::graphStatus SyncResizeBilinearV2AscendCTilingImpl::CheckDimsValid()
{
    // 用 < 0 而非 <= 0：lenDesH_/lenDesW_ == 0 是合法空输出快路径；x 的 0 维已由 inputSize <= 0 提前
    // 拒绝。inputSize 是各维乘积，含偶数个 -1 时仍可能为正（如 [-1,2,20,-1] -> 40），故必须逐维校验。
    if (lenN_ < 0 || lenC_ < 0 || lenSrcH_ < 0 || lenSrcW_ < 0 || lenDesH_ < 0 || lenDesW_ < 0) {
        std::string dimMsg = std::to_string(lenN_) + "," + std::to_string(lenC_) + "," + std::to_string(lenSrcH_) +
                             "," + std::to_string(lenSrcW_) + " / " + std::to_string(lenDesH_) + "," +
                             std::to_string(lenDesW_);
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            context_->GetNodeName(), "x/y dims N,C,H,W", dimMsg.c_str(),
            "N/C/H/W must be known non-negative dims for tiling; unknown (-1) dims are not supported");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool SyncResizeBilinearV2AscendCTilingImpl::IsMatchAllCopy()
{
    // sync 场景 scale 按全局尺寸计算，仅 scale 精确为 1 时整图拷贝才与插值语义逐点等价
    // （scale==1 时源坐标为整数、delta==0）。不能用 1e-6 近似判等：近 1 的 scale 会让
    // 源坐标小数部分随 w 累积，跳过真实插值（P1：static-final-report.md:52/314）。
    if (scaleH_ != 1.0f || scaleW_ != 1.0f) {
        return false;
    }
    return (lenSrcH_ == lenDesH_ && lenSrcW_ == lenDesW_);
}

bool SyncResizeBilinearV2AscendCTilingImpl::MatchPointCopyCondition()
{
    if (format_ != ge::FORMAT_NHWC) {
        return false;
    }

    if (lenC_ * dtypeSizeX_ < MIN_C_SIZE) {
        return false;
    }

    if (scaleH_ < 1.0 || scaleW_ < 1.0) {
        return false;
    }

    // scale 过大时后续 float→int64 取整（IsMatchPointCopy 的 floor+cast）与整数步长乘加会越界（UB）；
    // 限幅外不进入 POINT_COPY，回退通用插值（结果仍正确，仅不走捷径）。
    if (scaleH_ > MAX_POINT_COPY_SCALE || scaleW_ > MAX_POINT_COPY_SCALE) {
        return false;
    }
    return true;
}

bool SyncResizeBilinearV2AscendCTilingImpl::IsMatchPointCopy()
{
    if (!MatchPointCopyCondition()) {
        return false;
    }

    // 仅当全局 scale 精确为整数时才按整数步长单点采样（此时源坐标恰落整数、delta==0）。
    // 不能用 1e-6 近似判等：near-integer（如 2.000001）会被当成 2，整数 stride 采样点随 w
    // 累积漂移（dstW=1e6 时约 1 像素），跳过真实插值（P1：static-final-report.md:52/314）。
    const float floorScaleH = std::floor(scaleH_);
    const float floorScaleW = std::floor(scaleW_);
    if (scaleH_ != floorScaleH || scaleW_ != floorScaleW) {
        return false;
    }
    const int64_t intScaleH = static_cast<int64_t>(floorScaleH);
    const int64_t intScaleW = static_cast<int64_t>(floorScaleW);

    if (alignCorners_ != 0) {
        return true;
    } else {
        // alignCorners_ = False
        if (halfPixelCenters_ == 0) {
            // halfPixelCenters = False，整数倍缩小即可整点拷贝
            return true;
        }
        // halfPixelCenters = True：整数倍缩小，且倍数为奇数（偶数倍 src 落半像素，delta=0.5）
        if (intScaleH % EVEN_FACTOR == 1 && intScaleW % EVEN_FACTOR == 1) {
            return true;
        }
        return false;
    }
}

bool SyncResizeBilinearV2AscendCTilingImpl::IsMatchBroadCastNCHW()
{
    if (format_ != ge::FORMAT_NCHW) {
        return false;
    }

    if (lenDesH_ * lenDesW_ * dtypeSizeX_ < MIN_C_SIZE) {
        return false;
    }

    return (lenSrcH_ == 1 && lenSrcW_ == 1);
}

bool SyncResizeBilinearV2AscendCTilingImpl::IsMatchBroadCastNHWC()
{
    if (lenC_ * dtypeSizeX_ < MIN_C_SIZE) {
        return false;
    }

    if (format_ != ge::FORMAT_NHWC) {
        return false;
    }

    return (lenSrcH_ == 1 && lenSrcW_ == 1);
}

bool SyncResizeBilinearV2AscendCTilingImpl::IsMatchCParallel()
{
    if (format_ != ge::FORMAT_NHWC) {
        return false;
    }

    if (lenC_ * dtypeSizeX_ < MIN_C_SIZE) {
        return false;
    }

    if (scaleW_ < C_PARALLEL_SCALE_THRES || scaleH_ < C_PARALLEL_SCALE_THRES) {
        return false;
    }

    return true;
}

void SyncResizeBilinearV2AscendCTilingImpl::DoTilingAllCopy()
{
    realCoreNum_ = (yShape_.GetShapeSize() < coreNum_) ? yShape_.GetShapeSize() : coreNum_;
    splitBlockFactor_ = Ops::Base::FloorDiv(yShape_.GetShapeSize(), realCoreNum_);
    splitBlockTailFactor_ = yShape_.GetShapeSize() - splitBlockFactor_ * realCoreNum_;
    ubCFactor_ = ubBlockNum_ / DB_BUFF_NUM * ONE_BLOCK_SIZE / dtypeSizeX_;
}

void SyncResizeBilinearV2AscendCTilingImpl::DoTilingPointCopy()
{
    // N H多核双切分
    int64_t np = FindBest2DTiling(lenN_, lenDesH_);
    nFactor_ = Ops::Base::CeilDiv(lenN_, np);

    int64_t hp = coreNum_ / np;
    hFactor_ = Ops::Base::CeilDiv(lenDesH_, hp);

    realCoreNum_ = Ops::Base::CeilDiv(lenN_, nFactor_) * Ops::Base::CeilDiv(lenDesH_, hFactor_);
    if (realCoreNum_ <= coreNum_ / EVEN_FACTOR) {
        wFactor_ = Ops::Base::CeilDiv(lenDesW_, coreNum_ / realCoreNum_);
        realCoreNum_ *= Ops::Base::CeilDiv(lenDesW_, wFactor_);
    }

    if (realCoreNum_ <= coreNum_ / EVEN_FACTOR) {
        cFactor_ = Ops::Base::CeilDiv(lenC_, coreNum_ / realCoreNum_);
        realCoreNum_ *= Ops::Base::CeilDiv(lenC_, cFactor_);
    }

    realCoreNum_ = Min(realCoreNum_, coreNum_);

    // UB切分
    int64_t wcLenAlign = Ops::Base::CeilAlign(wFactor_ * cFactor_, ONE_BLOCK_SIZE / dtypeSizeX_);
    int64_t vol4AxisC = (ubBlockNum_ / DB_BUFF_NUM) * ONE_BLOCK_SIZE / dtypeSizeX_;
    if (vol4AxisC < cFactor_) {
        ubNFactor_ = 1;
        ubHFactor_ = 1;
        ubWFactor_ = 1;
        ubCFactor_ = vol4AxisC;
    } else if (vol4AxisC < wcLenAlign) {
        ubNFactor_ = 1;
        ubHFactor_ = 1;
        ubWFactor_ = vol4AxisC / cFactor_;
        ubCFactor_ = cFactor_;
    } else if (vol4AxisC < hFactor_ * wcLenAlign) {
        ubNFactor_ = 1;
        ubHFactor_ = vol4AxisC / (wcLenAlign);
        ubWFactor_ = wFactor_;
        ubCFactor_ = cFactor_;
    } else {
        ubNFactor_ = vol4AxisC / (hFactor_ * wcLenAlign);
        ubHFactor_ = hFactor_;
        ubWFactor_ = wFactor_;
        ubCFactor_ = cFactor_;
    }
    // 与 point_copy kernel（CopyIn）的 srcStride 不变式联动：blockCount>1 的 DataCopyPad 要求
    // cLength==lenC，否则跨 W 块的 srcStride 连续性假设被破坏、GM 读串位（见 point_copy.h CopyIn
    // 注释）。上面 branch2/3/4 可能产出 (ubCFactor=cFactor_<lenC, ubWFactor_>1) 组合（如 lenC=256、
    // cFactor_=128、ubW=239），违反该不变式；此处强制 ubWFactor_=1，保证 kernel 每次调用
    // wLength_==1（blockCount=1，不存在 W 块间隔）；wFactor_>1 时 kernel 循环内逐点搬运，功能正确。
    if (cFactor_ < lenC_) {
        ubWFactor_ = 1;
    }
    // API-3（UB 起始地址 32B 对齐，DESIGN §5「DataCopyPad GM→UB 目的地址须 32B 对齐」）：
    // point_copy 的 W 逐点路径（wAdjust_<0 逐点安全路径，或 W 越界补搬循环）以
    // widthIdx * cLength_ * sizeof(T) 作为 UB 目的偏移，要求每点步长 32B 对齐；而 cLength_ == lenC_
    // （未沿 C 轴切分时 wLength_ 才可能 > 1）非 ONE_BLOCK_SIZE/sizeof(T) 元素对齐时，逐点偏移会落到
    // 非 32B 边界（真机报 MTE errcode 80）。此处强制 ubWFactor_=1，使 wLength_ == 1、逐点偏移恒为 0，
    // 保证所有 DataCopyPad 的 UB 目的地址 32B 对齐（cFactor_ < lenC_ 时上一分支已强制 ubWFactor_=1）。
    if ((lenC_ % (ONE_BLOCK_SIZE / dtypeSizeX_)) != 0) {
        ubWFactor_ = 1;
    }
}

void SyncResizeBilinearV2AscendCTilingImpl::DoTilingBroadCastNCHW()
{
    // HW合轴 N->C->HW依次分核
    int64_t lenHW = lenDesH_ * lenDesW_;
    if (lenN_ * lenC_ <= coreNum_) {
        int64_t tileNum = coreNum_ / (lenN_ * lenC_);
        nFactor_ = 1;
        cFactor_ = 1;
        hwFactor_ = Ops::Base::CeilDiv(lenHW, tileNum);
        realCoreNum_ = lenN_ * lenC_ * Ops::Base::CeilDiv(lenHW, hwFactor_);
    } else if (lenN_ <= coreNum_) {
        int64_t tileNum = coreNum_ / lenN_;
        nFactor_ = 1;
        cFactor_ = Ops::Base::CeilDiv(lenC_, tileNum);
        realCoreNum_ = lenN_ * Ops::Base::CeilDiv(lenC_, cFactor_);
    } else {
        nFactor_ = Ops::Base::CeilDiv(lenN_, coreNum_);
        realCoreNum_ = Ops::Base::CeilDiv(lenN_, nFactor_);
    }
    realCoreNum_ = Min(realCoreNum_, coreNum_);

    // UB内切分，依次判断各个单轴是否能放下
    int64_t blockSingleN = Ops::Base::CeilDiv(cFactor_ * dtypeSizeX_, ONE_BLOCK_SIZE) +
                           cFactor_ * Ops::Base::CeilDiv(hwFactor_ * dtypeSizeX_, ONE_BLOCK_SIZE);
    int64_t blockSingleC = 1 + Ops::Base::CeilDiv(hwFactor_ * dtypeSizeX_, ONE_BLOCK_SIZE);

    int64_t ubBlockVol = ubBlockNum_ / DB_BUFF_NUM;
    if (blockSingleC > ubBlockVol) {
        ubNFactor_ = 1;
        ubCFactor_ = 1;
        ubHWFactor_ = (ubBlockVol - 1) * ONE_BLOCK_SIZE / dtypeSizeX_;
    } else if (cFactor_ * blockSingleC > ubBlockVol) {
        ubNFactor_ = 1;
        ubCFactor_ = ubBlockVol / blockSingleC;
    } else if (nFactor_ * blockSingleN > ubBlockVol) {
        // xQue_/yQue_ 各 Double Buffer，单核 UB 总量 = 2 *（x 单缓冲 + y 单缓冲），
        // 故本处必须与半区预算 ubBlockVol 比较（与前两处守卫口径一致），
        // 否则 nFactor_ * blockSingleN ∈ (ubBlockVol, ubBlockNum_] 时三守卫全假、
        // 走缺省分支保留 ubNFactor_ = nFactor_，Double Buffer 后总量可逼近 2×UB。
        ubNFactor_ = ubBlockVol / blockSingleN;
    }

    ubNFactor_ = Min(ubNFactor_, nFactor_);
    ubCFactor_ = Min(ubCFactor_, cFactor_);
    ubHWFactor_ = Min(ubHWFactor_, hwFactor_);
}

void SyncResizeBilinearV2AscendCTilingImpl::DoTilingBroadCastNHWC()
{
    // HW合轴 N->HW->C依次分核
    int64_t lenHW = lenDesH_ * lenDesW_;
    if (lenN_ * lenHW <= coreNum_) {
        int64_t tileNum = coreNum_ / (lenN_ * lenHW);
        nFactor_ = 1;
        hwFactor_ = 1;
        cFactor_ = Ops::Base::CeilDiv(lenC_, tileNum);
        realCoreNum_ = lenN_ * lenHW * Ops::Base::CeilDiv(lenC_, cFactor_);
    } else if (lenN_ <= coreNum_) {
        int64_t tileNum = coreNum_ / lenN_;
        nFactor_ = 1;
        hwFactor_ = Ops::Base::CeilDiv(lenHW, tileNum);
        realCoreNum_ = lenN_ * Ops::Base::CeilDiv(lenHW, hwFactor_);
    } else {
        nFactor_ = Ops::Base::CeilDiv(lenN_, coreNum_);
        realCoreNum_ = Ops::Base::CeilDiv(lenN_, nFactor_);
    }
    realCoreNum_ = Min(realCoreNum_, coreNum_);

    // UB内切分，依次判断各个单轴是否能放下
    int64_t blockSingleN = Ops::Base::CeilDiv(cFactor_ * dtypeSizeX_, ONE_BLOCK_SIZE) +
                           hwFactor_ * Ops::Base::CeilDiv(cFactor_ * dtypeSizeX_, ONE_BLOCK_SIZE);
    int64_t blockSingleHW = Ops::Base::CeilDiv(cFactor_ * dtypeSizeX_, ONE_BLOCK_SIZE) * DB_BUFF_NUM;

    int64_t ubBlockVol = ubBlockNum_ / DB_BUFF_NUM;
    if (blockSingleHW > ubBlockVol) {
        ubNFactor_ = 1;
        ubHWFactor_ = 1;
        ubCFactor_ = (ubBlockVol / DB_BUFF_NUM) * ONE_BLOCK_SIZE / dtypeSizeX_;
    } else if (hwFactor_ * blockSingleHW > ubBlockVol) {
        ubNFactor_ = 1;
        ubHWFactor_ = ubBlockVol / blockSingleHW;
    } else if (nFactor_ * blockSingleN > ubBlockVol) {
        // xQue_/yQue_ 各 Double Buffer，单核 UB 总量 = 2 *（x 单缓冲 + y 单缓冲），
        // 故本处必须与半区预算 ubBlockVol 比较（与前两处守卫口径一致），
        // 否则 nFactor_ * blockSingleN ∈ (ubBlockVol, ubBlockNum_] 时三守卫全假、
        // 走缺省分支保留 ubNFactor_ = nFactor_，Double Buffer 后总量可逼近 2×UB。
        ubNFactor_ = ubBlockVol / blockSingleN;
    }

    ubNFactor_ = Min(ubNFactor_, nFactor_);
    ubHWFactor_ = Min(ubHWFactor_, hwFactor_);
    ubCFactor_ = Min(ubCFactor_, cFactor_);
}

void SyncResizeBilinearV2AscendCTilingImpl::DoTilingCParallel()
{
    int64_t totalLen = lenDesH_ * lenDesW_;

    if (totalLen * lenN_ <= coreNum_) {
        int64_t tileNum = coreNum_ / (totalLen * lenN_);
        hwFactor_ = 1;
        nFactor_ = 1;
        cFactor_ = Ops::Base::CeilDiv(lenC_, tileNum);
        realCoreNum_ = totalLen * lenN_ * Ops::Base::CeilDiv(lenC_, cFactor_);
    } else if (totalLen <= coreNum_) {
        int64_t tileNum = coreNum_ / totalLen;
        hwFactor_ = 1;
        nFactor_ = Ops::Base::CeilDiv(lenN_, tileNum);
        cFactor_ = lenC_;
        realCoreNum_ = totalLen * Ops::Base::CeilDiv(lenN_, nFactor_);
    } else {
        hwFactor_ = Ops::Base::CeilDiv(totalLen, coreNum_);
        nFactor_ = lenN_;
        cFactor_ = lenC_;
        realCoreNum_ = Ops::Base::CeilDiv(totalLen, hwFactor_);
    }

    realCoreNum_ = Min(realCoreNum_, coreNum_);

    int64_t vol4AxisC = ((ubBlockNum_ / DB_BUFF_NUM) * ONE_BLOCK_SIZE) /
                        (C_PARALLEL_X_TENSOR_NUM * dtypeSizeX_ + C_PARALLEL_Y_TENSOR_NUM * dtypeSizeX_);

    if (vol4AxisC < lenC_) {
        ubNFactor_ = 1;
        ubCFactor_ = vol4AxisC;
    } else {
        ubNFactor_ = vol4AxisC / lenC_;
        ubNFactor_ = (ubNFactor_ < nFactor_) ? ubNFactor_ : nFactor_;
        ubCFactor_ = lenC_;
    }
}

int64_t SyncResizeBilinearV2AscendCTilingImpl::FindBest2DTiling(int64_t lenM, int64_t lenN)
{
    int64_t bestM = 1;
    int64_t bestN = coreNum_ / bestM;

    int64_t bestDelta = lenM * lenN;
    if (bestDelta <= coreNum_) {
        return lenM;
    }

    for (int64_t m = 1; m <= coreNum_; m++) {
        int64_t n = coreNum_ / m;

        if (m > lenM || n > lenN) {
            continue;
        }

        int64_t mFactor = Ops::Base::CeilDiv(lenM, m);
        int64_t nFactor = Ops::Base::CeilDiv(lenN, n);

        int64_t delta = mFactor * nFactor;
        if (m * n == coreNum_) {
            if (lenM % m == 0 && lenN % n == 0) {
                delta = 0;
            } else if (lenM % m == 0) {
                delta = delta - mFactor * (lenN % nFactor);
            } else if (lenN % n == 0) {
                delta = delta - (lenM % mFactor) * nFactor;
            } else {
                delta = delta - (lenM % mFactor) * (lenN % nFactor);
            }
        }

        if (delta < bestDelta || (delta == bestDelta && n < bestN)) {
            bestM = m;
            bestN = n;
            bestDelta = delta;
        }
    }

    return bestM;
}

void SyncResizeBilinearV2AscendCTilingImpl::DoTilingSIMT()
{
    realCoreNum_ = (yShape_.GetShapeSize() < coreNum_) ? yShape_.GetShapeSize() : coreNum_;
    splitBlockFactor_ = Ops::Base::FloorDiv(yShape_.GetShapeSize(), realCoreNum_);
    splitBlockTailFactor_ = yShape_.GetShapeSize() - splitBlockFactor_ * realCoreNum_;
}

void SyncResizeBilinearV2AscendCTilingImpl::DoTilingSIMT_HW()
{
    int64_t DesHWSize = lenDesH_ * lenDesW_;
    realCoreNum_ = coreNum_;
    splitBlockFactor_ = Ops::Base::FloorDiv(DesHWSize, realCoreNum_);
    splitBlockTailFactor_ = DesHWSize - splitBlockFactor_ * realCoreNum_;
}

void SyncResizeBilinearV2AscendCTilingImpl::MatchTilingStrategyAndSetTilingKey()
{
    bool useIdx32 = yShape_.GetShapeSize() < UINT32_MAX && xShape_.GetShapeSize() < UINT32_MAX &&
                    lenSrcH_ <= INT32_MAX && lenSrcW_ <= INT32_MAX && lenDesH_ <= INT32_MAX && lenDesW_ <= INT32_MAX;
    if (IsMatchAllCopy()) {
        tilingKey_ = TILING_KEY_ALL_COPY;
    } else if (IsMatchPointCopy()) {
        // W 窗口偏移由 kernel 统一处理（wAdjust），不再按 offset 拆分 key
        tilingKey_ = TILING_KEY_POINT_COPY;
    } else if (IsMatchBroadCastNCHW()) {
        tilingKey_ = TILING_KEY_NCHW_BROADCAST;
    } else if (IsMatchBroadCastNHWC()) {
        tilingKey_ = TILING_KEY_NHWC_BROADCAST;
    } else if (IsMatchCParallel()) {
        tilingKey_ = TILING_KEY_C_PARALLEL;
    } else if (format_ == ge::FORMAT_NCHW) {
        int64_t hwSizeThreshold = useIdx32 ? coreNum_ * SIMT_DEFAULT_THREAD_NUM :
                                             coreNum_ * SIMT_DEFAULT_THREAD_NUM_IDX64;
        bool needHWSplit = xShape_.GetShapeSize() != 1 && (lenSrcW_ != lenDesW_ || lenSrcH_ != lenDesH_) &&
                           lenDesH_ * lenDesW_ >= hwSizeThreshold;
        if (useIdx32) {
            tilingKey_ = (needHWSplit) ? TILING_KEY_SIMT_HW : TILING_KEY_SIMT_NCHW;
        } else {
            tilingKey_ = (needHWSplit) ? TILING_KEY_SIMT_HW_IDX64 : TILING_KEY_SIMT_NCHW_IDX64;
        }
    } else if (format_ == ge::FORMAT_NHWC) {
        if (useIdx32) {
            tilingKey_ = TILING_KEY_SIMT_NHWC;
        } else {
            tilingKey_ = TILING_KEY_SIMT_NHWC_IDX64;
        }
    }
}

void SyncResizeBilinearV2AscendCTilingImpl::TilingStrategy()
{
    MatchTilingStrategyAndSetTilingKey();
    switch (tilingKey_) {
        case TILING_KEY_ALL_COPY: {
            DoTilingAllCopy();
            break;
        }
        case TILING_KEY_POINT_COPY: {
            DoTilingPointCopy();
            break;
        }
        case TILING_KEY_NCHW_BROADCAST: {
            DoTilingBroadCastNCHW();
            break;
        }
        case TILING_KEY_NHWC_BROADCAST: {
            DoTilingBroadCastNHWC();
            break;
        }
        case TILING_KEY_C_PARALLEL: {
            DoTilingCParallel();
            break;
        }
        case TILING_KEY_SIMT_NHWC:
        case TILING_KEY_SIMT_NHWC_IDX64:
        case TILING_KEY_SIMT_NCHW:
        case TILING_KEY_SIMT_NCHW_IDX64: {
            DoTilingSIMT();
            break;
        }
        case TILING_KEY_SIMT_HW:
        case TILING_KEY_SIMT_HW_IDX64: {
            DoTilingSIMT_HW();
            break;
        }
        default: {
            break;
        }
    }
}

void SyncResizeBilinearV2AscendCTilingImpl::FillTilingData()
{
    tilingData_.set_tilingKey(tilingKey_);
    tilingData_.set_realCoreNum(realCoreNum_);
    tilingData_.set_ubSize(ubSize_);
    tilingData_.set_alignCorners(alignCorners_);
    tilingData_.set_halfPixelCenters(halfPixelCenters_);
    tilingData_.set_lenN(lenN_);
    tilingData_.set_lenC(lenC_);
    tilingData_.set_lenSrcH(lenSrcH_);
    tilingData_.set_lenSrcW(lenSrcW_);
    tilingData_.set_lenDesH(lenDesH_);
    tilingData_.set_lenDesW(lenDesW_);
    tilingData_.set_nFactor(nFactor_);
    tilingData_.set_hFactor(hFactor_);
    tilingData_.set_wFactor(wFactor_);
    tilingData_.set_cFactor(cFactor_);
    tilingData_.set_hwFactor(hwFactor_);
    tilingData_.set_ubNFactor(ubNFactor_);
    tilingData_.set_ubHFactor(ubHFactor_);
    tilingData_.set_ubWFactor(ubWFactor_);
    tilingData_.set_ubCFactor(ubCFactor_);
    tilingData_.set_ubHWFactor(ubHWFactor_);
    tilingData_.set_splitBlockFactor(splitBlockFactor_);
    tilingData_.set_splitBlockTailFactor(splitBlockTailFactor_);
    tilingData_.set_srcStartW(srcStartW_);
    tilingData_.set_dstStartW(dstStartW_);
    tilingData_.set_copyLineC(format_ == ge::FORMAT_NCHW ? 1 : lenC_);
    tilingData_.set_scaleW(scaleW_);
    tilingData_.set_scaleH(scaleH_);

    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
}

void SyncResizeBilinearV2AscendCTilingImpl::PrintTilingData()
{
    OP_LOGI(context_->GetNodeName(),
            "tilingData is tilingKey:%ld, realCoreNum:%ld, ubSize: %ld, alignCorners:%ld, halfPixelCenters:%ld,"
            "lenN:%ld, lenC:%ld, lenSrcH:%ld, lenSrcW:%ld, lenDesH:%ld, lenDesW:%ld, "
            "nFactor:%ld, hFactor:%ld, wFactor:%ld, cFactor:%ld, hwFactor:%ld, ubNFactor:%ld, ubHFactor:%ld, "
            "ubWFactor:%ld, ubCFactor:%ld, "
            "splitBlockFactor:%ld, splitBlockTailFactor: %ld, srcStartW: %ld, dstStartW: %ld, copyLineC: %ld, "
            "scaleW: %f, scaleH: %f",
            tilingData_.get_tilingKey(), tilingData_.get_realCoreNum(), tilingData_.get_ubSize(),
            tilingData_.get_alignCorners(), tilingData_.get_halfPixelCenters(), tilingData_.get_lenN(),
            tilingData_.get_lenC(), tilingData_.get_lenSrcH(), tilingData_.get_lenSrcW(), tilingData_.get_lenDesH(),
            tilingData_.get_lenDesW(), tilingData_.get_nFactor(), tilingData_.get_hFactor(), tilingData_.get_wFactor(),
            tilingData_.get_cFactor(), tilingData_.get_hwFactor(), tilingData_.get_ubNFactor(),
            tilingData_.get_ubHFactor(), tilingData_.get_ubWFactor(), tilingData_.get_ubCFactor(),
            tilingData_.get_splitBlockFactor(), tilingData_.get_splitBlockTailFactor(), tilingData_.get_srcStartW(),
            tilingData_.get_dstStartW(), tilingData_.get_copyLineC(), tilingData_.get_scaleW(),
            tilingData_.get_scaleH());
}

void SyncResizeBilinearV2AscendCTilingImpl::SetGlobalSize()
{
    const gert::Tensor* sizeTensor = context_->GetInputTensor(IN_SIZE_IDX);
    if (sizeTensor != nullptr && sizeTensor->GetShapeSize() == 2) {
        if (sizeTensor->GetDataType() != ge::DT_INT32) {
            OP_LOGW(context_->GetNodeName(),
                    "size tensor dtype must be int32, global size falls back to local output H/W.");
            return;
        }
        const int32_t* data = sizeTensor->GetData<int32_t>();
        if (data != nullptr) {
            sizeH_ = data[0];
            sizeW_ = data[1];
            sizeValid_ = true;
            return;
        }
    }
    OP_LOGI(context_->GetNodeName(), "size tensor unavailable, global size falls back to local output H/W.");
}

ge::graphStatus SyncResizeBilinearV2AscendCTilingImpl::CheckDtypeAndFormat()
{
    auto inputXDesc = context_->GetInputDesc(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXDesc);
    auto outputYDesc = context_->GetOutputDesc(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputYDesc);
    dtypeX_ = inputXDesc->GetDataType();
    dtypeY_ = outputYDesc->GetDataType();
    if (dtypeX_ != ge::DT_FLOAT || dtypeY_ != ge::DT_FLOAT) {
        std::string dtypeMsg = Ops::Base::ToString(dtypeX_) + " and " + Ops::Base::ToString(dtypeY_);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "x and y", dtypeMsg.c_str(),
                                               "SyncResizeBilinearV2 only supports float32 for input x and output y");
        return ge::GRAPH_FAILED;
    }
    dtypeSizeX_ = GetSizeByDataType(dtypeX_);
    dtypeSizeY_ = GetSizeByDataType(dtypeY_);
    if (dtypeSizeX_ <= 0 || dtypeSizeY_ <= 0) {
        std::string dtypeMsg = Ops::Base::ToString(dtypeX_) + " and " + Ops::Base::ToString(dtypeY_);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "x and y", dtypeMsg.c_str(),
                                               "The dtype sizes of input x and output y must be greater than zero");
        return ge::GRAPH_FAILED;
    }

    format_ = static_cast<ge::Format>(ge::GetPrimaryFormat(inputXDesc->GetStorageFormat()));
    auto outFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(outputYDesc->GetStorageFormat()));
    if (format_ != outFormat) {
        std::string formatMsg = Ops::Base::ToString(format_) + " and " + Ops::Base::ToString(outFormat);
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(context_->GetNodeName(), "x and y", formatMsg.c_str(),
                                                "The formats of input x and output y must be the same");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(
        (format_ != ge::FORMAT_NCHW && format_ != ge::FORMAT_NHWC),
        OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeName(), "x", Ops::Base::ToString(format_).c_str(), "NCHW or NHWC"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncResizeBilinearV2AscendCTilingImpl::SetShape()
{
    // Get xshape, yshape
    auto xStorage = context_->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xStorage);
    xShape_ = Ops::Cv::OpTiling::EnsureNotScalar(xStorage->GetStorageShape());
    auto yStorage = context_->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yStorage);
    yShape_ = Ops::Cv::OpTiling::EnsureNotScalar(yStorage->GetStorageShape());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncResizeBilinearV2AscendCTilingImpl::Init()
{
    OP_LOGD(context_->GetNodeName(), "Enter SyncResizeBilinearV2AscendCTilingImpl init.");
    // HOST-4：coreNum/UB 等运行时平台参数在 Tiling 内通过 TilingContext::GetPlatformInfo 直接获取，
    // 不经 TilingParse 的 CompileInfo 传递（避免编译期固化与 int32 窄化）。
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    // UB 保守 cap（DESIGN §3.10 / §5.4-1）：host 无法求值设备侧 GetRuntimeUBSize()，统一取
    // ubSizeEff = min(GetCoreMemSize(CoreMemType::UB), UB_MIXED_CAP=221184) 作为可用 UB。后续各模板
    // 因子（ubBlockNum_ / ubCFactor / vol4AxisC / ubBlockVol）均由该保守值反推，且该保守值写入
    // TilingData.ubSize，使 host 反推与 kernel scratch（以 tilingData.ubSize 为分母）共用同一口径、恒不越界。
    uint64_t ubSizeRaw = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeRaw);
    ubSize_ = Min(static_cast<int64_t>(ubSizeRaw), UB_MIXED_CAP);
    OP_CHECK_IF(coreNum_ <= 0 || ubSize_ <= 0,
                OP_LOGE(context_->GetNodeName(), "coreNum or ubSize must be greater than 0"), return ge::GRAPH_FAILED);
    ubBlockNum_ = Ops::Base::CeilDiv(ubSize_, ONE_BLOCK_SIZE) - RSV_BLOCK_NUM;
    OP_CHECK_IF(ubBlockNum_ <= 0, OP_LOGE(context_->GetNodeName(), "ub size invalid"), return ge::GRAPH_FAILED);
    OP_LOGI(context_->GetNodeName(), "coreNum_ is %ld, ubSize_ is %ld, ubBlockNum_ is %ld", coreNum_, ubSize_,
            ubBlockNum_);
    // Get attrs: alignCorners, halfPixelCenters
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const bool* alignCornersPtr = attrs->GetAttrPointer<bool>(ATTR_ALIGN_CORNERS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, alignCornersPtr);
    const bool* halfPixelCentersPtr = attrs->GetAttrPointer<bool>(ATTR_HALF_PIXEL_CENTERS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, halfPixelCentersPtr);
    alignCorners_ = *alignCornersPtr ? 1 : 0;
    halfPixelCenters_ = *halfPixelCentersPtr ? 1 : 0;

    // Get attrs: src_start_w, dst_start_w (sync W window offsets)
    const int64_t* srcStartWPtr = attrs->GetAttrPointer<int64_t>(ATTR_SRC_START_W_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, srcStartWPtr);
    const int64_t* dstStartWPtr = attrs->GetAttrPointer<int64_t>(ATTR_DST_START_W_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dstStartWPtr);
    srcStartW_ = *srcStartWPtr;
    dstStartW_ = *dstStartWPtr;

    // Get attr: ori_image_size, global source image size (oriH, oriW) of the sharded input
    const gert::ContinuousVector* oriImageSize = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_ORI_IMAGE_SIZE_IDX);
    if (oriImageSize != nullptr && oriImageSize->GetSize() == 2) {
        const int64_t* oriData = reinterpret_cast<const int64_t*>(oriImageSize->GetData());
        if (oriData != nullptr) {
            oriH_ = oriData[0];
            oriW_ = oriData[1];
            oriValid_ = true;
        }
    }
    // Get attr: split_size, local output window [splitH, splitW]; valid only when 2 elements.
    const gert::ContinuousVector* splitSize = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_SPLIT_SIZE_IDX);
    splitValid_ = (splitSize != nullptr && splitSize->GetSize() == 2);
    OP_LOGI(context_->GetNodeName(),
            "sync attrs: srcStartW:%ld, dstStartW:%ld, oriImageSize(%ld %ld) valid:%d, split_size valid:%d", srcStartW_,
            dstStartW_, oriH_, oriW_, static_cast<int32_t>(oriValid_), static_cast<int32_t>(splitValid_));

    if (CheckDtypeAndFormat() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (SetShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Get global size from const size tensor for global scale computation.
    SetGlobalSize();

    // Check format and dims match or not.
    if (CheckFormatMatchDims() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Set N,C,H,W dim length
    SetDimsByFormat();

    // 未知维（-1）或越界维（kInvalidDimValue）无法做静态切分，确定性拒绝，避免负维度进入分核/
    // 因子/scale 计算（除零/负核数/负索引）。x 的 N/C/H/W 与 y 的 H/W 统一在 CheckDimsValid 校验。
    if (CheckDimsValid() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Check sync contract: global ori/size validity and W window offsets.
    if (CheckSyncContract() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context_->GetNodeName(), "Exit SyncResizeBilinearV2AscendCTilingImpl init.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SyncResizeBilinearV2AscendCTilingImpl::DoTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter SyncResizeBilinearV2AscendCTilingImpl DoTiling.v1.1");

    // 空输出快路径（对齐内置旧版语义：size 某维 == 0 → 合法退化，y 该维为 0，算子返回成功且不做计算）。
    // 直接以最小合法 block dim（1）返回、写入可解析的最小 TilingData（tilingKey=0：kernel 内不匹配任何
    // 分支 → 不访存、不越界）；严禁进入 TilingStrategy 的正常分核/因子计算（lenDesH/lenDesW 为 0 会导致
    // 0 核 / 除零）。
    if (lenDesH_ == 0 || lenDesW_ == 0) {
        tilingKey_ = 0;
        realCoreNum_ = 1;
        FillTilingData();
        PrintTilingData();
        context_->SetBlockDim(realCoreNum_);
        context_->SetTilingKey(tilingKey_);
        size_t* workspaces = context_->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
        workspaces[0] = WORKSPACE_SIZE;
        OP_LOGI(context_->GetNodeName(),
                "empty output fast path: lenDesH=%ld, lenDesW=%ld, blockDim=%ld, tilingKey=%ld", lenDesH_, lenDesW_,
                realCoreNum_, tilingKey_);
        OP_LOGD(context_->GetNodeName(), "Exit SyncResizeBilinearV2AscendCTilingImpl DoTiling (empty output).");
        return ge::GRAPH_SUCCESS;
    }

    TilingStrategy();
    FillTilingData();
    PrintTilingData();

    context_->SetBlockDim(realCoreNum_);
    context_->SetTilingKey(tilingKey_);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    OP_LOGD(context_->GetNodeName(), "Exit SyncResizeBilinearV2AscendCTilingImpl DoTiling.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4SyncResizeBilinearV2(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start Tiling4SyncResizeBilinearV2.");
    SyncResizeBilinearV2AscendCTilingImpl tilingImpl = SyncResizeBilinearV2AscendCTilingImpl(context);
    if (tilingImpl.Init() != ge::GRAPH_SUCCESS) {
        // 下层已在根因处上报具体错误，这里仅补日志并透传失败，避免重复上报 EZ9999。
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Tiling4SyncResizeBilinearV2 init failed.");
        return ge::GRAPH_FAILED;
    }

    if (tilingImpl.DoTiling() != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Tiling4SyncResizeBilinearV2 do tiling failed.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 平台参数改由 Tiling 内通过 GetPlatformInfo 直接查询（HOST-4），TilingParse 不再写入 CompileInfo。
static ge::graphStatus TilingPrepare4SyncResizeBilinearV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// register tiling interface of the SyncResizeBilinearV2 op.
IMPL_OP_OPTILING(SyncResizeBilinearV2)
    .Tiling(Tiling4SyncResizeBilinearV2)
    .TilingParse<SyncResizeBilinearV2CompileInfo>(TilingPrepare4SyncResizeBilinearV2);
} // namespace optiling
