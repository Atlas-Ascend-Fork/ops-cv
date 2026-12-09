/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/* !
 * \file sync_resize_bilinear_v2_nc.h
 * \brief sync_resize_bilinear_v2_nc
 */

#ifndef RESIZE_BILINEARV2_NC_H
#define RESIZE_BILINEARV2_NC_H
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace SyncResizeBilinearV2 {
using namespace AscendC;
using AscendC::Reg::RegTensor;
constexpr int32_t BUFF_NUM = DB_BUFF_NUM;
constexpr int32_t POS_LU = 0;
constexpr int32_t POS_RU = 1;
constexpr int32_t POS_LD = 2;
constexpr int32_t POS_RD = 3;
constexpr int32_t POS_TOTAL = 4;

using OffsetDefSt = struct {
    int64_t nStart;
    int64_t hwStart;
    int64_t cStart;
    int64_t nLength;
    int64_t hwLength;
    int64_t cLength;
};

template <typename Tin, typename Tout>
class SyncResizeBilinearV2Nc : public SyncResizeBilinearV2Base {
public:
    __aicore__ inline SyncResizeBilinearV2Nc(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR size, GM_ADDR y, TPipe* pipe,
                                const SyncResizeBilinearV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void DivideNhwc();
    __aicore__ inline void ComputeSrcIdx(const int64_t& dstIdx, float& srcIdx, float scale);
    __aicore__ inline void ComputeDeltaArgus(int64_t idxHw, int64_t& srcUpper, int64_t& srcDown, int64_t& srcLeft,
                                             int64_t& srcRight);
    __aicore__ inline void ComputeDstValueWith4SrcDot(LocalTensor<Tout>& dstUb, uint32_t totalLen);
    __aicore__ inline void DataCopyPadUb2Gm(TQue<QuePosition::VECOUT, BUFF_NUM>& outQueue,
                                            const GlobalTensor<Tout>& dstGm, int64_t gmOffset, int32_t length);
    __aicore__ inline void DataCopyPadGm2Ub(TQue<QuePosition::VECIN, BUFF_NUM>& inQueue, const GlobalTensor<Tin>& srcGm,
                                            int64_t gmOffset, int32_t length);
    __aicore__ inline void ComputLengthOffset(OffsetDefSt& stOffset);

private:
    const SyncResizeBilinearV2TilingData* tilingDataPtr_;
    TQue<QuePosition::VECIN, BUFF_NUM> inQueue0;
    TQue<QuePosition::VECIN, BUFF_NUM> inQueue1;
    TQue<QuePosition::VECIN, BUFF_NUM> inQueue2;
    TQue<QuePosition::VECIN, BUFF_NUM> inQueue3;
    TQue<QuePosition::VECOUT, BUFF_NUM> outQueue;
    GlobalTensor<Tin> xGm_;
    GlobalTensor<Tout> yGm_;
    int64_t blockIdx_ = 0;
    DataCopyPadExtParams<Tin> padParams_ = {false, 0, 0, 0};

    /* tiling data and other data compute from tiling */
    int64_t realCoreNum_ = 0;
    int64_t alignCorners_ = 0;
    int64_t halfPixelCenters_ = 0;
    int64_t lenN_ = 0;
    int64_t lenC_ = 0;
    int64_t lenSrcH_ = 0;
    int64_t lenSrcW_ = 0;
    int64_t lenSrcHw_ = 0;
    int64_t lenDstH_ = 0;
    int64_t lenDstW_ = 0;
    int64_t nFactor_ = 0;
    int64_t hFactor_ = 0;
    int64_t wFactor_ = 0;
    int64_t cFactor_ = 0;
    int64_t hwFactor_ = 0;
    int64_t ubNFactor_ = 0;
    int64_t ubHFactor_ = 0;
    int64_t ubWFactor_ = 0;
    int64_t ubCFactor_ = 0;
    int64_t dataUbSize_ = 0;
    float scaleW_ = 0.0;
    float scaleH_ = 0.0;
    float wOffsetFp_ = 0.0f; // sync: W 窗口偏移的源映射平移量，无偏移时为 0
    int64_t lenDstHw_ = 0;
    float delta_[POS_TOTAL];
    uint32_t oneRepeat_ = Ops::Base::GetVRegSize() / sizeof(float);
    constexpr static AscendC::Reg::CastTrait castTrait0 = {
        AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
        AscendC::RoundMode::UNKNOWN}; // bf16 --float

    constexpr static AscendC::Reg::CastTrait castTrait1 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                           AscendC::Reg::MaskMergeMode::ZEROING,
                                                           AscendC::RoundMode::CAST_RINT}; // float---bf16
};

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::Init(GM_ADDR x, GM_ADDR size, GM_ADDR y, TPipe* pipe,
                                                               const SyncResizeBilinearV2TilingData* tilingData)
{
    this->BaseInit(x, size, y, pipe);
    blockIdx_ = GetBlockIdx();
    tilingDataPtr_ = tilingData;
    realCoreNum_ = tilingDataPtr_->realCoreNum;
    alignCorners_ = tilingDataPtr_->alignCorners;
    halfPixelCenters_ = tilingDataPtr_->halfPixelCenters;
    lenN_ = tilingDataPtr_->lenN;
    lenC_ = tilingDataPtr_->lenC;
    lenSrcH_ = tilingDataPtr_->lenSrcH;
    lenSrcW_ = tilingDataPtr_->lenSrcW;
    lenSrcHw_ = lenSrcW_ * lenSrcH_;
    lenDstH_ = tilingDataPtr_->lenDesH;
    lenDstW_ = tilingDataPtr_->lenDesW;
    nFactor_ = tilingDataPtr_->nFactor;
    hFactor_ = tilingDataPtr_->hFactor;
    wFactor_ = tilingDataPtr_->wFactor;
    cFactor_ = tilingDataPtr_->cFactor;
    hwFactor_ = tilingDataPtr_->hwFactor;
    ubNFactor_ = tilingDataPtr_->ubNFactor;
    ubHFactor_ = tilingDataPtr_->ubHFactor;
    ubWFactor_ = tilingDataPtr_->ubWFactor;
    ubCFactor_ = tilingDataPtr_->ubCFactor;
    dataUbSize_ = (sizeof(Tin) > sizeof(Tout)) ? ubCFactor_ * sizeof(Tin) : ubCFactor_ * sizeof(Tout);
    scaleW_ = static_cast<float>(tilingDataPtr_->scaleW);
    scaleH_ = static_cast<float>(tilingDataPtr_->scaleH);
    // sync: 全局列 (w + dstStartW) 的源映射平移量，无偏移时为 0
    wOffsetFp_ = static_cast<float>(tilingDataPtr_->dstStartW) * tilingDataPtr_->scaleW -
                 static_cast<float>(tilingDataPtr_->srcStartW);
    lenDstHw_ = lenDstH_ * lenDstW_;

    this->pipe_->InitBuffer(inQueue0, BUFF_NUM, dataUbSize_);
    this->pipe_->InitBuffer(inQueue1, BUFF_NUM, dataUbSize_);
    this->pipe_->InitBuffer(inQueue2, BUFF_NUM, dataUbSize_);
    this->pipe_->InitBuffer(inQueue3, BUFF_NUM, dataUbSize_);
    this->pipe_->InitBuffer(outQueue, BUFF_NUM, dataUbSize_);
    xGm_.SetGlobalBuffer((__gm__ Tin*)x);
    yGm_.SetGlobalBuffer((__gm__ Tout*)y);
}

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::Process()
{
    if (blockIdx_ >= realCoreNum_) {
        return;
    }
    DivideNhwc();
    return;
}

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::DataCopyPadGm2Ub(TQue<QuePosition::VECIN, BUFF_NUM>& inQueue,
                                                                           const GlobalTensor<Tin>& srcGm,
                                                                           int64_t gmOffset, int32_t length)
{
    LocalTensor<Tin> xUb = inQueue.AllocTensor<Tin>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = length * sizeof(Tin);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(xUb, srcGm[gmOffset], copyParams, padParams_);
    inQueue.EnQue(xUb);
}

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::DataCopyPadUb2Gm(
    TQue<QuePosition::VECOUT, BUFF_NUM>& outQueue, const GlobalTensor<Tout>& dstGm, int64_t gmOffset, int32_t length)
{
    LocalTensor<Tout> ubTensorOut = outQueue.DeQue<Tout>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = length * sizeof(Tout);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(dstGm[gmOffset], ubTensorOut, copyParams);
    outQueue.FreeTensor<Tout>(ubTensorOut);
}

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::ComputeDstValueWith4SrcDot(LocalTensor<Tout>& dstUb,
                                                                                     uint32_t totalLen)
{
    LocalTensor<Tin> srcUbLu = inQueue0.DeQue<Tin>();
    LocalTensor<Tin> srcUbRu = inQueue1.DeQue<Tin>();
    LocalTensor<Tin> srcUbLd = inQueue2.DeQue<Tin>();
    LocalTensor<Tin> srcUbRd = inQueue3.DeQue<Tin>();

    uint16_t repeatTimes = Ops::Base::CeilDiv(totalLen, oneRepeat_);
    auto dstUbPtr = (__ubuf__ Tout*)dstUb.GetPhyAddr();
    auto srcUbLuPrt = (__ubuf__ Tin*)srcUbLu.GetPhyAddr();
    auto srcUbRuPrt = (__ubuf__ Tin*)srcUbRu.GetPhyAddr();
    auto srcUbLdPrt = (__ubuf__ Tin*)srcUbLd.GetPhyAddr();
    auto srcUbRdPrt = (__ubuf__ Tin*)srcUbRd.GetPhyAddr();
    float delta_lu = delta_[POS_LU];
    float delta_ru = delta_[POS_RU];
    float delta_ld = delta_[POS_LD];
    float delta_rd = delta_[POS_RD];
    __VEC_SCOPE__
    {
        Reg::MaskReg pregFp16;
        Reg::MaskReg pregFp32;
        Reg::RegTensor<Tin> reg_srcLu;
        Reg::RegTensor<Tin> reg_srcRu;
        Reg::RegTensor<Tin> reg_srcLd;
        Reg::RegTensor<Tin> reg_srcRd;
        Reg::RegTensor<Tin> reg_srcLui32;
        Reg::RegTensor<Tin> reg_srcRui32;
        Reg::RegTensor<Tin> reg_srcLdi32;
        Reg::RegTensor<Tin> reg_srcRdi32;
        Reg::RegTensor<Tout> regOutputT2;
        Reg::RegTensor<Tout> regTmpT2;
        Reg::RegTensor<float> regSrcLuf32;
        Reg::RegTensor<float> regSrcRuf32;
        Reg::RegTensor<float> regSrcLdf32;
        Reg::RegTensor<float> regSrcRdf32;
        Reg::RegTensor<float> regDeltaLu;
        Reg::RegTensor<float> regDeltaRu;
        Reg::RegTensor<float> regDeltaLd;
        Reg::RegTensor<float> regDeltaRd;
        Reg::RegTensor<float> regSumUpperF32;
        Reg::RegTensor<float> regSumDownF32;
        Reg::RegTensor<float> regSumF32;

        for (uint16_t idx = 0; idx < repeatTimes; idx++) {
            pregFp32 = AscendC::Reg::UpdateMask<float>(totalLen);
            Reg::LoadAlign<Tin, Reg::PostLiteral::POST_MODE_UPDATE>(reg_srcLu, srcUbLuPrt, oneRepeat_);
            Reg::LoadAlign<Tin, Reg::PostLiteral::POST_MODE_UPDATE>(reg_srcRu, srcUbRuPrt, oneRepeat_);
            Reg::LoadAlign<Tin, Reg::PostLiteral::POST_MODE_UPDATE>(reg_srcLd, srcUbLdPrt, oneRepeat_);
            Reg::LoadAlign<Tin, Reg::PostLiteral::POST_MODE_UPDATE>(reg_srcRd, srcUbRdPrt, oneRepeat_);
            if constexpr (sizeof(Tin) != sizeof(int32_t)) {
                Reg::UnPack((RegTensor<int32_t>&)reg_srcLui32, (RegTensor<int16_t>&)reg_srcLu);
                Reg::UnPack((RegTensor<int32_t>&)reg_srcRui32, (RegTensor<int16_t>&)reg_srcRu);
                Reg::UnPack((RegTensor<int32_t>&)reg_srcLdi32, (RegTensor<int16_t>&)reg_srcLd);
                Reg::UnPack((RegTensor<int32_t>&)reg_srcRdi32, (RegTensor<int16_t>&)reg_srcRd);
                Reg::Cast<float, Tin, castTrait0>(regSrcLuf32, reg_srcLui32, pregFp32);
                Reg::Cast<float, Tin, castTrait0>(regSrcRuf32, reg_srcRui32, pregFp32);
                Reg::Cast<float, Tin, castTrait0>(regSrcLdf32, reg_srcLdi32, pregFp32);
                Reg::Cast<float, Tin, castTrait0>(regSrcRdf32, reg_srcRdi32, pregFp32);
                Reg::Muls(regSrcLuf32, regSrcLuf32, delta_lu, pregFp32);
                Reg::Muls(regSrcRuf32, regSrcRuf32, delta_ru, pregFp32);
                Reg::Muls(regSrcLdf32, regSrcLdf32, delta_ld, pregFp32);
                Reg::Muls(regSrcRdf32, regSrcRdf32, delta_rd, pregFp32);
            } else {
                Reg::Muls(regSrcLuf32, reg_srcLu, delta_lu, pregFp32);
                Reg::Muls(regSrcRuf32, reg_srcRu, delta_ru, pregFp32);
                Reg::Muls(regSrcLdf32, reg_srcLd, delta_ld, pregFp32);
                Reg::Muls(regSrcRdf32, reg_srcRd, delta_rd, pregFp32);
            }
            Reg::Add(regSumUpperF32, regSrcLuf32, regSrcRuf32, pregFp32);
            Reg::Add(regSumDownF32, regSrcLdf32, regSrcRdf32, pregFp32);
            Reg::Add(regSumF32, regSumUpperF32, regSumDownF32, pregFp32);

            if constexpr (sizeof(Tout) == sizeof(int16_t)) {
                Reg::Cast<Tout, float, castTrait1>(regTmpT2, regSumF32, pregFp32);
                Reg::Pack((RegTensor<uint16_t>&)regOutputT2, (RegTensor<uint32_t>&)regTmpT2);
                Reg::Pack(pregFp16, pregFp32);
                Reg::StoreAlign<Tout, Reg::PostLiteral::POST_MODE_UPDATE>(dstUbPtr, regOutputT2, oneRepeat_, pregFp16);
            } else {
                Reg::StoreAlign<Tout, Reg::PostLiteral::POST_MODE_UPDATE>(dstUbPtr, regSumF32, oneRepeat_, pregFp32);
            }
        }
    }

    inQueue0.FreeTensor(srcUbLu);
    inQueue1.FreeTensor(srcUbRu);
    inQueue2.FreeTensor(srcUbLd);
    inQueue3.FreeTensor(srcUbRd);
}

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::ComputLengthOffset(OffsetDefSt& stOffset)
{
    int64_t nDivNum = Ops::Base::CeilDiv(lenN_, nFactor_);
    int64_t hwDivNum = Ops::Base::CeilDiv(lenDstHw_, hwFactor_);
    int64_t cDivNum = Ops::Base::CeilDiv(lenC_, cFactor_);
    int64_t tmpBlockIdx = GetBlockIdx();
    int64_t cIdx = tmpBlockIdx % cDivNum;
    tmpBlockIdx = tmpBlockIdx / cDivNum;
    int64_t hwIdx = tmpBlockIdx % hwDivNum;
    tmpBlockIdx = tmpBlockIdx / hwDivNum;
    int64_t nIdx = tmpBlockIdx % nDivNum;

    stOffset.nStart = nIdx * nFactor_;
    stOffset.hwStart = hwIdx * hwFactor_;
    stOffset.cStart = cIdx * cFactor_;

    int64_t nTailLength = lenN_ - (nDivNum - 1) * nFactor_;
    int64_t hwTailLength = lenDstHw_ - (hwDivNum - 1) * hwFactor_;
    int64_t cTailLength = lenC_ - (cDivNum - 1) * cFactor_;
    stOffset.nLength = (nIdx < nDivNum - 1) ? nFactor_ : nTailLength;
    stOffset.hwLength = (hwIdx < hwDivNum - 1) ? hwFactor_ : hwTailLength;
    stOffset.cLength = (cIdx < cDivNum - 1) ? cFactor_ : cTailLength;
}

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::DivideNhwc()
{
    int64_t dst_h = 0;
    int64_t dst_w = 0;
    int64_t src_offset = 0;
    int64_t base_src_offset = 0;
    int64_t dst_offset = 0;
    int64_t base_dst_offset = 0;
    int64_t src_upper = 0;
    int64_t src_down = 0;
    int64_t src_right = 0;
    int64_t src_left = 0;
    uint32_t process_length = 0;
    OffsetDefSt point_offset_st = {0};
    ComputLengthOffset(point_offset_st);
    for (int64_t idx_hw = point_offset_st.hwStart; idx_hw < point_offset_st.hwStart + point_offset_st.hwLength;
         idx_hw++) {
        dst_h = idx_hw / lenDstW_;
        dst_w = idx_hw % lenDstW_;
        ComputeDeltaArgus(idx_hw, src_upper, src_down, src_left, src_right);
        for (int64_t idx_n = point_offset_st.nStart; idx_n < point_offset_st.nStart + point_offset_st.nLength;
             idx_n++) {
            base_src_offset = idx_n * lenSrcHw_ * lenC_;
            base_dst_offset = idx_n * lenDstHw_ * lenC_ + (lenDstW_ * dst_h + dst_w) * lenC_;
            for (int64_t idx_c = 0; idx_c < point_offset_st.cLength; idx_c = idx_c + ubCFactor_) {
                process_length = (idx_c + ubCFactor_) <= point_offset_st.cLength ? ubCFactor_ :
                                                                                   point_offset_st.cLength - idx_c;
                // 从 GM 搬入上/下 x 左/右 4 个源邻点到 UB
                src_offset = base_src_offset + (lenSrcW_ * src_upper + src_left) * lenC_ + idx_c +
                             point_offset_st.cStart;
                DataCopyPadGm2Ub(inQueue0, xGm_, src_offset, process_length);
                src_offset = base_src_offset + (lenSrcW_ * src_upper + src_right) * lenC_ + idx_c +
                             point_offset_st.cStart;
                DataCopyPadGm2Ub(inQueue1, xGm_, src_offset, process_length);
                src_offset = base_src_offset + (lenSrcW_ * src_down + src_left) * lenC_ + idx_c +
                             point_offset_st.cStart;
                DataCopyPadGm2Ub(inQueue2, xGm_, src_offset, process_length);
                src_offset = base_src_offset + (lenSrcW_ * src_down + src_right) * lenC_ + idx_c +
                             point_offset_st.cStart;
                DataCopyPadGm2Ub(inQueue3, xGm_, src_offset, process_length);
                // 用 Reg 对 4 个源邻点做双线性插值
                LocalTensor<Tout> ubTensorOut = outQueue.AllocTensor<Tout>();
                ComputeDstValueWith4SrcDot(ubTensorOut, process_length);
                outQueue.EnQue(ubTensorOut);
                // 将插值结果写回 GM
                dst_offset = base_dst_offset + idx_c + point_offset_st.cStart;
                DataCopyPadUb2Gm(outQueue, yGm_, dst_offset, process_length);
            }
        }
    }
    return;
}

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::ComputeSrcIdx(const int64_t& dstIdx, float& srcIdx,
                                                                        float scale)
{
    if ((alignCorners_ == 0) && (halfPixelCenters_ == 1)) {
        srcIdx = (dstIdx + HALF_PIXEL) * scale - HALF_PIXEL;
    } else {
        srcIdx = dstIdx * scale;
    }
}

template <typename Tin, typename Tout>
__aicore__ inline void SyncResizeBilinearV2Nc<Tin, Tout>::ComputeDeltaArgus(int64_t idxHw, int64_t& srcUpper,
                                                                            int64_t& srcDown, int64_t& srcLeft,
                                                                            int64_t& srcRight)
{
    int64_t dst_h = idxHw / lenDstW_;
    float hFp = 0.0f;
    ComputeSrcIdx(dst_h, hFp, scaleH_);
    float hLerp = hFp - Floor(hFp);
    srcUpper = (hFp > 0.0f) ? Floor(hFp) : 0;
    srcUpper = min(srcUpper, lenSrcH_ - 1);
    srcDown = (hFp > 0.0f) ? Ceil(hFp) : 0;
    srcDown = (srcDown >= lenSrcH_) ? lenSrcH_ - 1 : srcDown;

    int64_t dst_w = idxHw % lenDstW_;
    float wFp = 0.0f;
    ComputeSrcIdx(dst_w, wFp, scaleW_);
    // sync: 全局列映射平移（无偏移时为 0）；wFp<=0 时 srcLeft=srcRight=0，插值自然退化为 x[0]，无需钳位
    wFp += wOffsetFp_;
    float wLerp = wFp - Floor(wFp);
    srcLeft = (wFp > 0.0f) ? Floor(wFp) : 0;
    srcLeft = min(srcLeft, lenSrcW_ - 1);
    srcRight = (wFp > 0.0f) ? Ceil(wFp) : 0;
    srcRight = (srcRight >= lenSrcW_) ? lenSrcW_ - 1 : srcRight;

    delta_[POS_LU] = (1.0f - hLerp) * (1.0f - wLerp);
    delta_[POS_RU] = (1.0f - hLerp) * wLerp;
    delta_[POS_LD] = hLerp * (1.0f - wLerp);
    delta_[POS_RD] = hLerp * wLerp;
}
} // namespace SyncResizeBilinearV2
#endif // RESIZE_BILINEARV2_NC_H
