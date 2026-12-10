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
 * \file three_interpolate_backward_maskscan.h
 * \brief [R6-PB] one-pass vector mask scan + gxT ordered accumulate
 *
 * 仅 chunks>1、T/IDX 均 4B、3N>=4096 时由 host 置 route=3 启用：
 *   - idx/weight 全量搬入 UB；grad_x 按窗口转置为 gxT[n][strideCb]（一次）；
 *   - 单 pass 向量扫描全部 3N 条 edge：range 比较后把 64-lane 命中掩码以
 *     StoreAlign<uint64_t, DIST_PACK> 写回 UB（每向量 8B）；
 *   - 标量解码掩码，按 k 外层、n 内层升序对 gxT 行做 Muls->Add；
 *   - 累加顺序与 golden 完全一致（无原子、无跨核同步、无 FMA）。
 */

#ifndef THREE_INTERPOLATE_BACKWARD_MASKSCAN_H_
#define THREE_INTERPOLATE_BACKWARD_MASKSCAN_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "three_interpolate_backward_tiling_data.h"

namespace NsThreeInterpolateBackward {
using namespace AscendC;

constexpr uint32_t MASKSCAN_WIN_SPAN = 256U;
constexpr int32_t MASKSCAN_ALIGN_ELEMS = 8;

__aicore__ inline uint32_t MaskScanAlignElems(uint32_t count)
{
    return (count + MASKSCAN_ALIGN_ELEMS - 1U) / MASKSCAN_ALIGN_ELEMS * MASKSCAN_ALIGN_ELEMS;
}

template <typename T, typename IDX_T>
__aicore__ inline void ProcessMaskScan(GM_ADDR grad_x, GM_ADDR idx, GM_ADDR weight, GM_ADDR grad_y,
                                       const ThreeInterpolateBackwardTilingData* td)
{
    if constexpr (sizeof(T) == 4 && sizeof(IDX_T) == 4) {
        const int32_t b = td->b;
        const int32_t c = td->c;
        const int32_t n = td->n;
        const int32_t m = td->m;
        const int32_t cb = td->cb;
        const int32_t strideCb = td->strideCb;
        const int32_t chunkLen = td->chunkLen;
        const int32_t chunks = td->chunks;
        const int32_t cTiles = td->cTiles;
        const int64_t groups = td->groups;
        if (chunks <= 1 || chunkLen <= 0 || strideCb <= 0 || cTiles <= 0 || groups <= 0) {
            return;
        }
        const int64_t blockIdx0 = static_cast<int64_t>(GetBlockIdx());
        const int64_t blockDim = static_cast<int64_t>(GetBlockNum());

        __gm__ T* gradXGm = (__gm__ T*)grad_x;
        __gm__ IDX_T* idxGm = (__gm__ IDX_T*)idx;
        __gm__ T* weightGm = (__gm__ T*)weight;
        __gm__ T* gradYGm = (__gm__ T*)grad_y;
        GlobalTensor<T> gradXGt;
        GlobalTensor<IDX_T> idxGt;
        GlobalTensor<T> weightGt;
        GlobalTensor<T> gradYGt;
        gradXGt.SetGlobalBuffer(gradXGm);
        idxGt.SetGlobalBuffer(idxGm);
        weightGt.SetGlobalBuffer(weightGm);
        gradYGt.SetGlobalBuffer(gradYGm);

        const uint32_t tSize = static_cast<uint32_t>(sizeof(T));
        const uint32_t strideCbU = static_cast<uint32_t>(strideCb);
        const uint32_t n3 = static_cast<uint32_t>(n) * 3U;
        const uint32_t span = (static_cast<uint32_t>(n) < MASKSCAN_WIN_SPAN) ? static_cast<uint32_t>(n) :
                                                                               MASKSCAN_WIN_SPAN;
        const uint32_t spanPad = MaskScanAlignElems(span);
        const uint32_t gxRows = (n3 + 63U) / 64U * 64U;

        LocalMemAllocator<AscendC::Hardware::UB> ubAlloc;
        LocalTensor<int32_t> idxUb = ubAlloc.Alloc<int32_t>(MaskScanAlignElems(gxRows));
        LocalTensor<float> wUb = ubAlloc.Alloc<float>(MaskScanAlignElems(n3));
        LocalTensor<int32_t> hitN = ubAlloc.Alloc<int32_t>(MaskScanAlignElems(static_cast<uint32_t>(3) * n + 16U));
        LocalTensor<float> gxT = ubAlloc.Alloc<float>(MaskScanAlignElems(static_cast<uint32_t>(n) * strideCbU));
        LocalTensor<float> gxRaw = ubAlloc.Alloc<float>(MaskScanAlignElems(static_cast<uint32_t>(cb) * spanPad));
        LocalTensor<uint32_t> transOffs = ubAlloc.Alloc<uint32_t>(MaskScanAlignElems(span * strideCbU));
        LocalTensor<int32_t> transOffsI = transOffs.ReinterpretCast<int32_t>();
        LocalTensor<float> acc = ubAlloc.Alloc<float>(MaskScanAlignElems(static_cast<uint32_t>(chunkLen) * strideCbU));
        LocalTensor<float> tmp = ubAlloc.Alloc<float>(MaskScanAlignElems(strideCbU));
        LocalTensor<float> tmpB = ubAlloc.Alloc<float>(MaskScanAlignElems(strideCbU));
        LocalTensor<float> tmpC = ubAlloc.Alloc<float>(MaskScanAlignElems(strideCbU));
        LocalTensor<float> tmpD = ubAlloc.Alloc<float>(MaskScanAlignElems(strideCbU));
        LocalTensor<float> tmpE = ubAlloc.Alloc<float>(MaskScanAlignElems(strideCbU));
        LocalTensor<float> tmpF = ubAlloc.Alloc<float>(MaskScanAlignElems(strideCbU));
        LocalTensor<float> tmpG = ubAlloc.Alloc<float>(MaskScanAlignElems(strideCbU));
        LocalTensor<float> tmpH = ubAlloc.Alloc<float>(MaskScanAlignElems(strideCbU));
        LocalTensor<uint32_t> offsWbU = ubAlloc.Alloc<uint32_t>(MaskScanAlignElems(static_cast<uint32_t>(chunkLen)));
        LocalTensor<int32_t> offsWbI = offsWbU.ReinterpretCast<int32_t>();
        const uint32_t outFStride = MaskScanAlignElems(static_cast<uint32_t>(chunkLen));
        LocalTensor<float> outF = ubAlloc.Alloc<float>(2U * outFStride);

        Duplicate(transOffsI, 0, static_cast<int32_t>(span * strideCbU));
        for (uint32_t row = 0; row < span; ++row) {
            Arange<int32_t>(transOffsI[static_cast<int32_t>(row) * strideCb], static_cast<int32_t>(row) * 4,
                            static_cast<int32_t>(spanPad) * 4, strideCb);
        }

        DataCopyPadExtParams<IDX_T> idxPad;
        DataCopyPadExtParams<T> wPad;

        for (int64_t g = blockIdx0; g < groups; g += blockDim) {
            const int32_t chunkIdx = static_cast<int32_t>(g % chunks);
            const int64_t afterChunk = g / chunks;
            const int32_t tileIdx = static_cast<int32_t>(afterChunk % cTiles);
            const int32_t bIdx = static_cast<int32_t>(afterChunk / cTiles);
            const int32_t cBase = tileIdx * cb;
            const int32_t cCnt = (c - cBase < cb) ? (c - cBase) : cb;
            const int32_t jBase = chunkIdx * chunkLen;
            const int32_t len = (m - jBase < chunkLen) ? (m - jBase) : chunkLen;
            if (cCnt <= 0 || len <= 0) {
                continue;
            }
            const int64_t idxBase = static_cast<int64_t>(bIdx) * n * 3;
            const int64_t gxRowBase = (static_cast<int64_t>(bIdx) * c + cBase) * n;

            SetFlag<HardEvent::S_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID1);

            DataCopyExtParams lp;
            lp.blockCount = 1U;
            lp.blockLen = n3 * static_cast<uint32_t>(sizeof(IDX_T));
            lp.srcStride = 0;
            lp.dstStride = 0;
            lp.rsv = 0;
            DataCopyPad(idxUb, idxGt[idxBase], lp, idxPad);
            lp.blockLen = n3 * tSize;
            DataCopyPad(wUb, weightGt[idxBase], lp, wPad);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);

            for (int64_t n0 = 0; n0 < n; n0 += static_cast<int64_t>(span)) {
                const int32_t wLen = static_cast<int32_t>((n - n0 < static_cast<int64_t>(span)) ? (n - n0) : span);
                if (wLen == static_cast<int32_t>(span)) {
                    DataCopyExtParams gp;
                    gp.blockCount = static_cast<uint16_t>(cCnt);
                    gp.blockLen = static_cast<uint32_t>(wLen) * tSize;
                    gp.srcStride = static_cast<int64_t>(n - wLen) * static_cast<int64_t>(tSize);
                    gp.dstStride = 0;
                    gp.rsv = 0;
                    DataCopyPad(gxRaw, gradXGt[gxRowBase + n0], gp, wPad);
                } else {
                    DataCopyExtParams rp;
                    rp.blockCount = 1U;
                    rp.blockLen = static_cast<uint32_t>(wLen) * tSize;
                    rp.srcStride = 0;
                    rp.dstStride = 0;
                    rp.rsv = 0;
                    for (int32_t lane = 0; lane < cCnt; ++lane) {
                        DataCopyPad(gxRaw[lane * spanPad], gradXGt[gxRowBase + static_cast<int64_t>(lane) * n + n0], rp,
                                    wPad);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                for (int32_t lane = cCnt; lane < cb; ++lane) {
                    Duplicate(gxRaw[lane * spanPad], static_cast<float>(0), wLen);
                }
                Gather(gxT[n0 * strideCb], gxRaw, transOffs, 0U, static_cast<uint32_t>(wLen) * strideCbU);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            }

            // [R8-VDEC] 向量化掩码压缩解码：对每个 k 按 n 升序用 Reg Gather 取
            // idx[3n+k]，范围比较后用 Squeeze(STORE_REG)+StoreUnAlign 连续压缩写回
            // hitN[k*n+h]（AR 记录字节数），消除 round7 的逐字标量掩码读与逐命中
            // 标量 hitN 存储。解码结果与 32B 槽展开完全一致（n 升序、k 分组）。
            int32_t hc[3] = {0, 0, 0};
            {
                __ubuf__ uint32_t* idxP32 = reinterpret_cast<__ubuf__ uint32_t*>(idxUb.GetPhyAddr());
                __ubuf__ uint32_t* hitP32 = reinterpret_cast<__ubuf__ uint32_t*>(hitN.GetPhyAddr());
                const uint32_t nU = static_cast<uint32_t>(n);
                const uint32_t lenU = static_cast<uint32_t>(len);
                const uint32_t jbU = static_cast<uint32_t>(-jBase);
                const uint32_t nFull = nU / 64U;
                const uint32_t nTail = nU - nFull * 64U;
                for (uint32_t k = 0; k < 3U; ++k) {
                    __ubuf__ uint32_t* dstK = hitP32 + k * nU;
                    __VEC_SCOPE__
                    {
                        using namespace AscendC::Reg;
                        RegTensor<uint32_t> nv, gidx, iv, sq;
                        MaskReg all = CreateMask<int32_t, MaskPattern::ALL>();
                        MaskReg hit;
                        Arange<int32_t>(reinterpret_cast<RegTensor<int32_t>&>(nv), 0);
                        AscendC::Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
                        UnalignRegForStore ureg;
                        const uint16_t nFullU16 = static_cast<uint16_t>(nFull);
                        for (uint16_t i = 0; i < nFullU16; ++i) {
                            Muls(gidx, nv, 3U, all);
                            Adds(gidx, gidx, k, all);
                            Gather(iv, idxP32, gidx, all);
                            Adds(iv, iv, jbU, all);
                            Compares<uint32_t, CMPMODE::LT>(hit, iv, lenU, all);
                            Squeeze<uint32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(sq, nv, hit);
                            StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(dstK, sq, ureg);
                            Adds(nv, nv, 64U, all);
                        }
                        if (nTail > 0U) {
                            uint32_t cnt = nTail;
                            MaskReg valid = UpdateMask<int32_t>(cnt);
                            Muls(gidx, nv, 3U, valid);
                            Adds(gidx, gidx, k, valid);
                            Gather(iv, idxP32, gidx, valid);
                            Adds(iv, iv, jbU, valid);
                            Compares<uint32_t, CMPMODE::LT>(hit, iv, lenU, valid);
                            Squeeze<uint32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(sq, nv, hit);
                            StoreUnAlign<uint32_t, PostLiteral::POST_MODE_UPDATE>(dstK, sq, ureg);
                        }
                        StoreUnAlignPost(dstK, ureg);
                    }
                    SetFlag<HardEvent::V_S>(EVENT_ID3);
                    WaitFlag<HardEvent::V_S>(EVENT_ID3);
                    hc[k] = static_cast<int32_t>(AscendC::Reg::GetSpr<AscendC::SpecialPurposeReg::AR>() / 4);
                }
            }
            Duplicate(acc, static_cast<float>(0), static_cast<int32_t>(chunkLen) * strideCb);
            // R7-PB-4u: 4 路乘积缓冲展开，标量预取下一组命中，消除 tmp 写后读串行；
            // Add 严格按 k 外层、n 内层升序发出，fp32 乘积/累加各自单次舍入。
            for (uint32_t k = 0; k < 3U; ++k) {
                const int32_t hcK = hc[k];
                const uint32_t kbase = k * static_cast<uint32_t>(n);
                int32_t h = 0;
                int32_t pf0 = 0, pf1 = 0, pf2 = 0, pf3 = 0, pf4 = 0, pf5 = 0, pf6 = 0, pf7 = 0;
                if (hcK >= 4) {
                    pf0 = hitN.GetValue(kbase + static_cast<uint32_t>(h));
                    pf1 = hitN.GetValue(kbase + static_cast<uint32_t>(h + 1));
                    pf2 = hitN.GetValue(kbase + static_cast<uint32_t>(h + 2));
                    pf3 = hitN.GetValue(kbase + static_cast<uint32_t>(h + 3));
                }
                if (hcK >= 8) {
                    pf4 = hitN.GetValue(kbase + static_cast<uint32_t>(h + 4));
                    pf5 = hitN.GetValue(kbase + static_cast<uint32_t>(h + 5));
                    pf6 = hitN.GetValue(kbase + static_cast<uint32_t>(h + 6));
                    pf7 = hitN.GetValue(kbase + static_cast<uint32_t>(h + 7));
                }
                for (; h + 16 <= hcK; h += 8) {
                    const int32_t m0 = pf0;
                    const int32_t m1 = pf1;
                    const int32_t m2 = pf2;
                    const int32_t m3 = pf3;
                    const int32_t m4 = pf4;
                    const int32_t m5 = pf5;
                    const int32_t m6 = pf6;
                    const int32_t m7 = pf7;
                    pf0 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 8U);
                    pf1 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 9U);
                    pf2 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 10U);
                    pf3 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 11U);
                    pf4 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 12U);
                    pf5 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 13U);
                    pf6 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 14U);
                    pf7 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 15U);
                    const uint32_t f0 = static_cast<uint32_t>(m0) * 3U + k;
                    const uint32_t f1 = static_cast<uint32_t>(m1) * 3U + k;
                    const uint32_t f2 = static_cast<uint32_t>(m2) * 3U + k;
                    const uint32_t f3 = static_cast<uint32_t>(m3) * 3U + k;
                    const uint32_t f4 = static_cast<uint32_t>(m4) * 3U + k;
                    const uint32_t f5 = static_cast<uint32_t>(m5) * 3U + k;
                    const uint32_t f6 = static_cast<uint32_t>(m6) * 3U + k;
                    const uint32_t f7 = static_cast<uint32_t>(m7) * 3U + k;
                    const int32_t g0 = static_cast<int32_t>(idxUb.GetValue(f0)) - jBase;
                    const int32_t g1 = static_cast<int32_t>(idxUb.GetValue(f1)) - jBase;
                    const int32_t g2 = static_cast<int32_t>(idxUb.GetValue(f2)) - jBase;
                    const int32_t g3 = static_cast<int32_t>(idxUb.GetValue(f3)) - jBase;
                    const int32_t g4 = static_cast<int32_t>(idxUb.GetValue(f4)) - jBase;
                    const int32_t g5 = static_cast<int32_t>(idxUb.GetValue(f5)) - jBase;
                    const int32_t g6 = static_cast<int32_t>(idxUb.GetValue(f6)) - jBase;
                    const int32_t g7 = static_cast<int32_t>(idxUb.GetValue(f7)) - jBase;
                    const float v0 = wUb.GetValue(f0);
                    const float v1 = wUb.GetValue(f1);
                    const float v2 = wUb.GetValue(f2);
                    const float v3 = wUb.GetValue(f3);
                    const float v4 = wUb.GetValue(f4);
                    const float v5 = wUb.GetValue(f5);
                    const float v6 = wUb.GetValue(f6);
                    const float v7 = wUb.GetValue(f7);
                    Muls(tmp, gxT[static_cast<int64_t>(m0) * strideCb], v0, strideCb);
                    Muls(tmpB, gxT[static_cast<int64_t>(m1) * strideCb], v1, strideCb);
                    Muls(tmpC, gxT[static_cast<int64_t>(m2) * strideCb], v2, strideCb);
                    Muls(tmpD, gxT[static_cast<int64_t>(m3) * strideCb], v3, strideCb);
                    Muls(tmpE, gxT[static_cast<int64_t>(m4) * strideCb], v4, strideCb);
                    Muls(tmpF, gxT[static_cast<int64_t>(m5) * strideCb], v5, strideCb);
                    Muls(tmpG, gxT[static_cast<int64_t>(m6) * strideCb], v6, strideCb);
                    Muls(tmpH, gxT[static_cast<int64_t>(m7) * strideCb], v7, strideCb);
                    Add(acc[g0 * strideCb], acc[g0 * strideCb], tmp, strideCb);
                    Add(acc[g1 * strideCb], acc[g1 * strideCb], tmpB, strideCb);
                    Add(acc[g2 * strideCb], acc[g2 * strideCb], tmpC, strideCb);
                    Add(acc[g3 * strideCb], acc[g3 * strideCb], tmpD, strideCb);
                    Add(acc[g4 * strideCb], acc[g4 * strideCb], tmpE, strideCb);
                    Add(acc[g5 * strideCb], acc[g5 * strideCb], tmpF, strideCb);
                    Add(acc[g6 * strideCb], acc[g6 * strideCb], tmpG, strideCb);
                    Add(acc[g7 * strideCb], acc[g7 * strideCb], tmpH, strideCb);
                }
                for (; h + 8 <= hcK; h += 8) {
                    const int32_t mm0 = pf0;
                    const int32_t mm1 = pf1;
                    const int32_t mm2 = pf2;
                    const int32_t mm3 = pf3;
                    const int32_t mm4 = pf4;
                    const int32_t mm5 = pf5;
                    const int32_t mm6 = pf6;
                    const int32_t mm7 = pf7;
                    pf0 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 8U);
                    pf1 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 9U);
                    pf2 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 10U);
                    pf3 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 11U);
                    pf4 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 12U);
                    pf5 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 13U);
                    pf6 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 14U);
                    pf7 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 15U);
                    const int32_t q0 = mm0, q1 = mm1, q2 = mm2, q3 = mm3, q4 = mm4, q5 = mm5, q6 = mm6, q7 = mm7;
                    const uint32_t f0 = static_cast<uint32_t>(q0) * 3U + k;
                    const uint32_t f1 = static_cast<uint32_t>(q1) * 3U + k;
                    const uint32_t f2 = static_cast<uint32_t>(q2) * 3U + k;
                    const uint32_t f3 = static_cast<uint32_t>(q3) * 3U + k;
                    const uint32_t f4 = static_cast<uint32_t>(q4) * 3U + k;
                    const uint32_t f5 = static_cast<uint32_t>(q5) * 3U + k;
                    const uint32_t f6 = static_cast<uint32_t>(q6) * 3U + k;
                    const uint32_t f7 = static_cast<uint32_t>(q7) * 3U + k;
                    const int32_t g0 = static_cast<int32_t>(idxUb.GetValue(f0)) - jBase;
                    const int32_t g1 = static_cast<int32_t>(idxUb.GetValue(f1)) - jBase;
                    const int32_t g2 = static_cast<int32_t>(idxUb.GetValue(f2)) - jBase;
                    const int32_t g3 = static_cast<int32_t>(idxUb.GetValue(f3)) - jBase;
                    const int32_t g4 = static_cast<int32_t>(idxUb.GetValue(f4)) - jBase;
                    const int32_t g5 = static_cast<int32_t>(idxUb.GetValue(f5)) - jBase;
                    const int32_t g6 = static_cast<int32_t>(idxUb.GetValue(f6)) - jBase;
                    const int32_t g7 = static_cast<int32_t>(idxUb.GetValue(f7)) - jBase;
                    const float v0 = wUb.GetValue(f0);
                    const float v1 = wUb.GetValue(f1);
                    const float v2 = wUb.GetValue(f2);
                    const float v3 = wUb.GetValue(f3);
                    const float v4 = wUb.GetValue(f4);
                    const float v5 = wUb.GetValue(f5);
                    const float v6 = wUb.GetValue(f6);
                    const float v7 = wUb.GetValue(f7);
                    Muls(tmp, gxT[static_cast<int64_t>(q0) * strideCb], v0, strideCb);
                    Muls(tmpB, gxT[static_cast<int64_t>(q1) * strideCb], v1, strideCb);
                    Muls(tmpC, gxT[static_cast<int64_t>(q2) * strideCb], v2, strideCb);
                    Muls(tmpD, gxT[static_cast<int64_t>(q3) * strideCb], v3, strideCb);
                    Muls(tmpE, gxT[static_cast<int64_t>(q4) * strideCb], v4, strideCb);
                    Muls(tmpF, gxT[static_cast<int64_t>(q5) * strideCb], v5, strideCb);
                    Muls(tmpG, gxT[static_cast<int64_t>(q6) * strideCb], v6, strideCb);
                    Muls(tmpH, gxT[static_cast<int64_t>(q7) * strideCb], v7, strideCb);
                    Add(acc[g0 * strideCb], acc[g0 * strideCb], tmp, strideCb);
                    Add(acc[g1 * strideCb], acc[g1 * strideCb], tmpB, strideCb);
                    Add(acc[g2 * strideCb], acc[g2 * strideCb], tmpC, strideCb);
                    Add(acc[g3 * strideCb], acc[g3 * strideCb], tmpD, strideCb);
                    Add(acc[g4 * strideCb], acc[g4 * strideCb], tmpE, strideCb);
                    Add(acc[g5 * strideCb], acc[g5 * strideCb], tmpF, strideCb);
                    Add(acc[g6 * strideCb], acc[g6 * strideCb], tmpG, strideCb);
                    Add(acc[g7 * strideCb], acc[g7 * strideCb], tmpH, strideCb);
                }
                for (; h + 4 <= hcK; h += 4) {
                    const int32_t n0 = pf0;
                    const int32_t n1 = pf1;
                    const int32_t n2 = pf2;
                    const int32_t n3 = pf3;
                    pf0 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 4U);
                    pf1 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 5U);
                    pf2 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 6U);
                    pf3 = hitN.GetValue(kbase + static_cast<uint32_t>(h) + 7U);
                    const uint32_t e0 = static_cast<uint32_t>(n0) * 3U + k;
                    const uint32_t e1 = static_cast<uint32_t>(n1) * 3U + k;
                    const uint32_t e2 = static_cast<uint32_t>(n2) * 3U + k;
                    const uint32_t e3 = static_cast<uint32_t>(n3) * 3U + k;
                    const int32_t d0 = static_cast<int32_t>(idxUb.GetValue(e0)) - jBase;
                    const int32_t d1 = static_cast<int32_t>(idxUb.GetValue(e1)) - jBase;
                    const int32_t d2 = static_cast<int32_t>(idxUb.GetValue(e2)) - jBase;
                    const int32_t d3 = static_cast<int32_t>(idxUb.GetValue(e3)) - jBase;
                    const float w0 = wUb.GetValue(e0);
                    const float w1 = wUb.GetValue(e1);
                    const float w2 = wUb.GetValue(e2);
                    const float w3 = wUb.GetValue(e3);
                    Muls(tmp, gxT[static_cast<int64_t>(n0) * strideCb], w0, strideCb);
                    Muls(tmpB, gxT[static_cast<int64_t>(n1) * strideCb], w1, strideCb);
                    Muls(tmpC, gxT[static_cast<int64_t>(n2) * strideCb], w2, strideCb);
                    Muls(tmpD, gxT[static_cast<int64_t>(n3) * strideCb], w3, strideCb);
                    Add(acc[d0 * strideCb], acc[d0 * strideCb], tmp, strideCb);
                    Add(acc[d1 * strideCb], acc[d1 * strideCb], tmpB, strideCb);
                    Add(acc[d2 * strideCb], acc[d2 * strideCb], tmpC, strideCb);
                    Add(acc[d3 * strideCb], acc[d3 * strideCb], tmpD, strideCb);
                }
                for (; h < hcK; ++h) {
                    const int32_t nRel = hitN.GetValue(kbase + static_cast<uint32_t>(h));
                    const uint32_t e = static_cast<uint32_t>(nRel) * 3U + k;
                    const int32_t d = static_cast<int32_t>(idxUb.GetValue(e)) - jBase;
                    const float wv = wUb.GetValue(e);
                    Muls(tmp, gxT[static_cast<int64_t>(nRel) * strideCb], wv, strideCb);
                    Add(acc[d * strideCb], acc[d * strideCb], tmp, strideCb);
                }
            }
            SetFlag<HardEvent::V_S>(EVENT_ID5);
            WaitFlag<HardEvent::V_S>(EVENT_ID5);

            Arange<int32_t>(offsWbI, 0, strideCb * 4, len);
            for (int32_t lane = 0; lane < cCnt; ++lane) {
                if (lane >= 2) {
                    if ((lane & 1) == 0) {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    } else {
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
                    }
                }
                LocalTensor<float> outLane = outF[((lane & 1) != 0) ? outFStride : 0U];
                Gather(outLane, acc, offsWbU, static_cast<uint32_t>(lane) * 4U, static_cast<uint32_t>(len));
                SetFlag<HardEvent::V_MTE3>((lane & 1) == 0 ? EVENT_ID3 : EVENT_ID4);
                WaitFlag<HardEvent::V_MTE3>((lane & 1) == 0 ? EVENT_ID3 : EVENT_ID4);
                DataCopyExtParams op;
                op.blockCount = 1U;
                op.blockLen = static_cast<uint32_t>(len) * tSize;
                op.srcStride = 0;
                op.dstStride = 0;
                op.rsv = 0;
                DataCopyPad(gradYGt[(static_cast<int64_t>(bIdx) * c + cBase + lane) * m + jBase], outLane, op);
                SetFlag<HardEvent::MTE3_V>((lane & 1) == 0 ? EVENT_ID3 : EVENT_ID4);
            }
            if (cCnt >= 1) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            }
            if (cCnt >= 2) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID4);
            }
        }
    }
}

} // namespace NsThreeInterpolateBackward
#endif // THREE_INTERPOLATE_BACKWARD_MASKSCAN_H_
