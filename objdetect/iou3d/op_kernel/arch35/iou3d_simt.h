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
 * \file iou3d_simt.h
 * \brief Iou3D SIMT 大 shape 实现（arch35）
 *
 * 复用 Host 原 tiling 的连续 pair 区间（pairsPerCore / tileLen），每核启动一个
 * 256 线程 SIMT block：每线程独立计算一对 (b,n,k) 的 3D IoU，tile 内输出先写 UB，
 * 再整段 DataCopyPad 回 GM。
 */

#ifndef IOU3D_SIMT_H_
#define IOU3D_SIMT_H_

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "iou3d_tiling_data.h"

namespace NsIou3DSimt {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = 256;
constexpr uint32_t MAX_TILE_LEN = 256;
constexpr float EPS_IOU = 1e-6f;
constexpr float EPS_KERNEL = 1e-8f;
constexpr float MARGIN = 1e-2f;
constexpr float MAX_FINITE = 3.402823466e38f;
constexpr uint32_t ALIGN_ELEM = 8;

__aicore__ inline uint32_t CeilAlign(uint32_t n) { return ((n + ALIGN_ELEM - 1U) / ALIGN_ELEM) * ALIGN_ELEM; }

// ---------------------------------------------------------------------------
// BEV 几何链：与 RegBase 实现（golden/mmcv 语义）保持一致
// ---------------------------------------------------------------------------

__simt_callee__ inline float Iou3dMin(float a, float b) { return (a < b) ? a : b; }

__simt_callee__ inline float Iou3dMax(float a, float b) { return (a > b) ? a : b; }

__simt_callee__ inline void Iou3dRotatedCorners(float cx, float cy, float w, float h, float sinT, float cosT, float* xs,
                                                float* ys)
{
    const float halfW = w / 2.0f;
    const float halfH = h / 2.0f;
    xs[0] = cx - halfW;
    ys[0] = cy - halfH;
    xs[1] = cx + halfW;
    ys[1] = cy - halfH;
    xs[2] = cx + halfW;
    ys[2] = cy + halfH;
    xs[3] = cx - halfW;
    ys[3] = cy + halfH;
    for (int32_t k = 0; k < 4; k++) {
        const float dx = xs[k] - cx;
        const float dy = ys[k] - cy;
        const float nx = dx * cosT - dy * sinT + cx;
        const float ny = dx * sinT + dy * cosT + cy;
        xs[k] = nx;
        ys[k] = ny;
    }
}

__simt_callee__ inline float Iou3dAbs(float v) { return (v < 0.0f) ? -v : v; }

__simt_callee__ inline bool Iou3dSegIntersect(float p1x, float p1y, float p2x, float p2y, float p3x, float p3y,
                                              float p4x, float p4y, float* ox, float* oy)
{
    if (!(Iou3dMin(p1x, p2x) <= Iou3dMax(p3x, p4x) && Iou3dMin(p3x, p4x) <= Iou3dMax(p1x, p2x) &&
          Iou3dMin(p1y, p2y) <= Iou3dMax(p3y, p4y) && Iou3dMin(p3y, p4y) <= Iou3dMax(p1y, p2y))) {
        return false;
    }
    const float s1 = (p3x - p1x) * (p2y - p1y) - (p2x - p1x) * (p3y - p1y);
    const float s2 = (p2x - p1x) * (p4y - p1y) - (p4x - p1x) * (p2y - p1y);
    const float s3 = (p1x - p3x) * (p4y - p3y) - (p4x - p3x) * (p1y - p3y);
    const float s4 = (p4x - p3x) * (p2y - p3y) - (p2x - p3x) * (p4y - p3y);
    if (!(s1 * s2 > 0.0f && s3 * s4 > 0.0f)) {
        return false;
    }
    const float s5 = (p4x - p1x) * (p2y - p1y) - (p2x - p1x) * (p4y - p1y);
    float nx = 0.0f;
    float ny = 0.0f;
    if (Iou3dAbs(s5 - s1) > EPS_KERNEL) {
        nx = (s5 * p3x - s1 * p4x) / (s5 - s1);
        ny = (s5 * p3y - s1 * p4y) / (s5 - s1);
    } else {
        const float a0 = p1y - p2y;
        const float b0 = p2x - p1x;
        const float c0 = p1x * p2y - p2x * p1y;
        const float a1 = p3y - p4y;
        const float b1 = p4x - p3x;
        const float c1 = p3x * p4y - p4x * p3y;
        const float d = a0 * b1 - a1 * b0;
        nx = (b0 * c1 - b1 * c0) / d;
        ny = (a1 * c0 - a0 * c1) / d;
    }
    *ox = nx;
    *oy = ny;
    return true;
}

__simt_callee__ inline bool Iou3dPointInRect(float px, float py, float cx, float cy, float halfW, float halfH,
                                             float sinT, float cosT)
{
    const float dx = px - cx;
    const float dy = py - cy;
    const float lx = dx * cosT + dy * sinT;
    const float ly = -dx * sinT + dy * cosT;
    return (Iou3dAbs(lx) < halfW + MARGIN) && (Iou3dAbs(ly) < halfH + MARGIN);
}

__simt_callee__ inline float Iou3dBevArea(float ax, float ay, float aw, float ah, float sinA, float cosA, float bx,
                                          float by, float bw, float bh, float sinB, float cosB)
{
    float acx[4];
    float acy[4];
    float bcx[4];
    float bcy[4];
    Iou3dRotatedCorners(ax, ay, aw, ah, sinA, cosA, acx, acy);
    Iou3dRotatedCorners(bx, by, bw, bh, sinB, cosB, bcx, bcy);

    float vx[24];
    float vy[24];
    int32_t count = 0;
    for (int32_t i = 0; i < 4; i++) {
        for (int32_t j = 0; j < 4; j++) {
            float ox = 0.0f;
            float oy = 0.0f;
            if (Iou3dSegIntersect(acx[i], acy[i], acx[(i + 1) & 3], acy[(i + 1) & 3], bcx[j], bcy[j], bcx[(j + 1) & 3],
                                  bcy[(j + 1) & 3], &ox, &oy)) {
                if (count < 24) {
                    vx[count] = ox;
                    vy[count] = oy;
                    count++;
                }
            }
        }
    }
    const float ahw = aw * 0.5f;
    const float ahh = ah * 0.5f;
    const float bhw = bw * 0.5f;
    const float bhh = bh * 0.5f;
    for (int32_t i = 0; i < 4; i++) {
        if (Iou3dPointInRect(bcx[i], bcy[i], ax, ay, ahw, ahh, sinA, cosA)) {
            if (count < 24) {
                vx[count] = bcx[i];
                vy[count] = bcy[i];
                count++;
            }
        }
        if (Iou3dPointInRect(acx[i], acy[i], bx, by, bhw, bhh, sinB, cosB)) {
            if (count < 24) {
                vx[count] = acx[i];
                vy[count] = acy[i];
                count++;
            }
        }
    }
    if (count < 3) {
        return 0.0f;
    }
    float cx = 0.0f;
    float cy = 0.0f;
    for (int32_t i = 0; i < count; i++) {
        cx += vx[i];
        cy += vy[i];
    }
    const float invCount = 1.0f / static_cast<float>(count);
    cx *= invCount;
    cy *= invCount;
    float key[24];
    for (int32_t i = 0; i < count; i++) {
        const float xr = vx[i] - cx;
        const float yr = vy[i] - cy;
        const float s = Iou3dAbs(xr) + Iou3dAbs(yr);
        const float t = (s < 1.0e-20f) ? 0.0f : (yr / s);
        if (xr >= 0.0f) {
            key[i] = t;
        } else if (yr >= 0.0f) {
            key[i] = 2.0f - t;
        } else {
            key[i] = -2.0f - t;
        }
    }
    for (int32_t i = 1; i < count; i++) {
        const float keyx = vx[i];
        const float keyy = vy[i];
        const float keyA = key[i];
        int32_t j = i - 1;
        while (j >= 0 && key[j] >= keyA) {
            vx[j + 1] = vx[j];
            vy[j + 1] = vy[j];
            key[j + 1] = key[j];
            j--;
        }
        vx[j + 1] = keyx;
        vy[j + 1] = keyy;
        key[j + 1] = keyA;
    }
    const float baseX = vx[0];
    const float baseY = vy[0];
    float signedTwice = 0.0f;
    for (int32_t i = 0; i + 1 < count; i++) {
        const float ax1 = vx[i] - baseX;
        const float ay1 = vy[i] - baseY;
        const float bx1 = vx[i + 1] - baseX;
        const float by1 = vy[i + 1] - baseY;
        signedTwice += ax1 * by1 - ay1 * bx1;
    }
    return Iou3dAbs(signedTwice) * 0.5f;
}

__simt_callee__ inline float Iou3dPairCompute(float ax, float ay, float az, float aw, float ah, float ad, float atheta,
                                              float bx, float by, float bz, float bw, float bh, float bd, float btheta,
                                              float sinA, float cosA, float sinB, float cosB)
{
    const float volA = aw * ah * ad;
    const float volB = bw * bh * bd;
    const float azMin = az - 0.5f * ad;
    const float azMax = az + 0.5f * ad;
    const float bzMin = bz - 0.5f * bd;
    const float bzMax = bz + 0.5f * bd;
    const float realD = Iou3dMax(Iou3dMin(azMax, bzMax) - Iou3dMax(azMin, bzMin), 0.0f);
    if (realD == 0.0f) {
        const float values[14] = {ax, ay, az, aw, ah, ad, atheta, bx, by, bz, bw, bh, bd, btheta};
        bool allFinite = true;
        for (int32_t c = 0; c < 14; c++) {
            allFinite = allFinite && (values[c] == values[c]) && (Iou3dAbs(values[c]) <= MAX_FINITE);
        }
        if (allFinite) {
            return 0.0f;
        }
    }
    const float bevArea = Iou3dBevArea(ax, ay, aw, ah, sinA, cosA, bx, by, bw, bh, sinB, cosB);
    const float interVol = bevArea * realD;
    const float unionVol = volA + volB - interVol;
    const float denom = (unionVol > EPS_IOU) ? unionVol : EPS_IOU;
    return interVol / denom;
}

// ---------------------------------------------------------------------------
// SIMT VF：tile 内每线程处理一对，sin/cos 在 VF 内用 sincosf 计算
// ---------------------------------------------------------------------------

template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) void Iou3dSimtVF(__gm__ const T* bboxes, __gm__ const T* gtboxes,
                                                                      __ubuf__ T* iouUb, int64_t pairStart,
                                                                      uint32_t pairCount, int64_t dimN, int64_t dimK)
{
    const uint64_t nk = static_cast<uint64_t>(dimN) * static_cast<uint64_t>(dimK);
    for (uint32_t p = threadIdx.x; p < pairCount; p += blockDim.x) {
        const uint64_t flat = static_cast<uint64_t>(pairStart) + p;
        const uint64_t b = flat / nk;
        const uint64_t rem = flat - b * nk;
        const uint64_t n = rem / static_cast<uint64_t>(dimK);
        const uint64_t k = rem - n * static_cast<uint64_t>(dimK);
        const int64_t aBase = static_cast<int64_t>(b) * 7 * dimN + static_cast<int64_t>(n);
        const int64_t gBase = static_cast<int64_t>(b) * 7 * dimK + static_cast<int64_t>(k);
        float a[7];
        float g[7];
        for (int32_t c = 0; c < 7; c++) {
            a[c] = static_cast<float>(bboxes[aBase + static_cast<int64_t>(c) * dimN]);
            g[c] = static_cast<float>(gtboxes[gBase + static_cast<int64_t>(c) * dimK]);
        }
        float sinA, cosA, sinB, cosB;
        sincosf(a[6], &sinA, &cosA);
        sincosf(g[6], &sinB, &cosB);
        iouUb[p] = static_cast<T>(Iou3dPairCompute(a[0], a[1], a[2], a[3], a[4], a[5], a[6], g[0], g[1], g[2], g[3],
                                                   g[4], g[5], g[6], sinA, cosA, sinB, cosB));
    }
}

template <typename T>
class Iou3DSimtKernel {
public:
    __aicore__ inline void Init(GM_ADDR bboxes, GM_ADDR gtboxes, GM_ADDR iou, const Iou3DTilingData* tilingData);
    __aicore__ inline void Process();

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> outBuf;
    GlobalTensor<T> iouGm_;
    const Iou3DTilingData* td_ = nullptr;
    __gm__ const T* bboxesGm_ = nullptr;
    __gm__ const T* gtboxesGm_ = nullptr;
    uint32_t alignedTl_ = 0;
};

template <typename T>
__aicore__ inline void Iou3DSimtKernel<T>::Init(GM_ADDR bboxes, GM_ADDR gtboxes, GM_ADDR iou,
                                                const Iou3DTilingData* tilingData)
{
    td_ = tilingData;
    bboxesGm_ = reinterpret_cast<__gm__ const T*>(bboxes);
    gtboxesGm_ = reinterpret_cast<__gm__ const T*>(gtboxes);
    iouGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(iou));
    if (td_->isEmpty != 0U) {
        return;
    }
    alignedTl_ = CeilAlign(MAX_TILE_LEN);
    pipe_.InitBuffer(outBuf, alignedTl_ * sizeof(float));
}

template <typename T>
__aicore__ inline void Iou3DSimtKernel<T>::Process()
{
    if (td_->isEmpty != 0U) {
        return;
    }
    const int64_t totalPairs = static_cast<int64_t>(td_->batch) * static_cast<int64_t>(td_->numBboxes) *
                               static_cast<int64_t>(td_->numGtboxes);
    const int64_t pairStart = static_cast<int64_t>(td_->pairsPerCore) * static_cast<int64_t>(GetBlockIdx());
    const int64_t remain = totalPairs - pairStart;
    if (remain <= 0) {
        return;
    }
    const int64_t pairCount = (remain < static_cast<int64_t>(td_->pairsPerCore)) ?
                                  remain :
                                  static_cast<int64_t>(td_->pairsPerCore);
    const int64_t tileLen = (td_->tileLen == 0U) ? 1 : static_cast<int64_t>(td_->tileLen);
    LocalTensor<float> outTile = outBuf.Get<float>();
    __ubuf__ T* outPtr = reinterpret_cast<__ubuf__ T*>(outTile.GetPhyAddr());

    const int64_t nk = static_cast<int64_t>(td_->numBboxes) * static_cast<int64_t>(td_->numGtboxes);

    for (int64_t processed = 0; processed < pairCount; processed += tileLen) {
        int64_t cur = pairCount - processed;
        if (cur > tileLen) {
            cur = tileLen;
        }
        uint32_t curNum = static_cast<uint32_t>(cur);

        asc_vf_call<Iou3dSimtVF<T>>(dim3(THREAD_NUM), bboxesGm_, gtboxesGm_, outPtr, pairStart + processed,
                                    static_cast<uint32_t>(cur), td_->numBboxes, td_->numGtboxes);
        PipeBarrier<PIPE_ALL>();

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(cur * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;
        DataCopyPad(iouGm_[pairStart + processed], outTile, copyParams);
        PipeBarrier<PIPE_ALL>();
    }
}

} // namespace NsIou3DSimt

#endif // IOU3D_SIMT_H_
