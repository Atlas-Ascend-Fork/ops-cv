/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CIOU_REGBASE_H_
#define CIOU_REGBASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "ciou_tiling_data.h"
#include "ciou_tiling_key.h"

namespace NsCIoU {
using namespace AscendC;

// RegBase numeric policy:
// - fp16 → Cast→FP32 compute → Cast (promote; not A2 native-fp16 ALU)
// - atan: 3-branch Min + Taylor (aligned with A2 golden ManualAtan)
// Pattern refs: check_valid (__simd_vf__ + DataCopyPad tile), rotated_box_decode (AtanImpl)

constexpr AscendC::Reg::CastTrait kCiouCastB16ToB32 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN,
                                                       AscendC::Reg::MaskMergeMode::ZEROING,
                                                       AscendC::RoundMode::UNKNOWN};
constexpr AscendC::Reg::CastTrait kCiouCastB32ToB16 = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT,
                                                       AscendC::Reg::MaskMergeMode::ZEROING,
                                                       AscendC::RoundMode::CAST_RINT};

constexpr float kHalfF = 0.5f;
constexpr float kQuarterF = 0.25f; // (1/2)^2: center-diff was summed without *0.5
constexpr float kEpsAreaH = 1e-9f;
constexpr float kEpsArea = 1e-16f;
constexpr float kEpsAlphaFp16 = 1e-7f;
constexpr float kEpsAlphaFp32 = 1e-16f;
constexpr float kMaxWhRatio = 10000.0f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kPiByFour = 0.78539816f;
constexpr float kPiByEight = 0.39269908f;
constexpr float kTanPiByEight = 0.41421356f;
constexpr float kFourOverPi2 = 4.0f / (kPi * kPi);
constexpr int32_t kBboxCh = 4;
constexpr int32_t kInCh = 8;  // 4 bboxes + 4 gtboxes
constexpr int32_t kOutCh = 2; // overlap + atan_sub
constexpr int64_t kPingPongDepth = 2;
constexpr int64_t kOutBufIdx = 2;
constexpr int64_t kPhysNodes = kPingPongDepth + 1; // in ping-pong + shared out buf

__simd_callee__ inline void CiouAtanPoly5(AscendC::Reg::RegTensor<float>& res, AscendC::Reg::RegTensor<float>& z,
                                          AscendC::Reg::RegTensor<float>& z2, AscendC::Reg::RegTensor<float>& tmp,
                                          AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::Duplicate<float>(res, 1.0f / 9.0f);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, -1.0f / 7.0f, mask);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, 1.0f / 5.0f, mask);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, -1.0f / 3.0f, mask);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, 1.0f, mask);
    AscendC::Reg::Mul(res, res, z, mask);
}

__simd_callee__ inline void CiouAtanPoly7(AscendC::Reg::RegTensor<float>& res, AscendC::Reg::RegTensor<float>& z,
                                          AscendC::Reg::RegTensor<float>& z2, AscendC::Reg::RegTensor<float>& tmp,
                                          AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::Duplicate<float>(res, 1.0f / 13.0f);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, -1.0f / 11.0f, mask);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, 1.0f / 9.0f, mask);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, -1.0f / 7.0f, mask);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, 1.0f / 5.0f, mask);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, -1.0f / 3.0f, mask);
    AscendC::Reg::Mul(tmp, res, z2, mask);
    AscendC::Reg::Adds(res, tmp, 1.0f, mask);
    AscendC::Reg::Mul(res, res, z, mask);
}

__simd_callee__ inline void CiouAtanMapTanPi8(AscendC::Reg::RegTensor<float>& mapped, AscendC::Reg::RegTensor<float>& x,
                                              AscendC::Reg::RegTensor<float>& den, AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::Muls(den, x, kTanPiByEight, mask);
    AscendC::Reg::Adds(den, den, 1.0f, mask);
    AscendC::Reg::Adds(mapped, x, -kTanPiByEight, mask);
    AscendC::Reg::Div(mapped, mapped, den, mask);
    AscendC::Reg::Abs(mapped, mapped, mask);
}

/**
 * Positive-input atan on RegTensor (w/h ratios).
 * 3-branch Min selection matching A2 ManualAtan + DoTaylor (5-term / 7-term).
 */
__simd_callee__ inline void CiouAtan(AscendC::Reg::RegTensor<float>& dst, AscendC::Reg::RegTensor<float>& src,
                                     AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::RegTensor<float> x, squareX, res, den, mapped, sqm, resNew, m2, squareX2, res2, mapped2, sqm2,
        resNew2, atanX, atanM, tmp;

    AscendC::Reg::Mins(x, src, kMaxWhRatio, mask);
    AscendC::Reg::Maxs(x, x, 0.0f, mask);

    AscendC::Reg::Mul(squareX, x, x, mask);
    CiouAtanPoly5(res, x, squareX, tmp, mask);

    CiouAtanMapTanPi8(mapped, x, den, mask);
    AscendC::Reg::Mul(sqm, mapped, mapped, mask);
    CiouAtanPoly7(resNew, mapped, sqm, tmp, mask);
    AscendC::Reg::Adds(resNew, resNew, kPiByEight, mask);
    AscendC::Reg::Min(atanX, res, resNew, mask);

    AscendC::Reg::Adds(den, x, 1.0f, mask);
    AscendC::Reg::Adds(m2, x, -1.0f, mask);
    AscendC::Reg::Div(m2, m2, den, mask);
    AscendC::Reg::Abs(m2, m2, mask);
    AscendC::Reg::Mul(squareX2, m2, m2, mask);
    CiouAtanPoly5(res2, m2, squareX2, tmp, mask);

    CiouAtanMapTanPi8(mapped2, m2, den, mask);
    AscendC::Reg::Mul(sqm2, mapped2, mapped2, mask);
    CiouAtanPoly7(resNew2, mapped2, sqm2, tmp, mask);
    AscendC::Reg::Adds(resNew2, resNew2, kPiByEight, mask);
    AscendC::Reg::Min(atanM, res2, resNew2, mask);
    AscendC::Reg::Adds(atanM, atanM, kPiByFour, mask);
    AscendC::Reg::Min(dst, atanX, atanM, mask);
}

__simd_callee__ inline void CiouLoadBoxF32(AscendC::Reg::RegTensor<float>& dst, __ubuf__ float* src, int32_t off,
                                           AscendC::Reg::MaskReg& /*mask*/)
{
    AscendC::Reg::LoadAlign<float>(dst, src + off);
}

__simd_callee__ inline void CiouLoadBoxF16(AscendC::Reg::RegTensor<float>& dst, __ubuf__ half* src, int32_t off,
                                           AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::LoadAlign<half, AscendC::Reg::LoadDist::DIST_UNPACK_B16>((AscendC::Reg::RegTensor<half>&)dst,
                                                                           src + off);
    AscendC::Reg::Cast<float, half, kCiouCastB16ToB32>(dst, (AscendC::Reg::RegTensor<half>&)dst, mask);
}

__simd_callee__ inline void CiouXywhToXyxy(AscendC::Reg::RegTensor<float>& x1, AscendC::Reg::RegTensor<float>& y1,
                                           AscendC::Reg::RegTensor<float>& x2, AscendC::Reg::RegTensor<float>& y2,
                                           AscendC::Reg::RegTensor<float>& x, AscendC::Reg::RegTensor<float>& y,
                                           AscendC::Reg::RegTensor<float>& w, AscendC::Reg::RegTensor<float>& h,
                                           AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::RegTensor<float> halfW, halfH;
    AscendC::Reg::Muls(halfW, w, kHalfF, mask);
    AscendC::Reg::Muls(halfH, h, kHalfF, mask);
    AscendC::Reg::Sub(x1, x, halfW, mask);
    AscendC::Reg::Sub(y1, y, halfH, mask);
    AscendC::Reg::Add(x2, x, halfW, mask);
    AscendC::Reg::Add(y2, y, halfH, mask);
}

__simd_callee__ inline void CiouCopyXyxy(AscendC::Reg::RegTensor<float>& x1, AscendC::Reg::RegTensor<float>& y1,
                                         AscendC::Reg::RegTensor<float>& x2, AscendC::Reg::RegTensor<float>& y2,
                                         AscendC::Reg::RegTensor<float>& inX1, AscendC::Reg::RegTensor<float>& inY1,
                                         AscendC::Reg::RegTensor<float>& inX2, AscendC::Reg::RegTensor<float>& inY2,
                                         AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::Muls(x1, inX1, 1.0f, mask);
    AscendC::Reg::Muls(y1, inY1, 1.0f, mask);
    AscendC::Reg::Muls(x2, inX2, 1.0f, mask);
    AscendC::Reg::Muls(y2, inY2, 1.0f, mask);
}

__simd_callee__ inline void CiouBoxWhArea(AscendC::Reg::RegTensor<float>& w, AscendC::Reg::RegTensor<float>& h,
                                          AscendC::Reg::RegTensor<float>& wDivH, AscendC::Reg::RegTensor<float>& area,
                                          AscendC::Reg::RegTensor<float>& x1, AscendC::Reg::RegTensor<float>& y1,
                                          AscendC::Reg::RegTensor<float>& x2, AscendC::Reg::RegTensor<float>& y2,
                                          AscendC::Reg::RegTensor<float>& tmp, AscendC::Reg::RegTensor<float>& tmp2,
                                          AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::Sub(w, x2, x1, mask);
    AscendC::Reg::Sub(h, y2, y1, mask);
    AscendC::Reg::Adds(h, h, kEpsAreaH, mask);
    AscendC::Reg::Adds(tmp, h, kEpsAreaH, mask);
    AscendC::Reg::Div(wDivH, w, tmp, mask);
    AscendC::Reg::Mins(wDivH, wDivH, kMaxWhRatio, mask);
    AscendC::Reg::Adds(tmp, w, kEpsArea, mask);
    AscendC::Reg::Adds(tmp2, h, kEpsArea, mask);
    AscendC::Reg::Mul(area, tmp, tmp2, mask);
}

__simd_callee__ inline void CiouInterEnclose(AscendC::Reg::RegTensor<float>& inter, AscendC::Reg::RegTensor<float>& c2,
                                             AscendC::Reg::RegTensor<float>& rho2, AscendC::Reg::RegTensor<float>& bx1,
                                             AscendC::Reg::RegTensor<float>& by1, AscendC::Reg::RegTensor<float>& bx2,
                                             AscendC::Reg::RegTensor<float>& by2, AscendC::Reg::RegTensor<float>& gx1,
                                             AscendC::Reg::RegTensor<float>& gy1, AscendC::Reg::RegTensor<float>& gx2,
                                             AscendC::Reg::RegTensor<float>& gy2, AscendC::Reg::RegTensor<float>& tmp,
                                             AscendC::Reg::RegTensor<float>& tmp2, AscendC::Reg::MaskReg& mask)
{
    AscendC::Reg::RegTensor<float> interW, interH, cw, ch, dx, dy;
    AscendC::Reg::Min(tmp, bx2, gx2, mask);
    AscendC::Reg::Max(tmp2, bx1, gx1, mask);
    AscendC::Reg::Sub(interW, tmp, tmp2, mask);
    AscendC::Reg::Maxs(interW, interW, 0.0f, mask);
    AscendC::Reg::Min(tmp, by2, gy2, mask);
    AscendC::Reg::Max(tmp2, by1, gy1, mask);
    AscendC::Reg::Sub(interH, tmp, tmp2, mask);
    AscendC::Reg::Adds(interH, interH, kEpsAreaH, mask);
    AscendC::Reg::Maxs(interH, interH, 0.0f, mask);
    AscendC::Reg::Mul(inter, interW, interH, mask);

    AscendC::Reg::Max(tmp, bx2, gx2, mask);
    AscendC::Reg::Min(tmp2, bx1, gx1, mask);
    AscendC::Reg::Sub(cw, tmp, tmp2, mask);
    AscendC::Reg::Max(tmp, by2, gy2, mask);
    AscendC::Reg::Min(tmp2, by1, gy1, mask);
    AscendC::Reg::Sub(ch, tmp, tmp2, mask);
    AscendC::Reg::Mul(tmp, cw, cw, mask);
    AscendC::Reg::Mul(tmp2, ch, ch, mask);
    AscendC::Reg::Add(c2, tmp, tmp2, mask);
    AscendC::Reg::Adds(c2, c2, kEpsArea, mask);

    AscendC::Reg::Add(tmp, gx1, gx2, mask);
    AscendC::Reg::Add(tmp2, bx1, bx2, mask);
    AscendC::Reg::Sub(dx, tmp, tmp2, mask);
    AscendC::Reg::Add(tmp, gy1, gy2, mask);
    AscendC::Reg::Add(tmp2, by1, by2, mask);
    AscendC::Reg::Sub(dy, tmp, tmp2, mask);
    AscendC::Reg::Mul(tmp, dx, dx, mask);
    AscendC::Reg::Mul(tmp2, dy, dy, mask);
    AscendC::Reg::Add(rho2, tmp, tmp2, mask);
    AscendC::Reg::Muls(rho2, rho2, kQuarterF, mask);
}

__simd_callee__ inline void CiouIouAndPenalty(AscendC::Reg::RegTensor<float>& out,
                                              AscendC::Reg::RegTensor<float>& atanDiff,
                                              AscendC::Reg::RegTensor<float>& wDivH1,
                                              AscendC::Reg::RegTensor<float>& wDivH2,
                                              AscendC::Reg::RegTensor<float>& s1, AscendC::Reg::RegTensor<float>& s2,
                                              AscendC::Reg::RegTensor<float>& inter, AscendC::Reg::RegTensor<float>& c2,
                                              AscendC::Reg::RegTensor<float>& rho2, AscendC::Reg::RegTensor<float>& tmp,
                                              AscendC::Reg::MaskReg& mask, uint32_t mode, float alphaEps)
{
    AscendC::Reg::RegTensor<float> a1, a2, v, unionArea, iou, alpha;
    CiouAtan(a2, wDivH2, mask);
    CiouAtan(a1, wDivH1, mask);
    AscendC::Reg::Sub(atanDiff, a2, a1, mask);
    AscendC::Reg::Mul(tmp, atanDiff, atanDiff, mask);
    AscendC::Reg::Muls(v, tmp, kFourOverPi2, mask);

    if (mode == CIOU_TPL_KEY_MODE_IOF) {
        AscendC::Reg::Muls(unionArea, s2, 1.0f, mask);
    } else {
        AscendC::Reg::Add(tmp, s1, s2, mask);
        AscendC::Reg::Sub(unionArea, tmp, inter, mask);
    }
    AscendC::Reg::Div(iou, inter, unionArea, mask);

    // Add eps stepwise: (1.0f + 1e-16f) folds to 1.0f in fp32 and can yield alpha=inf.
    AscendC::Reg::Sub(tmp, v, iou, mask);
    AscendC::Reg::Adds(tmp, tmp, 1.0f, mask);
    AscendC::Reg::Adds(tmp, tmp, alphaEps, mask);
    AscendC::Reg::Div(alpha, v, tmp, mask);
    AscendC::Reg::Div(tmp, rho2, c2, mask);
    AscendC::Reg::Sub(out, iou, tmp, mask);
    AscendC::Reg::Mul(tmp, alpha, v, mask);
    AscendC::Reg::Sub(out, out, tmp, mask);
}

__simd_callee__ inline void CiouComputeOverlap(AscendC::Reg::RegTensor<float>& out,
                                               AscendC::Reg::RegTensor<float>& atanDiff,
                                               AscendC::Reg::RegTensor<float>& bx1, AscendC::Reg::RegTensor<float>& by1,
                                               AscendC::Reg::RegTensor<float>& bx2, AscendC::Reg::RegTensor<float>& by2,
                                               AscendC::Reg::RegTensor<float>& gx1, AscendC::Reg::RegTensor<float>& gy1,
                                               AscendC::Reg::RegTensor<float>& gx2, AscendC::Reg::RegTensor<float>& gy2,
                                               AscendC::Reg::MaskReg& mask, uint32_t mode, float alphaEps)
{
    AscendC::Reg::RegTensor<float> w1, h1, w2, h2, wDivH1, wDivH2, s1, s2, tmp, tmp2, inter, c2, rho2;
    CiouBoxWhArea(w1, h1, wDivH1, s1, bx1, by1, bx2, by2, tmp, tmp2, mask);
    CiouBoxWhArea(w2, h2, wDivH2, s2, gx1, gy1, gx2, gy2, tmp, tmp2, mask);
    CiouInterEnclose(inter, c2, rho2, bx1, by1, bx2, by2, gx1, gy1, gx2, gy2, tmp, tmp2, mask);
    CiouIouAndPenalty(out, atanDiff, wDivH1, wDivH2, s1, s2, inter, c2, rho2, tmp, mask, mode, alphaEps);
}

template <typename T>
__simd_callee__ inline void CiouVfLoadBoxes(AscendC::Reg::RegTensor<float>& inBx, AscendC::Reg::RegTensor<float>& inBy,
                                            AscendC::Reg::RegTensor<float>& inBw, AscendC::Reg::RegTensor<float>& inBh,
                                            AscendC::Reg::RegTensor<float>& inGx, AscendC::Reg::RegTensor<float>& inGy,
                                            AscendC::Reg::RegTensor<float>& inGw, AscendC::Reg::RegTensor<float>& inGh,
                                            __ubuf__ T* bx, __ubuf__ T* by, __ubuf__ T* bw, __ubuf__ T* bh,
                                            __ubuf__ T* gx, __ubuf__ T* gy, __ubuf__ T* gw, __ubuf__ T* gh, int32_t off,
                                            AscendC::Reg::MaskReg& mask)
{
    if constexpr (std::is_same_v<T, half>) {
        CiouLoadBoxF16(inBx, bx, off, mask);
        CiouLoadBoxF16(inBy, by, off, mask);
        CiouLoadBoxF16(inBw, bw, off, mask);
        CiouLoadBoxF16(inBh, bh, off, mask);
        CiouLoadBoxF16(inGx, gx, off, mask);
        CiouLoadBoxF16(inGy, gy, off, mask);
        CiouLoadBoxF16(inGw, gw, off, mask);
        CiouLoadBoxF16(inGh, gh, off, mask);
    } else {
        CiouLoadBoxF32(inBx, bx, off, mask);
        CiouLoadBoxF32(inBy, by, off, mask);
        CiouLoadBoxF32(inBw, bw, off, mask);
        CiouLoadBoxF32(inBh, bh, off, mask);
        CiouLoadBoxF32(inGx, gx, off, mask);
        CiouLoadBoxF32(inGy, gy, off, mask);
        CiouLoadBoxF32(inGw, gw, off, mask);
        CiouLoadBoxF32(inGh, gh, off, mask);
    }
}

template <bool Trans>
__simd_callee__ inline void CiouVfToXyxy(AscendC::Reg::RegTensor<float>& bx1, AscendC::Reg::RegTensor<float>& by1,
                                         AscendC::Reg::RegTensor<float>& bx2, AscendC::Reg::RegTensor<float>& by2,
                                         AscendC::Reg::RegTensor<float>& gx1, AscendC::Reg::RegTensor<float>& gy1,
                                         AscendC::Reg::RegTensor<float>& gx2, AscendC::Reg::RegTensor<float>& gy2,
                                         AscendC::Reg::RegTensor<float>& inBx, AscendC::Reg::RegTensor<float>& inBy,
                                         AscendC::Reg::RegTensor<float>& inBw, AscendC::Reg::RegTensor<float>& inBh,
                                         AscendC::Reg::RegTensor<float>& inGx, AscendC::Reg::RegTensor<float>& inGy,
                                         AscendC::Reg::RegTensor<float>& inGw, AscendC::Reg::RegTensor<float>& inGh,
                                         AscendC::Reg::MaskReg& mask)
{
    if constexpr (Trans) {
        CiouXywhToXyxy(bx1, by1, bx2, by2, inBx, inBy, inBw, inBh, mask);
        CiouXywhToXyxy(gx1, gy1, gx2, gy2, inGx, inGy, inGw, inGh, mask);
    } else {
        CiouCopyXyxy(bx1, by1, bx2, by2, inBx, inBy, inBw, inBh, mask);
        CiouCopyXyxy(gx1, gy1, gx2, gy2, inGx, inGy, inGw, inGh, mask);
    }
}

template <typename T>
__simd_callee__ inline void CiouVfStoreOut(AscendC::Reg::RegTensor<float>& out,
                                           AscendC::Reg::RegTensor<float>& atanDiff, __ubuf__ T* ov, __ubuf__ T* as,
                                           int32_t off, AscendC::Reg::MaskReg& mask)
{
    if constexpr (std::is_same_v<T, half>) {
        AscendC::Reg::Cast<half, float, kCiouCastB32ToB16>((AscendC::Reg::RegTensor<half>&)out, out, mask);
        AscendC::Reg::Cast<half, float, kCiouCastB32ToB16>((AscendC::Reg::RegTensor<half>&)atanDiff, atanDiff, mask);
        AscendC::Reg::StoreAlign<half, AscendC::Reg::StoreDist::DIST_PACK_B32>(
            ov + off, (AscendC::Reg::RegTensor<half>&)out, mask);
        AscendC::Reg::StoreAlign<half, AscendC::Reg::StoreDist::DIST_PACK_B32>(
            as + off, (AscendC::Reg::RegTensor<half>&)atanDiff, mask);
    } else {
        AscendC::Reg::StoreAlign<float>(ov + off, out, mask);
        AscendC::Reg::StoreAlign<float>(as + off, atanDiff, mask);
    }
}

template <typename T, bool Trans, uint32_t Mode>
__simd_vf__ inline void CIoURegbaseVF(__ubuf__ T* outPtr, __ubuf__ T* inPtr, uint32_t totalElems, uint16_t repeatTime,
                                      uint32_t tileN)
{
    constexpr uint32_t VL_F = AscendC::GetVecLen() / sizeof(float);
    constexpr int32_t kChBx = 0;
    constexpr int32_t kChBy = 1;
    constexpr int32_t kChBw = 2;
    constexpr int32_t kChBh = 3;
    constexpr int32_t kChGx = 4;
    constexpr int32_t kChGy = 5;
    constexpr int32_t kChGw = 6;
    constexpr int32_t kChGh = 7;
    constexpr int32_t kChOverlap = 0;
    constexpr int32_t kChAtanSub = 1;
    __ubuf__ T* bx = inPtr + kChBx * tileN;
    __ubuf__ T* by = inPtr + kChBy * tileN;
    __ubuf__ T* bw = inPtr + kChBw * tileN;
    __ubuf__ T* bh = inPtr + kChBh * tileN;
    __ubuf__ T* gx = inPtr + kChGx * tileN;
    __ubuf__ T* gy = inPtr + kChGy * tileN;
    __ubuf__ T* gw = inPtr + kChGw * tileN;
    __ubuf__ T* gh = inPtr + kChGh * tileN;
    __ubuf__ T* ov = outPtr + kChOverlap * tileN;
    __ubuf__ T* as = outPtr + kChAtanSub * tileN;
    const float alphaEps = (sizeof(T) == sizeof(half)) ? kEpsAlphaFp16 : kEpsAlphaFp32;

    // UpdateMask takes uint32_t& and consumes/zeros the count in-place; pass remaining directly
    // (same pattern as bounding_box_decode / check_valid). Do NOT subtract a separate procCount.
    uint32_t remaining = totalElems;
    for (uint16_t i = 0; i < repeatTime; ++i) {
        int32_t off = static_cast<int32_t>(i) * static_cast<int32_t>(VL_F);
        AscendC::Reg::MaskReg mask = AscendC::Reg::UpdateMask<float>(remaining);

        AscendC::Reg::RegTensor<float> inBx, inBy, inBw, inBh, inGx, inGy, inGw, inGh;
        CiouVfLoadBoxes(inBx, inBy, inBw, inBh, inGx, inGy, inGw, inGh, bx, by, bw, bh, gx, gy, gw, gh, off, mask);

        AscendC::Reg::RegTensor<float> bx1, by1, bx2, by2, gx1, gy1, gx2, gy2;
        CiouVfToXyxy<Trans>(bx1, by1, bx2, by2, gx1, gy1, gx2, gy2, inBx, inBy, inBw, inBh, inGx, inGy, inGw, inGh,
                            mask);

        AscendC::Reg::RegTensor<float> out, atanDiff;
        CiouComputeOverlap(out, atanDiff, bx1, by1, bx2, by2, gx1, gy1, gx2, gy2, mask, Mode, alphaEps);
        CiouVfStoreOut(out, atanDiff, ov, as, off, mask);
    }
}

template <typename T, bool Trans, uint32_t Mode>
class CIoURegbaseKernel {
public:
    __aicore__ inline CIoURegbaseKernel() {}

    __aicore__ inline void Init(GM_ADDR bboxes, GM_ADDR gtboxes, GM_ADDR overlap, GM_ADDR atanSub,
                                const CIoUTilingData* td)
    {
        td_ = td;
        gmBboxes_.SetGlobalBuffer((__gm__ T*)bboxes);
        gmGtboxes_.SetGlobalBuffer((__gm__ T*)gtboxes);
        gmOverlap_.SetGlobalBuffer((__gm__ T*)overlap);
        gmAtanSub_.SetGlobalBuffer((__gm__ T*)atanSub);
        if (td_->totalNum <= 0 || td_->numTiles <= 0) {
            return;
        }
        for (int64_t i = 0; i < kPhysNodes; ++i) {
            pipe_.InitBuffer(buf_[i], static_cast<uint32_t>(td_->perBufBytes));
        }
    }

    __aicore__ inline void Process()
    {
        if (td_->totalNum <= 0 || td_->numTiles <= 0) {
            return;
        }
        const int64_t blockIdx = AscendC::GetBlockIdx();
        int64_t start = 0;
        int64_t end = 0;
        GetCoreRange(blockIdx, td_->numCores, td_->tilesMain, td_->coresTail, start, end);

        for (int64_t tileIdx = start; tileIdx < end; ++tileIdx) {
            bool isTail = (tileIdx == td_->numTiles - 1);
            int64_t rowCount = isTail ? td_->tileNTail : td_->tileN;
            int64_t rowBegin = tileIdx * td_->tileN;
            uint8_t eid = static_cast<uint8_t>(tileIdx % kPingPongDepth);

            // Ping-pong: in uses buf_[eid], out uses two halves of buf_[kOutBufIdx].
            // Wait previous same-eid iteration before reuse (depth == kPingPongDepth).
            if (tileIdx - start >= kPingPongDepth) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eid);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eid);
            }

            CopyInTile(rowBegin, rowCount, eid);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eid);

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eid);
            ComputeTile(rowCount, eid);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eid);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eid);

            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eid);
            CopyOutTile(rowBegin, rowCount, eid);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eid);
        }
    }

private:
    __aicore__ inline void GetCoreRange(int64_t blockIdx, int64_t numCores, int64_t tilesMain, int64_t coresTail,
                                        int64_t& start, int64_t& end) const
    {
        if (blockIdx < 0 || blockIdx >= numCores || numCores <= 0) {
            start = 0;
            end = 0;
            return;
        }
        // Same schedule as check_valid: first coresTail cores get (tilesMain+1) tiles.
        const int64_t tilesThisCore = tilesMain + ((blockIdx < coresTail) ? 1 : 0);
        if (blockIdx < coresTail) {
            start = blockIdx * (tilesMain + 1);
        } else {
            start = coresTail * (tilesMain + 1) + (blockIdx - coresTail) * tilesMain;
        }
        end = start + tilesThisCore;
        if (end > td_->numTiles) {
            end = td_->numTiles;
        }
        if (start > end) {
            start = end;
        }
    }

    __aicore__ inline void CopyInTile(int64_t rowBegin, int64_t rowCount, uint8_t eid)
    {
        // GM layout [4, N]: each channel is contiguous along N.
        const int64_t nAll = static_cast<int64_t>(td_->totalNum);
        AscendC::DataCopyExtParams params(1, static_cast<uint32_t>(rowCount * sizeof(T)), 0, 0, 0);
        AscendC::DataCopyPadExtParams<T> pad(false, 0, 0, 0);
        const uint32_t cap = static_cast<uint32_t>(td_->tileN);
        LocalTensor<T> in = buf_[eid].Get<T>();
        for (int32_t c = 0; c < kBboxCh; ++c) {
            AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(
                in[static_cast<uint32_t>(c) * cap],
                gmBboxes_[static_cast<uint64_t>(c) * static_cast<uint64_t>(nAll) + static_cast<uint64_t>(rowBegin)],
                params, pad);
        }
        for (int32_t c = 0; c < kBboxCh; ++c) {
            AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(
                in[static_cast<uint32_t>(kBboxCh + c) * cap],
                gmGtboxes_[static_cast<uint64_t>(c) * static_cast<uint64_t>(nAll) + static_cast<uint64_t>(rowBegin)],
                params, pad);
        }
    }

    __aicore__ inline void ComputeTile(int64_t rowCount, uint8_t eid)
    {
        constexpr uint32_t VL_F = AscendC::GetVecLen() / sizeof(float);
        uint32_t totalElems = static_cast<uint32_t>(rowCount);
        uint16_t repeatTime = static_cast<uint16_t>((totalElems + VL_F - 1) / VL_F);
        uint32_t tileN = static_cast<uint32_t>(td_->tileN);
        __ubuf__ T* inPtr = (__ubuf__ T*)buf_[eid].Get<T>().GetPhyAddr();
        LocalTensor<T> outAll = buf_[kOutBufIdx].Get<T>();
        __ubuf__ T* outPtr = (__ubuf__ T*)outAll.GetPhyAddr() + static_cast<uint32_t>(eid) * (kOutCh * tileN);
        asc_vf_call<CIoURegbaseVF<T, Trans, Mode>>(outPtr, inPtr, totalElems, repeatTime, tileN);
    }

    __aicore__ inline void CopyOutTile(int64_t rowBegin, int64_t rowCount, uint8_t eid)
    {
        AscendC::DataCopyExtParams params(1, static_cast<uint32_t>(rowCount * sizeof(T)), 0, 0, 0);
        const uint32_t cap = static_cast<uint32_t>(td_->tileN);
        LocalTensor<T> outAll = buf_[kOutBufIdx].Get<T>();
        const uint32_t halfOff = static_cast<uint32_t>(eid) * (kOutCh * cap);
        AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(gmOverlap_[static_cast<uint64_t>(rowBegin)],
                                                               outAll[halfOff + 0 * cap], params);
        AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(gmAtanSub_[static_cast<uint64_t>(rowBegin)],
                                                               outAll[halfOff + 1 * cap], params);
    }

    AscendC::TPipe pipe_;
    const CIoUTilingData* td_;
    AscendC::GlobalTensor<T> gmBboxes_;
    AscendC::GlobalTensor<T> gmGtboxes_;
    AscendC::GlobalTensor<T> gmOverlap_;
    AscendC::GlobalTensor<T> gmAtanSub_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];
};

template <typename T, bool Trans, uint32_t Mode>
__aicore__ inline void ProcessRegbase(GM_ADDR bboxes, GM_ADDR gtboxes, GM_ADDR overlap, GM_ADDR atanSub,
                                      GM_ADDR /*workspace*/, const CIoUTilingData* tilingData)
{
    CIoURegbaseKernel<T, Trans, Mode> kernel;
    kernel.Init(bboxes, gtboxes, overlap, atanSub, tilingData);
    kernel.Process();
}

} // namespace NsCIoU

#endif // CIOU_REGBASE_H_
