/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "c_io_u.h"

namespace {

__global__ __aicore__ void CIoUKernelFp32Ut(GM_ADDR bboxes, GM_ADDR gtboxes, GM_ADDR overlap, GM_ADDR atanSub,
                                            GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    NsCIoU::CIoU<float> op;
    op.Init(bboxes, gtboxes, overlap, atanSub, reinterpret_cast<const CIoUTilingData*>(tiling), &pipe);
    op.Process();
}

__global__ __aicore__ void CIoUKernelFp16Ut(GM_ADDR bboxes, GM_ADDR gtboxes, GM_ADDR overlap, GM_ADDR atanSub,
                                            GM_ADDR tiling)
{
    AscendC::TPipe pipe;
    NsCIoU::CIoU<half> op;
    op.Init(bboxes, gtboxes, overlap, atanSub, reinterpret_cast<const CIoUTilingData*>(tiling), &pipe);
    op.Process();
}

uint16_t Fp32ToFp16(float f)
{
    uint32_t x = 0U;
    std::memcpy(&x, &f, 4U);
    const uint32_t sign = (x >> 31U) & 0x1U;
    const int32_t exp = static_cast<int32_t>((x >> 23U) & 0xffU) - 127 + 15;
    uint32_t mant = x & 0x7fffffU;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign << 15U);
        }
        mant |= 0x800000U;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t sub = mant >> shift;
        const uint32_t rem = mant & ((1U << shift) - 1U);
        const uint32_t halfV = 1U << (shift - 1U);
        return static_cast<uint16_t>((sign << 15U) + sub + ((rem > halfV || (rem == halfV && (sub & 1U))) ? 1U : 0U));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>((sign << 15U) | (0x1fU << 10U));
    }
    const uint32_t rem = mant & 0x1fffU;
    mant >>= 13U;
    if (rem > 0x1000U || (rem == 0x1000U && (mant & 1U))) {
        mant += 1U;
        if (mant == 0x400U) {
            return static_cast<uint16_t>((sign << 15U) | (((exp + 1) & 0x1fU) << 10U));
        }
    }
    return static_cast<uint16_t>((sign << 15U) | (static_cast<uint32_t>(exp) << 10U) | mant);
}

float Fp16ToFp32(uint16_t h)
{
    const uint32_t sign = (h >> 15U) & 0x1U;
    const uint32_t exp = (h >> 10U) & 0x1fU;
    const uint32_t mant = h & 0x3ffU;
    if (exp == 0U) {
        if (mant == 0U) {
            return sign ? -0.0f : 0.0f;
        }
        const float v = std::ldexp(static_cast<float>(mant), -24);
        return sign ? -v : v;
    }
    if (exp == 31U) {
        const uint32_t x = (sign << 31U) | (0xffU << 23U) | (mant ? (1U << 22U) : 0U);
        float f = 0.0f;
        std::memcpy(&f, &x, 4U);
        return f;
    }
    const uint32_t x = (sign << 31U) | ((exp - 15U + 127U) << 23U) | (mant << 13U);
    float f = 0.0f;
    std::memcpy(&f, &x, 4U);
    return f;
}

void ReferenceCIoU(const std::vector<float>& bb, const std::vector<float>& gb, uint32_t n, bool trans, int modeId,
                   bool atanSubFlag, std::vector<float>& overlap, std::vector<float>& atanSub)
{
    constexpr float kEps = 1e-7f;
    constexpr float kFourOverPiSq = 0.4052847345693511f;
    overlap.assign(n, 0.0f);
    atanSub.assign(n, 0.0f);
    for (uint32_t i = 0U; i < n; ++i) {
        const float a0 = bb[0U * n + i];
        const float a1 = bb[1U * n + i];
        const float a2 = bb[2U * n + i];
        const float a3 = bb[3U * n + i];
        const float b0 = gb[0U * n + i];
        const float b1 = gb[1U * n + i];
        const float b2 = gb[2U * n + i];
        const float b3 = gb[3U * n + i];
        float bx1, by1, bx2, by2, gx1, gy1, gx2, gy2, bw, bh, gw, gh;
        if (trans) {
            bw = std::max(0.0f, a2);
            bh = std::max(0.0f, a3);
            gw = std::max(0.0f, b2);
            gh = std::max(0.0f, b3);
            bx1 = a0 - bw * 0.5f;
            bx2 = a0 + bw * 0.5f;
            by1 = a1 - bh * 0.5f;
            by2 = a1 + bh * 0.5f;
            gx1 = b0 - gw * 0.5f;
            gx2 = b0 + gw * 0.5f;
            gy1 = b1 - gh * 0.5f;
            gy2 = b1 + gh * 0.5f;
        } else {
            bx1 = a0;
            by1 = a1;
            bx2 = a2;
            by2 = a3;
            gx1 = b0;
            gy1 = b1;
            gx2 = b2;
            gy2 = b3;
            bw = std::max(0.0f, bx2 - bx1);
            bh = std::max(0.0f, by2 - by1);
            gw = std::max(0.0f, gx2 - gx1);
            gh = std::max(0.0f, gy2 - gy1);
        }
        const float iw = std::max(0.0f, std::min(bx2, gx2) - std::max(bx1, gx1));
        const float ih = std::max(0.0f, std::min(by2, gy2) - std::max(by1, gy1));
        const float inter = iw * ih;
        const float ab = bw * bh;
        const float ag = gw * gh;
        const float unionDenom = std::max(ab + ag - inter + kEps, 1e-4f);
        const float iou = inter / unionDenom;
        const float denom = (modeId == 0) ? unionDenom : std::max(ag + kEps, 1e-4f);
        const float baseOv = inter / denom;
        const float cdx = 0.5f * (bx1 + bx2 - gx1 - gx2);
        const float cdy = 0.5f * (by1 + by2 - gy1 - gy2);
        const float cdist = cdx * cdx + cdy * cdy;
        const float ew = std::max(bx2, gx2) - std::min(bx1, gx1);
        const float eh = std::max(by2, gy2) - std::min(by1, gy1);
        const float ediag = std::max(ew * ew + eh * eh + kEps, 1e-4f);
        if (atanSubFlag) {
            const float d = std::atan(bw / std::max(bh + kEps, 1e-4f)) - std::atan(gw / std::max(gh + kEps, 1e-4f));
            atanSub[i] = d;
            float out = baseOv - cdist / ediag;
            if (modeId == 0) {
                const float v = d * d * kFourOverPiSq;
                out -= (v / std::max(1.0f + v - iou, 1e-4f)) * v;
            }
            overlap[i] = out;
        } else {
            atanSub[i] = 0.0f;
            overlap[i] = baseOv - cdist / ediag;
        }
    }
}

CIoUTilingData MakeTiling(uint32_t n, uint32_t elemBytes, uint32_t reqCores, bool trans, int modeId, bool atanSubFlag)
{
    CIoUTilingData td{};
    td.totalN = n;
    td.tileN = 512U;
    td.alignElem = 32U / elemBytes;
    td.usedCoreNum = 1U;
    td.trans = trans ? 1 : 0;
    td.modeId = modeId;
    td.atanSubFlag = atanSubFlag ? 1 : 0;
    td.eps = 1e-7f;
    const uint32_t chunks = n / td.alignElem;
    td.tailN = n % td.alignElem;
    if (n == 0U) {
        td.tailN = 0U;
    } else if (chunks == 0U) {
        td.basePerCore = n;
        td.tailN = 0U;
    } else {
        td.usedCoreNum = (chunks < reqCores) ? chunks : reqCores;
        td.basePerCore = (chunks / td.usedCoreNum) * td.alignElem;
        td.pivot = chunks % td.usedCoreNum;
    }
    return td;
}

void MakeBoxes(uint32_t n, bool isFp16, bool trans, int dist, std::vector<float>& bb, std::vector<float>& gb)
{
    bb.assign(4U * n, 0.0f);
    gb.assign(4U * n, 0.0f);
    std::mt19937 rng(2026U + n * 13U + (trans ? 7U : 0U) + static_cast<uint32_t>(dist));
    std::uniform_real_distribution<float> u(0.0f, isFp16 ? 32.0f : 128.0f);
    for (uint32_t i = 0U; i < n; ++i) {
        if (dist == 1) {
            const float x = u(rng);
            const float y = u(rng);
            const float w = 1.0f + u(rng) * 0.25f;
            const float h = 1.0f + u(rng) * 0.25f;
            bb[0U * n + i] = x;
            bb[1U * n + i] = y;
            bb[2U * n + i] = trans ? w : x + w;
            bb[3U * n + i] = trans ? h : y + h;
            gb[0U * n + i] = bb[0U * n + i];
            gb[1U * n + i] = bb[1U * n + i];
            gb[2U * n + i] = bb[2U * n + i];
            gb[3U * n + i] = bb[3U * n + i];
        } else if (dist == 2) {
            if (i % 3U == 0U) {
                bb[0U * n + i] = 10.0f;
                bb[1U * n + i] = 10.0f;
                bb[2U * n + i] = 2.0f;
                bb[3U * n + i] = 2.0f;
                gb[0U * n + i] = 5.0f;
                gb[1U * n + i] = 5.0f;
                gb[2U * n + i] = 1.0f;
                gb[3U * n + i] = 1.0f;
            } else if (i % 3U == 1U) {
                bb[0U * n + i] = 5.0f;
                bb[1U * n + i] = 5.0f;
                bb[2U * n + i] = 5.0f;
                bb[3U * n + i] = 5.0f;
                gb[0U * n + i] = 5.0f;
                gb[1U * n + i] = 5.0f;
                gb[2U * n + i] = 5.0f;
                gb[3U * n + i] = 5.0f;
            } else {
                bb[0U * n + i] = 0.0f;
                bb[1U * n + i] = 0.0f;
                bb[2U * n + i] = 4.0f;
                bb[3U * n + i] = 4.0f;
                gb[0U * n + i] = 20.0f;
                gb[1U * n + i] = 20.0f;
                gb[2U * n + i] = 28.0f;
                gb[3U * n + i] = 28.0f;
            }
        } else if (trans) {
            bb[0U * n + i] = u(rng);
            bb[1U * n + i] = u(rng);
            bb[2U * n + i] = 1.0f + u(rng) * 0.5f;
            bb[3U * n + i] = 1.0f + u(rng) * 0.5f;
            gb[0U * n + i] = u(rng);
            gb[1U * n + i] = u(rng);
            gb[2U * n + i] = 1.0f + u(rng) * 0.5f;
            gb[3U * n + i] = 1.0f + u(rng) * 0.5f;
        } else {
            float x1 = u(rng);
            float x2 = u(rng);
            if (x2 < x1) {
                std::swap(x1, x2);
            }
            float y1 = u(rng);
            float y2 = u(rng);
            if (y2 < y1) {
                std::swap(y1, y2);
            }
            bb[0U * n + i] = x1;
            bb[1U * n + i] = y1;
            bb[2U * n + i] = x2 + 0.5f;
            bb[3U * n + i] = y2 + 0.5f;
            x1 = u(rng);
            x2 = u(rng);
            if (x2 < x1) {
                std::swap(x1, x2);
            }
            y1 = u(rng);
            y2 = u(rng);
            if (y2 < y1) {
                std::swap(y1, y2);
            }
            gb[0U * n + i] = x1;
            gb[1U * n + i] = y1;
            gb[2U * n + i] = x2 + 0.5f;
            gb[3U * n + i] = y2 + 0.5f;
        }
    }
}

void RunAndCheck(uint32_t n, bool isFp16, uint32_t reqCores, bool trans, int modeId, bool atanSubFlag, int dist = 0,
                 uint32_t overrideCoreNum = 0U, uint32_t overrideTileN = 0U)
{
    std::vector<float> bb;
    std::vector<float> gb;
    MakeBoxes(n, isFp16, trans, dist, bb, gb);

    const uint32_t elemBytes = isFp16 ? 2U : 4U;
    std::vector<uint16_t> bbH(4U * n, 0U);
    std::vector<uint16_t> gbH(4U * n, 0U);
    if (isFp16) {
        for (uint32_t i = 0U; i < 4U * n; ++i) {
            bbH[i] = Fp32ToFp16(bb[i]);
            bb[i] = Fp16ToFp32(bbH[i]);
            gbH[i] = Fp32ToFp16(gb[i]);
            gb[i] = Fp16ToFp32(gbH[i]);
        }
    }
    std::vector<float> refO;
    std::vector<float> refA;
    ReferenceCIoU(bb, gb, n, trans, modeId, atanSubFlag, refO, refA);

    CIoUTilingData td = MakeTiling(n, elemBytes, reqCores, trans, modeId, atanSubFlag);
    const uint32_t launchCores = td.usedCoreNum;
    if (overrideCoreNum == 1U) {
        td.usedCoreNum = 0U;
    }
    if (overrideTileN == 1U) {
        td.tileN = 0U;
    }
    const bool expectNoOp = (n == 0U) || (overrideCoreNum == 1U) || (overrideTileN == 1U);

    const size_t inBytes = std::max<size_t>(4U * n * elemBytes, 32U);
    const size_t outDataBytes = n * elemBytes;
    const size_t outAllocBytes = std::max<size_t>(((outDataBytes + 64U + 31U) & ~size_t(31U)), 64U);

    uint8_t* bbGm = static_cast<uint8_t*>(AscendC::GmAlloc(inBytes));
    uint8_t* gbGm = static_cast<uint8_t*>(AscendC::GmAlloc(inBytes));
    uint8_t* ovGm = static_cast<uint8_t*>(AscendC::GmAlloc(outAllocBytes));
    uint8_t* atGm = static_cast<uint8_t*>(AscendC::GmAlloc(outAllocBytes));
    uint8_t* tdGm = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(CIoUTilingData)));
    ASSERT_NE(bbGm, nullptr);
    ASSERT_NE(gbGm, nullptr);
    ASSERT_NE(ovGm, nullptr);
    ASSERT_NE(atGm, nullptr);
    ASSERT_NE(tdGm, nullptr);

    std::memset(bbGm, 0, inBytes);
    std::memset(gbGm, 0, inBytes);
    std::memset(ovGm, 0xA5, outAllocBytes);
    std::memset(atGm, 0xA5, outAllocBytes);
    if (n > 0U) {
        if (isFp16) {
            std::memcpy(bbGm, bbH.data(), 4U * n * sizeof(uint16_t));
            std::memcpy(gbGm, gbH.data(), 4U * n * sizeof(uint16_t));
        } else {
            std::memcpy(bbGm, bb.data(), 4U * n * sizeof(float));
            std::memcpy(gbGm, gb.data(), 4U * n * sizeof(float));
        }
    }
    std::memcpy(tdGm, &td, sizeof(td));

    if (isFp16) {
        ICPU_RUN_KF(CIoUKernelFp16Ut, launchCores, bbGm, gbGm, ovGm, atGm, tdGm);
    } else {
        ICPU_RUN_KF(CIoUKernelFp32Ut, launchCores, bbGm, gbGm, ovGm, atGm, tdGm);
    }

    if (expectNoOp) {
        for (size_t i = 0U; i < outAllocBytes; ++i) {
            EXPECT_EQ(ovGm[i], 0xA5U);
            EXPECT_EQ(atGm[i], 0xA5U);
        }
    } else {
        for (size_t i = outDataBytes; i < outAllocBytes; ++i) {
            EXPECT_EQ(ovGm[i], 0xA5U);
            EXPECT_EQ(atGm[i], 0xA5U);
        }
        const float tolO = isFp16 ? 5e-2f : 5e-5f;
        const float tolA = isFp16 ? 5e-2f : 2e-4f;
        for (uint32_t i = 0U; i < n; ++i) {
            float ov = 0.0f;
            float av = 0.0f;
            if (isFp16) {
                uint16_t oh = 0U;
                uint16_t ah = 0U;
                std::memcpy(&oh, ovGm + i * 2U, 2U);
                std::memcpy(&ah, atGm + i * 2U, 2U);
                ov = Fp16ToFp32(oh);
                av = Fp16ToFp32(ah);
            } else {
                std::memcpy(&ov, ovGm + i * 4U, 4U);
                std::memcpy(&av, atGm + i * 4U, 4U);
            }
            ASSERT_TRUE(std::isfinite(ov));
            ASSERT_TRUE(std::isfinite(av));
            EXPECT_NEAR(ov, refO[i], tolO) << "n=" << n << " i=" << i;
            EXPECT_NEAR(av, refA[i], tolA) << "n=" << n << " i=" << i;
        }
    }

    AscendC::GmFree(bbGm);
    AscendC::GmFree(gbGm);
    AscendC::GmFree(ovGm);
    AscendC::GmFree(atGm);
    AscendC::GmFree(tdGm);
}

} // namespace

TEST(CIoUKernelTest, Fp32UnalignedAndMultiCoreMatchReference)
{
    for (const uint32_t n : {1U, 3U, 7U, 8U, 9U, 15U, 17U}) {
        RunAndCheck(n, false, 4U, false, 0, true);
    }
}

TEST(CIoUKernelTest, Fp32MultiTileModesAndAtanOffMatchReference)
{
    RunAndCheck(520U, false, 1U, false, 0, true);
    RunAndCheck(520U, false, 2U, true, 1, true);
    RunAndCheck(129U, false, 4U, false, 0, false);
}

TEST(CIoUKernelTest, Fp16UnalignedMultiTileAndModesMatchReference)
{
    for (const uint32_t n : {1U, 7U, 15U, 17U}) {
        RunAndCheck(n, true, 4U, false, 0, true);
    }
    RunAndCheck(520U, true, 1U, true, 0, true);
    RunAndCheck(65U, true, 4U, false, 1, false);
}

TEST(CIoUKernelTest, IdenticalAndDegenerateBoxesAreFiniteAndMatchReference)
{
    RunAndCheck(33U, false, 2U, false, 0, true, 1);
    RunAndCheck(33U, false, 2U, false, 0, true, 2);
    RunAndCheck(33U, true, 2U, false, 0, true, 2);
}

TEST(CIoUKernelTest, EmptyAndInvalidTilingAreSafeNoOps)
{
    RunAndCheck(0U, false, 1U, false, 0, true);
    RunAndCheck(16U, false, 1U, false, 0, true, 0, 1U, 0U);
    RunAndCheck(16U, false, 1U, false, 0, true, 0, 0U, 1U);
}
