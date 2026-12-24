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
 * \file grid_sample_simd.h
 * \brief Ascend5162A (DAV_5162) Vector kernel of GridSample (TilingKey 50000..51110). The platform has no SIMT, so the
 * single core walks the output pixels serially and vectorizes the channel dimension; fp16/bf16 samples are widened to
 * fp32 before any arithmetic and the fp32 result is rounded once on output.
 */

#ifndef GRID_SAMPLE_SIMD_H_
#define GRID_SAMPLE_SIMD_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"

// Forbid the compiler to fuse the separate mul/add back into FMA, keeping the Ascend950 roundings.
#pragma clang fp contract(off)

namespace GridSample {
using namespace AscendC;
using AscendC::Reg::RegTensor;

constexpr int32_t SIMD_INTERP_BILINEAR = 0;
constexpr int32_t SIMD_INTERP_NEAREST = 1;
constexpr int32_t SIMD_INTERP_BICUBIC = 2;

constexpr int32_t SIMD_PADDING_ZEROS = 0;
constexpr int32_t SIMD_PADDING_BORDER = 1;
constexpr int32_t SIMD_PADDING_REFLECTION = 2;

constexpr int32_t SIMD_TAP_NEAREST = 1;
constexpr int32_t SIMD_TAP_BILINEAR_2D = 4;
constexpr int32_t SIMD_TAP_BILINEAR_3D = 8;
constexpr int32_t SIMD_TAP_BICUBIC = 16;
constexpr int32_t SIMD_BICUBIC_TAPS_PER_AXIS = 4;

constexpr int32_t SIMD_GRID_SLOT_BYTES = 32;
// DataCopyPad moves at most 4095 blocks per call; one pixel is split into channel tiles of at most this size.
constexpr int32_t SIMD_MAX_CHAN_PER_TILE = 1024;
// Sentinel returned by ComputeSourceIndex* for NaN/Inf coordinates: outside every image.
constexpr float SIMD_FAULT_COORD = -100.0f;

union FloatBits {
    uint32_t u;
    float f;
};

__aicore__ inline bool IsNan(float x)
{
    FloatBits c;
    c.f = x;
    return (c.u & 0x7FFFFFFFU) > 0x7F800000U;
}

__aicore__ inline bool IsNanOrInf(float x)
{
    FloatBits c;
    c.f = x;
    return (c.u & 0x7FFFFFFFU) >= 0x7F800000U;
}

__aicore__ inline float FAbs(float x)
{
    FloatBits c;
    c.f = x;
    c.u &= 0x7FFFFFFFU;
    return c.f;
}

__aicore__ inline int32_t FloorToInt(float x)
{
    int32_t t = static_cast<int32_t>(x);
    if (x < 0.0f && static_cast<float>(t) != x) {
        --t;
    }
    return t;
}

__aicore__ inline float FloorFloat(float x)
{
    if (IsNan(x) || x >= 8388608.0f || x <= -8388608.0f) {
        return x;
    }
    if (x == 0.0f) {
        return x;
    }
    return static_cast<float>(FloorToInt(x));
}

__aicore__ inline int32_t BankerRoundToInt(float x)
{
    const int32_t floorInt = FloorToInt(x);
    const float frac = x - static_cast<float>(floorInt);
    if (frac < 0.5f) {
        return floorInt;
    }
    if (frac > 0.5f) {
        return floorInt + 1;
    }
    return ((floorInt & 1) == 0) ? floorInt : floorInt + 1;
}

__aicore__ inline float HalfToFloat(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp = (h >> 10) & 0x1FU;
    const uint32_t frac = h & 0x3FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            int32_t shift = 0;
            uint32_t f = frac;
            while ((f & 0x400U) == 0) {
                f <<= 1;
                ++shift;
            }
            bits = sign | (static_cast<uint32_t>(113 - shift) << 23) | ((f & 0x3FFU) << 13);
        }
    } else if (exp == 0x1FU) {
        bits = sign | 0x7F800000U | (frac << 13);
    } else {
        bits = sign | ((exp - 15U + 127U) << 23) | (frac << 13);
    }
    FloatBits c;
    c.u = bits;
    return c.f;
}

__aicore__ inline float Bfloat16ToFloat(uint16_t b)
{
    FloatBits c;
    c.u = static_cast<uint32_t>(b) << 16;
    return c.f;
}

__aicore__ inline float UnnormalizeBilinear(float coord, int32_t size, int32_t alignCorners)
{
    if (alignCorners != 0) {
        return (coord + 1.0f) / 2.0f * static_cast<float>(size - 1);
    }
    return ((coord + 1.0f) * static_cast<float>(size) - 1.0f) / 2.0f;
}

__aicore__ inline float ClipCoordinates(float coord, int32_t size)
{
    coord = (coord < 0.0f) ? 0.0f : coord;
    coord = (coord > static_cast<float>(size - 1)) ? static_cast<float>(size) - 1.0f : coord;
    if (IsNan(coord) || IsNanOrInf(coord)) {
        return 0.0f;
    }
    return coord;
}

__aicore__ inline float ReflectCoordinates(float coord, float low, float span)
{
    if (span == 0.0f) {
        return 0.0f;
    }
    const float absIn = FAbs(coord - low);
    const float flips = FloorFloat(absIn / span);
    const float extra = absIn - flips * span;
    const float parity = flips - 2.0f * FloorFloat(flips * 0.5f);
    const float result = (parity == 0.0f) ? extra : span - extra;
    return result + low;
}

__aicore__ inline float ReflectCoordinate(float coord, int32_t size, int32_t alignCorners)
{
    if (alignCorners != 0) {
        return ReflectCoordinates(coord, 0.0f, static_cast<float>(size - 1));
    }
    return ReflectCoordinates(coord, -0.5f, static_cast<float>(size));
}

__aicore__ inline float ComputeSourceIndexBilinear(float coord, int32_t size, int32_t paddingMode, int32_t alignCorners)
{
    coord = UnnormalizeBilinear(coord, size, alignCorners);
    if (paddingMode == SIMD_PADDING_BORDER) {
        coord = ClipCoordinates(coord, size);
    } else if (paddingMode == SIMD_PADDING_REFLECTION) {
        coord = ClipCoordinates(ReflectCoordinate(coord, size, alignCorners), size);
    }
    if (IsNanOrInf(coord)) {
        return SIMD_FAULT_COORD;
    }
    return coord;
}

__aicore__ inline float UnnormalizeVector(float coord, int32_t size, int32_t alignCorners)
{
    if (alignCorners != 0) {
        return (coord + 1.0f) * (0.5f * static_cast<float>(size - 1));
    }
    return (coord + 1.0f) * (0.5f * static_cast<float>(size)) - 0.5f;
}

__aicore__ inline float ComputeSourceIndexNearest(float coord, int32_t size, int32_t paddingMode, int32_t alignCorners)
{
    coord = UnnormalizeVector(coord, size, alignCorners);
    if (paddingMode == SIMD_PADDING_BORDER || paddingMode == SIMD_PADDING_REFLECTION) {
        if (paddingMode == SIMD_PADDING_REFLECTION) {
            coord = ReflectCoordinate(coord, size, alignCorners);
        }
        if (IsNan(coord)) {
            coord = 0.0f;
        }
        coord = (coord < 0.0f) ? 0.0f : coord;
        coord = (coord > static_cast<float>(size - 1)) ? static_cast<float>(size) - 1.0f : coord;
    }
    if (IsNanOrInf(coord)) {
        return SIMD_FAULT_COORD;
    }
    return coord;
}

__aicore__ inline int32_t TapIndexClip(float coord, int32_t size)
{
    if (IsNanOrInf(coord)) {
        coord = 0.0f;
    }
    if (coord <= 0.0f) {
        return 0;
    }
    if (coord >= static_cast<float>(size - 1)) {
        return size - 1;
    }
    return FloorToInt(coord);
}

__aicore__ inline int32_t TapIndexReflect(float coord, int32_t size, int32_t alignCorners)
{
    return TapIndexClip(ReflectCoordinate(coord, size, alignCorners), size);
}

__aicore__ inline bool TapIndexZeros(float coord, int32_t size, int32_t& index)
{
    const bool inBounds = (coord >= 0.0f) && (coord <= static_cast<float>(size - 1));
    index = inBounds ? FloorToInt(coord) : 0;
    return inBounds;
}

__aicore__ inline float CubicConvolution1(float x)
{
    const float alpha = 2.0f - 0.75f;
    const float beta = 0.75f - 3.0f;
    float coeff = x * alpha;
    coeff = coeff + beta;
    coeff = coeff * x;
    coeff = coeff * x;
    return coeff + 1.0f;
}

__aicore__ inline float CubicConvolution2(float x)
{
    const float alpha = 0.75f * 5.0f;
    const float beta = -0.75f * 8.0f;
    const float gamma = 0.75f * 4.0f;
    float coeff = x * (-0.75f);
    coeff = coeff + alpha;
    coeff = coeff * x;
    coeff = coeff + beta;
    coeff = coeff * x;
    return coeff + gamma;
}

template <typename T, int32_t INTERP, bool IS_3D>
class GridSampleSimd {
public:
    __aicore__ inline GridSampleSimd() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR grid, GM_ADDR y, GM_ADDR workspace,
                                const GridSampleTilingData* tilingData, TPipe* pipe);

    __aicore__ inline void Process();

private:
    constexpr static int32_t TAP_NUM = (INTERP == SIMD_INTERP_BICUBIC) ?
                                           SIMD_TAP_BICUBIC :
                                           ((INTERP == SIMD_INTERP_BILINEAR) ?
                                                (IS_3D ? SIMD_TAP_BILINEAR_3D : SIMD_TAP_BILINEAR_2D) :
                                                SIMD_TAP_NEAREST);
    constexpr static int32_t COORD_NUM = IS_3D ? 3 : 2;
    constexpr static Reg::CastTrait castTraitToFloat = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                        Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    __aicore__ inline void ReadGridCoord(int64_t gridOff, float& xCoord, float& yCoord, float& zCoord);
    __aicore__ inline void FillZero(__ubuf__ float* dstAddr, int32_t rounds, int32_t chanCount);
    __aicore__ inline void AccumulateTap(__ubuf__ float* accAddr, __ubuf__ T* tapAddr, float weight, int32_t rounds,
                                         int32_t chanCount);
    __aicore__ inline void AccumulateF32(__ubuf__ float* accAddr, __ubuf__ float* srcAddr, float weight, int32_t rounds,
                                         int32_t chanCount);
    __aicore__ inline void WritePixel(int64_t xBatchBase, int64_t yBase, const int32_t* spatial, const bool* active,
                                      const float* weights, const float* rowWeights);
    __aicore__ inline void HandleBilinear2D(float xCoord, float yCoord);
    __aicore__ inline void HandleBilinear3D(float xCoord, float yCoord, float zCoord);
    __aicore__ inline void HandleNearest(float xCoord, float yCoord, float zCoord);
    __aicore__ inline void HandleBicubic2D(float xCoord, float yCoord);

    TPipe* pipe_ = nullptr;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> gridGm_;
    GlobalTensor<T> yGm_;
    TQue<QuePosition::VECIN, 1> gridQue_;
    TQue<QuePosition::VECIN, TAP_NUM> tapQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<QuePosition::VECCALC> accBuf_;
    TBuf<QuePosition::VECCALC> rowAccBuf_;
    DataCopyPadExtParams<T> padParams_ = {false, 0, 0, 0};

    int64_t xBatchBase_ = 0;
    int64_t yBase_ = 0;

    int32_t vf_ = 0;
    int32_t chanPerTile_ = 0;
    int64_t inN_ = 0;
    int64_t inC_ = 0;
    int64_t inD_ = 1;
    int64_t inH_ = 0;
    int64_t inW_ = 0;
    int64_t outD_ = 1;
    int64_t outH_ = 0;
    int64_t outW_ = 0;
    int64_t xChanStride_ = 0;
    int64_t yChanStride_ = 0;
    int32_t paddingMode_ = 0;
    int32_t alignCorners_ = 0;
    bool channelLast_ = false;
    bool valid_ = false;
};

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::Init(GM_ADDR x, GM_ADDR grid, GM_ADDR y, GM_ADDR,
                                                              const GridSampleTilingData* tilingData, TPipe* pipe)
{
    pipe_ = pipe;
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    gridGm_.SetGlobalBuffer((__gm__ T*)grid);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    inN_ = tilingData->inN;
    inC_ = tilingData->inC;
    inD_ = IS_3D ? tilingData->inD : 1;
    inH_ = tilingData->inH;
    inW_ = tilingData->inW;
    outD_ = IS_3D ? tilingData->outD : 1;
    outH_ = tilingData->outH;
    outW_ = tilingData->outW;
    paddingMode_ = static_cast<int32_t>(tilingData->paddingMode);
    alignCorners_ = static_cast<int32_t>(tilingData->alignCorners);
    channelLast_ = tilingData->channelLast != 0;
    xChanStride_ = channelLast_ ? 1 : inD_ * inH_ * inW_;
    yChanStride_ = outD_ * outH_ * outW_;

    if (inN_ <= 0 || inC_ <= 0 || inD_ <= 0 || inH_ <= 0 || inW_ <= 0 || outD_ <= 0 || outH_ <= 0 || outW_ <= 0) {
        return;
    }

    vf_ = static_cast<int32_t>(Ops::Base::GetVRegSize()) / static_cast<int32_t>(sizeof(float));
    int32_t bytesPerChan = (TAP_NUM + 1) * static_cast<int32_t>(sizeof(T)) + static_cast<int32_t>(sizeof(float));
    if constexpr (INTERP == SIMD_INTERP_BICUBIC) {
        bytesPerChan += static_cast<int32_t>(sizeof(float));
    }
    if constexpr (sizeof(T) == 2) {
        bytesPerChan += static_cast<int32_t>(sizeof(float));
    }
    const int64_t budget = static_cast<int64_t>(GetRuntimeUBSize());
    if (vf_ <= 0 || budget < static_cast<int64_t>(bytesPerChan) * vf_) {
        return;
    }
    const int64_t chanBudget = (budget / bytesPerChan) / vf_ * vf_;
    chanPerTile_ = static_cast<int32_t>((chanBudget < SIMD_MAX_CHAN_PER_TILE) ? chanBudget : SIMD_MAX_CHAN_PER_TILE);

    const int32_t tapSlotBytes = (chanPerTile_ * static_cast<int32_t>(sizeof(T)) + 31) / 32 * 32;
    const int32_t accTileBytes = (chanPerTile_ * static_cast<int32_t>(sizeof(float)) + 31) / 32 * 32;
    pipe_->InitBuffer(gridQue_, 1, SIMD_GRID_SLOT_BYTES);
    pipe_->InitBuffer(tapQue_, TAP_NUM, tapSlotBytes);
    pipe_->InitBuffer(outQue_, 1, tapSlotBytes);
    if constexpr (sizeof(T) == 2) {
        pipe_->InitBuffer(accBuf_, accTileBytes);
    }
    if constexpr (INTERP == SIMD_INTERP_BICUBIC) {
        pipe_->InitBuffer(rowAccBuf_, accTileBytes);
    }
    valid_ = true;
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::ReadGridCoord(int64_t gridOff, float& xCoord, float& yCoord,
                                                                       float& zCoord)
{
    DataCopyExtParams gridParams;
    gridParams.blockCount = 1;
    gridParams.blockLen = static_cast<uint32_t>(COORD_NUM * sizeof(T));
    gridParams.srcStride = 0;
    gridParams.dstStride = 0;
    gridParams.rsv = 0;
    LocalTensor<T> gridLocal = gridQue_.template AllocTensor<T>();
    DataCopyPad(gridLocal, gridGm_[gridOff], gridParams, padParams_);
    gridQue_.EnQue(gridLocal);
    gridLocal = gridQue_.template DeQue<T>();
    const event_t eventVS = static_cast<event_t>(pipe_->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventVS);
    WaitFlag<HardEvent::V_S>(eventVS);
    if constexpr (sizeof(T) == 4) {
        xCoord = gridLocal.GetValue(0);
        yCoord = gridLocal.GetValue(1);
        if constexpr (IS_3D) {
            zCoord = gridLocal.GetValue(2);
        }
    } else {
        LocalTensor<uint16_t> gridBits = gridLocal.template ReinterpretCast<uint16_t>();
        if constexpr (IsSameType<T, half>::value) {
            xCoord = HalfToFloat(gridBits.GetValue(0));
            yCoord = HalfToFloat(gridBits.GetValue(1));
            if constexpr (IS_3D) {
                zCoord = HalfToFloat(gridBits.GetValue(2));
            }
        } else {
            xCoord = Bfloat16ToFloat(gridBits.GetValue(0));
            yCoord = Bfloat16ToFloat(gridBits.GetValue(1));
            if constexpr (IS_3D) {
                zCoord = Bfloat16ToFloat(gridBits.GetValue(2));
            }
        }
    }
    gridQue_.FreeTensor(gridLocal);
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::FillZero(__ubuf__ float* dstAddr, int32_t rounds,
                                                                  int32_t chanCount)
{
    const int32_t vf = vf_;
    __VEC_SCOPE__
    {
        Reg::MaskReg preg;
        for (uint16_t r = 0; r < static_cast<uint16_t>(rounds); r++) {
            const int32_t remain = chanCount - static_cast<int32_t>(r) * vf;
            uint32_t maskLen = static_cast<uint32_t>((remain > vf) ? vf : remain);
            preg = Reg::UpdateMask<float>(maskLen);
            Reg::RegTensor<float> zeroReg;
            Reg::Duplicate<float>(zeroReg, 0.0f, preg);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(dstAddr + static_cast<int32_t>(r) * vf, zeroReg, preg);
        }
    }
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::AccumulateTap(__ubuf__ float* accAddr, __ubuf__ T* tapAddr,
                                                                       float weight, int32_t rounds, int32_t chanCount)
{
    const int32_t vf = vf_;
    __VEC_SCOPE__
    {
        Reg::MaskReg preg;
        for (uint16_t r = 0; r < static_cast<uint16_t>(rounds); r++) {
            const int32_t remain = chanCount - static_cast<int32_t>(r) * vf;
            uint32_t maskLen = static_cast<uint32_t>((remain > vf) ? vf : remain);
            preg = Reg::UpdateMask<float>(maskLen);
            Reg::RegTensor<float> tapReg;
            if constexpr (sizeof(T) == 2) {
                Reg::RegTensor<T> tapHalf;
                Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(tapHalf, tapAddr + static_cast<int32_t>(r) * vf);
                Reg::Cast<float, T, castTraitToFloat>(tapReg, tapHalf, preg);
            } else {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(tapReg, tapAddr + static_cast<int32_t>(r) * vf);
            }
            Reg::Muls(tapReg, tapReg, weight, preg);
            Reg::RegTensor<float> accReg;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(accReg, accAddr + static_cast<int32_t>(r) * vf);
            Reg::Add(accReg, accReg, tapReg, preg);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(accAddr + static_cast<int32_t>(r) * vf, accReg, preg);
        }
    }
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::AccumulateF32(__ubuf__ float* accAddr, __ubuf__ float* srcAddr,
                                                                       float weight, int32_t rounds, int32_t chanCount)
{
    const int32_t vf = vf_;
    __VEC_SCOPE__
    {
        Reg::MaskReg preg;
        for (uint16_t r = 0; r < static_cast<uint16_t>(rounds); r++) {
            const int32_t remain = chanCount - static_cast<int32_t>(r) * vf;
            uint32_t maskLen = static_cast<uint32_t>((remain > vf) ? vf : remain);
            preg = Reg::UpdateMask<float>(maskLen);
            Reg::RegTensor<float> srcReg;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(srcReg, srcAddr + static_cast<int32_t>(r) * vf);
            Reg::Muls(srcReg, srcReg, weight, preg);
            Reg::RegTensor<float> accReg;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(accReg, accAddr + static_cast<int32_t>(r) * vf);
            Reg::Add(accReg, accReg, srcReg, preg);
            Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(accAddr + static_cast<int32_t>(r) * vf, accReg, preg);
        }
    }
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::WritePixel(int64_t xBatchBase, int64_t yBase,
                                                                    const int32_t* spatial, const bool* active,
                                                                    const float* weights, const float* rowWeights)
{
    DataCopyExtParams inParams;
    inParams.blockCount = 0;
    inParams.blockLen = 0;
    inParams.srcStride = 0;
    inParams.dstStride = 0;
    inParams.rsv = 0;
    DataCopyExtParams outParams;
    outParams.blockCount = 0;
    outParams.blockLen = 0;
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    outParams.rsv = 0;
    if (!channelLast_) {
        inParams.blockLen = static_cast<uint32_t>(sizeof(T));
        inParams.srcStride = static_cast<uint32_t>((xChanStride_ - 1) * static_cast<int64_t>(sizeof(T)));
    }
    outParams.blockLen = static_cast<uint32_t>(sizeof(T));
    outParams.dstStride = static_cast<uint32_t>((yChanStride_ - 1) * static_cast<int64_t>(sizeof(T)));

    for (int32_t c0 = 0; c0 < inC_; c0 += chanPerTile_) {
        const int32_t remainChan = static_cast<int32_t>(inC_ - c0);
        const int32_t chanCount = (remainChan < chanPerTile_) ? remainChan : chanPerTile_;
        const int32_t rounds = (chanCount + vf_ - 1) / vf_;
        if (channelLast_) {
            inParams.blockCount = 1;
            inParams.blockLen = static_cast<uint32_t>(chanCount * sizeof(T));
        } else {
            inParams.blockCount = static_cast<uint16_t>(chanCount);
        }
        outParams.blockCount = static_cast<uint16_t>(chanCount);
        const int64_t chanOffset = static_cast<int64_t>(c0) * xChanStride_;

        LocalTensor<T> tapTensor[TAP_NUM];
        __ubuf__ T* tapAddr[TAP_NUM] = {nullptr};
        for (int32_t t = 0; t < TAP_NUM; t++) {
            if (!active[t]) {
                continue;
            }
            const int64_t tapOffset = channelLast_ ? static_cast<int64_t>(spatial[t]) * inC_ :
                                                     static_cast<int64_t>(spatial[t]);
            tapTensor[t] = tapQue_.template AllocTensor<T>();
            // Compact keeps UB blocks contiguous (stride = sizeof(T)) instead of 32B-padded Normal layout.
            DataCopyPad<T, PaddingMode::Compact>(tapTensor[t], xGm_[xBatchBase + chanOffset + tapOffset], inParams,
                                                 padParams_);
            tapQue_.EnQue(tapTensor[t]);
        }
        for (int32_t t = 0; t < TAP_NUM; t++) {
            if (!active[t]) {
                continue;
            }
            tapTensor[t] = tapQue_.template DeQue<T>();
            tapAddr[t] = (__ubuf__ T*)tapTensor[t].GetPhyAddr();
        }

        LocalTensor<T> outTensor = outQue_.template AllocTensor<T>();
        __ubuf__ float* accAddr = nullptr;
        if constexpr (sizeof(T) == 4) {
            accAddr = (__ubuf__ float*)outTensor.GetPhyAddr();
        } else {
            accAddr = (__ubuf__ float*)accBuf_.Get<float>().GetPhyAddr();
        }
        FillZero(accAddr, rounds, chanCount);
        if constexpr (INTERP == SIMD_INTERP_BICUBIC) {
            __ubuf__ float* rowAccAddr = (__ubuf__ float*)rowAccBuf_.Get<float>().GetPhyAddr();
            for (int32_t row = 0; row < SIMD_BICUBIC_TAPS_PER_AXIS; row++) {
                bool rowActive = false;
                for (int32_t col = 0; col < SIMD_BICUBIC_TAPS_PER_AXIS; col++) {
                    rowActive = rowActive || active[row * SIMD_BICUBIC_TAPS_PER_AXIS + col];
                }
                if (!rowActive) {
                    continue;
                }
                FillZero(rowAccAddr, rounds, chanCount);
                for (int32_t col = 0; col < SIMD_BICUBIC_TAPS_PER_AXIS; col++) {
                    const int32_t t = row * SIMD_BICUBIC_TAPS_PER_AXIS + col;
                    if (active[t]) {
                        AccumulateTap(rowAccAddr, tapAddr[t], weights[t], rounds, chanCount);
                    }
                }
                AccumulateF32(accAddr, rowAccAddr, rowWeights[row], rounds, chanCount);
            }
        } else {
            for (int32_t t = 0; t < TAP_NUM; t++) {
                if (active[t]) {
                    AccumulateTap(accAddr, tapAddr[t], weights[t], rounds, chanCount);
                }
            }
        }
        if constexpr (sizeof(T) == 2) {
            Cast(outTensor, accBuf_.Get<float>(), RoundMode::CAST_RINT, chanCount);
            PipeBarrier<PIPE_V>();
        }
        for (int32_t t = 0; t < TAP_NUM; t++) {
            if (active[t]) {
                tapQue_.FreeTensor(tapTensor[t]);
            }
        }
        outQue_.EnQue(outTensor);
        outTensor = outQue_.template DeQue<T>();
        DataCopyPad<T, PaddingMode::Compact>(yGm_[yBase + static_cast<int64_t>(c0) * yChanStride_], outTensor,
                                             outParams);
        outQue_.FreeTensor(outTensor);
    }
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::HandleBilinear2D(float xCoord, float yCoord)
{
    const int32_t width = static_cast<int32_t>(inW_);
    const int32_t height = static_cast<int32_t>(inH_);
    const float ix = ComputeSourceIndexBilinear(xCoord, width, paddingMode_, alignCorners_);
    const float iy = ComputeSourceIndexBilinear(yCoord, height, paddingMode_, alignCorners_);
    const float ixFloor = FloorFloat(ix);
    const float iyFloor = FloorFloat(iy);
    const float widthDelta = ix - ixFloor;
    const float heightDelta = iy - iyFloor;
    const bool inW0 = (ix >= 0.0f) && (ix < static_cast<float>(width));
    const bool inW1 = (ix >= -1.0f) && (ix < static_cast<float>(width - 1));
    const bool inH0 = (iy >= 0.0f) && (iy < static_cast<float>(height));
    const bool inH1 = (iy >= -1.0f) && (iy < static_cast<float>(height - 1));
    int32_t rows[SIMD_TAP_BILINEAR_2D] = {0, 0, 0, 0};
    int32_t cols[SIMD_TAP_BILINEAR_2D] = {0, 0, 0, 0};
    if (inW0 || inW1) {
        const int32_t ixNw = FloorToInt(ix);
        cols[0] = ixNw;
        cols[1] = ixNw + 1;
        cols[2] = ixNw;
        cols[3] = ixNw + 1;
    }
    if (inH0 || inH1) {
        const int32_t iyNw = FloorToInt(iy);
        rows[0] = iyNw;
        rows[1] = iyNw;
        rows[2] = iyNw + 1;
        rows[3] = iyNw + 1;
    }
    const bool colIn[SIMD_TAP_BILINEAR_2D] = {inW0, inW1, inW0, inW1};
    const bool rowIn[SIMD_TAP_BILINEAR_2D] = {inH0, inH0, inH1, inH1};
    int32_t spatial[SIMD_TAP_BILINEAR_2D] = {0, 0, 0, 0};
    bool active[SIMD_TAP_BILINEAR_2D] = {false, false, false, false};
    const float weights[SIMD_TAP_BILINEAR_2D] = {(1.0f - heightDelta) * (1.0f - widthDelta),
                                                 (1.0f - heightDelta) * widthDelta, heightDelta * (1.0f - widthDelta),
                                                 heightDelta * widthDelta};
    for (int32_t t = 0; t < SIMD_TAP_BILINEAR_2D; t++) {
        active[t] = colIn[t] && rowIn[t];
        spatial[t] = rows[t] * width + cols[t];
    }
    WritePixel(xBatchBase_, yBase_, spatial, active, weights, nullptr);
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::HandleBilinear3D(float xCoord, float yCoord, float zCoord)
{
    const int32_t width = static_cast<int32_t>(inW_);
    const int32_t height = static_cast<int32_t>(inH_);
    const int32_t depth = static_cast<int32_t>(inD_);
    const float ix = ComputeSourceIndexBilinear(xCoord, width, paddingMode_, alignCorners_);
    const float iy = ComputeSourceIndexBilinear(yCoord, height, paddingMode_, alignCorners_);
    const float iz = ComputeSourceIndexBilinear(zCoord, depth, paddingMode_, alignCorners_);
    const float ixFloor = FloorFloat(ix);
    const float iyFloor = FloorFloat(iy);
    const float izFloor = FloorFloat(iz);
    const float widthDelta = ix - ixFloor;
    const float heightDelta = iy - iyFloor;
    const float depthDelta = iz - izFloor;
    const bool inW0 = (ix >= 0.0f) && (ix < static_cast<float>(width));
    const bool inW1 = (ix >= -1.0f) && (ix < static_cast<float>(width - 1));
    const bool inH0 = (iy >= 0.0f) && (iy < static_cast<float>(height));
    const bool inH1 = (iy >= -1.0f) && (iy < static_cast<float>(height - 1));
    const bool inD0 = (iz >= 0.0f) && (iz < static_cast<float>(depth));
    const bool inD1 = (iz >= -1.0f) && (iz < static_cast<float>(depth - 1));
    int32_t ixNw = 0;
    int32_t iyNw = 0;
    int32_t izNw = 0;
    if (inW0 || inW1) {
        ixNw = FloorToInt(ix);
    }
    if (inH0 || inH1) {
        iyNw = FloorToInt(iy);
    }
    if (inD0 || inD1) {
        izNw = FloorToInt(iz);
    }
    const int32_t plane = width * height;
    const int32_t wOffset[SIMD_TAP_BILINEAR_3D] = {0, 1, 0, 1, 0, 1, 0, 1};
    const int32_t hOffset[SIMD_TAP_BILINEAR_3D] = {0, 0, 1, 1, 0, 0, 1, 1};
    const int32_t dOffset[SIMD_TAP_BILINEAR_3D] = {0, 0, 0, 0, 1, 1, 1, 1};
    const bool wIn[SIMD_TAP_BILINEAR_3D] = {inW0, inW1, inW0, inW1, inW0, inW1, inW0, inW1};
    const bool hIn[SIMD_TAP_BILINEAR_3D] = {inH0, inH0, inH1, inH1, inH0, inH0, inH1, inH1};
    const bool dIn[SIMD_TAP_BILINEAR_3D] = {inD0, inD0, inD0, inD0, inD1, inD1, inD1, inD1};
    int32_t spatial[SIMD_TAP_BILINEAR_3D] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool active[SIMD_TAP_BILINEAR_3D] = {false, false, false, false, false, false, false, false};
    const float weights[SIMD_TAP_BILINEAR_3D] = {(1.0f - widthDelta) * (1.0f - heightDelta) * (1.0f - depthDelta),
                                                 widthDelta * (1.0f - heightDelta) * (1.0f - depthDelta),
                                                 (1.0f - widthDelta) * heightDelta * (1.0f - depthDelta),
                                                 widthDelta * heightDelta * (1.0f - depthDelta),
                                                 (1.0f - widthDelta) * (1.0f - heightDelta) * depthDelta,
                                                 widthDelta * (1.0f - heightDelta) * depthDelta,
                                                 (1.0f - widthDelta) * heightDelta * depthDelta,
                                                 widthDelta * heightDelta * depthDelta};
    for (int32_t t = 0; t < SIMD_TAP_BILINEAR_3D; t++) {
        active[t] = wIn[t] && hIn[t] && dIn[t];
        const int32_t w = ixNw + wOffset[t];
        const int32_t h = iyNw + hOffset[t];
        const int32_t d = izNw + dOffset[t];
        spatial[t] = d * plane + h * width + w;
    }
    WritePixel(xBatchBase_, yBase_, spatial, active, weights, nullptr);
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::HandleNearest(float xCoord, float yCoord, float zCoord)
{
    const int32_t width = static_cast<int32_t>(inW_);
    const int32_t height = static_cast<int32_t>(inH_);
    const int32_t depth = static_cast<int32_t>(inD_);
    const float ix = ComputeSourceIndexNearest(xCoord, width, paddingMode_, alignCorners_);
    const float iy = ComputeSourceIndexNearest(yCoord, height, paddingMode_, alignCorners_);
    const float iz = ComputeSourceIndexNearest(zCoord, depth, paddingMode_, alignCorners_);
    bool inX = false;
    bool inY = false;
    bool inZ = false;
    int32_t ixNear = 0;
    int32_t iyNear = 0;
    int32_t izNear = 0;
    if (ix >= -1.0f && ix <= static_cast<float>(width)) {
        ixNear = BankerRoundToInt(ix);
        inX = (ixNear >= 0) && (ixNear < width);
    }
    if (iy >= -1.0f && iy <= static_cast<float>(height)) {
        iyNear = BankerRoundToInt(iy);
        inY = (iyNear >= 0) && (iyNear < height);
    }
    if (iz >= -1.0f && iz <= static_cast<float>(depth)) {
        izNear = BankerRoundToInt(iz);
        inZ = (izNear >= 0) && (izNear < depth);
    }
    const int32_t spatial[SIMD_TAP_NEAREST] = {(izNear * height + iyNear) * width + ixNear};
    const bool active[SIMD_TAP_NEAREST] = {inX && inY && inZ};
    const float weights[SIMD_TAP_NEAREST] = {1.0f};
    WritePixel(xBatchBase_, yBase_, spatial, active, weights, nullptr);
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::HandleBicubic2D(float xCoord, float yCoord)
{
    constexpr int32_t taps = SIMD_BICUBIC_TAPS_PER_AXIS;
    const int32_t width = static_cast<int32_t>(inW_);
    const int32_t height = static_cast<int32_t>(inH_);
    const float ix = UnnormalizeVector(xCoord, width, alignCorners_);
    const float iy = UnnormalizeVector(yCoord, height, alignCorners_);
    const float tx = ix - FloorFloat(ix);
    const float ty = iy - FloorFloat(iy);
    const float xFloor = FloorFloat(ix);
    const float yFloor = FloorFloat(iy);
    const float colCoords[taps] = {xFloor - 1.0f, xFloor, xFloor + 1.0f, xFloor + 2.0f};
    const float rowCoords[taps] = {yFloor - 1.0f, yFloor, yFloor + 1.0f, yFloor + 2.0f};
    const float colWeights[taps] = {CubicConvolution2(tx + 1.0f), CubicConvolution1(tx), CubicConvolution1(1.0f - tx),
                                    CubicConvolution2(2.0f - tx)};
    const float rowWeights[taps] = {CubicConvolution2(ty + 1.0f), CubicConvolution1(ty), CubicConvolution1(1.0f - ty),
                                    CubicConvolution2(2.0f - ty)};
    int32_t colIndex[taps] = {0, 0, 0, 0};
    int32_t rowIndex[taps] = {0, 0, 0, 0};
    bool colIn[taps] = {false, false, false, false};
    bool rowIn[taps] = {false, false, false, false};
    for (int32_t k = 0; k < taps; k++) {
        if (paddingMode_ == SIMD_PADDING_ZEROS) {
            colIn[k] = TapIndexZeros(colCoords[k], width, colIndex[k]);
            rowIn[k] = TapIndexZeros(rowCoords[k], height, rowIndex[k]);
        } else if (paddingMode_ == SIMD_PADDING_BORDER) {
            colIndex[k] = TapIndexClip(colCoords[k], width);
            rowIndex[k] = TapIndexClip(rowCoords[k], height);
            colIn[k] = true;
            rowIn[k] = true;
        } else {
            colIndex[k] = TapIndexReflect(colCoords[k], width, alignCorners_);
            rowIndex[k] = TapIndexReflect(rowCoords[k], height, alignCorners_);
            colIn[k] = true;
            rowIn[k] = true;
        }
    }
    int32_t spatial[SIMD_TAP_BICUBIC] = {0};
    bool active[SIMD_TAP_BICUBIC] = {false};
    float weights[SIMD_TAP_BICUBIC] = {0.0f};
    for (int32_t row = 0; row < taps; row++) {
        for (int32_t col = 0; col < taps; col++) {
            const int32_t t = row * taps + col;
            active[t] = rowIn[row] && colIn[col];
            spatial[t] = rowIndex[row] * width + colIndex[col];
            weights[t] = colWeights[col];
        }
    }
    WritePixel(xBatchBase_, yBase_, spatial, active, weights, rowWeights);
}

template <typename T, int32_t INTERP, bool IS_3D>
__aicore__ inline void GridSampleSimd<T, INTERP, IS_3D>::Process()
{
    if (!valid_) {
        return;
    }
    const int64_t totalPixels = inN_ * outD_ * outH_ * outW_;
    if (totalPixels <= 0 || totalPixels > INT32_MAX) {
        return;
    }
    const uint32_t uTotal = static_cast<uint32_t>(totalPixels);
    const uint32_t uOutW = static_cast<uint32_t>(outW_);
    const uint32_t uOutH = static_cast<uint32_t>(outH_);
    const uint32_t uOutD = static_cast<uint32_t>(outD_);
    for (uint32_t idx = 0; idx < uTotal; idx++) {
        const uint32_t wOut = idx % uOutW;
        const uint32_t hw = idx / uOutW;
        const uint32_t hOut = hw % uOutH;
        const uint32_t dhw = hw / uOutH;
        const uint32_t dOut = dhw % uOutD;
        const uint32_t n = dhw / uOutD;
        float xCoord = 0.0f;
        float yCoord = 0.0f;
        float zCoord = 0.0f;
        ReadGridCoord(static_cast<int64_t>(idx) * COORD_NUM, xCoord, yCoord, zCoord);

        const int64_t spatialOut = (static_cast<int64_t>(dOut) * outH_ + hOut) * outW_ + wOut;
        if (channelLast_) {
            xBatchBase_ = static_cast<int64_t>(n) * inD_ * inH_ * inW_ * inC_;
        } else {
            xBatchBase_ = static_cast<int64_t>(n) * inC_ * inD_ * inH_ * inW_;
        }
        yBase_ = static_cast<int64_t>(n) * inC_ * outD_ * outH_ * outW_ + spatialOut;
        if constexpr (INTERP == SIMD_INTERP_BILINEAR) {
            if constexpr (IS_3D) {
                HandleBilinear3D(xCoord, yCoord, zCoord);
            } else {
                HandleBilinear2D(xCoord, yCoord);
            }
        } else if constexpr (INTERP == SIMD_INTERP_NEAREST) {
            HandleNearest(xCoord, yCoord, zCoord);
        } else {
            HandleBicubic2D(xCoord, yCoord);
        }
    }
}

} // namespace GridSample
#endif // GRID_SAMPLE_SIMD_H_
