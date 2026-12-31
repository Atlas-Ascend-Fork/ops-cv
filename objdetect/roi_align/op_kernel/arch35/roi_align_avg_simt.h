/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ROI_ALIGN_AVG_SIMT_H_
#define ROI_ALIGN_AVG_SIMT_H_

#include "roi_align_avg_grid.h"

namespace NsROIAlign {
constexpr uint32_t WARP_THREADS = 32;
constexpr float RESIDUAL_SAFE_MAGNITUDE = 0x1p12f;
// Integers through 2^24 are exact in float. Check the plane size separately.
constexpr int64_t MAX_EXACT_AXIS = 1LL << 24;

template <bool GROUPED>
constexpr uint32_t AVG_THREADS = GROUPED ? 256 : WARP_THREADS;

__simt_callee__ __aicore__ inline float WeightedSumDf(Df w1, Df w2, Df w3, Df w4, float v1, float v2, float v3,
                                                      float v4)
{
    // DfMul products can overflow for near-FLT_MAX features; scale down by
    // 2^2 first and clamp the convex combination back to the sampled range.
    const float maxMagnitude = fmaxf(fmaxf(fabsf(v1), fabsf(v2)), fmaxf(fabsf(v3), fabsf(v4)));
    constexpr float QUARTER_MAX = 0x1.fffffep125f; // FLT_MAX / 4
    constexpr float FINITE_MAX = 0x1.fffffep127f;  // FLT_MAX
    if (maxMagnitude > QUARTER_MAX && maxMagnitude <= FINITE_MAX) {
        const float s1 = v1 * 0.25f;
        const float s2 = v2 * 0.25f;
        const float s3 = v3 * 0.25f;
        const float s4 = v4 * 0.25f;
        const float value = w1.hi * s1 + w2.hi * s2 + w3.hi * s3 + w4.hi * s4;
        if (value != value) {
            return value; // preserve NaN propagation; fminf/fmaxf ignore one NaN
        }
        const float lower = fminf(fminf(s1, s2), fminf(s3, s4));
        const float upper = fmaxf(fmaxf(s1, s2), fmaxf(s3, s4));
        return fminf(fmaxf(value, lower), upper) * 4.0f;
    }
    Df acc = DfWeightedValue(w1, v1);
    acc = DfAdd(acc, DfWeightedValue(w2, v2));
    acc = DfAdd(acc, DfWeightedValue(w3, v3));
    acc = DfAdd(acc, DfWeightedValue(w4, v4));
    return acc.hi + acc.lo;
}

__simt_callee__ __aicore__ inline Df Center(Df start, Df size, uint32_t bin)
{
    const Df base = DfAdd(start, DfMul(DfFromF32(static_cast<float>(bin)), size));
    return DfAdd(base, DfMul(DfFromF32(BIN_CENTER_OFFSET), size));
}

__simt_callee__ __aicore__ inline float Center(float start, float size, uint32_t bin)
{
    // fmaf(a, b, 0) rounds the product before adding the coordinate.
    return start + fmaf(static_cast<float>(bin), size, 0.0f) + fmaf(BIN_CENTER_OFFSET, size, 0.0f);
}

// Large opposite terms can cancel after rounding the compensation terms.
// With fp32 unit roundoff u = 2^-24, limit the residual error scale
// 32 * u^2 * max(|v|) to 2^-31 on the fast path.
__simt_callee__ __aicore__ inline float InterpolateChannelsDf(Df w1, Df w2, Df w3, Df w4, float v1, float v2, float v3,
                                                              float v4)
{
    if (!(fabsf(v1) <= RESIDUAL_SAFE_MAGNITUDE && fabsf(v2) <= RESIDUAL_SAFE_MAGNITUDE &&
          fabsf(v3) <= RESIDUAL_SAFE_MAGNITUDE && fabsf(v4) <= RESIDUAL_SAFE_MAGNITUDE)) {
        return WeightedSumDf(w1, w2, w3, w4, v1, v2, v3, v4);
    }
    const Df parts = InterpolateFinite(w1, w2, w3, w4, v1, v2, v3, v4);
    return parts.hi + parts.lo;
}

__simt_callee__ __aicore__ inline void AccumulateSample(Df& sum, float value, Df invCount)
{
    if (isfinite(value) && isfinite(sum.hi)) {
        sum = DfAddFinite(sum, DfMulFinite(DfFromF32(value), invCount));
    } else {
        sum = DfAdd(sum, DfMul(DfFromF32(value), invCount));
    }
}

// Reuse fp32 interpolation weights across channels.
struct FloatAxis {
    int32_t low;
    int32_t high;
    float left;
    float right;
};

__simt_callee__ __aicore__ inline FloatAxis GetFloatAxis(float pos, int32_t dim)
{
    pos = fmaxf(pos, 0.0f);
    int32_t low = static_cast<int32_t>(pos);
    if (low >= dim - 1) {
        return {dim - 1, dim - 1, 1.0f, 0.0f};
    }
    float delta = pos - static_cast<float>(low);
    return {low, low + 1, 1.0f - delta, delta};
}

__simt_callee__ __aicore__ inline bool InBounds(float pos, int32_t dim)
{
    return pos >= OUT_OF_BOUNDS_MARGIN && pos <= static_cast<float>(dim);
}

template <int32_t GRID, typename T>
__simt_callee__ __aicore__ inline void PoolChannelsF32(__gm__ const T* features, __gm__ T* y, int32_t height,
                                                       int32_t width, uint32_t channels, uint32_t groups,
                                                       uint32_t group, uint32_t bins, uint32_t ph, uint32_t pw,
                                                       float startH, float startW, float sizeH, float sizeW, int64_t gh,
                                                       int64_t gw, int64_t count)
{
    const Df inv = DfDiv(DfFromF32(1.0f), DfFromI64(count));
    // Half input uses ordered fp32 additions and one final division, including adaptive grids.
    using Acc = std::conditional_t<std::is_same_v<T, half>, float, Df>;
    Acc acc[CHANNEL_TILE] = {};
    using Index = std::conditional_t<GRID == 0, int64_t, int32_t>;
    for (Index iy = 0; iy < static_cast<Index>(gh); ++iy) {
        const auto yPos = SampleCoord<T>(startH, sizeH, ph, iy, gh);
        if (!InBounds(yPos, height)) {
            continue;
        }
        FloatAxis v = GetFloatAxis(yPos, height);
        int32_t r0 = v.low * width;
        int32_t r1 = v.high * width;
        for (Index ix = 0; ix < static_cast<Index>(gw); ++ix) {
            const auto xPos = SampleCoord<T>(startW, sizeW, pw, ix, gw);
            if (!InBounds(xPos, width)) {
                continue;
            }
            FloatAxis u = GetFloatAxis(xPos, width);
            float a = v.left * u.left;
            float b = v.left * u.right;
            float c = v.right * u.left;
            float d = v.right * u.right;
            uint32_t i = 0;
            for (uint32_t ch = group; ch < channels; ch += groups, ++i) {
                __gm__ const T* src = features + static_cast<int64_t>(ch) * height * width;
                const float p0 = ReadAsFloat(src[r0 + u.low]);
                const float p1 = ReadAsFloat(src[r0 + u.high]);
                const float p2 = ReadAsFloat(src[r1 + u.low]);
                const float p3 = ReadAsFloat(src[r1 + u.high]);
                const float value = WeightedTerm(a, p0) + WeightedTerm(b, p1) + WeightedTerm(c, p2) +
                                    WeightedTerm(d, p3);
                if constexpr (std::is_same_v<T, half>) {
                    acc[i] += value;
                } else {
                    AccumulateSample(acc[i], value, inv);
                }
            }
        }
    }
    uint32_t i = 0;
    for (uint32_t ch = group; ch < channels; ch += groups, ++i) {
        if constexpr (std::is_same_v<T, half>) {
            y[ch * bins] = __float2half(acc[i] / static_cast<float>(count));
        } else {
            y[ch * bins] = WriteAsType(acc[i].hi + acc[i].lo, static_cast<T>(0));
        }
    }
}

// In a narrow map, the entire bin can sample the same last column.
// Count valid samples on that axis once. Keep the original grid denominator
// because the out-of-bounds samples contribute zero.
__simt_callee__ __aicore__ inline bool PoolLastColumn(__gm__ const float* features, __gm__ float* y, int32_t height,
                                                      int32_t width, uint32_t channels, uint32_t groups, uint32_t group,
                                                      uint32_t bins, Df baseY, Df baseX, Df sizeH, Df sizeW,
                                                      int32_t grid)
{
    if (!(sizeW.hi >= 0.0f && baseX.hi >= static_cast<float>(width - 1)) ||
        DfLtConst(baseX, static_cast<float>(width - 1))) {
        return false;
    }
    const Df g = DfFromF32(static_cast<float>(grid));
    int32_t valid = 0;
    for (int32_t j = 0; j < grid; ++j) {
        const Df t = DfSnapSpurious(SamplePosition<RUNTIME_GRID>(baseX, sizeW, j, g));
        valid += isfinite(t.hi) && !DfGtConst(t, static_cast<float>(width));
    }
    const Df weight = DfDiv(DfFromF32(static_cast<float>(valid)), DfFromI64(grid * grid));
    Df acc[CHANNEL_TILE] = {};
    for (int32_t j = 0; valid > 0 && j < grid; ++j) {
        const Df t = DfSnapSpurious(SamplePosition<RUNTIME_GRID>(baseY, sizeH, j, g));
        if (!isfinite(t.hi) || DfLtConst(t, OUT_OF_BOUNDS_MARGIN) || DfGtConst(t, static_cast<float>(height))) {
            continue;
        }
        const AxisWeights u = GetAxis(t, height);
        uint32_t i = 0;
        for (uint32_t c = group; c < channels; c += groups, ++i) {
            __gm__ const float* src = features + static_cast<int64_t>(c) * height * width + (width - 1);
            const float a = src[u.low * width];
            const float b = src[u.high * width];
            const Df zero = DfFromF32(0.0f);
            const float value = InterpolateChannelsDf(u.loWeight, u.hiWeight, zero, zero, a, b, a, b);
            acc[i] = DfAdd(acc[i], DfMul(DfFromF32(value), weight));
        }
    }
    uint32_t i = 0;
    for (uint32_t c = group; c < channels; c += groups, ++i) {
        y[c * bins] = acc[i].hi + acc[i].lo;
    }
    return true;
}

// Both vertical samples use the same two rows. Combine their weights only
// for bounded finite pixels. Keep the partial sums private until the whole
// channel group passes so the caller can retry all four samples on failure.
__simt_callee__ __aicore__ inline bool TryPoolTwoRows(__gm__ const float* features, __gm__ float* y, int32_t width,
                                                      uint32_t channels, uint32_t groups, uint32_t group, uint32_t bins,
                                                      Df baseY, Df baseX, Df sizeH, Df sizeW)
{
    const Df grid = DfFromF32(2.0f);
    Df acc[CHANNEL_TILE] = {};
    Df lower = DfFromF32(0.0f);
    int32_t valid = 0;
    for (int32_t i = 0; i < 2; ++i) {
        Df pos = DfSnapSpurious(SamplePosition<2>(baseY, sizeH, i, grid));
        if (isfinite(pos.hi) && !DfLtConst(pos, OUT_OF_BOUNDS_MARGIN) && !DfGtConst(pos, 2.0f)) {
            pos = DfLeConst(pos, 0.0f) ? DfFromF32(0.0f) : pos;
            lower = DfAddFinite(lower, DfGtConst(pos, 1.0f) ? DfFromF32(1.0f) : pos);
            ++valid;
        }
    }
    if (!valid) {
        for (uint32_t c = group; c < channels; c += groups) {
            y[c * bins] = 0.0f;
        }
        return true;
    }
    lower = DfMulFinite(lower, DfFromF32(valid == 2 ? 0.5f : 1.0f));
    const Df upper = DfAddFinite(DfFromF32(1.0f), DfNeg(lower));
    const int32_t row = upper.hi == 0.0f && upper.lo == 0.0f ? width : 0;
    const float factor = static_cast<float>(valid) * 0.25f;
    for (int32_t j = 0; j < 2; ++j) {
        const Df pos = DfSnapSpurious(SamplePosition<2>(baseX, sizeW, j, grid));
        if (!isfinite(pos.hi) || DfLtConst(pos, OUT_OF_BOUNDS_MARGIN) || DfGtConst(pos, static_cast<float>(width))) {
            continue;
        }
        const AxisWeights u = GetAxis(pos, width);
        const Df w1 = DfMulFinite(upper, u.loWeight);
        const Df w2 = DfMulFinite(upper, u.hiWeight);
        const Df w3 = DfMulFinite(lower, u.loWeight);
        const Df w4 = DfMulFinite(lower, u.hiWeight);
        uint32_t i = 0;
        for (uint32_t c = group; c < channels; c += groups, ++i) {
            __gm__ const float* src = features + static_cast<int64_t>(c) * 2 * width;
            const float v1 = src[row + u.low];
            const float v2 = src[row + u.high];
            const float v3 = src[width + u.low];
            const float v4 = src[width + u.high];
            if (!(fabsf(v1) <= RESIDUAL_SAFE_MAGNITUDE && fabsf(v2) <= RESIDUAL_SAFE_MAGNITUDE &&
                  fabsf(v3) <= RESIDUAL_SAFE_MAGNITUDE && fabsf(v4) <= RESIDUAL_SAFE_MAGNITUDE)) {
                return false;
            }
            const Df parts = InterpolateFinite(w1, w2, w3, w4, v1, v2, v3, v4);
            // The horizontal samples may cancel after merging rows. Scale
            // before adding to avoid overflow and keep both residuals.
            const Df sum = DfTwoSum(acc[i].hi, parts.hi * factor);
            acc[i] = {sum.hi, sum.lo + (acc[i].lo + parts.lo * factor)};
        }
    }
    uint32_t i = 0;
    for (uint32_t c = group; c < channels; c += groups, ++i) {
        y[c * bins] = acc[i].hi + acc[i].lo;
    }
    return true;
}

// GRID = 0 is adaptive, RUNTIME_GRID handles fixed sampling above two.
template <int32_t GRID>
__simt_callee__ __aicore__ inline void PoolChannelsDf(__gm__ const float* features, __gm__ float* y, int32_t height,
                                                      int32_t width, uint32_t channels, uint32_t groups, uint32_t group,
                                                      uint32_t bins, uint32_t ph, uint32_t pw, Df startH, Df startW,
                                                      Df sizeH, Df sizeW, int64_t gh, int64_t gw, int64_t count)
{
    const Df invCount = GRID == 1 ? DfFromF32(1.0f) :
                        GRID == 2 ? DfFromF32(0.25f) :
                                    DfDiv(DfFromF32(1.0f), DfFromI64(count));
    // groups >= ceil(channels / CHANNEL_TILE), including after rounding to whole warps.
    Df acc[CHANNEL_TILE] = {};
    const Df baseY = DfAdd(startH, DfMul(DfFromF32(static_cast<float>(ph)), sizeH));
    const Df baseX = DfAdd(startW, DfMul(DfFromF32(static_cast<float>(pw)), sizeW));
    const Df gridH = DfFromF32(static_cast<float>(gh));
    const Df gridW = DfFromF32(static_cast<float>(gw));
    if constexpr (GRID == 2) {
        if (height == 2 &&
            TryPoolTwoRows(features, y, width, channels, groups, group, bins, baseY, baseX, sizeH, sizeW)) {
            return;
        }
    }
    if constexpr (GRID == RUNTIME_GRID) {
        if (width <= 2 &&
            PoolLastColumn(features, y, height, width, channels, groups, group, bins, baseY, baseX, sizeH, sizeW, gh)) {
            return;
        }
    }
    if constexpr (GRID == 1) {
        if (height == 1 && width == 1) {
            const Df yy = DfSnapSpurious(SamplePosition<GRID>(baseY, sizeH, 0, gridH));
            const Df xx = DfSnapSpurious(SamplePosition<GRID>(baseX, sizeW, 0, gridW));
            const bool valid = isfinite(yy.hi) && isfinite(xx.hi) && !DfLtConst(yy, OUT_OF_BOUNDS_MARGIN) &&
                               !DfGtConst(yy, 1.0f) && !DfLtConst(xx, OUT_OF_BOUNDS_MARGIN) && !DfGtConst(xx, 1.0f);
            for (uint32_t c = group; c < channels; c += groups) {
                y[c * bins] = valid ? features[c] : 0.0f;
            }
            return;
        }
    }
    using Index = std::conditional_t<GRID == 0, int64_t, int32_t>;
    for (Index iy = 0; iy < static_cast<Index>(gh); ++iy) {
        const Df yy = DfSnapSpurious(SamplePosition<GRID>(baseY, sizeH, iy, gridH));
        if (!isfinite(yy.hi) || DfLtConst(yy, OUT_OF_BOUNDS_MARGIN) || DfGtConst(yy, static_cast<float>(height))) {
            continue;
        }
        const AxisWeights v = GetAxis(yy, height);
        for (Index ix = 0; ix < static_cast<Index>(gw); ++ix) {
            const Df xx = DfSnapSpurious(SamplePosition<GRID>(baseX, sizeW, ix, gridW));
            if (!isfinite(xx.hi) || DfLtConst(xx, OUT_OF_BOUNDS_MARGIN) || DfGtConst(xx, static_cast<float>(width))) {
                continue;
            }
            const AxisWeights u = GetAxis(xx, width);
            const Df w1 = DfMulFinite(v.loWeight, u.loWeight);
            const Df w2 = DfMulFinite(v.loWeight, u.hiWeight);
            const Df w3 = DfMulFinite(v.hiWeight, u.loWeight);
            const Df w4 = DfMulFinite(v.hiWeight, u.hiWeight);
            const int32_t row0 = v.low * width;
            const int32_t row1 = v.high * width;
            uint32_t i = 0;
            for (uint32_t c = group; c < channels; c += groups, ++i) {
                __gm__ const float* plane = features + static_cast<int64_t>(c) * height * width;
                const float val = InterpolateChannelsDf(w1, w2, w3, w4, plane[row0 + u.low], plane[row0 + u.high],
                                                        plane[row1 + u.low], plane[row1 + u.high]);
                if constexpr (GRID == 1) {
                    acc[i] = DfFromF32(val);
                } else {
                    acc[i] = DfAdd(acc[i], DfMul(DfFromF32(val), invCount));
                }
            }
        }
    }
    uint32_t i = 0;
    for (uint32_t c = group; c < channels; c += groups, ++i) {
        y[c * bins] = acc[i].hi + acc[i].lo;
    }
}

// A short output can still address a plane larger than INT32_MAX.
// A negative low marks an out-of-bounds sample and must never form a GM address.
struct ShortAxis {
    int64_t low;
    int64_t high;
    Df loWeight;
    Df hiWeight;
};

__simt_callee__ __aicore__ inline ShortAxis GetShortAxis(Df position, int64_t length)
{
    Df pos = DfSnapSpurious(position);
    if (!isfinite(pos.hi) || DfLtConst(pos, OUT_OF_BOUNDS_MARGIN) || DfGtConst(DfSub(pos, DfFromI64(length)), 0.0f)) {
        return {-1, 0, {}, {}};
    }
    const Df one = DfFromF32(1.0f);
    if (length == 1) {
        return {0, 0, one, {}};
    }
    pos = DfLeConst(pos, 0.0f) ? DfFromF32(0.0f) : pos;
    const int64_t low = DfFloorI64(pos);
    if (low >= length - 1) {
        return {length - 1, length - 1, one, {}};
    }
    const Df delta = DfAddFinite(pos, DfNeg(DfFromI64(low)));
    return {low, low + 1, DfAddFinite(one, DfNeg(delta)), delta};
}

__simt_callee__ __aicore__ inline float ShortSample(__gm__ const float* plane, int64_t width, const ShortAxis& v,
                                                    const ShortAxis& u)
{
    if (v.low < 0 || u.low < 0) {
        return 0.0f;
    }
    const int64_t row0 = v.low * width;
    const int64_t row1 = v.high * width;
    const Df w1 = DfMulFinite(v.loWeight, u.loWeight);
    const Df w2 = DfMulFinite(v.loWeight, u.hiWeight);
    const Df w3 = DfMulFinite(v.hiWeight, u.loWeight);
    const Df w4 = DfMulFinite(v.hiWeight, u.hiWeight);
    return WeightedSumDf(w1, w2, w3, w4, plane[row0 + u.low], plane[row0 + u.high], plane[row1 + u.low],
                         plane[row1 + u.high]);
}

__simt_callee__ __aicore__ inline float PoolShortTwo(__gm__ const float* plane, int64_t height, int64_t width,
                                                     Df startH, Df startW, Df sizeH, Df sizeW, uint32_t ph, uint32_t pw)
{
    const Df baseY = DfAdd(startH, DfMul(DfFromF32(static_cast<float>(ph)), sizeH));
    const Df baseX = DfAdd(startW, DfMul(DfFromF32(static_cast<float>(pw)), sizeW));
    const Df grid = DfFromF32(2.0f);
    const ShortAxis v0 = GetShortAxis(SamplePosition<2>(baseY, sizeH, 0, grid), height);
    const ShortAxis v1 = GetShortAxis(SamplePosition<2>(baseY, sizeH, 1, grid), height);
    const ShortAxis u0 = GetShortAxis(SamplePosition<2>(baseX, sizeW, 0, grid), width);
    const ShortAxis u1 = GetShortAxis(SamplePosition<2>(baseX, sizeW, 1, grid), width);
    // Two valid positions clamped to the last pixel share both neighbors and
    // weights. This covers every valid position along a singleton axis.
    const bool sameRow = v0.low == height - 1 && v1.low == height - 1;
    const bool sameCol = u0.low == width - 1 && u1.low == width - 1;
    const float a = ShortSample(plane, width, v0, u0);
    const float b = sameCol ? a : ShortSample(plane, width, v0, u1);
    const float c = sameRow ? a : ShortSample(plane, width, v1, u0);
    const float d = sameRow ? b : (sameCol ? c : ShortSample(plane, width, v1, u1));
    // Keep the original sample rounding, denominator and summation order.
    const Df quarter = DfFromF32(0.25f);
    Df sum = DfMul(DfFromF32(a), quarter);
    sum = DfAdd(sum, DfMul(DfFromF32(b), quarter));
    sum = DfAdd(sum, DfMul(DfFromF32(c), quarter));
    sum = DfAdd(sum, DfMul(DfFromF32(d), quarter));
    return sum.hi + sum.lo;
}

// TryAvg admits grids 0 and 1 only when each axis is exact in fp32 and a
// plane fits int32. The caller still uses int64 for the selected plane.
__simt_callee__ __aicore__ inline float ShortSingle(__gm__ const float* plane, int32_t height, int32_t width, float y,
                                                    float x)
{
    if (!InBounds(y, height) || !InBounds(x, width)) {
        return 0.0f;
    }
    const FloatAxis v = GetFloatAxis(y, height);
    const FloatAxis u = GetFloatAxis(x, width);
    const int32_t row0 = v.low * width;
    const int32_t row1 = v.high * width;
    return WeightedTerm(v.left * u.left, plane[row0 + u.low]) + WeightedTerm(v.left * u.right, plane[row0 + u.high]) +
           WeightedTerm(v.right * u.left, plane[row1 + u.low]) + WeightedTerm(v.right * u.right, plane[row1 + u.high]);
}

__simt_callee__ __aicore__ inline float ShortSingle(__gm__ const float* plane, int32_t height, int32_t width, Df y,
                                                    Df x)
{
    y = DfSnapSpurious(y);
    x = DfSnapSpurious(x);
    if (!ValidPosition(y, height) || !ValidPosition(x, width)) {
        return 0.0f;
    }
    const AxisWeights v = GetAxis(y, height);
    const AxisWeights u = GetAxis(x, width);
    const int32_t row0 = v.low * width;
    const int32_t row1 = v.high * width;
    const float a = plane[row0 + u.low];
    const float b = plane[row0 + u.high];
    const float c = plane[row1 + u.low];
    const float d = plane[row1 + u.high];
    const Df w1 = DfMulFinite(v.loWeight, u.loWeight);
    const Df w2 = DfMulFinite(v.loWeight, u.hiWeight);
    const Df w3 = DfMulFinite(v.hiWeight, u.loWeight);
    const Df w4 = DfMulFinite(v.hiWeight, u.hiWeight);
    // Keep the original product and addition order. Test each pixel so a
    // single NaN also takes the guarded interpolation path.
    if (!(fabsf(a) <= RESIDUAL_SAFE_MAGNITUDE && fabsf(b) <= RESIDUAL_SAFE_MAGNITUDE &&
          fabsf(c) <= RESIDUAL_SAFE_MAGNITUDE && fabsf(d) <= RESIDUAL_SAFE_MAGNITUDE)) {
        return WeightedSumDf(w1, w2, w3, w4, a, b, c, d);
    }
    Df sum = DfMulFinite(w1, DfFromF32(a));
    sum = DfAddFinite(sum, DfMulFinite(w2, DfFromF32(b)));
    sum = DfAddFinite(sum, DfMulFinite(w3, DfFromF32(c)));
    sum = DfAddFinite(sum, DfMulFinite(w4, DfFromF32(d)));
    return sum.hi + sum.lo;
}

template <typename T, int32_t MODE, int32_t GRID, bool GROUPED, bool USE_DF>
__simt_callee__ __aicore__ inline void PoolChannels(__gm__ const T* roi, __gm__ const T* features, __gm__ T* y,
                                                    int64_t height, int64_t width, uint32_t channels, uint32_t groups,
                                                    uint32_t group, uint32_t pooledH, uint32_t pooledW, uint32_t ph,
                                                    uint32_t pw, float scale, int32_t sampleNum)
{
    using Coord = std::conditional_t<USE_DF, Df, float>;
    Coord startW, startH, sizeH, sizeW;
    int64_t gh, gw, count;
    if constexpr (USE_DF) {
        ComputeRoiCoordsDf<T, MODE, ROI_ALIGN_POOL_AVG>(roi, scale, pooledH, pooledW, startW, startH, sizeH, sizeW, gh,
                                                        gw, count, sampleNum);
    } else {
        ComputeRoiCoords<T, MODE, ROI_ALIGN_POOL_AVG>(roi, scale, pooledH, pooledW, startW, startH, sizeH, sizeW, gh,
                                                      gw, count, sampleNum);
    }

    if constexpr (GRID == 0) {
        if (gh <= 0 || gw <= 0) {
            for (uint32_t c = group; c < channels; c += groups) {
                y[c * pooledH * pooledW] = WriteAsType(0.0f, static_cast<T>(0));
            }
            return;
        }
    }
    if constexpr (USE_DF && std::is_same_v<T, half> && (GRID == 2 || GRID == RUNTIME_GRID)) {
        const Df baseY = DfAdd(startH, DfMul(DfFromI64(ph), sizeH));
        const Df baseX = DfAdd(startW, DfMul(DfFromI64(pw), sizeW));
        PoolHalfGrid<GRID>(features, y, height, width, channels, groups, group, pooledH * pooledW, baseY, baseX, sizeH,
                           sizeW, sampleNum);
        return;
    }
    if constexpr (GROUPED && USE_DF && std::is_same_v<T, float>) {
        if (groups < channels || GRID != 0) {
            PoolChannelsDf<GRID>(features, y, height, width, channels, groups, group, pooledH * pooledW, ph, pw, startH,
                                 startW, sizeH, sizeW, gh, gw, count);
            return;
        }
    } else if constexpr (GROUPED && !USE_DF && (GRID == RUNTIME_GRID || (std::is_same_v<T, half> && GRID == 0))) {
        PoolChannelsF32<GRID>(features, y, height, width, channels, groups, group, pooledH * pooledW, ph, pw, startH,
                              startW, sizeH, sizeW, gh, gw, count);
        return;
    }

    if constexpr (!GROUPED && std::is_same_v<T, float> && (GRID == 0 || GRID == 1)) {
        __gm__ const float* plane = features + static_cast<int64_t>(group) * height * width;
        if constexpr (GRID == 0 && !USE_DF) {
            // Only in-plane offsets narrow to int32. Keep the full grid and
            // accumulate even out-of-bounds zeros in the original order.
            const Df inv = DfDiv(DfFromF32(1.0f), DfFromI64(count));
            Df sum = {};
            for (int64_t iy = 0; iy < gh; ++iy) {
                const float yy = SampleCoord<float>(startH, sizeH, ph, iy, gh);
                for (int64_t ix = 0; ix < gw; ++ix) {
                    const float xx = SampleCoord<float>(startW, sizeW, pw, ix, gw);
                    AccumulateSample(sum, ShortSingle(plane, height, width, yy, xx), inv);
                }
            }
            y[group * pooledH * pooledW] = sum.hi + sum.lo;
            return;
        } else if (GRID == 1 || (gh == 1 && gw == 1)) {
            const Coord yy = Center(startH, sizeH, ph);
            const Coord xx = Center(startW, sizeW, pw);
            const float value = ShortSingle(plane, height, width, yy, xx);
            // The adaptive sample has unit weight and was added to an initial zero.
            y[group * pooledH * pooledW] = GRID == 0 ? 0.0f + value : value;
            return;
        }
    }
    // Channel c belongs to group c % groups. Neighboring threads write adjacent output bins.
    for (uint32_t c = group; c < channels; c += groups) {
        __gm__ const T* plane = features + static_cast<int64_t>(c) * height * width;
        float value;
        if constexpr (GRID == 1) {
            Coord yy = Center(startH, sizeH, ph);
            Coord xx = Center(startW, sizeW, pw);
            if constexpr (USE_DF) {
                const Df sample = BilinearInterpolateDf<T>(plane, height, width, yy, xx);
                value = sample.hi + sample.lo;
            } else {
                value = BilinearInterpolate<T, ROI_ALIGN_POOL_AVG>(plane, height, width, yy, xx);
            }
        } else if constexpr (GRID == 2 && std::is_same_v<T, half> && !USE_DF) {
            // Keep one sum in registers. All four sample coordinates are
            // common across the channel planes of this output bin.
            const float y0 = SampleCoord<T>(startH, sizeH, ph, 0, 2);
            const float y1 = SampleCoord<T>(startH, sizeH, ph, 1, 2);
            const float x0 = SampleCoord<T>(startW, sizeW, pw, 0, 2);
            const float x1 = SampleCoord<T>(startW, sizeW, pw, 1, 2);
            float sum = BilinearInterpolate<T, ROI_ALIGN_POOL_AVG>(plane, height, width, y0, x0);
            sum += BilinearInterpolate<T, ROI_ALIGN_POOL_AVG>(plane, height, width, y0, x1);
            sum += BilinearInterpolate<T, ROI_ALIGN_POOL_AVG>(plane, height, width, y1, x0);
            sum += BilinearInterpolate<T, ROI_ALIGN_POOL_AVG>(plane, height, width, y1, x1);
            value = sum * 0.25f;
        } else if constexpr (!GROUPED && GRID == 2 && USE_DF && std::is_same_v<T, float>) {
            value = PoolShortTwo(plane, height, width, startH, startW, sizeH, sizeW, ph, pw);
        } else if constexpr (USE_DF) {
            value = SampleAndPoolAvgDf<T>(plane, height, width, startH, startW, sizeH, sizeW, ph, pw, gh, gw, count);
        } else {
            value = SampleAndPoolAvg<T>(plane, height, width, startH, startW, sizeH, sizeW, ph, pw, gh, gw, count);
        }
        y[c * pooledH * pooledW] = WriteAsType(value, static_cast<T>(0));
        if constexpr (!GROUPED) {
            break;
        }
    }
}

template <typename T, int32_t MODE, int32_t GRID, bool GROUPED>
__simt_vf__ __aicore__ __launch_bounds__(AVG_THREADS<GROUPED>) inline void RoiAlignAvgKernel(
    uint32_t elements, uint32_t channels, uint32_t groups, int64_t height, int64_t width, uint32_t pooledH,
    uint32_t pooledW, float scale, int64_t batchSize, __gm__ const T* features, __gm__ const T* rois, __gm__ T* y,
    __gm__ const int32_t* roisN, int32_t fixedGrid)
{
    const uint32_t tasks = GROUPED ? (elements / channels) * groups : elements;
    const uint32_t bins = pooledH * pooledW;
    // Stripe adaptive ROIs by warp to balance variable sampling counts between cores.
    constexpr bool stripeWarps = GRID == 0 && std::is_same_v<T, float>;
    const uint32_t start = stripeWarps ? ((threadIdx.x / WARP_THREADS) * gridDim.x + blockIdx.x) * WARP_THREADS +
                                             threadIdx.x % WARP_THREADS :
                                         blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t step = blockDim.x * gridDim.x;
    const int32_t sampleNum = GRID == RUNTIME_GRID ? fixedGrid : GRID;
    const bool largeGrid = IsLargeFixedGridAvg(elements, sampleNum);
    // Only output indices narrow to uint32. Feature offsets and ROI addresses remain 64-bit.
    for (uint32_t task = start; task < tasks; task += step) {
        const uint32_t plane = task / bins;
        const uint32_t bin = task - plane * bins;
        const uint32_t n = plane / groups;
        const uint32_t group = plane - n * groups;
        __gm__ T* outputBin = y + (n * channels * bins + bin);
        __gm__ const T* roi = rois + static_cast<int64_t>(n) * COORDS_PER_ROI;
        const int64_t batch = GetBatchIdx<T>(roi, roisN, n, roisN != nullptr);
        // For modes 0 and 1 the extent is at least one pixel. For aligned
        // coordinates check both endpoints because the span can be negative.
        // Leave a relative guard band around the upper bound for fp32 rounding.
        bool outside = false;
        if constexpr (MODE == ROI_ALIGN_MODE_1 || GRID == RUNTIME_GRID) {
            const float offset = MODE == ROI_ALIGN_MODE_1 ? ROI_PLUS1_OFFSET : 0.0f;
            const float shift = MODE == ROI_ALIGN_MODE_2 ? ROI_HALF_OFFSET : 0.0f;
            const float sx = (ReadAsFloat(roi[ROI_IDX_X1]) + offset) * scale - shift;
            const float sy = (ReadAsFloat(roi[ROI_IDX_Y1]) + offset) * scale - shift;
            constexpr float guard = 1.0f + 0x1p-20f;
            const float right = static_cast<float>(width) * guard;
            const float bottom = static_cast<float>(height) * guard;
            if constexpr (MODE == ROI_ALIGN_MODE_2) {
                outside = (sx > right && ReadAsFloat(roi[ROI_IDX_X2]) >= ReadAsFloat(roi[ROI_IDX_X1])) ||
                          (sy > bottom && ReadAsFloat(roi[ROI_IDX_Y2]) >= ReadAsFloat(roi[ROI_IDX_Y1]));
            } else {
                outside = sx > right || sy > bottom;
            }
        }
        if (outside || batch < 0 || batch >= batchSize) {
            for (uint32_t c = group; c < channels; c += groups) {
                outputBin[c * bins] = WriteAsType(0.0f, static_cast<T>(0));
            }
            continue;
        }

        const uint32_t ph = bin / pooledW;
        const uint32_t pw = bin - ph * pooledW;
        __gm__ const T* featureBatch = features + batch * channels * height * width;
        // For densely spaced bins, rounding the bin size before multiplying
        // by the bin index can move a sample appreciably inside a pixel.
        const bool dense = GRID == 2 && (pooledH > 4096 || pooledW > 4096);
        const bool widePlane = !GROUPED && GRID == 2 && std::is_same_v<T, float> && height * width > INT32_MAX;
        if (largeGrid || widePlane ||
            (std::is_same_v<T, float> &&
             (dense || IsNearRoiBoundary<T, MODE>(roi, scale, pooledH, pooledW, height, width)))) {
            PoolChannels<T, MODE, GRID, GROUPED, true>(roi, featureBatch, outputBin, height, width, channels, groups,
                                                       group, pooledH, pooledW, ph, pw, scale, sampleNum);
        } else {
            PoolChannels<T, MODE, GRID, GROUPED, false>(roi, featureBatch, outputBin, height, width, channels, groups,
                                                        group, pooledH, pooledW, ph, pw, scale, sampleNum);
        }
    }
}

template <typename T, int32_t MODE, int32_t GRID, bool GROUPED>
__aicore__ inline void LaunchAvg(GM_ADDR features, GM_ADDR rois, GM_ADDR roisN, GM_ADDR y,
                                 const ROIAlignTilingData& data)
{
    // Keep enough independent bins in flight before reusing a thread for more channels.
    uint32_t tile = 1;
    if constexpr (GROUPED) {
        const uint32_t capacity = data.needCoreNum * AVG_THREADS<GROUPED>;
        constexpr bool usePairs = std::is_same_v<T, half> && GRID == 1;
        // Larger fixed half grids reuse more weights per channel group. Allow
        // half a block per core after doubling the tile to avoid an extra
        // grid-stride iteration when a full block would leave a small tail.
        constexpr bool reuseWeights = std::is_same_v<T, half> && GRID == RUNTIME_GRID;
        const uint32_t minElements = reuseWeights ? capacity : 2 * capacity;
        while (tile < CHANNEL_TILE && data.totalElements >= tile * minElements &&
               (usePairs ? data.channels >= 2 * tile : data.channels > tile)) {
            tile *= 2;
        }
    }
    uint32_t groups = (static_cast<uint32_t>(data.channels) + tile - 1) / tile;
    if constexpr (GRID == 0 && GROUPED && std::is_same_v<T, float>) {
        // A warp crossing an ROI boundary can execute two different adaptive grids.
        if (tile > 1 && groups >= WARP_THREADS) {
            groups = (groups + WARP_THREADS - 1) / WARP_THREADS * WARP_THREADS;
        }
    }
    asc_vf_call<RoiAlignAvgKernel<T, MODE, GRID, GROUPED>>(
        dim3(AVG_THREADS<GROUPED>), static_cast<uint32_t>(data.totalElements), static_cast<uint32_t>(data.channels),
        groups, data.height, data.width, static_cast<uint32_t>(data.pooledHeight),
        static_cast<uint32_t>(data.pooledWidth), data.spatialScale, data.batchSize, (__gm__ const T*)features,
        (__gm__ const T*)rois, (__gm__ T*)y, data.hasRoisN ? (__gm__ const int32_t*)roisN : nullptr, data.sampleNum);
}

template <typename T, int32_t MODE, bool GROUPED>
__aicore__ inline void DispatchAvg(GM_ADDR features, GM_ADDR rois, GM_ADDR roisN, GM_ADDR y,
                                   const ROIAlignTilingData& data)
{
    if (data.sampleNum == 1) {
        LaunchAvg<T, MODE, 1, GROUPED>(features, rois, roisN, y, data);
    } else if (data.sampleNum == 2) {
        LaunchAvg<T, MODE, 2, GROUPED>(features, rois, roisN, y, data);
    } else if (data.sampleNum > 2) {
        LaunchAvg<T, MODE, RUNTIME_GRID, GROUPED>(features, rois, roisN, y, data);
    } else {
        LaunchAvg<T, MODE, 0, GROUPED>(features, rois, roisN, y, data);
    }
}

template <typename T, int32_t MODE>
__aicore__ inline bool TryAvg(GM_ADDR features, GM_ADDR rois, GM_ADDR roisN, GM_ADDR y, const ROIAlignTilingData& data)
{
    // One warp per core covers short outputs. Its fixed 2x2 fp32 path keeps
    // both the interpolator and the feature offsets safe for wide planes.
    if constexpr (std::is_same_v<T, float>) {
        if (data.sampleNum == 2 && data.totalElements > 0 && data.totalElements <= data.needCoreNum * WARP_THREADS &&
            data.height > 0 && data.width > 0) {
            LaunchAvg<T, MODE, 2, false>(features, rois, roisN, y, data);
            return true;
        }
    }
    // The grouped kernel narrows plane offsets to int32 and compares pixel bounds in fp32.
    // Larger input axes and planes use the general 64-bit interpolation path.
    if (data.totalElements <= 0 || data.height <= 0 || data.width <= 0 || data.height > MAX_EXACT_AXIS ||
        data.width > MAX_EXACT_AXIS || data.height * data.width > INT32_MAX) {
        return false;
    }
    if constexpr (std::is_same_v<T, float>) {
        if (data.pooledHeight > MAX_EXACT_AXIS || data.pooledWidth > MAX_EXACT_AXIS) {
            return false;
        }
    }
    if (data.totalElements > data.needCoreNum * WARP_THREADS) {
        DispatchAvg<T, MODE, true>(features, rois, roisN, y, data);
    } else {
        DispatchAvg<T, MODE, false>(features, rois, roisN, y, data);
    }
    return true;
}
} // namespace NsROIAlign
#endif // ROI_ALIGN_AVG_SIMT_H_
