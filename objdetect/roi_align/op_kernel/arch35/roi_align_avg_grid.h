/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ROI_ALIGN_AVG_GRID_H_
#define ROI_ALIGN_AVG_GRID_H_

#include "roi_align_simt.h"

namespace NsROIAlign {
constexpr uint32_t CHANNEL_TILE = 8;
constexpr int32_t RUNTIME_GRID = -1;

__simt_callee__ __aicore__ inline Df DfAddFinite(Df a, Df b)
{
    Df s = DfTwoSum(a.hi, b.hi);
    const Df t = DfTwoSum(a.lo, b.lo);
    s.lo += t.hi;
    s = DfQuickTwoSum(s.hi, s.lo);
    s.lo += t.lo;
    return DfQuickTwoSum(s.hi, s.lo);
}

__simt_callee__ __aicore__ inline Df DfMulFinite(Df a, Df b)
{
    const Df pe = DfTwoProd(a.hi, b.hi);
    const float e = pe.lo + (a.hi * b.lo + a.lo * b.hi);
    return DfQuickTwoSum(pe.hi, e);
}

// For small feature planes the integer part is exactly representable in fp32.
// Compute the two neighbors once per axis and reuse the weights across channel planes.
struct AxisWeights {
    int32_t low;
    int32_t high;
    Df loWeight;
    Df hiWeight;
};

__simt_callee__ __aicore__ inline AxisWeights GetAxis(Df coord, int32_t length)
{
    coord = DfLeConst(coord, 0.0f) ? DfFromF32(0.0f) : coord;
    int32_t low = static_cast<int32_t>(coord.hi);
    // Callers already applied DfSnapSpurious. At an integer hi any remaining
    // negative residual, including the exact threshold, floors to the previous pixel.
    if (low > 0 && static_cast<float>(low) == coord.hi && coord.lo < 0.0f) {
        --low;
    }
    if (low >= length - 1) {
        return {length - 1, length - 1, DfFromF32(1.0f), DfFromF32(0.0f)};
    }
    const Df delta = DfAddFinite(coord, DfFromF32(-static_cast<float>(low)));
    return {low, low + 1, DfAddFinite(DfFromF32(1.0f), DfNeg(delta)), delta};
}

// A fixed grid has at most 46340 points per axis. The half-integer
// numerator and denominator are exact floats, so only the quotient needs a residual.
template <int32_t GRID>
__simt_callee__ __aicore__ inline Df SamplePosition(Df base, Df size, int64_t index, Df grid)
{
    if constexpr (GRID == 0) {
        Df t = DfAdd(DfFromF32(static_cast<float>(index)), DfFromF32(BIN_CENTER_OFFSET));
        return DfAdd(base, DfMul(DfDiv(t, grid), size));
    }
    const float num = static_cast<float>(index) + BIN_CENTER_OFFSET;
    Df fraction;
    if constexpr (GRID > 0) {
        fraction = DfFromF32(num / GRID);
    } else {
        const float q = num / grid.hi;
        const Df prod = DfTwoProd(q, grid.hi);
        fraction = DfQuickTwoSum(q, ((num - prod.hi) - prod.lo) / grid.hi);
    }
    return DfAddFinite(base, DfMulFinite(fraction, size));
}

__simt_callee__ __aicore__ inline bool ValidPosition(Df pos, int32_t length)
{
    return isfinite(pos.hi) && !DfLtConst(pos, OUT_OF_BOUNDS_MARGIN) && !DfGtConst(pos, static_cast<float>(length));
}

// Consume one run with common low/high pixels. Invalid samples have zero
// contribution and still count in the denominator. This works in either direction.
template <int32_t GRID>
__simt_callee__ __aicore__ inline bool NextAxisRun(Df base, Df size, int32_t length, int32_t grid, int32_t& index,
                                                   AxisWeights& run)
{
    const Df g = DfFromF32(static_cast<float>(grid));
    while (index < grid) {
        const Df pos = DfSnapSpurious(SamplePosition<GRID>(base, size, index++, g));
        if (!ValidPosition(pos, length)) {
            if ((DfGtConst(pos, static_cast<float>(length)) && size.hi >= 0.0f) ||
                (DfLtConst(pos, OUT_OF_BOUNDS_MARGIN) && size.hi <= 0.0f)) {
                index = grid;
                return false;
            }
            continue;
        }
        run = GetAxis(pos, length);
        if constexpr (GRID == RUNTIME_GRID) {
            // Equally spaced samples within one affine segment have a mean
            // weight equal to the mean of the endpoint weights. Never span
            // the clamp at zero, even though the two pixel indices agree.
            if (index == 1) {
                const Df end = DfSnapSpurious(SamplePosition<GRID>(base, size, grid - 1, g));
                if (ValidPosition(end, length) && DfLeConst(pos, 0.0f) == DfLeConst(end, 0.0f)) {
                    const AxisWeights last = GetAxis(end, length);
                    if (last.low == run.low) {
                        const Df scale = DfFromF32(static_cast<float>(grid) * 0.5f);
                        run.loWeight = DfMulFinite(DfAddFinite(run.loWeight, last.loWeight), scale);
                        run.hiWeight = DfMulFinite(DfAddFinite(run.hiWeight, last.hiWeight), scale);
                        index = grid;
                        return true;
                    }
                }
            }
        }
        while (index < grid) {
            const Df next = DfSnapSpurious(SamplePosition<GRID>(base, size, index, g));
            if (!ValidPosition(next, length)) {
                index = grid;
                break;
            }
            const AxisWeights item = GetAxis(next, length);
            if (item.low != run.low) {
                break;
            }
            run.loWeight = DfAddFinite(run.loWeight, item.loWeight);
            run.hiWeight = DfAddFinite(run.hiWeight, item.hiWeight);
            ++index;
        }
        return true;
    }
    return false;
}

// Accumulate the high products with error-free sums and collect the
// product and addition residuals separately. The two parts may overlap.
// FP32 rounds them once, while FP16 large grids renormalize for accumulation.
__simt_callee__ __aicore__ inline Df InterpolateFinite(Df w1, Df w2, Df w3, Df w4, float v1, float v2, float v3,
                                                       float v4)
{
    const Df a = DfTwoProd(w1.hi, v1);
    const Df b = DfTwoProd(w2.hi, v2);
    const Df c = DfTwoProd(w3.hi, v3);
    const Df d = DfTwoProd(w4.hi, v4);
    const Df top = DfTwoSum(a.hi, b.hi);
    const Df bottom = DfTwoSum(c.hi, d.hi);
    const Df total = DfTwoSum(top.hi, bottom.hi);
    const float topLo = fmaf(w1.lo, v1, a.lo) + fmaf(w2.lo, v2, b.lo) + top.lo;
    const float bottomLo = fmaf(w3.lo, v3, c.lo) + fmaf(w4.lo, v4, d.lo) + bottom.lo;
    return {total.hi, total.lo + (topLo + bottomLo)};
}

__simt_callee__ __aicore__ inline Df HalfGridSum(Df a, Df b, Df c, Df d, float p, float q, float r, float s)
{
    // Even 46340^2 finite half samples fit in fp32. Keep the residual of
    // every product and addition until the final division.
    if (isfinite(p) && isfinite(q) && isfinite(r) && isfinite(s)) {
        const Df parts = InterpolateFinite(a, b, c, d, p, q, r, s);
        return DfTwoSum(parts.hi, parts.lo);
    }
    Df sum = DfWeightedValue(a, p);
    sum = DfAdd(sum, DfWeightedValue(b, q));
    sum = DfAdd(sum, DfWeightedValue(c, r));
    return DfAdd(sum, DfWeightedValue(d, s));
}

template <int32_t GRID>
__simt_callee__ __aicore__ inline void PoolHalfGrid(__gm__ const half* features, __gm__ half* y, int32_t height,
                                                    int32_t width, uint32_t channels, uint32_t groups, uint32_t group,
                                                    uint32_t bins, Df baseY, Df baseX, Df sizeH, Df sizeW, int32_t grid)
{
    Df acc[CHANNEL_TILE] = {};
    int32_t iy = 0;
    AxisWeights v;
    while (NextAxisRun<GRID>(baseY, sizeH, height, grid, iy, v)) {
        const int32_t row0 = v.low * width;
        const int32_t row1 = v.high * width;
        int32_t ix = 0;
        AxisWeights u;
        while (NextAxisRun<GRID>(baseX, sizeW, width, grid, ix, u)) {
            const Df a = DfMulFinite(v.loWeight, u.loWeight);
            const Df b = DfMulFinite(v.loWeight, u.hiWeight);
            const Df c = DfMulFinite(v.hiWeight, u.loWeight);
            const Df d = DfMulFinite(v.hiWeight, u.hiWeight);
            uint32_t i = 0;
            for (uint32_t ch = group; ch < channels; ch += groups, ++i) {
                __gm__ const half* src = features + static_cast<int64_t>(ch) * height * width;
                const Df value = HalfGridSum(a, b, c, d, ReadAsFloat(src[row0 + u.low]),
                                             ReadAsFloat(src[row0 + u.high]), ReadAsFloat(src[row1 + u.low]),
                                             ReadAsFloat(src[row1 + u.high]));
                acc[i] = DfAdd(acc[i], value);
            }
        }
    }
    const Df count = DfFromI64(static_cast<int64_t>(grid) * grid);
    uint32_t i = 0;
    for (uint32_t ch = group; ch < channels; ch += groups, ++i) {
        if constexpr (GRID == 2) {
            // The power-of-two denominator scales both parts exactly.
            y[ch * bins] = __float2half(acc[i].hi * 0.25f + acc[i].lo * 0.25f);
        } else {
            const Df result = DfDiv(acc[i], count);
            y[ch * bins] = __float2half(result.hi + result.lo);
        }
    }
}
} // namespace NsROIAlign
#endif // ROI_ALIGN_AVG_GRID_H_
