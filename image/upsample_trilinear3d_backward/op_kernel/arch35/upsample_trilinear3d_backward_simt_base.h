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
 * \file upsample_trilinear3d_backward_simt_base.h
 * \brief
 */
#ifndef UPSAMPLE_TRILINEAR3D_BACKWARD_SIMT_BASE_H
#define UPSAMPLE_TRILINEAR3D_BACKWARD_SIMT_BASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"
#include "./upsample_trilinear3d_backward_tiling_data.h"

namespace UpsampleTrilinear3dBackward {
using namespace AscendC;

const int32_t TRILINEAR_THREAD_NUM_B32 = 2048;
const int32_t TRILINEAR_THREAD_NUM_B64 = 1024;
const uint64_t TRILINEAR_SCH_ID_1 = 1;
const uint64_t TRILINEAR_SCH_ID_2 = 2;
const uint64_t TRILINEAR_SCH_ID_3 = 3;

/*
 * 三线性插值反向，gather 视角（与 PyTorch CPU 参考实现逐位对齐，含 INF/NAN 语义）：
 *   gradInput(dst) = Σ_{src} gradOut(src) * λD(src,dst) * λH(src,dst) * λW(src,dst)
 *
 * 每维坐标映射（src 为 gradOut 下标，dst 为 gradInput 下标，srcLen 为 gradOut 维长，
 * dstLen 为 gradInput 维长，scale = dstLen/srcLen 即 gradInput/gradOut）：
 *   1. 恒等维（srcLen == dstLen，上游已保证 scale == 1）：
 *      i0 == i1 == src，λ0 = 1、λ1 = 0，两项累加均落在 src 上。
 *      —— 参考实现在此维上不做插值，但第二项 val*0 仍会累加，INF 输入时产生 NAN，
 *         纯拷贝路径无法复现该语义，故本实现不设拷贝快路径。
 *   2. 非恒等维：
 *      real = alignCorners ? src*scale : max(0, (src+0.5)*scale-0.5)
 *      i0 = floor(real)，i1 = (i0 < dstLen-1) ? i0+1 : i0
 *      λ0 = 1-frac（指向 i0），λ1 = frac（指向 i1）
 *
 * INF/NAN 约束（与参考实现一致，mix_tolerance 要求 NaN==NaN、同号 inf==inf）：
 *   - 命中目标的组合即使权重为 0 也必须累加（INF*0=NAN 会落到该目标上），
 *     仅允许跳过"该维 i0/i1 均不等于 dst"的 src；
 *   - 坍缩维（i0 == i1 == dst，恒等维或右边界）的两项 λ0/λ1 必须分别累加，
 *     不可合并权重（λ1 可能为 0）。
 * 注：SIMT 环境下 ceilf/floorf/fmaxf 不可用，以截断+比较实现。
 */

// 自实现 ceilf（截断后比较修正），避免依赖 SIMT math 库
__simt_callee__ __aicore__ __attribute__((always_inline)) inline float TrilinearCeilF(float x)
{
    float f = static_cast<float>(static_cast<int64_t>(x));
    if (f < x) {
        f += 1.0f;
    }
    return f;
}

// 计算输出点 dstIdx 在源侧(gradOut)的非零贡献区间 [start, end)，clamp 到 [0, srcLen)
template <typename T2>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeSrcRange(T2 dstIdx, float scale, T2 srcLen,
                                                                                      T2 dstLen, bool alignCorners,
                                                                                      T2& start, T2& end)
{
    if (srcLen == dstLen) {
        // 恒等维仅 src == dst 命中
        start = dstIdx;
        end = dstIdx + 1;
        return;
    }
    if (scale <= 0.0f) { // 仅 alignCorners 且 srcLen==1 时出现：所有源点 real=0，i1==1 命中 dst=1
        start = 0;
        end = (dstIdx == 0 || (dstIdx == 1 && dstLen > 1)) ? srcLen : 0;
        return;
    }
    float lo;
    float hi;
    float dst = static_cast<float>(dstIdx);
    if (alignCorners) {
        lo = (dst - 1.0f) / scale;
        hi = (dst + 1.0f) / scale;
    } else {
        lo = (dst - 0.5f) / scale - 0.5f;
        hi = (dst + 1.5f) / scale - 0.5f;
    }
    float loCeil = TrilinearCeilF(lo);
    float hiCeil = TrilinearCeilF(hi);
    int64_t startI = (loCeil < 0.0f) ? 0 : static_cast<int64_t>(loCeil);
    int64_t endI = (hiCeil < 0.0f) ? 0 : static_cast<int64_t>(hiCeil);
    if (dstIdx <= 1) {
        // real 被截断到 0 的源点（non-align 且 scale<1 时 real(src=0)<0）经 i1==1 命中 dst=1，
        // 其原始 real 位于区间外，需将下界放开到 0
        startI = 0;
    }
    // 盒式边界 ±1 宽放：设备端标量除法（AICore fdiv 走 rcp+mul 双舍入，非正确舍入）的商
    // 在整数上方 ~1ULP 处抖动，使 ceil 越过整数落点源点（实测 dst=22, scale=fl32(4.2)：
    // 21/scale 精确值 5.0000002，正确舍入为 5.0，设备双舍入为 5.0000002 -> ceil=6，
    // 漏掉 src=5 的 λB=0 项 -> INF*0=NAN 丢失，golden 判 NaN 而 kernel 为 0）。
    // 盒式仅为剪枝优化，±1 保证任何舍入路径下不漏目标；多余源点由 i0/i1 命中检查过滤。
    startI = (startI > 0) ? (startI - 1) : 0;
    endI = (endI + 1 > static_cast<int64_t>(srcLen)) ? static_cast<int64_t>(srcLen) : (endI + 1);
    start = static_cast<T2>(startI);
    end = static_cast<T2>(endI);
    if (start > srcLen) {
        start = srcLen;
    }
    if (end > srcLen) {
        end = srcLen;
    }
    if (end < start) {
        end = start;
    }
}

// 计算源点 srcIdx 的一维插值坐标与权重：i0/i1 为目标侧(gradInput)邻居下标，
// lamA 指向 i0，lamB 指向 i1；i0 == i1（恒等维或右边界坍缩）时两项均指向 i0。
// real 以 fp32 计算（AICore 禁止 double 运算）；golden/参考实现采用相同的 fp32 坐标模型
// （见 tests/assets/golden.py 的 _dim_coords），含相同的整数落点吸附规则，保证
// λ=0 项（INF*0=NAN 语义）的分类在两侧逐位一致。
template <typename T2>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeDimCoord(T2 srcIdx, float scale, T2 srcLen,
                                                                                      T2 dstLen, bool alignCorners,
                                                                                      T2& i0, T2& i1, float& lamA,
                                                                                      float& lamB)
{
    if (srcLen == dstLen) {
        // 恒等维：参考实现两项累加均落在 src（λ=1/λ=0），INF 输入时 src 处为 NAN
        i0 = srcIdx;
        i1 = srcIdx;
        lamA = 1.0f;
        lamB = 0.0f;
        return;
    }
    float src = static_cast<float>(srcIdx);
    float real = alignCorners ? (src * scale) : ((src + 0.5f) * scale - 0.5f);
    if (real < 0.0f) {
        real = 0.0f; // area_pixel_compute_source_index 的非负截断
    }
    // 正常语义下 real < dstLen；对异常 attr scale 做防御，保证截断后下标不越界
    float cap = static_cast<float>(dstLen);
    if (real > cap) {
        real = cap;
    }
    // 整数落点吸附（与 golden 的 _dim_coords 同款规则）：fp32 乘法（含编译器 FMA 融合）在
    // 数学整数落点处可偏离数个 ULP（如 23*fl32(95/23)=95.00001），使 λ=0 项（INF*0=NAN）
    // 分类分歧。两侧统一吸附后 FMA/非 FMA/不同舍入路径的坐标在整数落点处归一，
    // 模式逐位一致；有理坐标到最近整数的真实距离 >= 1/(srcLen-1)，远大于吸附阈值，
    // 不会误吸附；有限值即使误吸附也仅 ε 级权重变化（输出 dtype 不可见）。
    float rint = static_cast<float>(static_cast<int64_t>(real + 0.5f)); // real >= 0，round-half-up
    float snapDelta = real - rint;
    if (snapDelta < 0.0f) {
        snapDelta = -snapDelta;
    }
    // 吸附阈值 = min(3 ULP 舍入覆盖, 真实最小小数部分 × 0.4)
    // 前者覆盖 fp32 乘法/FMA 在数学整数落点的 2~3 ULP 偏差(设计初衷);
    // 后者防止大维度(srcLen→2^20)时小数部分(1/(srcLen-1)≈9.5e-7)被吞掉 —
    // 无此下界时 real>~84 万后 20% 非整数落点被误吸附, lambda 偏差最大 25%
    // 边界说明: srcLen 接近 2^20 且 real≳1e6 时, fp32 的 1 ULP(≈0.06)可能超过
    // 可吸附阈值(≈3.8e-7), FMA/非 FMA 的舍入差异会超出吸附范围, λ=0 项(INF×0=NaN)
    // 的整点分类理论上仍可与 golden 分歧 —— 大维度+非有限值失配优先排查此处
    float snapNoise = (real + 1.0f) * 2.38e-7f;
    float minFrac = 0.4f / static_cast<float>(srcLen - 1);
    if (minFrac < snapNoise) {
        snapNoise = minFrac;
    }
    if (snapDelta <= snapNoise) {
        real = rint;
    }
    float f0 = static_cast<float>(static_cast<int64_t>(real)); // real >= 0，向零截断即 floor
    T2 idx0 = static_cast<T2>(f0);
    if (idx0 > dstLen - 1) {
        idx0 = dstLen - 1;
    }
    float frac = real - f0;
    i0 = idx0;
    i1 = (i0 < dstLen - 1) ? (i0 + 1) : i0;
    lamA = 1.0f - frac;
    lamB = frac;
}

// 对 gradInput 的 (dstD, dstH, dstW) 点执行三线性反向 gather 求和，srcBase 为该 (n, c) 平面的源起始偏移
template <typename T1, typename T2>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void TrilinearGatherSum(
    __gm__ T1* inputGm, T2 srcBase, T2 dstD, T2 dstH, T2 dstW, T2 lenSrcD, T2 lenSrcH, T2 lenSrcW, T2 lenDstD,
    T2 lenDstH, T2 lenDstW, float scaleD, float scaleH, float scaleW, bool alignCorners, float& grad)
{
    T2 xStart = 0, xEnd = 0, yStart = 0, yEnd = 0, zStart = 0, zEnd = 0;
    ComputeSrcRange<T2>(dstD, scaleD, lenSrcD, lenDstD, alignCorners, xStart, xEnd);
    ComputeSrcRange<T2>(dstH, scaleH, lenSrcH, lenDstH, alignCorners, yStart, yEnd);
    ComputeSrcRange<T2>(dstW, scaleW, lenSrcW, lenDstW, alignCorners, zStart, zEnd);
    if (xStart >= xEnd || yStart >= yEnd || zStart >= zEnd) {
        return;
    }
    T2 lenSrcHw = lenSrcH * lenSrcW;
    // 分层累加（x/y/z 三级求和树）：fp32 平铺顺序累加的舍入误差随项数按 O(n^1.5·ULP)
    // 增长，重下采样构型（单输出点多源，实测 L0 下采样用例 mare 超 5 倍比值）在
    // |g| 刚过 small_value 的抵消位置误差可达数个 ULP；按 x/y 分块累加将误差降到
    // O(log n·ULP)。语义安全：所有项仍逐项累加恰好一次（INF*0=NAN 落位不变），
    // NaN/±INF 的分类与累加顺序无关。
    for (T2 x = xStart; x < xEnd; x++) {
        T2 i0D = 0, i1D = 0;
        float lamAD = 0.0f, lamBD = 0.0f;
        ComputeDimCoord<T2>(x, scaleD, lenSrcD, lenDstD, alignCorners, i0D, i1D, lamAD, lamBD);
        bool matchAD = (i0D == dstD);
        bool matchBD = (i1D == dstD);
        if (!matchAD && !matchBD) {
            continue; // 该 src 在 D 维无命中组合
        }
        float wD = matchAD ? lamAD : lamBD;
        float wD2 = lamBD;
        bool dupD = matchAD && matchBD;
        float gradX = 0.0f; // x 级部分和
        for (T2 y = yStart; y < yEnd; y++) {
            T2 i0H = 0, i1H = 0;
            float lamAH = 0.0f, lamBH = 0.0f;
            ComputeDimCoord<T2>(y, scaleH, lenSrcH, lenDstH, alignCorners, i0H, i1H, lamAH, lamBH);
            bool matchAH = (i0H == dstH);
            bool matchBH = (i1H == dstH);
            if (!matchAH && !matchBH) {
                continue;
            }
            float wH = matchAH ? lamAH : lamBH;
            float wH2 = lamBH;
            bool dupH = matchAH && matchBH;
            T2 rowOffset = srcBase + x * lenSrcHw + y * lenSrcW;
            float gradXY = 0.0f; // (x, y) 级部分和
            for (T2 z = zStart; z < zEnd; z++) {
                T2 i0W = 0, i1W = 0;
                float lamAW = 0.0f, lamBW = 0.0f;
                ComputeDimCoord<T2>(z, scaleW, lenSrcW, lenDstW, alignCorners, i0W, i1W, lamAW, lamBW);
                bool matchAW = (i0W == dstW);
                bool matchBW = (i1W == dstW);
                if (!matchAW && !matchBW) {
                    continue;
                }
                float wW = matchAW ? lamAW : lamBW;
                float wW2 = lamBW;
                bool dupW = matchAW && matchBW;
                float val = static_cast<float>(inputGm[rowOffset + z]);
                // 主组合 + 坍缩维展开的全部命中组合；零权重命中组合不跳过（INF*0=NAN 语义）
                gradXY += val * wD * wH * wW;
                if (dupD) {
                    gradXY += val * wD2 * wH * wW;
                }
                if (dupH) {
                    gradXY += val * wD * wH2 * wW;
                }
                if (dupW) {
                    gradXY += val * wD * wH * wW2;
                }
                if (dupD && dupH) {
                    gradXY += val * wD2 * wH2 * wW;
                }
                if (dupD && dupW) {
                    gradXY += val * wD2 * wH * wW2;
                }
                if (dupH && dupW) {
                    gradXY += val * wD * wH2 * wW2;
                }
                if (dupD && dupH && dupW) {
                    gradXY += val * wD2 * wH2 * wW2;
                }
            }
            gradX += gradXY;
        }
        grad += gradX;
    }
}

// schId=3: ncdhw 分线程，每线程独立处理一个输出点（N 为 nc 合并下标）
template <typename T1, typename T2>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeForSplitNcdhw(
    __gm__ T1* inputGm, __gm__ T1* outputGm, T2 lenSrcW, T2 lenSrcHw, T2 lenSrcDhw, T2 N, T2 dstD, T2 dstH, T2 dstW,
    T2 lenSrcD, T2 lenSrcH, T2 lenDstD, T2 lenDstH, T2 lenDstW, float scaleD, float scaleH, float scaleW,
    bool alignCorners, T2 yGmIdx)
{
    float grad = 0;
    T2 srcBase = N * lenSrcDhw;
    TrilinearGatherSum<T1, T2>(inputGm, srcBase, dstD, dstH, dstW, lenSrcD, lenSrcH, lenSrcW, lenDstD, lenDstH, lenDstW,
                               scaleD, scaleH, scaleW, alignCorners, grad);
    outputGm[yGmIdx] = static_cast<T1>(grad);
}

// schId=1: dhw 分线程，nc 拉成一维循环
template <typename T1, typename T2>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeForSplitDhw(
    __gm__ T1* inputGm, __gm__ T1* outputGm, T2 lenNc, T2 lenSrcW, T2 lenSrcHw, T2 lenSrcDhw, T2 lenDstDhw, T2 dstD,
    T2 dstH, T2 dstW, T2 lenSrcD, T2 lenSrcH, T2 lenDstD, T2 lenDstH, T2 lenDstW, float scaleD, float scaleH,
    float scaleW, bool alignCorners, T2 yGmIdx)
{
    for (T2 nc = 0; nc < lenNc; nc++) {
        float grad = 0;
        T2 srcBase = nc * lenSrcDhw;
        TrilinearGatherSum<T1, T2>(inputGm, srcBase, dstD, dstH, dstW, lenSrcD, lenSrcH, lenSrcW, lenDstD, lenDstH,
                                   lenDstW, scaleD, scaleH, scaleW, alignCorners, grad);
        T2 outOffset = nc * lenDstDhw + yGmIdx;
        outputGm[outOffset] = static_cast<T1>(grad);
    }
}

// schId=2: cdhw 分线程，n 维循环
template <typename T1, typename T2>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void ComputeForSplitCdhw(
    __gm__ T1* inputGm, __gm__ T1* outputGm, T2 lenN, T2 lenC, T2 lenSrcW, T2 lenSrcHw, T2 lenSrcDhw, T2 lenDstDhw,
    T2 C, T2 dstD, T2 dstH, T2 dstW, T2 lenSrcD, T2 lenSrcH, T2 lenDstD, T2 lenDstH, T2 lenDstW, float scaleD,
    float scaleH, float scaleW, bool alignCorners, T2 yGmIdx)
{
    for (T2 n = 0; n < lenN; n++) {
        float grad = 0;
        T2 srcBase = (n * lenC + C) * lenSrcDhw;
        TrilinearGatherSum<T1, T2>(inputGm, srcBase, dstD, dstH, dstW, lenSrcD, lenSrcH, lenSrcW, lenDstD, lenDstH,
                                   lenDstW, scaleD, scaleH, scaleW, alignCorners, grad);
        T2 outOffset = n * lenC * lenDstDhw + yGmIdx;
        outputGm[outOffset] = static_cast<T1>(grad);
    }
}

template <typename T1, typename T2, uint64_t schId>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline void SimtCompute(
    __gm__ T1* inputGm, __gm__ T1* outputGm, T2 blkStartOffset, T2 blkProcessNum, T2 lenN, T2 lenC, T2 mD, T2 shiftD,
    T2 mH, T2 shiftH, T2 mW, T2 shiftW, T2 lenSrcD, T2 lenSrcH, T2 lenSrcW, T2 lenDstD, T2 lenDstH, T2 lenDstW,
    float scaleD, float scaleH, float scaleW, bool alignCorners)
{
    for (T2 idx = static_cast<T2>(threadIdx.x); idx < blkProcessNum; idx += static_cast<T2>(blockDim.x)) {
        T2 yGmIdx = blkStartOffset + idx;
        T2 W = 0, H = 0, D = 0, C = 0, N = 0;
#ifdef ASCENDC_CPU_DEBUG
        // CPU 仿真下 GetUintDivMagicAndShift 依赖的位计数实现不可用，退化为普通除法
        T2 tempRes = yGmIdx / lenDstW;
        W = yGmIdx - tempRes * lenDstW;
        if constexpr (schId == TRILINEAR_SCH_ID_1) {
            D = tempRes / lenDstH;
            H = tempRes - D * lenDstH;
        }
        if constexpr (schId == TRILINEAR_SCH_ID_2) {
            T2 tempRes1 = tempRes / lenDstH;
            H = tempRes - tempRes1 * lenDstH;
            C = tempRes1 / lenDstD;
            D = tempRes1 - C * lenDstD;
        }
        if constexpr (schId == TRILINEAR_SCH_ID_3) {
            T2 tempRes1 = tempRes / lenDstH;
            H = tempRes - tempRes1 * lenDstH;
            N = tempRes1 / lenDstD;
            D = tempRes1 - N * lenDstD;
        }
#else
        T2 tempRes = Simt::UintDiv(yGmIdx, mW, shiftW);
        W = yGmIdx - tempRes * lenDstW;
        if constexpr (schId == TRILINEAR_SCH_ID_1) {
            D = Simt::UintDiv(tempRes, mH, shiftH);
            H = tempRes - D * lenDstH;
        }
        if constexpr (schId == TRILINEAR_SCH_ID_2) {
            T2 tempRes1 = Simt::UintDiv(tempRes, mH, shiftH);
            H = tempRes - tempRes1 * lenDstH;
            C = Simt::UintDiv(tempRes1, mD, shiftD);
            D = tempRes1 - C * lenDstD;
        }
        if constexpr (schId == TRILINEAR_SCH_ID_3) {
            T2 tempRes1 = Simt::UintDiv(tempRes, mH, shiftH);
            H = tempRes - tempRes1 * lenDstH;
            N = Simt::UintDiv(tempRes1, mD, shiftD);
            D = tempRes1 - N * lenDstD;
        }
#endif
        if constexpr (schId == TRILINEAR_SCH_ID_3) {
            ComputeForSplitNcdhw<T1, T2>(inputGm, outputGm, lenSrcW, lenSrcH * lenSrcW, lenSrcD * lenSrcH * lenSrcW, N,
                                         D, H, W, lenSrcD, lenSrcH, lenDstD, lenDstH, lenDstW, scaleD, scaleH, scaleW,
                                         alignCorners, yGmIdx);
        }
        if constexpr (schId == TRILINEAR_SCH_ID_1) {
            ComputeForSplitDhw<T1, T2>(inputGm, outputGm, lenN, lenSrcW, lenSrcH * lenSrcW, lenSrcD * lenSrcH * lenSrcW,
                                       lenDstD * lenDstH * lenDstW, D, H, W, lenSrcD, lenSrcH, lenDstD, lenDstH,
                                       lenDstW, scaleD, scaleH, scaleW, alignCorners, yGmIdx);
        }
        if constexpr (schId == TRILINEAR_SCH_ID_2) {
            ComputeForSplitCdhw<T1, T2>(inputGm, outputGm, lenN, lenC, lenSrcW, lenSrcH * lenSrcW,
                                        lenSrcD * lenSrcH * lenSrcW, lenDstD * lenDstH * lenDstW, C, D, H, W, lenSrcD,
                                        lenSrcH, lenDstD, lenDstH, lenDstW, scaleD, scaleH, scaleW, alignCorners,
                                        yGmIdx);
        }
    }
}

template <typename T1, typename T2, uint64_t schId>
__simt_vf__ LAUNCH_BOUND(TRILINEAR_THREAD_NUM_B32) __aicore__
    void TrilinearCalleeInt32(__gm__ T1* inputGm, __gm__ T1* outputGm, T2 blkStartOffset, T2 blkProcessNum, T2 lenN,
                              T2 lenC, T2 mD, T2 shiftD, T2 mH, T2 shiftH, T2 mW, T2 shiftW, T2 lenSrcD, T2 lenSrcH,
                              T2 lenSrcW, T2 lenDstD, T2 lenDstH, T2 lenDstW, float scaleD, float scaleH, float scaleW,
                              bool alignCorners)
{
    SimtCompute<T1, T2, schId>(inputGm, outputGm, blkStartOffset, blkProcessNum, lenN, lenC, mD, shiftD, mH, shiftH, mW,
                               shiftW, lenSrcD, lenSrcH, lenSrcW, lenDstD, lenDstH, lenDstW, scaleD, scaleH, scaleW,
                               alignCorners);
}

template <typename T1, typename T2, uint64_t schId>
__simt_vf__ LAUNCH_BOUND(TRILINEAR_THREAD_NUM_B64) __aicore__
    void TrilinearCalleeInt64(__gm__ T1* inputGm, __gm__ T1* outputGm, T2 blkStartOffset, T2 blkProcessNum, T2 lenN,
                              T2 lenC, T2 mD, T2 shiftD, T2 mH, T2 shiftH, T2 mW, T2 shiftW, T2 lenSrcD, T2 lenSrcH,
                              T2 lenSrcW, T2 lenDstD, T2 lenDstH, T2 lenDstW, float scaleD, float scaleH, float scaleW,
                              bool alignCorners)
{
    SimtCompute<T1, T2, schId>(inputGm, outputGm, blkStartOffset, blkProcessNum, lenN, lenC, mD, shiftD, mH, shiftH, mW,
                               shiftW, lenSrcD, lenSrcH, lenSrcW, lenDstD, lenDstH, lenDstW, scaleD, scaleH, scaleW,
                               alignCorners);
}
} // namespace UpsampleTrilinear3dBackward
#endif // UPSAMPLE_TRILINEAR3D_BACKWARD_SIMT_BASE_H
