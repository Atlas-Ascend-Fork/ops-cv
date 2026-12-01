/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _ROI_EXTRACTOR_SIMT_H_
#define _ROI_EXTRACTOR_SIMT_H_

#include "simt_api/common_functions.h"
#include "simt_api/math_functions.h"
#include "simt_api/asc_fp16.h" // __half2float/__float2half
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "roi_extractor_tiling_data.h"
#include "roi_extractor_tiling_key.h"

// ============================================================================
// RoiExtractor SIMT kernel（deformable_roi_pool 同构样板）
// 结构：核间按 RoI（perCoreRois）→ 核内 256 线程按输出元素 (C·pH·pW) stride 遍历
// 数据流：GM 直读特征图 4 邻居（NCHW 线性寻址）→ fp32 域加权累加 → GM 直写 y（原位原序）
// 数学语义（TIK 真值）：左开右闭层级/越界 clamp 外推/grid=ceil(bin)
// ============================================================================

namespace REX {

using namespace AscendC;

// dtype 整型模式 → C++ 类型映射（DTYPE_MODE(UINT) 经 Host 决策进入模板）
template <int DTYPE_MODE>
struct RexDtypeTraits;
template <>
struct RexDtypeTraits<TPL_DTYPE_FP32> {
    using Type = float;
};
template <>
struct RexDtypeTraits<TPL_DTYPE_FP16> {
    using Type = half;
};

// dtype 升降精度（deformable_roi_pool 同款内联转换）
template <typename T>
__simt_callee__ inline float RexToFloat(T val);
template <>
__simt_callee__ inline float RexToFloat<float>(float val)
{
    return val;
}
template <>
__simt_callee__ inline float RexToFloat<half>(half val)
{
    return __half2float(val);
}

template <typename T>
__simt_callee__ inline T RexFromFloat(float val);
template <>
__simt_callee__ inline float RexFromFloat<float>(float val)
{
    return val;
}
template <>
__simt_callee__ inline half RexFromFloat<half>(float val)
{
    return __float2half(val);
}

// int32 转换 UB 防护：极端坐标 |v|≥2^30 时截断（NaN 一并截断为正值侧）。
// 语义保持：最终 ix/iy 会被 clamp 到 [0,w-1]/[0,h-1]，±2^30 外的位置输出与真值一致。
__simt_callee__ inline float RexCvtSafe(float v)
{
    if (!(v > -1073741824.0f && v < 1073741824.0f)) {
        return (v < 0.0f) ? -1073741824.0f : 1073741824.0f;
    }
    return v;
}

// floor（支持负值；RexFloor(-0.3)=-1）：大坐标精度拆分用（见 kernel 主体注释）
__simt_callee__ inline float RexFloor(float v)
{
    const float vc = RexCvtSafe(v);
    const int32_t i = static_cast<int32_t>(vc);
    return (static_cast<float>(i) > vc) ? static_cast<float>(i - 1) : static_cast<float>(i);
}

// 精确乘积对（Dekker two-product，fmaf 残差）：a*b = hi+lo，精度 ~eps²
// （crop_and_resize DsDiv 同族思路：消除与 float64 golden 的坐标差异）
__simt_callee__ inline void RexTwoProd(float a, float b, float* hi, float* lo)
{
    *hi = a * b;
    *lo = fmaf(a, b, -*hi);
}

// (hi+lo) → (整数, 小数∈[0,1)) 精确拆分（carry 归一；全部小量域运算）
__simt_callee__ inline void RexSplit(float hi, float lo, int32_t* ip, float* fr)
{
    hi = RexCvtSafe(hi);
    const float f = RexFloor(hi);
    *ip = static_cast<int32_t>(f);
    float r = hi - f + lo;
    if (r < 0.0f) {
        --(*ip);
        r += 1.0f;
    } else if (r >= 1.0f) {
        ++(*ip);
        r -= 1.0f;
    }
    *fr = r;
}

// 自适应网格：ceil(bin) ≥ 1。精确对版本 RexCeilPair：
// 朴素 RexCeil 只用 fp32 高位，bin 宽贴整数时（真值略大于 n 而高位舍到 n）与
// golden 的 float64 ceil 差 1（采样点数/位置/分母全偏）。
__simt_callee__ inline int32_t RexCeilPair(float hi, float lo)
{
    int32_t ip;
    float fr;
    RexSplit(hi, lo, &ip, &fr);            // (ip, fr=真值小数) 精确拆分（含 carry 归一）
    int32_t r = (fr > 0.0f) ? ip + 1 : ip; // ceil(v) = floor(v)+1（非整除时）
    if (r < 1) {
        r = 1;
    }
    if (r > ROI_GRID_MAX) { // 病态坐标防护：按上限截断（README 约束表声明）
        r = ROI_GRID_MAX;
    }
    return r;
}

// tilingData SIMT 本地视图：静态 bake（constexpr）/动态（栈拷贝）两种装载形态下，
// Process 在 __aicore__ inline 层拆标量传入 SIMT kernel，kernel 内重组为本结构体
// （对齐 roi_align 静态 bake 成功先例；__simt_vf__ 指针参数仅允许 __gm__/__ubuf__，
// 栈/constexpr 地址不可跨 VF 调用传递——裸 tiling GM 指针在静态编译下为 nullptr，
// 经其读字段会命中绝对低地址 IO 区 → levelNum 野值 → 越界 271）。
struct RexTdView {
    int32_t numRois;
    int32_t perCoreRois;
    int32_t pooledHeight;
    int32_t pooledWidth;
    int32_t batchNum;
    int32_t levelNum;
    int32_t sampleNum;
    int32_t roiCols;
    int32_t featH[ROI_MAX_LEVELS];
    int32_t featW[ROI_MAX_LEVELS];
    float spatialScale[ROI_MAX_LEVELS];
    float powTable[ROI_MAX_LEVELS + 1];
};

// per-RoI 元数据（每线程重复计算，标量开销小——deformable_roi_pool ReadRoiMeta 同款）
// 位置全链路精确对（two-product/精确商），输出 (sx0I,sx0R)/(sy0I,sy0R)
// 与 (bwHi,bwLo)/(bhHi,bhLo)——大坐标（img~1300·s~0.5 → sx0~700，f32 ulp=3e-5）
// 下朴素 f32 位置误差超 fp32 rtol 1e-4（GEN 泛化实测），此包将位置精度回 ~1e-7。
template <typename T>
__simt_callee__ inline void RexReadRoiMeta(const __gm__ T* roisGm, int32_t roiIdx, const RexTdView* td,
                                           float alignedOff, int32_t* batchIdx, int32_t* lvl, int32_t* sx0I,
                                           float* sx0R, int32_t* sy0I, float* sy0R, float* bwHi, float* bwLo,
                                           float* bhHi, float* bhLo, int32_t* gw, int32_t* gh)
{
    const int32_t batchNum = td->batchNum;
    const int32_t levelNum = td->levelNum;
    const int32_t pooledW = td->pooledWidth;
    const int32_t pooledH = td->pooledHeight;
    const int32_t sampleNum = td->sampleNum;
    const int32_t roiCols = td->roiCols;
    const __gm__ T* row = roisGm + static_cast<int64_t>(roiIdx) * roiCols;
    float x0, y0, x1, y1;
    if (roiCols == 5) {
        float bx = RexToFloat<T>(row[0]);
        if (bx < 0.0f) {
            bx = 0.0f;
        }
        if (bx > static_cast<float>(batchNum - 1)) {
            bx = static_cast<float>(batchNum - 1);
        }
        *batchIdx = static_cast<int32_t>(bx);
        x0 = RexToFloat<T>(row[1]);
        y0 = RexToFloat<T>(row[2]);
        x1 = RexToFloat<T>(row[3]);
        y1 = RexToFloat<T>(row[4]);
    } else { // roiCols == 4：legacy 兼容，batch 恒 0
        *batchIdx = 0;
        x0 = RexToFloat<T>(row[0]);
        y0 = RexToFloat<T>(row[1]);
        x1 = RexToFloat<T>(row[2]);
        y1 = RexToFloat<T>(row[3]);
    }

    // 层级分配（TIK 左开右闭真值）：cnt=#{k<L: powTable[k]<roi_size}; lvl=clamp(cnt-1,0,L-1)
    // 平方域精确比较：sqrtf 的两次 f32 舍入在阈值附近可与 golden
    // float64 层级翻转。等价变形（两侧非负、sqrt 单调、等号保序）：
    //   powTable[k] < sqrt(prod) ⟺ powTable[k]^2 < prod
    // prod 与 b^2 均用 two-prod 精确对表示，差值合并后判符号（不可按高位先行判——
    // pHi 自带 half-ulp 舍入误差）。离线 200000 次贴阈值对抗试验 0 翻转。
    const float wD = x1 - x0;
    const float wE = (x1 - wD) - x0; // Dekker two-diff：wD+wE 精确
    const float hD = y1 - y0;
    const float hE = (y1 - hD) - y0;
    const float pHi = wD * hD;
    const float pLo = fmaf(wD, hE, fmaf(wE, hD, fmaf(wD, hD, -pHi)));
    const bool prodNonPos = (pHi < 0.0f) || (pHi == 0.0f && pLo <= 0.0f);
    int32_t cnt = 0;
    for (int32_t k = 0; k < levelNum; ++k) {
        const float b = td->powTable[k];
        const float b2Hi = b * b;
        const float b2Lo = fmaf(b, b, -b2Hi);
        const float d = (pHi - b2Hi) + (pLo - b2Lo); // 差值合并（Sterbenz 精确段）
        if (!prodNonPos && d > 0.0f) {
            ++cnt;
        }
    }
    int32_t l = cnt - 1;
    if (l < 0) {
        l = 0;
    }
    if (l > levelNum - 1) {
        l = levelNum - 1;
    }
    *lvl = l;

    // 坐标映射 + aligned −0.5 + max(·,1)——全链路精确对
    const float s = td->spatialScale[l];
    float xHi, xLo, yHi, yLo;
    RexTwoProd(x0, s, &xHi, &xLo);
    RexTwoProd(y0, s, &yHi, &yLo);
    xLo -= alignedOff; // off∈{0,0.5} 并入低位（避免大数减法舍入）
    yLo -= alignedOff;
    RexSplit(xHi, xLo, sx0I, sx0R);
    RexSplit(yHi, yLo, sy0I, sy0R);
    float wHi, wLo, hHi, hLo;
    RexTwoProd(x1 - x0, s, &wHi, &wLo);
    RexTwoProd(y1 - y0, s, &hHi, &hLo);
    if (wHi < 1.0f) { // max(·,1) 退化 bin
        wHi = 1.0f;
        wLo = 0.0f;
    }
    if (hHi < 1.0f) {
        hHi = 1.0f;
        hLo = 0.0f;
    }
    const float pwF = static_cast<float>(pooledW);
    const float phF = static_cast<float>(pooledH);
    *bwHi = wHi / pwF;
    *bwLo = (fmaf(*bwHi, pwF, -wHi) + wLo) / pwF; // 精确商对（残差修正）
    *bhHi = hHi / phF;
    *bhLo = (fmaf(*bhHi, phF, -hHi) + hLo) / phF;

    // 采样网格
    if (sampleNum > 0) {
        *gw = sampleNum;
        *gh = sampleNum;
    } else {
        *gw = RexCeilPair(*bwHi, *bwLo);
        *gh = RexCeilPair(*bhHi, *bhLo);
    }
    // 单 bin 总采样数截断：防病态网格挂死（golden.py 同款整除规则）
    if (*gw > 0 && static_cast<int64_t>(*gh) > ROI_GRID_TOTAL_MAX / (*gw)) {
        *gh = static_cast<int32_t>(ROI_GRID_TOTAL_MAX / (*gw));
    }
}

// SIMT kernel 主体：逐输出元素独立计算（该 bin 全部采样点串行累加，保证确定性）
// tiling 字段全部经 asc_vf_call 标量传入（__aicore__ inline 层拆自 tilingData），kernel 内重组 RexTdView；
// 定长数组（featH/featW/spatialScale/powTable）拆为逐元素标量传参，避免 __gm__ tiling 指针依赖。
template <typename T>
__simt_vf__ __aicore__ __launch_bounds__(ROI_SIMT_THREAD_NUM) inline void RoiExtractorSimtKernel(
    int32_t numRois, int32_t perCoreRois, int32_t pooledH, int32_t pooledW, int32_t batchNum, int32_t levelNum,
    int32_t sampleNum, int32_t roiCols, float alignedOff, int32_t channel, int32_t featH0, int32_t featH1,
    int32_t featH2, int32_t featH3, int32_t featW0, int32_t featW1, int32_t featW2, int32_t featW3, float spatialScale0,
    float spatialScale1, float spatialScale2, float spatialScale3, float powTable0, float powTable1, float powTable2,
    float powTable3, float powTable4, const __gm__ T* featL0, const __gm__ T* featL1, const __gm__ T* featL2,
    const __gm__ T* featL3, const __gm__ T* roisGm, __gm__ T* yGm)
{
    const RexTdView td = {numRois,
                          perCoreRois,
                          pooledH,
                          pooledW,
                          batchNum,
                          levelNum,
                          sampleNum,
                          roiCols,
                          {featH0, featH1, featH2, featH3},
                          {featW0, featW1, featW2, featW3},
                          {spatialScale0, spatialScale1, spatialScale2, spatialScale3},
                          {powTable0, powTable1, powTable2, powTable3, powTable4}};
    const int32_t coreId = blockIdx.x;
    const int32_t tid = threadIdx.x;
    const int32_t stride = blockDim.x;

    const int64_t roiStart = static_cast<int64_t>(coreId) * perCoreRois;
    const int64_t roiEndCandidate = roiStart + perCoreRois;
    const int64_t roiEnd = (roiEndCandidate > numRois) ? numRois : roiEndCandidate;

    const int64_t phwSize = static_cast<int64_t>(pooledH) * pooledW;
    const int64_t elemPerRoi = static_cast<int64_t>(channel) * phwSize;

    // 全局采样预算：单 bin 网格上限随总输出规模收紧（totalOut ≤ 2e8 由 host 保证）
    const int64_t totalOutElems = static_cast<int64_t>(numRois) * elemPerRoi;
    const int64_t budgetCap = totalOutElems > 0 ? SAMPLES_BUDGET / totalOutElems : SAMPLES_BUDGET;
    const int64_t gridCap = (budgetCap < ROI_GRID_TOTAL_MAX) ? ((budgetCap < 1) ? 1 : budgetCap) : ROI_GRID_TOTAL_MAX;

    for (int64_t roiIdx = roiStart; roiIdx < roiEnd; ++roiIdx) {
        // per-RoI 元数据（每线程重复；位置精确对输出）
        int32_t batchIdx = 0;
        int32_t lvl = 0;
        int32_t sx0I = 0;
        int32_t sy0I = 0;
        float sx0R = 0.0f;
        float sy0R = 0.0f;
        float bwHi = 0.0f;
        float bwLo = 0.0f;
        float bhHi = 0.0f;
        float bhLo = 0.0f;
        int32_t gw = 1;
        int32_t gh = 1;
        RexReadRoiMeta<T>(roisGm, static_cast<int32_t>(roiIdx), &td, alignedOff, &batchIdx, &lvl, &sx0I, &sx0R, &sy0I,
                          &sy0R, &bwHi, &bwLo, &bhHi, &bhLo, &gw, &gh);
        // 全局采样预算截断（golden.py 同款整除规则）：totalOut×gw·gh 恒 ≤ SAMPLES_BUDGET
        if (gw > 0 && static_cast<int64_t>(gh) > gridCap / gw) {
            gh = static_cast<int32_t>(gridCap / gw);
            if (gh < 1) {
                gh = 1;
            }
        }

        const int32_t h = td.featH[lvl];
        const int32_t w = td.featW[lvl];
        const __gm__ T* levelBase[ROI_MAX_LEVELS] = {featL0, featL1, featL2, featL3};
        const __gm__ T* featGm = levelBase[lvl] + static_cast<int64_t>(batchIdx) * channel * h * w;
        __gm__ T* outGm = yGm + roiIdx * elemPerRoi;

        // 坐标（线程间共享的标量，重复计算）
        const float invGw = 1.0f / static_cast<float>(gw);
        const float invGh = 1.0f / static_cast<float>(gh);

        // 线程按输出元素划分（含全部采样点累加；空特征图防御全零填充——样板同款）
        if (h <= 0 || w <= 0) {
            for (int64_t e = tid; e < elemPerRoi; e += stride) {
                outGm[e] = RexFromFloat<T>(0.0f);
            }
            continue;
        }

        for (int64_t elem = tid; elem < elemPerRoi; elem += stride) {
            // 解码 elem → (c, ph, pw)（NCHW [C, pH, pW]，接口契约 v3.0）
            const int32_t pw = static_cast<int32_t>(elem % pooledW);
            const int64_t rem = elem / pooledW;
            const int32_t ph = static_cast<int32_t>(rem % pooledH);
            const int32_t c = static_cast<int32_t>(rem / pooledH);

            // bin 基点精确拆分：pw·bw 可达数百，two-product 后全小量域
            float tHiX, tLoX, tHiY, tLoY;
            RexTwoProd(static_cast<float>(pw), bwHi, &tHiX, &tLoX);
            tLoX += static_cast<float>(pw) * bwLo;
            RexTwoProd(static_cast<float>(ph), bhHi, &tHiY, &tLoY);
            tLoY += static_cast<float>(ph) * bhLo;
            int32_t itX, itY;
            float rtX, rtY;
            RexSplit(tHiX, tLoX, &itX, &rtX);
            RexSplit(tHiY, tLoY, &itY, &rtY);
            int32_t baseIx = sx0I + itX;
            int32_t baseIy = sy0I + itY;
            float baseRx = sx0R + rtX; // 双小量域 ∈ [0,2)
            float baseRy = sy0R + rtY;
            if (baseRx >= 1.0f) {
                ++baseIx;
                baseRx -= 1.0f;
            }
            if (baseRy >= 1.0f) {
                ++baseIy;
                baseRy -= 1.0f;
            }

            float acc = 0.0f;
            float comp = 0.0f; // Kahan 补偿（大网格 N~1e4 时顺序累加误差 ~eps·N·|v| 超 rtol）
            for (int32_t gy = 0; gy < gh; ++gy) {
                for (int32_t gx = 0; gx < gw; ++gx) {
                    // 采样点位置：u·bw 可达百级，同样先精确拆分再进小量域
                    const float u = (static_cast<float>(gx) + 0.5f) * invGw;
                    const float v = (static_cast<float>(gy) + 0.5f) * invGh;
                    float pHi, pLo, qHi, qLo;
                    RexTwoProd(u, bwHi, &pHi, &pLo);
                    pLo += u * bwLo;
                    RexTwoProd(v, bhHi, &qHi, &qLo);
                    qLo += v * bhLo;
                    int32_t iu, iv;
                    float ru, rv;
                    RexSplit(pHi, pLo, &iu, &ru);
                    RexSplit(qHi, qLo, &iv, &rv);
                    float alpha = baseRx + ru; // ∈ [0,2)
                    float beta = baseRy + rv;
                    int32_t ix = baseIx + iu;
                    int32_t iy = baseIy + iv;
                    if (alpha >= 1.0f) {
                        ++ix;
                        alpha -= 1.0f;
                    }
                    if (beta >= 1.0f) {
                        ++iy;
                        beta -= 1.0f;
                    }
                    // 越界 clamp（与 min/max(sx,0/w-1) 后取整完全等价的整数形式）
                    if (ix < 0) {
                        ix = 0;
                        alpha = 0.0f;
                    } else if (ix >= w - 1) {
                        ix = w - 1;
                        alpha = 0.0f;
                    }
                    if (iy < 0) {
                        iy = 0;
                        beta = 0.0f;
                    } else if (iy >= h - 1) {
                        iy = h - 1;
                        beta = 0.0f;
                    }
                    const int32_t ix1 = (ix + 1 < w) ? (ix + 1) : (w - 1);
                    const int32_t iy1 = (iy + 1 < h) ? (iy + 1) : (h - 1);

                    // NCHW 寻址：feat[((b*C + c)*H + y)*W + x]
                    // x 邻居必须用 clamp 后的 ix1（右边界时回退同列），否则
                    // (b=N-1, c=C-1, iy=H-1, ix=W-1) 角点越界读 GM 垃圾——
                    // 即便 α=0，0×NaN=NaN 仍会污染累加器（L1_008 实测）
                    const int64_t cPlane = static_cast<int64_t>(c) * h * w;
                    const int64_t rowLo = cPlane + static_cast<int64_t>(iy) * w;
                    const int64_t rowHi = cPlane + static_cast<int64_t>(iy1) * w;
                    const float v00 = RexToFloat<T>(featGm[rowLo + ix]);
                    const float v01 = RexToFloat<T>(featGm[rowLo + ix1]);
                    const float v10 = RexToFloat<T>(featGm[rowHi + ix]);
                    const float v11 = RexToFloat<T>(featGm[rowHi + ix1]);
                    const float val = (v00 * (1.0f - alpha) + v01 * alpha) * (1.0f - beta) +
                                      (v10 * (1.0f - alpha) + v11 * alpha) * beta;
                    // Kahan 补偿累加（与 golden float64 对齐的关键路径之一）
                    const float yk = val - comp;
                    const float tk = acc + yk;
                    comp = (tk - acc) - yk;
                    acc = tk;
                }
            }
            outGm[elem] = RexFromFloat<T>((acc - comp) / static_cast<float>(static_cast<int64_t>(gw) * gh));
        }
    }
}

// Process 层（__aicore__ inline）：解析 tensorlist 各层地址，tilingData 为宏装载产物
// （静态 bake=constexpr / 动态=InitTilingData 栈拷贝），字段在本层拆标量后经 asc_vf_call
// 传入 SIMT kernel（对齐 roi_align 先例；禁止把栈/constexpr 地址当 __gm__ 传参）。
template <typename T>
__aicore__ inline void RoiExtractorProcess(const RoiExtractorTilingData* tilingData, const __gm__ void* features,
                                           const __gm__ T* roisGm, __gm__ T* yGm)
{
    // DYNAMIC_INPUT tensorlist → 各层 GM 基址（ListTensorDesc，chunk_cat 先例）
    ListTensorDesc featuresList(const_cast<__gm__ void*>(features));
    const __gm__ T* levelBase[ROI_MAX_LEVELS] = {nullptr, nullptr, nullptr, nullptr};
    for (int32_t l = 0; l < tilingData->levelNum; ++l) {
        levelBase[l] = featuresList.GetDataPtr<T>(l);
    }

    const float alignedOff = (tilingData->aligned != 0) ? 0.5f : 0.0f;
    const int32_t channel = tilingData->channel;

    asc_vf_call<RoiExtractorSimtKernel<T>>(
        dim3(ROI_SIMT_THREAD_NUM), tilingData->numRois, tilingData->perCoreRois, tilingData->pooledHeight,
        tilingData->pooledWidth, tilingData->batchNum, tilingData->levelNum, tilingData->sampleNum, tilingData->roiCols,
        alignedOff, channel, tilingData->featH[0], tilingData->featH[1], tilingData->featH[2], tilingData->featH[3],
        tilingData->featW[0], tilingData->featW[1], tilingData->featW[2], tilingData->featW[3],
        tilingData->spatialScale[0], tilingData->spatialScale[1], tilingData->spatialScale[2],
        tilingData->spatialScale[3], tilingData->powTable[0], tilingData->powTable[1], tilingData->powTable[2],
        tilingData->powTable[3], tilingData->powTable[4], levelBase[0], levelBase[1], levelBase[2], levelBase[3],
        roisGm, yGm);
}

} // namespace REX

#endif // _ROI_EXTRACTOR_SIMT_H_
