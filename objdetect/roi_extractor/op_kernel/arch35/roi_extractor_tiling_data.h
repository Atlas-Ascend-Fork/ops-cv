/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _ROI_EXTRACTOR_TILING_DATA_H_
#define _ROI_EXTRACTOR_TILING_DATA_H_

#include <cstdint>
#include <cstddef>

// features 层数上限：L ∈ [1,4]，L=1 为合法单层退化
constexpr uint32_t ROI_MAX_LEVELS = 4;
// SIMT 线程块大小（deformable_roi_pool 同款：线程按 C 通道划分）
constexpr uint32_t ROI_SIMT_THREAD_NUM = 256;
// 自适应采样网格单轴上限：病态坐标（超大 rw/小 pooledW）防 kernel 挂死，
// 超限按上限截断（公开声明于 README 约束表；固定 sample_num 由 host 上界管控）
constexpr int32_t ROI_GRID_MAX = 65535;
// 单 bin 总采样数上限（gw·gh）：单轴截断仍可组合出 65535²≈4.3e9 采样/bin
// （固定 sample_num 路径 46340²≈2.1e9 同理），总量超限压缩 gh（整除截断，
// golden.py 同款规则，README 约束表声明）
constexpr int32_t ROI_GRID_TOTAL_MAX = 65535;
// 全局采样预算：totalOut×单bin采样数 恒 ≤ 该值（单 bin 上限随输出规模动态收紧
// budget/totalOut，上限 1e11 ≈ 实测算力数十秒量级；golden.py 同款规则）
constexpr int64_t SAMPLES_BUDGET = 100000000000LL;

// SIMT 路线 TilingData
// 变更：删除全部 UB buffer/倒数表/outBuf 子块字段（SIMT GM 直读直写、标量除法）；
//      新增 needCoreNum/perCoreRois（块内 256 线程按通道划分）；保留层级区间语义 powTable。
struct RoiExtractorCompileInfo {};

struct RoiExtractorTilingData {
    // ---- 基础 shape（接口契约 v3.0：ND + 逻辑 NCHW 4 维，对齐 TBE 老算子）----
    int32_t numRois = 0;                         // N：rois 行数（N=0 合法，kernel 写空输出）
    int32_t batchNum = 0;                        // features 的 N 维（batch_idx clamp 上界）
    int32_t levelNum = 0;                        // L：features 层数 [1,4]
    int32_t channel = 0;                         // C：各层一致（逻辑通道数）
    int32_t featH[ROI_MAX_LEVELS] = {0};         // 各层 H_l
    int32_t featW[ROI_MAX_LEVELS] = {0};         // 各层 W_l
    int32_t inPlaneSize[ROI_MAX_LEVELS] = {0};   // 各层 H_l*W_l（行寻址步长）
    int32_t inBatchStride[ROI_MAX_LEVELS] = {0}; // 各层 C*H*W（batch 寻址步长）
    float spatialScale[ROI_MAX_LEVELS] = {0.0f};
    // ---- 属性 ----
    float powTable[ROI_MAX_LEVELS + 1] = {0.0f}; // powTable[k] = 2^k·finest_scale（层级区间比较语义）
    int32_t pooledHeight = 0;
    int32_t pooledWidth = 0;
    int32_t sampleNum = 0; // 0 = 自适应 ceil(bin)
    int32_t roiCols = 5;   // rois 末维（5 主形态 / 4 legacy，运行期承载 v3.1）
    int32_t aligned = 0;   // 0/1（-0.5 半像素对齐）
    // ---- 多核切分（SIMT：核间按 RoI，核内 256 线程按 C 通道） ----
    int32_t needCoreNum = 0;
    int32_t perCoreRois = 0;
};

#endif // _ROI_EXTRACTOR_TILING_DATA_H_
