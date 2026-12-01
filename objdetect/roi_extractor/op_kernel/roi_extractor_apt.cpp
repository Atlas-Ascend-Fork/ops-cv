/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include <cstdint>
#include "arch35/roi_extractor_tiling_data.h"
#include "arch35/roi_extractor_tiling_key.h"
#include "arch35/roi_extractor_simt.h"

using namespace AscendC;
using namespace REX;

// SIMT 路线：TPipe/UB buffer/MTE 同步全部移除，GM 直读直写。
// TPL 模板参数（v3.1：仅 DTYPE_MODE = dtype 整型编码 fp32=0/fp16=1，Host 决策，
// apt 侧经 RexDtypeTraits 映射为 C++ 类型）。ROI_COLS 不再作模板参数——
// FORMAT_DECL 是 format 枚举型声明，误用于承载 rois 末维(5/4)后，folded_with_desc
// 模式下 runtime 按输入 format 值匹配 TPL_FORMAT_SEL（rois format=ND 不在值域），
// 模板选择失败导致 fold 中止（tilingData 不填 → AI Core 271）。改由 TilingData
// 的 roiCols 字段运行期承载（kernel 内 if 分支）。
// index（OPTIONAL_INPUT，融合配套）按 legacy 非 310P 行为忽略，不参与计算。
template <int DTYPE_MODE>
__global__ __aicore__ void roi_extractor(GM_ADDR features, GM_ADDR rois, GM_ADDR index, GM_ADDR y, GM_ADDR workspace,
                                         GM_ADDR tiling)
{
    using D_T = typename RexDtypeTraits<DTYPE_MODE>::Type;
    REGISTER_TILING_DEFAULT(RoiExtractorTilingData);
    GET_TILING_DATA_WITH_STRUCT(RoiExtractorTilingData, tilingData, tiling);

    RoiExtractorProcess<D_T>(&tilingData, (const __gm__ void*)features, (const __gm__ D_T*)rois, (__gm__ D_T*)y);
}
