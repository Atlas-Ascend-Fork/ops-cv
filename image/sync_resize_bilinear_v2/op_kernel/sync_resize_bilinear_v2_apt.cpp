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
 * \file sync_resize_bilinear_v2.cpp
 * \brief sync_resize_bilinear_v2
 */
#include "./arch35/sync_resize_bilinear_v2_base.h"
#include "./arch35/sync_resize_bilinear_v2_all_copy.h"
#include "./arch35/sync_resize_bilinear_v2_point_copy.h"
#include "./arch35/sync_resize_bilinear_v2_broadcast_nchw.h"
#include "./arch35/sync_resize_bilinear_v2_broadcast_nhwc.h"
#include "./arch35/sync_resize_bilinear_v2_c_parallel.h"
#include "./arch35/sync_resize_bilinear_v2_nc.h"
#include "./arch35/sync_resize_bilinear_v2_simt_nchw.h"
#include "./arch35/sync_resize_bilinear_v2_simt_nhwc.h"
#include "./arch35/sync_resize_bilinear_v2_simt_hw.h"

#define TILING_KEY_C_PARALLEL 10000
#define TILING_KEY_SIMT_NHWC 30000
#define TILING_KEY_SIMT_NCHW 30001
#define TILING_KEY_SIMT_NHWC_IDX64 30002
#define TILING_KEY_SIMT_NCHW_IDX64 30003
#define TILING_KEY_SIMT_HW 30004
#define TILING_KEY_SIMT_HW_IDX64 30005
#define TILING_KEY_ALL_COPY 40000
#define TILING_KEY_POINT_COPY 40001
#define TILING_KEY_NCHW_BROADCAST 40002
#define TILING_KEY_NHWC_BROADCAST 40003

using namespace AscendC;

// 仅当全局 scale 精确为 1 时，等尺寸直拷（SIMT mode 1）才与插值等价（源坐标为整数、delta==0）。
// 不能用 1e-6 近似判等：近 1 的 scale 会让源坐标小数随 w 累积，跳过真实插值。
__aicore__ inline bool IsScaleEqOne(float scale) { return scale == 1.0f; }

extern "C" __global__ __aicore__ void sync_resize_bilinear_v2(GM_ADDR x, GM_ADDR size, GM_ADDR y, GM_ADDR workspace,
                                                              GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);

    TPipe pipe;

    // 空输出（size 某维为 0）：tiling 空输出快路径下发 tilingKey=0，y 为空张量，无需计算/访存。
    // 必须显式注册 key 0——否则 CST 编译期按 compile_info.tiling_key_kernel_type['0'] 查表
    // 触发 KeyError: '0'（ascendc_compile_v220.py get_v220_kernel_type_mix_flag）。
    if (TILING_KEY_IS(0)) {
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_ALL_COPY)) {
        // 等尺寸 scale==1 直拷；带 W 窗口平移时同一 key 内按 offset 运行时分流到 SHIFTED 模板
        if (tilingData.srcStartW != 0 || tilingData.dstStartW != 0) {
            SyncResizeBilinearV2::SyncResizeBilinearV2AllCopy<DTYPE_X, true> op;
            op.Init(x, size, y, &pipe, &tilingData);
            op.Process();
        } else {
            SyncResizeBilinearV2::SyncResizeBilinearV2AllCopy<DTYPE_X, false> op;
            op.Init(x, size, y, &pipe, &tilingData);
            op.Process();
        }
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_POINT_COPY)) {
        SyncResizeBilinearV2::SyncResizeBilinearV2PointCopy<DTYPE_X> op;
        op.Init(x, size, y, &pipe, &tilingData);
        op.Process();
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_NCHW_BROADCAST)) {
        SyncResizeBilinearV2::SyncResizeBilinearV2BroadcastNCHW<DTYPE_X> op;
        op.Init(x, size, y, &pipe, &tilingData);
        op.Process();
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_NHWC_BROADCAST)) {
        SyncResizeBilinearV2::SyncResizeBilinearV2BroadcastNHWC<DTYPE_X> op;
        op.Init(x, size, y, &pipe, &tilingData);
        op.Process();
        return;
    }
    if (TILING_KEY_IS(TILING_KEY_C_PARALLEL)) {
        if (tilingData.cFactor < tilingData.lenC) {
            SyncResizeBilinearV2::SyncResizeBilinearV2Nc<DTYPE_X, DTYPE_Y> op;
            op.Init(x, size, y, &pipe, &tilingData);
            op.Process();
        } else {
            SyncResizeBilinearV2::SyncResizeBilinearV2CParallel<DTYPE_X, DTYPE_Y> op;
            op.Init(x, size, y, &pipe, &tilingData);
            op.Process();
        }
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_SIMT_NCHW)) {
        // 带 W 窗口偏移时强制走通用双线性分支（mode 0）：等尺寸直拷（mode 1）/输出单点（mode 3）捷径会忽略平移；
        // halfPixel 仅由属性决定。注意 halfPixel 下输出单点(dst=1x1)映射 src=scale/2-0.5 非整点，禁用 mode 3 捷径。
        if (tilingData.srcStartW != 0 || tilingData.dstStartW != 0) {
            if (tilingData.halfPixelCenters > 0) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, true, 0, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 0, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
            return;
        }
        // sync 场景 scale 按全局 ori/size 计算，本地等尺寸不蕴含全局 scale==1（如 x/y 均 4x4、
        // ori=(4,8)、size=(4,4)、offset=0 时 scaleW=2）；等尺寸且全局 scale==1 才可直拷（mode 1）。
        bool scaleEqOne = IsScaleEqOne(tilingData.scaleH) && IsScaleEqOne(tilingData.scaleW);
        if (tilingData.halfPixelCenters > 0) {
            // 等尺寸且全局 scale==1 → <true,1>；src 1x1 → <true,2>；其余 → <true,0>
            if (tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW && scaleEqOne) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, true, 1, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, true, 2, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, true, 0, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
        } else {
            // 等尺寸且全局 scale==1 → <false,1>；src 1x1 → <false,2>；dst 1x1 → <false,3>；其余 → <false,0>
            if (tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW && scaleEqOne) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 1, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 2, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenDesH == 1 && tilingData.lenDesW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 3, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 0, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
        }
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_SIMT_NHWC)) {
        // 带 W 窗口偏移时强制走通用双线性分支（mode 0）：等尺寸直拷（mode 1）/输出单点（mode 3）捷径会忽略平移；
        // halfPixel 仅由属性决定。注意 halfPixel 下输出单点(dst=1x1)映射 src=scale/2-0.5 非整点，禁用 mode 3 捷径。
        if (tilingData.srcStartW != 0 || tilingData.dstStartW != 0) {
            if (tilingData.halfPixelCenters > 0) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 0, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 0, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
            return;
        }
        // sync 场景 scale 按全局 ori/size 计算，本地等尺寸不蕴含全局 scale==1（如 x/y 均 4x4、
        // ori=(4,8)、size=(4,4)、offset=0 时 scaleW=2）；等尺寸且全局 scale==1 才可直拷（mode 1）。
        bool scaleEqOne = IsScaleEqOne(tilingData.scaleH) && IsScaleEqOne(tilingData.scaleW);
        if (tilingData.halfPixelCenters > 0) {
            // 等尺寸且全局 scale==1 → <true,1>；src 1x1 → <true,2>；其余 → <true,0>
            if (tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW && scaleEqOne) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 1, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 2, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 0, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
        } else {
            // 等尺寸且全局 scale==1 → <false,1>；src 1x1 → <false,2>；dst 1x1 → <false,3>；其余 → <false,0>
            if (tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW && scaleEqOne) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 1, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 2, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenDesH == 1 && tilingData.lenDesW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 3, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 0, uint32_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
        }
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_SIMT_NCHW_IDX64)) {
        // 带 W 窗口偏移时强制走通用双线性分支（mode 0）：等尺寸直拷（mode 1）/输出单点（mode 3）捷径会忽略平移；
        // halfPixel 仅由属性决定。注意 halfPixel 下输出单点(dst=1x1)映射 src=scale/2-0.5 非整点，禁用 mode 3 捷径。
        if (tilingData.srcStartW != 0 || tilingData.dstStartW != 0) {
            if (tilingData.halfPixelCenters > 0) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, true, 0, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 0, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
            return;
        }
        // sync 场景 scale 按全局 ori/size 计算，本地等尺寸不蕴含全局 scale==1（如 x/y 均 4x4、
        // ori=(4,8)、size=(4,4)、offset=0 时 scaleW=2）；等尺寸且全局 scale==1 才可直拷（mode 1）。
        bool scaleEqOne = IsScaleEqOne(tilingData.scaleH) && IsScaleEqOne(tilingData.scaleW);
        if (tilingData.halfPixelCenters > 0) {
            // 等尺寸且全局 scale==1 → <true,1>；src 1x1 → <true,2>；其余 → <true,0>
            if (tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW && scaleEqOne) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, true, 1, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, true, 2, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, true, 0, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
        } else {
            // 等尺寸且全局 scale==1 → <false,1>；src 1x1 → <false,2>；dst 1x1 → <false,3>；其余 → <false,0>
            if (tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW && scaleEqOne) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 1, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 2, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenDesH == 1 && tilingData.lenDesW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 3, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, false, 0, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
        }
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_SIMT_NHWC_IDX64)) {
        // 带 W 窗口偏移时强制走通用双线性分支（mode 0）：等尺寸直拷（mode 1）/输出单点（mode 3）捷径会忽略平移；
        // halfPixel 仅由属性决定。注意 halfPixel 下输出单点(dst=1x1)映射 src=scale/2-0.5 非整点，禁用 mode 3 捷径。
        if (tilingData.srcStartW != 0 || tilingData.dstStartW != 0) {
            if (tilingData.halfPixelCenters > 0) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 0, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 0, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
            return;
        }
        // sync 场景 scale 按全局 ori/size 计算，本地等尺寸不蕴含全局 scale==1（如 x/y 均 4x4、
        // ori=(4,8)、size=(4,4)、offset=0 时 scaleW=2）；等尺寸且全局 scale==1 才可直拷（mode 1）。
        bool scaleEqOne = IsScaleEqOne(tilingData.scaleH) && IsScaleEqOne(tilingData.scaleW);
        if (tilingData.halfPixelCenters > 0) {
            // 等尺寸且全局 scale==1 → <true,1>；src 1x1 → <true,2>；其余 → <true,0>
            if (tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW && scaleEqOne) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 1, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 2, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 0, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
        } else {
            // 等尺寸且全局 scale==1 → <false,1>；src 1x1 → <false,2>；dst 1x1 → <false,3>；其余 → <false,0>
            if (tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW && scaleEqOne) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 1, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 2, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else if (tilingData.lenDesH == 1 && tilingData.lenDesW == 1) {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 3, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            } else {
                SyncResizeBilinearV2::SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 0, uint64_t> op;
                op.Init(x, size, y, &tilingData);
                op.Process();
            }
        }
        return;
    }

    if (TILING_KEY_IS(TILING_KEY_SIMT_HW)) {
        if (tilingData.halfPixelCenters > 0) {
            SyncResizeBilinearV2::SyncResizeBilinearV2SimtHW<DTYPE_X, DTYPE_Y, true, 0, uint32_t> op;
            op.Init(x, size, y, &tilingData);
            op.Process();
        } else {
            SyncResizeBilinearV2::SyncResizeBilinearV2SimtHW<DTYPE_X, DTYPE_Y, false, 0, uint32_t> op;
            op.Init(x, size, y, &tilingData);
            op.Process();
        }
        return;
    }
    if (TILING_KEY_IS(TILING_KEY_SIMT_HW_IDX64)) {
        if (tilingData.halfPixelCenters > 0) {
            SyncResizeBilinearV2::SyncResizeBilinearV2SimtHW<DTYPE_X, DTYPE_Y, true, 0, uint64_t> op;
            op.Init(x, size, y, &tilingData);
            op.Process();
        } else {
            SyncResizeBilinearV2::SyncResizeBilinearV2SimtHW<DTYPE_X, DTYPE_Y, false, 0, uint64_t> op;
            op.Init(x, size, y, &tilingData);
            op.Process();
        }
        return;
    }
}
