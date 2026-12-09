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
 * \file test_sync_resize_bilinear_v2.cpp
 * \brief sync_resize_bilinear_v2 kernel UT test - selective compilation (ALL_COPY / POINT_COPY branches)
 *
 * 通过 ICPU_RUN_KF 以 CPU 仿真方式启动本地 kernel 入口（分发逻辑与 apt.cpp 一致，仅包含
 * 本 UT 编译的 ALL_COPY/POINT_COPY 两个分支），逐元素校验输出。
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "data_utils.h"
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

// Selective compilation: 本 UT 按需包含被测分支的头文件（不 include apt.cpp 全量分发入口，
// 以缩小编译面并便于按分支构造受控 TilingData）：
//   - ALL_COPY / POINT_COPY（DMA/规则化子路径）
//   - SIMT NCHW 主路径（迭代一核心路径，TilingKey 30001）
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_base.h"
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_all_copy.h"

// CPU 仿真 stub 头（stub_fun.h）只声明了 long long / unsigned 的 min/max 重载，而 LP64 下
// int64_t 即 long，point_copy.h 内 unqualified min/max(int64_t, int64_t) 调用产生二义性。
// 这里补充 long 精确匹配重载，仅作用于本 UT 编译单元，不改动算子代码。
inline int64_t min(int64_t x, int64_t y) { return (x < y) ? x : y; }
inline int64_t max(int64_t x, int64_t y) { return (x < y) ? y : x; }

#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_point_copy.h"
// 迭代三 A2 全覆盖补充：广播 / C 轴并行 / NC / SIMT NHWC / SIMT HW 模板头。
// 各头文件带 include guard 且同处 SyncResizeBilinearV2 命名空间，可安全并入同一编译单元。
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_broadcast_nchw.h"
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_broadcast_nhwc.h"
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_c_parallel.h"
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_nc.h"
// SIMT NCHW 主路径（迭代一核心路径，TilingKey 30001）—— GM 直读直写的四邻 gather 双线性。
// SIMT 头使用 __simt_vf__ / asc_vf_call / Simt::UintDiv，CPU 仿真（ASCENDC_CPU_DEBUG）下由
// simt_stub.h + cce::async_invoke 逐线程解释执行，编译与运行均已验证可用。
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_simt_nchw.h"
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_simt_nhwc.h"
#include "../../../op_kernel/arch35/sync_resize_bilinear_v2_simt_hw.h"
#include "sync_resize_bilinear_v2_tiling.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#define UT_TILING_KEY_SIMT_NCHW 30001

using namespace std;
using namespace AscendC;
using namespace SyncResizeBilinearV2;

namespace {
// 与 apt.cpp / host tiling 同值的 scale==1 判定（设备侧入口不可用 fabsf，用双向比较）
constexpr float UT_FLT_EPSILON = 1e-6f;
inline bool UtIsScaleEqOne(float scale) { return scale > 1.0f - UT_FLT_EPSILON && scale < 1.0f + UT_FLT_EPSILON; }

// -------------------------------------------------------------------------------------------
// SIMT NCHW 编译期 mode 启动器：复刻 apt.cpp 对 TILING_KEY_SIMT_NCHW 的运行期 mode 分流
// （等尺寸且全局 scale==1 -> mode 1；源 1x1 -> mode 2；输出 1x1 且 !halfPixel -> mode 3；其余 0）。
// -------------------------------------------------------------------------------------------
template <bool HP>
void LaunchSimtNCHWMode(int mode, GM_ADDR x, GM_ADDR size, GM_ADDR y, const SyncResizeBilinearV2TilingData* td)
{
    switch (mode) {
        case 1: {
            SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, HP, 1, uint32_t> op;
            op.Init(x, size, y, td);
            op.Process();
            break;
        }
        case 2: {
            SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, HP, 2, uint32_t> op;
            op.Init(x, size, y, td);
            op.Process();
            break;
        }
        case 3: {
            SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, HP, 3, uint32_t> op;
            op.Init(x, size, y, td);
            op.Process();
            break;
        }
        default: {
            SyncResizeBilinearV2SimtNCHW<DTYPE_X, DTYPE_Y, HP, 0, uint32_t> op;
            op.Init(x, size, y, td);
            op.Process();
            break;
        }
    }
}

// UT 本地 kernel 入口（分发逻辑与 apt.cpp 一致），供 ICPU_RUN_KF 启动。
// 迭代三 A2 扩展覆盖：40002/40003 广播、10000 CParallel/NC、30000 SIMT-NHWC、
// 30001 SIMT-NCHW（含 mode 运行期分流）、30004 SIMT-HW、40000 ALL_COPY、40001 POINT_COPY。
extern "C" __global__ __aicore__ void sync_resize_bilinear_v2(GM_ADDR x, GM_ADDR size, GM_ADDR y, GM_ADDR workspace,
                                                              GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);

    TPipe pipe;
    if (tilingData.tilingKey == 40000) { // TILING_KEY_ALL_COPY
        // 等尺寸 scale==1 直拷；带 W 窗口平移时同一 key 内按 offset 运行时分流到 SHIFTED 模板
        if (tilingData.srcStartW != 0 || tilingData.dstStartW != 0) {
            SyncResizeBilinearV2AllCopy<DTYPE_X, true> op;
            op.Init(x, size, y, &pipe, &tilingData);
            op.Process();
        } else {
            SyncResizeBilinearV2AllCopy<DTYPE_X, false> op;
            op.Init(x, size, y, &pipe, &tilingData);
            op.Process();
        }
        return;
    }
    if (tilingData.tilingKey == 40001) { // TILING_KEY_POINT_COPY
        SyncResizeBilinearV2PointCopy<DTYPE_X> op;
        op.Init(x, size, y, &pipe, &tilingData);
        op.Process();
        return;
    }
    if (tilingData.tilingKey == 40002) { // TILING_KEY_NCHW_BROADCAST
        SyncResizeBilinearV2BroadcastNCHW<DTYPE_X> op;
        op.Init(x, size, y, &pipe, &tilingData);
        op.Process();
        return;
    }
    if (tilingData.tilingKey == 40003) { // TILING_KEY_NHWC_BROADCAST
        SyncResizeBilinearV2BroadcastNHWC<DTYPE_X> op;
        op.Init(x, size, y, &pipe, &tilingData);
        op.Process();
        return;
    }
    if (tilingData.tilingKey == 10000) { // TILING_KEY_C_PARALLEL
        if (tilingData.cFactor < tilingData.lenC) {
            SyncResizeBilinearV2Nc<DTYPE_X, DTYPE_Y> op;
            op.Init(x, size, y, &pipe, &tilingData);
            op.Process();
        } else {
            SyncResizeBilinearV2CParallel<DTYPE_X, DTYPE_Y> op;
            op.Init(x, size, y, &pipe, &tilingData);
            op.Process();
        }
        return;
    }
    if (tilingData.tilingKey == UT_TILING_KEY_SIMT_NCHW) { // 30001
        // 带 W 窗口偏移时强制 mode 0；否则复刻 apt.cpp 的 mode 运行期分流
        if (tilingData.srcStartW != 0 || tilingData.dstStartW != 0) {
            if (tilingData.halfPixelCenters > 0) {
                LaunchSimtNCHWMode<true>(0, x, size, y, &tilingData);
            } else {
                LaunchSimtNCHWMode<false>(0, x, size, y, &tilingData);
            }
            return;
        }
        bool scaleEqOne = UtIsScaleEqOne(tilingData.scaleH) && UtIsScaleEqOne(tilingData.scaleW);
        bool srcEqDes = tilingData.lenSrcH == tilingData.lenDesH && tilingData.lenSrcW == tilingData.lenDesW;
        bool srcOne = tilingData.lenSrcH == 1 && tilingData.lenSrcW == 1;
        bool desOne = tilingData.lenDesH == 1 && tilingData.lenDesW == 1;
        if (tilingData.halfPixelCenters > 0) {
            int mode = srcEqDes && scaleEqOne ? 1 : (srcOne ? 2 : 0);
            LaunchSimtNCHWMode<true>(mode, x, size, y, &tilingData);
        } else {
            int mode = srcEqDes && scaleEqOne ? 1 : (srcOne ? 2 : (desOne ? 3 : 0));
            LaunchSimtNCHWMode<false>(mode, x, size, y, &tilingData);
        }
        return;
    }
    if (tilingData.tilingKey == 30000) { // TILING_KEY_SIMT_NHWC（mode 0 通用双线性）
        if (tilingData.halfPixelCenters > 0) {
            SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, true, 0, uint32_t> op;
            op.Init(x, size, y, &tilingData);
            op.Process();
        } else {
            SyncResizeBilinearV2SimtNHWC<DTYPE_X, DTYPE_Y, false, 0, uint32_t> op;
            op.Init(x, size, y, &tilingData);
            op.Process();
        }
        return;
    }
    if (tilingData.tilingKey == 30004) { // TILING_KEY_SIMT_HW
        if (tilingData.halfPixelCenters > 0) {
            SyncResizeBilinearV2SimtHW<DTYPE_X, DTYPE_Y, true, 0, uint32_t> op;
            op.Init(x, size, y, &tilingData);
            op.Process();
        } else {
            SyncResizeBilinearV2SimtHW<DTYPE_X, DTYPE_Y, false, 0, uint32_t> op;
            op.Init(x, size, y, &tilingData);
            op.Process();
        }
        return;
    }
}

// 手工构造一份最小可用的 tilingData（字段与 op_host 真实结构体一致）。
// 单核跑满整个输出；offset 用例按 sync 语义设置 srcStartW/dstStartW/copyLineC。
void FillBaseTiling(SyncResizeBilinearV2TilingData* tilingData)
{
    tilingData->ubSize = 262144;
    tilingData->alignCorners = 0;
    tilingData->halfPixelCenters = 0;
    tilingData->nFactor = 1;
    tilingData->ubNFactor = 1;
    tilingData->splitBlockTailFactor = 0;
    // sync W 窗口偏移缺省为 0（否则 uninitialized 值会污染 wOffsetFp）；offset 用例在其后覆盖。
    tilingData->srcStartW = 0;
    tilingData->dstStartW = 0;
    tilingData->scaleW = 1.0f;
    tilingData->scaleH = 1.0f;
}
} // namespace

class sync_resize_bilinear_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "sync_resize_bilinear_v2 SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "sync_resize_bilinear_v2 TearDown\n" << endl; }
    void TearDown() override
    {
        // CPU 仿真下 ICPU_RUN_KF 会把 block_idx/block_num 留在最后一次启动的核上；
        // 后续直接调用 Process() 的 SIMT 用例（如 upsample_trilinear3d_backward）会沿用该状态，
        // 按错误核号计算偏移而越界。每个用例结束后恢复默认单核状态，保证测试间隔离。
        block_idx = 0;
        block_num = 1;
    }
};

// 用例一：TILING_KEY_ALL_COPY(40000)，无 W 偏移的等尺寸拷贝（NCHW 语义，copyLineC=1）
// dtype 收窄为 float32：缓冲字节数按 sizeof(float)=4 复核（元素数不变、字节数翻倍），
// 整数序列逐点断言在 float32 下仍精确成立。
TEST_F(sync_resize_bilinear_v2_test, test_sync_resize_bilinear_v2_950_all_copy_fp32)
{
    constexpr int64_t kElem = 1 * 1 * 2 * 2;
    size_t inputByteSize = kElem * sizeof(float);
    size_t sizeByteSize = 2 * sizeof(int32_t);
    size_t outputByteSize = kElem * sizeof(float);
    size_t tilingDataSize = sizeof(SyncResizeBilinearV2TilingData);

    uint8_t* x = (uint8_t*)GmAlloc(inputByteSize);
    uint8_t* size_tensor = (uint8_t*)GmAlloc(sizeByteSize);
    uint8_t* y = (uint8_t*)GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)GmAlloc(16);
    uint8_t* tiling = (uint8_t*)GmAlloc(tilingDataSize);
    memset(y, 0, outputByteSize);

    // 输入递增序列 x[i] = i（float32 整数精确）
    float* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < kElem; i++) {
        xData[i] = static_cast<float>(i);
    }
    int32_t* sizeData = reinterpret_cast<int32_t*>(size_tensor);
    sizeData[0] = 2; // output H
    sizeData[1] = 2; // output W

    // Manually construct TilingData
    SyncResizeBilinearV2TilingData* tilingData = reinterpret_cast<SyncResizeBilinearV2TilingData*>(tiling);
    tilingData->tilingKey = 40000;
    tilingData->realCoreNum = 1;
    FillBaseTiling(tilingData);
    tilingData->lenN = 1;
    tilingData->lenC = 1;
    tilingData->lenSrcH = 2;
    tilingData->lenSrcW = 2;
    tilingData->lenDesH = 2;
    tilingData->lenDesW = 2;
    tilingData->hFactor = 1;
    tilingData->wFactor = 1;
    tilingData->cFactor = 1;
    tilingData->hwFactor = 1;
    tilingData->ubHFactor = 1;
    tilingData->ubWFactor = 1;
    tilingData->ubCFactor = 4;
    tilingData->splitBlockFactor = 4;
    tilingData->srcStartW = 0;
    tilingData->dstStartW = 0;
    tilingData->copyLineC = 1; // NCHW: 一条连续 W 行内通道元素数为 1
    tilingData->ubHWFactor = 4;

    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sync_resize_bilinear_v2, 1, x, size_tensor, y, workspace, tiling);

    // 等尺寸无偏移拷贝：输出逐点等于输入
    float* yData = reinterpret_cast<float*>(y);
    for (int64_t i = 0; i < kElem; i++) {
        ASSERT_EQ(yData[i], xData[i]) << "i = " << i;
    }

    GmFree(x);
    GmFree(size_tensor);
    GmFree(y);
    GmFree(workspace);
    GmFree(tiling);
}

// 用例二：TILING_KEY_ALL_COPY(40000) 正向 W 平移（dstStartW - srcStartW = +1）——offset 由合并后的
// TILING_KEY_ALL_COPY 运行时分流处理。
// NHWC N=1 C=4 H=2，输入窗口 W=5（含 1 列右 halo）、输出窗口 W=4：
// 语义 y(n,h,w) == x(n,h,w+1)。注意 lenSrcW 必须大于 lenDesW，否则最后一列
// y(·,·,3) 映射到的 x(·,·,4) 越界，断言无从成立。
TEST_F(sync_resize_bilinear_v2_test, test_sync_resize_bilinear_v2_950_all_copy_sync_shift_plus1_fp32)
{
    constexpr int64_t kN = 1, kC = 4, kH = 2, kSrcW = 5, kDesW = 4;
    constexpr int64_t kXElem = kN * kH * kSrcW * kC; // 40
    constexpr int64_t kYElem = kN * kH * kDesW * kC; // 32

    size_t inputByteSize = kXElem * sizeof(float);
    size_t sizeByteSize = 2 * sizeof(int32_t);
    size_t outputByteSize = kYElem * sizeof(float);
    size_t tilingDataSize = sizeof(SyncResizeBilinearV2TilingData);

    uint8_t* x = (uint8_t*)GmAlloc(inputByteSize);
    uint8_t* size_tensor = (uint8_t*)GmAlloc(sizeByteSize);
    uint8_t* y = (uint8_t*)GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)GmAlloc(16);
    uint8_t* tiling = (uint8_t*)GmAlloc(tilingDataSize);
    memset(y, 0, outputByteSize);

    // 输入递增序列 x[i] = i（float32 在 2^24 内整数精确）
    float* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < kXElem; i++) {
        xData[i] = static_cast<float>(i);
    }
    int32_t* sizeData = reinterpret_cast<int32_t*>(size_tensor);
    sizeData[0] = static_cast<int32_t>(kH);
    sizeData[1] = static_cast<int32_t>(kDesW);

    SyncResizeBilinearV2TilingData* tilingData = reinterpret_cast<SyncResizeBilinearV2TilingData*>(tiling);
    tilingData->tilingKey = 40000;
    tilingData->realCoreNum = 1;
    FillBaseTiling(tilingData);
    tilingData->lenN = kN;
    tilingData->lenC = kC;
    tilingData->lenSrcH = kH;
    tilingData->lenSrcW = kSrcW;
    tilingData->lenDesH = kH;
    tilingData->lenDesW = kDesW;
    tilingData->hFactor = kH;
    tilingData->wFactor = kDesW;
    tilingData->cFactor = kC;
    tilingData->hwFactor = kH * kDesW;
    tilingData->ubHFactor = kH;
    tilingData->ubWFactor = kDesW;
    tilingData->ubCFactor = kYElem;
    tilingData->splitBlockFactor = kYElem;
    tilingData->srcStartW = 1;  // 源窗口全局起点
    tilingData->dstStartW = 2;  // 目的窗口全局起点，shift = dst - src = +1
    tilingData->copyLineC = kC; // NHWC: 一条连续 W 行 = lenC 个元素
    tilingData->ubHWFactor = kH * kDesW;

    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sync_resize_bilinear_v2, 1, x, size_tensor, y, workspace, tiling);

    // 逐元素断言 y(n,h,w,c) == x(n,h,w+1,c)
    // NHWC 平铺：y[o] 的 o = (h*kDesW + w)*kC + c；对应 x 平铺下标 = h*(kSrcW*kC) + (w+1)*kC + c
    // shift 元素数 = kC = 4，float32 下为 4*4B = 16B 正向平移（无越界读取，无需哨兵）
    float* yData = reinterpret_cast<float*>(y);
    for (int64_t h = 0; h < kH; h++) {
        for (int64_t w = 0; w < kDesW; w++) {
            for (int64_t c = 0; c < kC; c++) {
                int64_t yIdx = (h * kDesW + w) * kC + c;
                int64_t xIdx = h * (kSrcW * kC) + (w + 1) * kC + c;
                ASSERT_EQ(yData[yIdx], xData[xIdx])
                    << "y[" << yIdx << "] (h=" << h << ", w=" << w << ", c=" << c << ")";
            }
        }
    }

    GmFree(x);
    GmFree(size_tensor);
    GmFree(y);
    GmFree(workspace);
    GmFree(tiling);
}

// 用例三：TILING_KEY_ALL_COPY(40000) 负向 W 平移（dstStartW - srcStartW = -1）——offset 由合并后的
// TILING_KEY_ALL_COPY 运行时分流处理。
// dst_start_w=0、src_start_w=1：kernel 的窗口平移映射为
//   y(n,h,w,c) = x(n,h,clamp(w + shiftW, 0, lenSrcW-1),c)，shiftW = dstStartW - srcStartW = -1。
// w=0 列映射到源列 -1，防护路径按边缘钳位语义取源列 0（与 SIMT 路径一致），
// 不做平铺越界读；w>=1 列为 y(n,h,w,c) == x(n,h,w-1,c)。
TEST_F(sync_resize_bilinear_v2_test, test_sync_resize_bilinear_v2_950_all_copy_sync_shift_minus1_fp32)
{
    constexpr int64_t kN = 1, kC = 4, kH = 2, kSrcW = 4, kDesW = 4;
    constexpr int64_t kXElem = kN * kH * kSrcW * kC; // 32
    constexpr int64_t kYElem = kN * kH * kDesW * kC; // 32
    constexpr int64_t kShiftW = -1;                  // dstStartW - srcStartW（W 方向窗口平移，列粒度）

    size_t inputByteSize = kXElem * sizeof(float);
    size_t sizeByteSize = 2 * sizeof(int32_t);
    size_t outputByteSize = kYElem * sizeof(float);
    size_t tilingDataSize = sizeof(SyncResizeBilinearV2TilingData);

    uint8_t* x = (uint8_t*)GmAlloc(inputByteSize);
    uint8_t* size_tensor = (uint8_t*)GmAlloc(sizeByteSize);
    uint8_t* y = (uint8_t*)GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)GmAlloc(16);
    uint8_t* tiling = (uint8_t*)GmAlloc(tilingDataSize);
    memset(y, 0, outputByteSize);

    // 输入递增序列 x[i] = i（float32 在 2^24 内整数精确）
    float* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < kXElem; i++) {
        xData[i] = static_cast<float>(i);
    }
    int32_t* sizeData = reinterpret_cast<int32_t*>(size_tensor);
    sizeData[0] = static_cast<int32_t>(kH);
    sizeData[1] = static_cast<int32_t>(kDesW);

    SyncResizeBilinearV2TilingData* tilingData = reinterpret_cast<SyncResizeBilinearV2TilingData*>(tiling);
    tilingData->tilingKey = 40000;
    tilingData->realCoreNum = 1;
    FillBaseTiling(tilingData);
    tilingData->lenN = kN;
    tilingData->lenC = kC;
    tilingData->lenSrcH = kH;
    tilingData->lenSrcW = kSrcW;
    tilingData->lenDesH = kH;
    tilingData->lenDesW = kDesW;
    tilingData->hFactor = kH;
    tilingData->wFactor = kDesW;
    tilingData->cFactor = kC;
    tilingData->hwFactor = kH * kDesW;
    tilingData->ubHFactor = kH;
    tilingData->ubWFactor = kDesW;
    // ubCFactor 对齐 op_host DoTilingAllCopy 的生产取值（ubBlockNum/2*32/dtypeSizeX=30688）：
    // 缓冲随其放大，负向平移防护路径中段 DataCopyPad(Compact) 写入需按 32B 对齐补尾，
    // 贴满缓冲的紧尾构造（ubCFactor=kYElem）会触发仿真端 dstLocal 余量断言，生产 tiling
    // （单核分片远小于 ubCFactor）不存在该场景。
    tilingData->ubCFactor = 30688;
    tilingData->splitBlockFactor = kYElem;
    tilingData->srcStartW = 1;
    tilingData->dstStartW = 0; // shiftW = dst - src = -1
    tilingData->copyLineC = kC;
    tilingData->ubHWFactor = kH * kDesW;

    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sync_resize_bilinear_v2, 1, x, size_tensor, y, workspace, tiling);

    // 边缘钳位语义断言：
    //   y(n,h,w,c) = x(n,h,clamp(w + kShiftW, 0, kSrcW-1),c)，
    //   即 w=0 列钳位取源列 0，w>=1 列 y(n,h,w,c) == x(n,h,w-1,c)。
    float* yData = reinterpret_cast<float*>(y);
    for (int64_t h = 0; h < kH; h++) {
        for (int64_t w = 0; w < kDesW; w++) {
            int64_t srcW = w + kShiftW;
            srcW = srcW < 0 ? 0 : srcW;
            srcW = srcW > kSrcW - 1 ? kSrcW - 1 : srcW;
            for (int64_t c = 0; c < kC; c++) {
                int64_t yIdx = (h * kDesW + w) * kC + c;
                int64_t xIdx = (h * kSrcW + srcW) * kC + c;
                ASSERT_EQ(yData[yIdx], xData[xIdx])
                    << "y[" << yIdx << "] (h=" << h << ", w=" << w << ", c=" << c << ")";
            }
        }
    }
    // 额外抽查钳位列：y(n,h,0,c) == x(n,h,0,c)（w=0 左钳位）
    for (int64_t h = 0; h < kH; h++) {
        for (int64_t c = 0; c < kC; c++) {
            int64_t yIdx = (h * kDesW) * kC + c;
            int64_t xIdx = (h * kSrcW) * kC + c;
            ASSERT_EQ(yData[yIdx], xData[xIdx]) << "y[" << yIdx << "] clamp (h=" << h << ", c=" << c << ")";
        }
    }

    GmFree(x);
    GmFree(size_tensor);
    GmFree(y);
    GmFree(workspace);
    GmFree(tiling);
}

// 用例四：TILING_KEY_ALL_COPY(40000) 正向 W 平移 + 右边缘钳位（NCHW 等尺寸）——offset 由合并后的
// TILING_KEY_ALL_COPY 运行时分流处理。
// lenSrcW=lenDesW=8，srcStartW=0/dstStartW=1：shiftW = dstStartW - srcStartW = +1，
// y(n,c,h,w) = x(n,c,h,clamp(w + 1, 0, lenSrcW-1))。w<=6 列取源列 w+1（合法中段），
// w=7 列映射源列 8 越过源行末列 7，走防护路径 posCnt>0 → CopyEdgeFill
// （edgeBase=(lenSrcW-1)*lineC，即最后一列）右钳位分支，y(w=7)=x(7)。
// NCHW 语义 copyLineC=1：输出一条 W 行 = lenDesW 个元素，行首元素偏移恒为 8 的整数倍
// （= 32B 对齐），因此首块各防护行的中段起点 midStart 均已对齐、headCnt=0 —— 本用例
// 不触发 M1 修复路径（CopyHeadViaScratch 的 ubPos 非对齐小头部转写），该路径由
// shift=-1 用例（midStart=4 非对齐）覆盖；本用例聚焦右钳位分支本身。
// ubCFactor 用生产值 30688（与 shift=-1 用例一致，避免贴满缓冲的紧尾构造）。
TEST_F(sync_resize_bilinear_v2_test, test_sync_resize_bilinear_v2_950_all_copy_sync_shift_plus1_right_clamp)
{
    constexpr int64_t kN = 1, kC = 4, kH = 2, kW = 8;
    constexpr int64_t kXElem = kN * kC * kH * kW; // 64
    constexpr int64_t kYElem = kN * kC * kH * kW; // 64
    constexpr int64_t kShiftW = 1;                // dstStartW - srcStartW（W 方向窗口平移，列粒度）

    size_t inputByteSize = kXElem * sizeof(float);
    size_t sizeByteSize = 2 * sizeof(int32_t);
    size_t outputByteSize = kYElem * sizeof(float);
    size_t tilingDataSize = sizeof(SyncResizeBilinearV2TilingData);

    uint8_t* x = (uint8_t*)GmAlloc(inputByteSize);
    uint8_t* size_tensor = (uint8_t*)GmAlloc(sizeByteSize);
    uint8_t* y = (uint8_t*)GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)GmAlloc(16);
    uint8_t* tiling = (uint8_t*)GmAlloc(tilingDataSize);
    memset(y, 0, outputByteSize);

    // 输入递增序列 x[i] = i（float32 在 2^24 内整数精确）
    float* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < kXElem; i++) {
        xData[i] = static_cast<float>(i);
    }
    int32_t* sizeData = reinterpret_cast<int32_t*>(size_tensor);
    sizeData[0] = static_cast<int32_t>(kH);
    sizeData[1] = static_cast<int32_t>(kW);

    SyncResizeBilinearV2TilingData* tilingData = reinterpret_cast<SyncResizeBilinearV2TilingData*>(tiling);
    tilingData->tilingKey = 40000;
    tilingData->realCoreNum = 1;
    FillBaseTiling(tilingData);
    tilingData->lenN = kN;
    tilingData->lenC = kC;
    tilingData->lenSrcH = kH;
    tilingData->lenSrcW = kW;
    tilingData->lenDesH = kH;
    tilingData->lenDesW = kW;
    tilingData->hFactor = kH;
    tilingData->wFactor = kW;
    tilingData->cFactor = kC;
    tilingData->hwFactor = kH * kW;
    tilingData->ubHFactor = kH;
    tilingData->ubWFactor = kW;
    // 生产取值（ubBlockNum/2*32/dtypeSizeX = 30688），见 shift=-1 用例注释
    tilingData->ubCFactor = 30688;
    tilingData->splitBlockFactor = kYElem;
    tilingData->srcStartW = 0;
    tilingData->dstStartW = 1; // shiftW = dst - src = +1
    tilingData->copyLineC = 1; // NCHW: 一条连续 W 行内通道元素数为 1
    tilingData->ubHWFactor = kH * kW;

    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sync_resize_bilinear_v2, 1, x, size_tensor, y, workspace, tiling);

    // 边缘钳位语义断言（NCHW 平铺，行 r = n*C*H + c*H + h）：
    //   y[r*W + w] = x[r*W + clamp(w + kShiftW, 0, kW-1)]，
    //   即 w<=6 列 y == x(w+1)，w=7 列右钳位 y == x(7)。
    float* yData = reinterpret_cast<float*>(y);
    for (int64_t r = 0; r < kN * kC * kH; r++) {
        for (int64_t w = 0; w < kW; w++) {
            int64_t srcW = w + kShiftW;
            srcW = srcW < 0 ? 0 : srcW;
            srcW = srcW > kW - 1 ? kW - 1 : srcW;
            int64_t yIdx = r * kW + w;
            int64_t xIdx = r * kW + srcW;
            ASSERT_EQ(yData[yIdx], xData[xIdx]) << "y[" << yIdx << "] (row=" << r << ", w=" << w << ")";
        }
    }
    // 额外抽查右钳位列：每行 w=7 列 == 该行 w=7 源列（右边缘钳位，非 x(8) 越界读）
    for (int64_t r = 0; r < kN * kC * kH; r++) {
        ASSERT_EQ(yData[r * kW + (kW - 1)], xData[r * kW + (kW - 1)]) << "right clamp (row=" << r << ")";
    }

    GmFree(x);
    GmFree(size_tensor);
    GmFree(y);
    GmFree(workspace);
    GmFree(tiling);
}

// 用例四：TILING_KEY_POINT_COPY(40001)（改造后单模板，含 W 偏移，不再有 40005）。
// NHWC C=128(fp32, C*4>=128)，整数 3 倍缩小（halfPixel=false 满足奇数倍约束），
// dst_start_w=3、src_start_w=1：y(0,h,w,c) == x(0, 3h, 3w+8, c)。
// sync 语义下 scaleW/scaleH 用全局尺寸（36->12 缩小 3 倍），本地源窗口宽于
// scaleW*lenDesW（含 halo）：lenSrcW=21 覆盖映射后源列 [8,18)，无越界钳位分支。
// H 轴按 hFactor=1 分到 4 个核（CPU 仿真对 SetLoopModePara 的 DataCopyPad 不执行
// loop1 多次迭代，仅拷贝首个 loop 迭代，多行必须借助多核分别处理，见返回报告）。
TEST_F(sync_resize_bilinear_v2_test, test_sync_resize_bilinear_v2_950_point_copy_offset_fp32)
{
    constexpr int64_t kN = 1, kC = 128, kSrcH = 12, kSrcW = 21, kDesH = 4, kDesW = 4;
    constexpr int64_t kScale = 3; // 全局整数倍缩小
    constexpr int64_t kSrcStartW = 1;
    constexpr int64_t kDstStartW = 3;
    constexpr int64_t kXElem = kN * kSrcH * kSrcW * kC;
    constexpr int64_t kYElem = kN * kDesH * kDesW * kC;

    size_t inputByteSize = kXElem * sizeof(float);
    size_t sizeByteSize = 2 * sizeof(int32_t);
    size_t outputByteSize = kYElem * sizeof(float);
    size_t tilingDataSize = sizeof(SyncResizeBilinearV2TilingData);

    uint8_t* x = (uint8_t*)GmAlloc(inputByteSize);
    uint8_t* size_tensor = (uint8_t*)GmAlloc(sizeByteSize);
    uint8_t* y = (uint8_t*)GmAlloc(outputByteSize);
    uint8_t* workspace = (uint8_t*)GmAlloc(16);
    uint8_t* tiling = (uint8_t*)GmAlloc(tilingDataSize);
    memset(y, 0, outputByteSize);

    // 输入递增序列（float32 整数精确范围 2^24，kXElem=32256 远小于该值，逐点断言精确成立）
    float* xData = reinterpret_cast<float*>(x);
    for (int64_t i = 0; i < kXElem; i++) {
        xData[i] = static_cast<float>(i % 2048);
    }
    int32_t* sizeData = reinterpret_cast<int32_t*>(size_tensor);
    sizeData[0] = static_cast<int32_t>(kDesH);
    sizeData[1] = static_cast<int32_t>(kDesW);

    SyncResizeBilinearV2TilingData* tilingData = reinterpret_cast<SyncResizeBilinearV2TilingData*>(tiling);
    tilingData->tilingKey = 40001;
    tilingData->realCoreNum = kDesH; // H 轴一核一行
    FillBaseTiling(tilingData);
    tilingData->lenN = kN;
    tilingData->lenC = kC;
    tilingData->lenSrcH = kSrcH;
    tilingData->lenSrcW = kSrcW;
    tilingData->lenDesH = kDesH;
    tilingData->lenDesW = kDesW;
    tilingData->hFactor = 1;
    tilingData->wFactor = kDesW;
    tilingData->cFactor = kC;
    tilingData->hwFactor = kDesH * kDesW;
    tilingData->ubHFactor = 1;
    tilingData->ubWFactor = kDesW;
    tilingData->ubCFactor = kC;
    tilingData->splitBlockFactor = 0;
    tilingData->srcStartW = kSrcStartW;
    tilingData->dstStartW = kDstStartW;
    tilingData->copyLineC = kC; // NHWC
    // 全局 scale（36->12），本地窗口宽含 halo，二者解耦（kernel 按全局 scale 采样）
    tilingData->scaleW = static_cast<float>(kScale);
    tilingData->scaleH = static_cast<float>(kScale);
    tilingData->ubHWFactor = kDesH * kDesW;

    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sync_resize_bilinear_v2, static_cast<uint32_t>(kDesH), x, size_tensor, y, workspace, tiling);

    // 逐元素断言 y(0,h,w,c) == x(0, scaleH*h, scaleW*(w + dstStartW) - srcStartW, c)
    //   = x(0, 3h, 3w + 8, c)
    float* yData = reinterpret_cast<float*>(y);
    for (int64_t h = 0; h < kDesH; h++) {
        for (int64_t w = 0; w < kDesW; w++) {
            for (int64_t c = 0; c < kC; c++) {
                int64_t yIdx = (h * kDesW + w) * kC + c;
                int64_t srcH = kScale * h;
                int64_t srcW = kScale * (w + kDstStartW) - kSrcStartW;
                int64_t xIdx = (srcH * kSrcW + srcW) * kC + c;
                ASSERT_EQ(yData[yIdx], xData[xIdx])
                    << "y[" << yIdx << "] (h=" << h << ", w=" << w << ", c=" << c << ")";
            }
        }
    }

    GmFree(x);
    GmFree(size_tensor);
    GmFree(y);
    GmFree(workspace);
    GmFree(tiling);
}

// ============================================================================================
// 迭代一核心路径 UT（TilingKey 30001，SIMT NCHW/uint32 通用双线性 mode 0）
// 覆盖：浮点源坐标计算（全局 scale + W 窗口偏移）/ floor-ceil 邻域 / 邻域索引钳位 / 四邻加权。
// 说明：本算子图模式专用、无 aclnn 出口，核心路径的正确性在 CPU 仿真（tikicpulib/TmSim）上
// 以保证 Kernel 逻辑可编译、可运行并与 CPU 参考逐点一致为准。
// ============================================================================================
namespace {

// 确定性输入：以 0.25 的整数倍构造（fp32 精确可表示），幅值 <= 2.75，避免输入量化误差干扰比对。
std::vector<float> MakeSimtInput(int64_t n)
{
    std::vector<float> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        v[static_cast<size_t>(i)] = static_cast<float>((i * 17 % 23) - 11) * 0.25f;
    }
    return v;
}

// CPU 参考实现：逐句复刻 sync_resize_bilinear_v2_simt_nchw.h::SimtCompute 的 mode 0 计算顺序
// （fp64 代表数学真值；输入为 0.25 精确倍数）。公式与 spec.yaml math_semantics.formula 一致：
//   先钳 0 再 floor/ceil；邻域索引钳到 [0, len-1]；delta 不由钳位后的值计算；
//   y = (1-dy)((1-dx)LT + dx·RT) + dy((1-dx)LB + dx·RB)。
std::vector<float> RefBilinearNCHW(const std::vector<float>& x, int64_t N, int64_t C, int64_t srcH, int64_t srcW,
                                   int64_t desH, int64_t desW, double scaleH, double scaleW, double wOffsetFp,
                                   bool halfPixel)
{
    std::vector<float> y(static_cast<size_t>(N * C * desH * desW), 0.0f);
    for (int64_t n = 0; n < N; n++) {
        for (int64_t c = 0; c < C; c++) {
            for (int64_t H = 0; H < desH; H++) {
                for (int64_t W = 0; W < desW; W++) {
                    double oh = halfPixel ? (static_cast<double>(H) + 0.5) * scaleH - 0.5 :
                                            static_cast<double>(H) * scaleH;
                    double ow = (halfPixel ? (static_cast<double>(W) + 0.5) * scaleW - 0.5 :
                                             static_cast<double>(W) * scaleW) +
                                wOffsetFp;
                    if (oh < 0.0) {
                        oh = 0.0;
                    }
                    if (ow < 0.0) {
                        ow = 0.0;
                    }
                    int64_t leftX = (ow > 0.0) ? static_cast<int64_t>(std::floor(ow)) : 0;
                    leftX = leftX < srcW - 1 ? leftX : srcW - 1;
                    int64_t rightX = (ow > 0.0) ? static_cast<int64_t>(std::ceil(ow)) : 0;
                    rightX = rightX < srcW - 1 ? rightX : srcW - 1;
                    double dx = ow - std::floor(ow);
                    int64_t topY = (oh > 0.0) ? static_cast<int64_t>(std::floor(oh)) : 0;
                    topY = topY < srcH - 1 ? topY : srcH - 1;
                    int64_t bottomY = (oh > 0.0) ? static_cast<int64_t>(std::ceil(oh)) : 0;
                    bottomY = bottomY < srcH - 1 ? bottomY : srcH - 1;
                    double dy = oh - std::floor(oh);
                    int64_t base = (n * C + c) * (srcH * srcW);
                    double lt = x[static_cast<size_t>(base + topY * srcW + leftX)];
                    double rt = x[static_cast<size_t>(base + topY * srcW + rightX)];
                    double lb = x[static_cast<size_t>(base + bottomY * srcW + leftX)];
                    double rb = x[static_cast<size_t>(base + bottomY * srcW + rightX)];
                    double out = (1.0 - dy) * ((1.0 - dx) * lt + dx * rt) + dy * ((1.0 - dx) * lb + dx * rb);
                    y[static_cast<size_t>(((n * C + c) * desH + H) * desW + W)] = static_cast<float>(out);
                }
            }
        }
    }
    return y;
}

// 运行一次 SIMT NCHW 核心路径用例并与 CPU 参考逐点比对。
// absTol 取 ST CSV 绝对容差口径（整数倍 scale 1e-6 / 非整除 scale 3e-6）；同时校验 spec
// mix_tolerance（rtol 9.77e-4 / atol 1.53e-5）。
void RunSimtNCHWCase(const char* tag, int64_t N, int64_t C, int64_t srcH, int64_t srcW, int64_t desH, int64_t desW,
                     double scaleH, double scaleW, int64_t srcStartW, int64_t dstStartW, bool halfPixel, double absTol)
{
    const int64_t xElems = N * C * srcH * srcW;
    const int64_t yElems = N * C * desH * desW;
    std::vector<float> xHost = MakeSimtInput(xElems);

    size_t xBytes = static_cast<size_t>(xElems) * sizeof(float);
    size_t yBytes = static_cast<size_t>(yElems) * sizeof(float);
    size_t sizeBytes = 2 * sizeof(int32_t);
    size_t tilingBytes = sizeof(SyncResizeBilinearV2TilingData);

    uint8_t* x = (uint8_t*)GmAlloc(xBytes);
    uint8_t* sizeTensor = (uint8_t*)GmAlloc(sizeBytes);
    uint8_t* y = (uint8_t*)GmAlloc(yBytes);
    uint8_t* workspace = (uint8_t*)GmAlloc(16);
    uint8_t* tiling = (uint8_t*)GmAlloc(tilingBytes);
    memset(y, 0, yBytes);
    memcpy(x, xHost.data(), xBytes);
    int32_t* sizeData = reinterpret_cast<int32_t*>(sizeTensor);
    sizeData[0] = static_cast<int32_t>(desH);
    sizeData[1] = static_cast<int32_t>(desW);

    SyncResizeBilinearV2TilingData* td = reinterpret_cast<SyncResizeBilinearV2TilingData*>(tiling);
    FillBaseTiling(td);
    td->tilingKey = UT_TILING_KEY_SIMT_NCHW;
    td->realCoreNum = 1;
    td->lenN = N;
    td->lenC = C;
    td->lenSrcH = srcH;
    td->lenSrcW = srcW;
    td->lenDesH = desH;
    td->lenDesW = desW;
    td->scaleH = static_cast<float>(scaleH);
    td->scaleW = static_cast<float>(scaleW);
    td->srcStartW = srcStartW;
    td->dstStartW = dstStartW;
    td->halfPixelCenters = halfPixel ? 1 : 0;
    td->alignCorners = 0;
    td->copyLineC = 1; // NCHW：一条连续 W 行内通道元素数为 1
    // 单核跑满整个输出：splitBlockFactor = 输出元素数，尾块 0。
    td->splitBlockFactor = yElems;
    td->splitBlockTailFactor = 0;

    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sync_resize_bilinear_v2, 1, x, sizeTensor, y, workspace, tiling);

    const double wOffsetFp = static_cast<double>(dstStartW) * scaleW - static_cast<double>(srcStartW);
    std::vector<float> ref = RefBilinearNCHW(xHost, N, C, srcH, srcW, desH, desW, scaleH, scaleW, wOffsetFp, halfPixel);

    float* yData = reinterpret_cast<float*>(y);
    double maxAbs = 0.0;
    int64_t worst = -1;
    for (int64_t i = 0; i < yElems; i++) {
        double d = std::fabs(static_cast<double>(yData[i]) - static_cast<double>(ref[static_cast<size_t>(i)]));
        if (d > maxAbs) {
            maxAbs = d;
            worst = i;
        }
    }
    const double kRtol = 9.77e-4;
    const double kAtol = 1.53e-5;
    double worstMix = 0.0;
    for (int64_t i = 0; i < yElems; i++) {
        double d = std::fabs(static_cast<double>(yData[i]) - static_cast<double>(ref[static_cast<size_t>(i)]));
        double bound = kAtol + kRtol * std::fabs(static_cast<double>(ref[static_cast<size_t>(i)]));
        if (d - bound > worstMix) {
            worstMix = d - bound;
        }
    }
    std::cout << "[" << tag << "] elems=" << yElems << " max_abs_diff=" << maxAbs << " abs_tol=" << absTol
              << (maxAbs <= absTol ? " -> PASS" : " -> FAIL") << " | mix_tolerance "
              << (worstMix <= 0.0 ? "PASS" : "FAIL") << std::endl;
    EXPECT_LE(maxAbs, absTol) << tag << " max_abs_diff " << maxAbs << " exceeds abs_tol " << absTol << " (worst idx "
                              << worst << ", kernel " << (worst >= 0 ? yData[worst] : 0.0f) << " ref "
                              << (worst >= 0 ? ref[static_cast<size_t>(worst)] : 0.0f) << ")";
    EXPECT_LE(worstMix, 0.0) << tag << " violates mix_tolerance";

    GmFree(x);
    GmFree(sizeTensor);
    GmFree(y);
    GmFree(workspace);
    GmFree(tiling);
}
} // namespace

// 核心路径 1：非整除 scale 的四邻加权（scaleH=5/3、scaleW=7/6），覆盖浮点源坐标 + floor/ceil + dx/dy 加权。
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_frac_scale_four_neighbor_fp32)
{
    RunSimtNCHWCase("simt_frac_scale", 1, 2, 5, 7, 3, 6, 5.0 / 3.0, 7.0 / 6.0, 0, 0, false, 3e-6);
}

// 核心路径 2：align_corners=true（scale=(ori-1)/(out-1)，H: 1.0 / W: 3/7），覆盖 align_corners 的浮点 scale。
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_align_corners_fp32)
{
    RunSimtNCHWCase("simt_align_corners", 1, 1, 4, 4, 4, 8, 1.0, 3.0 / 7.0, 0, 0, false, 3e-6);
}

// 核心路径 3：half_pixel_centers=true + 升采样（scale=0.5），覆盖 (idx+0.5)*scale-0.5 的负值截断与 ceil 钳位。
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_half_pixel_negative_and_clamp_fp32)
{
    RunSimtNCHWCase("simt_half_pixel", 1, 1, 2, 2, 4, 4, 0.5, 0.5, 0, 0, true, 3e-6);
}

// 核心路径 4：升采样（scale=0.5、halfPixel=false），覆盖 ceil 越界 → 邻域索引钳到 [0, len-1]。
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_ceil_index_clamp_fp32)
{
    RunSimtNCHWCase("simt_ceil_clamp", 1, 1, 2, 2, 4, 4, 0.5, 0.5, 0, 0, false, 3e-6);
}

// 核心路径 5：sync W 窗口偏移（src_start_w=2 / dst_start_w=1 → wOffsetFp=-0.5），覆盖全局列映射 +
// 负值截断 + 分数坐标四邻加权（scaleH=1.5 同时触发 H 方向 floor/ceil 与钳位）。
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_sync_w_offset_fp32)
{
    RunSimtNCHWCase("simt_sync_offset", 1, 1, 4, 8, 4, 4, 1.5, 1.5, 2, 1, false, 3e-6);
}

// 核心路径 6：标准全宽缩放（spec 主用例 x [1,3,8,8] → size [4,8]，scaleH=2.0/scaleW=1.0），
// 覆盖多通道 NCHW 索引分解（整数采样坐标 → 逐点精确）。
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_std_fullwidth_fp32)
{
    RunSimtNCHWCase("simt_std_fullwidth", 1, 3, 8, 8, 4, 8, 2.0, 1.0, 0, 0, false, 1e-6);
}

// 核心路径 7：单像素源高（H=1，floor/ceil 在 H 方向邻域重合）+ W 非整除 scale，覆盖退化邻域。
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_single_source_row_fp32)
{
    RunSimtNCHWCase("simt_single_row", 1, 1, 1, 5, 1, 3, 1.0, 5.0 / 3.0, 0, 0, false, 3e-6);
}

// ============================================================================================
// 迭代三 A2 全覆盖 UT：SIMT 运行期分流（mode 1/2/3）× NHWC/HW 主路径 × 广播 × C 轴并行/NC
// × POINT_COPY 负 W 平移安全路径。CPU 仿真（tikicpulib / TmSim, DAV_3510）逐点比对 CPU 参考。
// ============================================================================================
namespace {

// NHWC 参考实现：与 NCHW 数学逐句一致（先钳 0 再 floor/ceil；邻域索引钳到 [0,len-1]；
// delta 不钳位；四邻加权），仅索引排布不同（通道轴 = 3）。
std::vector<float> RefBilinearNHWC(const std::vector<float>& x, int64_t N, int64_t C, int64_t srcH, int64_t srcW,
                                   int64_t desH, int64_t desW, double scaleH, double scaleW, double wOffsetFp,
                                   bool halfPixel)
{
    std::vector<float> y(static_cast<size_t>(N * desH * desW * C), 0.0f);
    for (int64_t n = 0; n < N; n++) {
        for (int64_t h = 0; h < desH; h++) {
            for (int64_t w = 0; w < desW; w++) {
                double oh = halfPixel ? (static_cast<double>(h) + 0.5) * scaleH - 0.5 : static_cast<double>(h) * scaleH;
                double ow = (halfPixel ? (static_cast<double>(w) + 0.5) * scaleW - 0.5 :
                                         static_cast<double>(w) * scaleW) +
                            wOffsetFp;
                if (oh < 0.0) {
                    oh = 0.0;
                }
                if (ow < 0.0) {
                    ow = 0.0;
                }
                int64_t top = (oh > 0.0) ? static_cast<int64_t>(std::floor(oh)) : 0;
                top = top < srcH - 1 ? top : srcH - 1;
                int64_t bot = (oh > 0.0) ? static_cast<int64_t>(std::ceil(oh)) : 0;
                bot = bot < srcH - 1 ? bot : srcH - 1;
                double dy = oh - std::floor(oh);

                int64_t left = (ow > 0.0) ? static_cast<int64_t>(std::floor(ow)) : 0;
                left = left < srcW - 1 ? left : srcW - 1;
                int64_t right = (ow > 0.0) ? static_cast<int64_t>(std::ceil(ow)) : 0;
                right = right < srcW - 1 ? right : srcW - 1;
                double dx = ow - std::floor(ow);

                for (int64_t c = 0; c < C; c++) {
                    auto at = [&](int64_t hh, int64_t ww) -> double {
                        return static_cast<double>(x[static_cast<size_t>(((n * srcH + hh) * srcW + ww) * C + c)]);
                    };
                    double lt = at(top, left);
                    double rt = at(top, right);
                    double lb = at(bot, left);
                    double rb = at(bot, right);
                    double out = (1.0 - dy) * ((1.0 - dx) * lt + dx * rt) + dy * ((1.0 - dx) * lb + dx * rb);
                    y[static_cast<size_t>(((n * desH + h) * desW + w) * C + c)] = static_cast<float>(out);
                }
            }
        }
    }
    return y;
}

// 运行一次 kernel 并取回输出（单/多核由 blockDim 控制）；size 张量写入 [sizeH, sizeW]。
std::vector<float> RunKernelFetch(const SyncResizeBilinearV2TilingData& tdIn, const std::vector<float>& xHost,
                                  int64_t yElems, uint32_t blockDim, int32_t sizeH, int32_t sizeW)
{
    size_t xBytes = xHost.size() * sizeof(float);
    size_t yBytes = static_cast<size_t>(yElems) * sizeof(float);
    size_t sizeBytes = 2 * sizeof(int32_t);
    size_t tilingBytes = sizeof(SyncResizeBilinearV2TilingData);

    uint8_t* x = (uint8_t*)GmAlloc(xBytes);
    uint8_t* sizeTensor = (uint8_t*)GmAlloc(sizeBytes);
    uint8_t* y = (uint8_t*)GmAlloc(yBytes);
    uint8_t* workspace = (uint8_t*)GmAlloc(16);
    uint8_t* tiling = (uint8_t*)GmAlloc(tilingBytes);
    memset(y, 0, yBytes);
    memcpy(x, xHost.data(), xBytes);
    int32_t* sizeData = reinterpret_cast<int32_t*>(sizeTensor);
    sizeData[0] = sizeH;
    sizeData[1] = sizeW;
    memcpy(tiling, &tdIn, tilingBytes);

    SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(sync_resize_bilinear_v2, blockDim, x, sizeTensor, y, workspace, tiling);

    std::vector<float> out(static_cast<size_t>(yElems));
    memcpy(out.data(), y, yBytes);
    GmFree(x);
    GmFree(sizeTensor);
    GmFree(y);
    GmFree(workspace);
    GmFree(tiling);
    return out;
}

// 确定性输入（0.25 的整数倍，fp32 精确，幅值 <= 2.75）
std::vector<float> MakeUtInput(int64_t n)
{
    std::vector<float> v(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; i++) {
        v[static_cast<size_t>(i)] = static_cast<float>((i * 17 % 23) - 11) * 0.25f;
    }
    return v;
}

// SIMT NCHW mode 1/2/3 直判：跑一次 kernel 并与期望输出逐点精确比对。
void CheckModeCase(int64_t N, int64_t C, int64_t srcH, int64_t srcW, int64_t desH, int64_t desW, float scaleH,
                   float scaleW, const std::vector<float>& expect, const std::vector<float>& xHost)
{
    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = UT_TILING_KEY_SIMT_NCHW;
    td.realCoreNum = 1;
    td.lenN = N;
    td.lenC = C;
    td.lenSrcH = srcH;
    td.lenSrcW = srcW;
    td.lenDesH = desH;
    td.lenDesW = desW;
    td.scaleH = scaleH;
    td.scaleW = scaleW;
    td.srcStartW = 0;
    td.dstStartW = 0;
    td.copyLineC = 1;
    td.splitBlockFactor = N * C * desH * desW;
    td.splitBlockTailFactor = 0;
    std::vector<float> out = RunKernelFetch(td, xHost, N * C * desH * desW, 1, static_cast<int32_t>(desH),
                                            static_cast<int32_t>(desW));
    for (size_t i = 0; i < expect.size(); i++) {
        ASSERT_EQ(out[i], expect[i]) << "mode case idx=" << i;
    }
}

} // namespace

// SIMT mode 1：输入输出等尺寸且全局 scale==1 -> 直拷（y == x）
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_mode1_equal_size_copy_fp32)
{
    constexpr int64_t N = 1, C = 1, H = 4, W = 4;
    std::vector<float> xHost = MakeUtInput(N * C * H * W);
    CheckModeCase(N, C, H, W, H, W, 1.0f, 1.0f, xHost, xHost);
}

// SIMT mode 2：单源点（src 1x1）-> 输出全为源点值 x[0]
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_mode2_input_one_fp32)
{
    constexpr int64_t N = 1, C = 1, srcH = 1, srcW = 1, desH = 4, desW = 4;
    std::vector<float> xHost = {2.5f};
    std::vector<float> expect(N * C * desH * desW, 2.5f);
    CheckModeCase(N, C, srcH, srcW, desH, desW, 0.25f, 0.25f, expect, xHost);
}

// SIMT mode 3：输出单点（des 1x1，!halfPixel）-> y[0] = x[0]
TEST_F(sync_resize_bilinear_v2_test, test_simt_nchw_mode3_output_one_fp32)
{
    constexpr int64_t N = 1, C = 1, srcH = 4, srcW = 4, desH = 1, desW = 1;
    std::vector<float> xHost = MakeUtInput(N * C * srcH * srcW);
    std::vector<float> expect = {xHost[0]};
    CheckModeCase(N, C, srcH, srcW, desH, desW, 4.0f, 4.0f, expect, xHost);
}

// SIMT NHWC 主路径（TilingKey 30000，mode 0 通用双线性，多通道 + 非整除 scale）
TEST_F(sync_resize_bilinear_v2_test, test_simt_nhwc_bilinear_fp32)
{
    constexpr int64_t N = 1, C = 2, srcH = 5, srcW = 7, desH = 3, desW = 6;
    std::vector<float> xHost = MakeUtInput(N * srcH * srcW * C);

    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = 30000;
    td.realCoreNum = 1;
    td.lenN = N;
    td.lenC = C;
    td.lenSrcH = srcH;
    td.lenSrcW = srcW;
    td.lenDesH = desH;
    td.lenDesW = desW;
    td.scaleH = static_cast<float>(srcH) / static_cast<float>(desH);
    td.scaleW = static_cast<float>(srcW) / static_cast<float>(desW);
    td.copyLineC = C;
    td.splitBlockFactor = N * desH * desW * C;
    td.splitBlockTailFactor = 0;

    std::vector<float> out = RunKernelFetch(td, xHost, N * desH * desW * C, 1, desH, desW);
    std::vector<float> ref = RefBilinearNHWC(xHost, N, C, srcH, srcW, desH, desW, td.scaleH, td.scaleW, 0.0, false);
    double maxAbs = 0.0;
    for (int64_t i = 0; i < N * desH * desW * C; i++) {
        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(out[i]) - ref[static_cast<size_t>(i)]));
    }
    std::cout << "[simt_nhwc] elems=" << (N * desH * desW * C) << " max_abs_diff=" << maxAbs << std::endl;
    EXPECT_LE(maxAbs, 3e-6);
}

// SIMT HW 合轴分核主路径（TilingKey 30004，mode 0，核内遍历 N/C）
TEST_F(sync_resize_bilinear_v2_test, test_simt_hw_bilinear_fp32)
{
    constexpr int64_t N = 1, C = 2, srcH = 4, srcW = 4, desH = 2, desW = 2;
    std::vector<float> xHost = MakeUtInput(N * C * srcH * srcW);

    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = 30004;
    td.realCoreNum = 1;
    td.lenN = N;
    td.lenC = C;
    td.lenSrcH = srcH;
    td.lenSrcW = srcW;
    td.lenDesH = desH;
    td.lenDesW = desW;
    td.scaleH = 2.0f;
    td.scaleW = 2.0f;
    td.copyLineC = 1;
    td.splitBlockFactor = desH * desW; // HW 合轴：每核处理 lenDesH*lenDesW 个位置
    td.splitBlockTailFactor = 0;

    std::vector<float> out = RunKernelFetch(td, xHost, N * C * desH * desW, 1, desH, desW);
    std::vector<float> ref = RefBilinearNCHW(xHost, N, C, srcH, srcW, desH, desW, 2.0, 2.0, 0.0, false);
    double maxAbs = 0.0;
    for (int64_t i = 0; i < N * C * desH * desW; i++) {
        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(out[i]) - ref[static_cast<size_t>(i)]));
    }
    std::cout << "[simt_hw] elems=" << (N * C * desH * desW) << " max_abs_diff=" << maxAbs << std::endl;
    EXPECT_LE(maxAbs, 1e-6);
}

// NCHW 单源点广播（TilingKey 40002，RegBase Reg::Duplicate + StoreAlign 填满 HW）
TEST_F(sync_resize_bilinear_v2_test, test_broadcast_nchw_single_point_fp32)
{
    constexpr int64_t N = 1, C = 1, desH = 6, desW = 8;
    constexpr float kV = 7.0f;
    std::vector<float> xHost = {kV};

    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = 40002;
    td.realCoreNum = 1;
    td.lenN = N;
    td.lenC = C;
    td.lenSrcH = 1;
    td.lenSrcW = 1;
    td.lenDesH = desH;
    td.lenDesW = desW;
    td.nFactor = 1;
    td.cFactor = 1;
    td.hwFactor = desH * desW;
    td.ubNFactor = 1;
    td.ubCFactor = 1;
    td.ubHWFactor = desH * desW;
    td.copyLineC = 1;

    std::vector<float> out = RunKernelFetch(td, xHost, N * C * desH * desW, 1, desH, desW);
    for (int64_t i = 0; i < N * C * desH * desW; i++) {
        ASSERT_EQ(out[i], kV) << "broadcast_nchw idx=" << i;
    }
}

// NHWC 单源点广播（TilingKey 40003，UB→UB 掩码式高维 Copy），逐通道校验
TEST_F(sync_resize_bilinear_v2_test, test_broadcast_nhwc_single_point_fp32)
{
    constexpr int64_t N = 1, C = 64, desH = 3, desW = 2;
    std::vector<float> xHost(static_cast<size_t>(N * C));
    for (int64_t c = 0; c < C; c++) {
        xHost[static_cast<size_t>(c)] = static_cast<float>(c);
    }

    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = 40003;
    td.realCoreNum = 1;
    td.lenN = N;
    td.lenC = C;
    td.lenSrcH = 1;
    td.lenSrcW = 1;
    td.lenDesH = desH;
    td.lenDesW = desW;
    td.nFactor = 1;
    td.cFactor = C;
    td.hwFactor = desH * desW;
    td.ubNFactor = 1;
    td.ubCFactor = C;
    td.ubHWFactor = desH * desW;
    td.copyLineC = C;

    std::vector<float> out = RunKernelFetch(td, xHost, N * desH * desW * C, 1, desH, desW);
    for (int64_t h = 0; h < desH; h++) {
        for (int64_t w = 0; w < desW; w++) {
            for (int64_t c = 0; c < C; c++) {
                ASSERT_EQ(out[static_cast<size_t>((h * desW + w) * C + c)], static_cast<float>(c))
                    << "broadcast_nhwc h=" << h << " w=" << w << " c=" << c;
            }
        }
    }
}

// C 轴并行（TilingKey 10000，CParallel 模板）：NHWC 大通道 + 非整除 scale(2.5) 四路源点向量乘加
TEST_F(sync_resize_bilinear_v2_test, test_c_parallel_bilinear_fp32)
{
    constexpr int64_t N = 1, C = 128, srcH = 10, srcW = 10, desH = 4, desW = 4;
    std::vector<float> xHost = MakeUtInput(N * srcH * srcW * C);

    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = 10000;
    td.realCoreNum = 1;
    td.lenN = N;
    td.lenC = C;
    td.lenSrcH = srcH;
    td.lenSrcW = srcW;
    td.lenDesH = desH;
    td.lenDesW = desW;
    td.nFactor = 1;
    td.hwFactor = desH * desW;
    td.cFactor = C;
    td.ubNFactor = 1;
    td.ubCFactor = C;
    td.scaleH = 2.5f;
    td.scaleW = 2.5f;
    td.copyLineC = C;

    std::vector<float> out = RunKernelFetch(td, xHost, N * desH * desW * C, 1, desH, desW);
    std::vector<float> ref = RefBilinearNHWC(xHost, N, C, srcH, srcW, desH, desW, 2.5, 2.5, 0.0, false);
    double maxAbs = 0.0;
    for (int64_t i = 0; i < N * desH * desW * C; i++) {
        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(out[i]) - ref[static_cast<size_t>(i)]));
    }
    std::cout << "[c_parallel] elems=" << (N * desH * desW * C) << " max_abs_diff=" << maxAbs << std::endl;
    EXPECT_LE(maxAbs, 3e-6);
}

// C 轴并行降级路径（TilingKey 10000 + cFactor < lenC -> Nc 模板）：2 核各处理一半 C
TEST_F(sync_resize_bilinear_v2_test, test_nc_bilinear_fp32)
{
    constexpr int64_t N = 1, C = 128, srcH = 10, srcW = 10, desH = 4, desW = 4;
    constexpr int64_t kCFactor = 64;
    std::vector<float> xHost = MakeUtInput(N * srcH * srcW * C);

    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = 10000;
    td.realCoreNum = 2;
    td.lenN = N;
    td.lenC = C;
    td.lenSrcH = srcH;
    td.lenSrcW = srcW;
    td.lenDesH = desH;
    td.lenDesW = desW;
    td.nFactor = 1;
    td.hwFactor = desH * desW;
    td.cFactor = kCFactor; // < lenC -> kernel 运行期分流到 Nc
    td.ubNFactor = 1;
    td.ubCFactor = kCFactor;
    td.scaleH = 2.5f;
    td.scaleW = 2.5f;
    td.copyLineC = C;

    std::vector<float> out = RunKernelFetch(td, xHost, N * desH * desW * C, 2, desH, desW);
    std::vector<float> ref = RefBilinearNHWC(xHost, N, C, srcH, srcW, desH, desW, 2.5, 2.5, 0.0, false);
    double maxAbs = 0.0;
    for (int64_t i = 0; i < N * desH * desW * C; i++) {
        maxAbs = std::max(maxAbs, std::fabs(static_cast<double>(out[i]) - ref[static_cast<size_t>(i)]));
    }
    std::cout << "[nc] elems=" << (N * desH * desW * C) << " max_abs_diff=" << maxAbs << std::endl;
    EXPECT_LE(maxAbs, 3e-6);
}

// POINT_COPY 负 W 平移安全路径（wAdjust_ < 0 逐点搬入）：src_start_w=1 / dst_start_w=0，
// 整数 3 倍缩小；源局部列 = 3w - 1（负值钳 0）。H 轴按 hFactor=1 分到 4 个核（与既有
// point_copy 用例一致，规避 CPU 仿真 loop1 多次迭代限制）。
TEST_F(sync_resize_bilinear_v2_test, test_sync_resize_bilinear_v2_950_point_copy_negative_wadjust_fp32)
{
    constexpr int64_t kN = 1, kC = 128, kSrcH = 12, kSrcW = 21, kDesH = 4, kDesW = 4;
    constexpr int64_t kScale = 3;
    constexpr int64_t kSrcStartW = 1;
    constexpr int64_t kDstStartW = 0;
    constexpr int64_t kXElem = kN * kSrcH * kSrcW * kC;
    constexpr int64_t kYElem = kN * kDesH * kDesW * kC;

    std::vector<float> xHost(static_cast<size_t>(kXElem));
    for (int64_t i = 0; i < kXElem; i++) {
        xHost[static_cast<size_t>(i)] = static_cast<float>(i % 2048);
    }

    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = 40001;
    td.realCoreNum = kDesH; // H 轴一核一行
    td.lenN = kN;
    td.lenC = kC;
    td.lenSrcH = kSrcH;
    td.lenSrcW = kSrcW;
    td.lenDesH = kDesH;
    td.lenDesW = kDesW;
    td.hFactor = 1;
    td.wFactor = kDesW;
    td.cFactor = kC;
    td.hwFactor = kDesH * kDesW;
    td.ubHFactor = 1;
    td.ubWFactor = kDesW;
    td.ubCFactor = kC;
    td.splitBlockFactor = 0;
    td.srcStartW = kSrcStartW;
    td.dstStartW = kDstStartW; // wAdjust_ = (0*3 - 1)*128 = -128 < 0 -> 逐点安全路径
    td.copyLineC = kC;
    td.scaleW = static_cast<float>(kScale);
    td.scaleH = static_cast<float>(kScale);
    td.ubHWFactor = kDesH * kDesW;

    std::vector<float> out = RunKernelFetch(td, xHost, kYElem, static_cast<uint32_t>(kDesH), kDesH, kDesW);
    for (int64_t h = 0; h < kDesH; h++) {
        for (int64_t w = 0; w < kDesW; w++) {
            int64_t srcH = kScale * h;
            int64_t srcW = kScale * (w + kDstStartW) - kSrcStartW;
            srcW = srcW < 0 ? 0 : (srcW > kSrcW - 1 ? kSrcW - 1 : srcW);
            for (int64_t c = 0; c < kC; c++) {
                int64_t yIdx = (h * kDesW + w) * kC + c;
                int64_t xIdx = (srcH * kSrcW + srcW) * kC + c;
                ASSERT_EQ(out[static_cast<size_t>(yIdx)], xHost[static_cast<size_t>(xIdx)])
                    << "point_copy_neg_wadjust h=" << h << " w=" << w << " c=" << c;
            }
        }
    }
}

// POINT_COPY 负 W 平移 + C 非 8 元素对齐（API-3）：lenC=33 时 host tiling 强制 ubWFactor=1
// （见 tiling UT `..._point_copy_c_unaligned`），kernel 逐点路径的 UB 目的偏移 widthIdx*cLength_
// 恒为 0（32B 对齐），负平移逐点钳位结果正确。回归：防再次出现 widthIdx*cLength_ 非 32B 对齐。
TEST_F(sync_resize_bilinear_v2_test, test_sync_resize_bilinear_v2_950_point_copy_c_unaligned_neg_wadjust_fp32)
{
    constexpr int64_t kN = 1, kC = 33, kSrcH = 12, kSrcW = 21, kDesH = 4, kDesW = 4;
    constexpr int64_t kScale = 3;
    constexpr int64_t kSrcStartW = 1;
    constexpr int64_t kDstStartW = 0;
    constexpr int64_t kXElem = kN * kSrcH * kSrcW * kC;
    constexpr int64_t kYElem = kN * kDesH * kDesW * kC;

    std::vector<float> xHost(static_cast<size_t>(kXElem));
    for (int64_t i = 0; i < kXElem; i++) {
        xHost[static_cast<size_t>(i)] = static_cast<float>(i % 2048);
    }

    SyncResizeBilinearV2TilingData td{};
    FillBaseTiling(&td);
    td.tilingKey = 40001;
    td.realCoreNum = kDesH;
    td.lenN = kN;
    td.lenC = kC;
    td.lenSrcH = kSrcH;
    td.lenSrcW = kSrcW;
    td.lenDesH = kDesH;
    td.lenDesW = kDesW;
    td.hFactor = 1;
    td.wFactor = kDesW;
    td.cFactor = kC;
    td.hwFactor = kDesH * kDesW;
    td.ubHFactor = 1;
    td.ubWFactor = 1; // host tiling：lenC=33 非 8 元素对齐 -> 强制 ubWFactor=1
    td.ubCFactor = kC;
    td.splitBlockFactor = 0;
    td.srcStartW = kSrcStartW;
    td.dstStartW = kDstStartW; // wAdjust_ = (0*3 - 1)*33 = -33 < 0 -> 逐点安全路径
    td.copyLineC = kC;
    td.scaleW = static_cast<float>(kScale);
    td.scaleH = static_cast<float>(kScale);
    td.ubHWFactor = kDesH * kDesW;

    std::vector<float> out = RunKernelFetch(td, xHost, kYElem, static_cast<uint32_t>(kDesH), kDesH, kDesW);
    for (int64_t h = 0; h < kDesH; h++) {
        for (int64_t w = 0; w < kDesW; w++) {
            int64_t srcH = kScale * h;
            int64_t srcW = kScale * (w + kDstStartW) - kSrcStartW;
            srcW = srcW < 0 ? 0 : (srcW > kSrcW - 1 ? kSrcW - 1 : srcW);
            for (int64_t c = 0; c < kC; c++) {
                int64_t yIdx = (h * kDesW + w) * kC + c;
                int64_t xIdx = (srcH * kSrcW + srcW) * kC + c;
                ASSERT_EQ(out[static_cast<size_t>(yIdx)], xHost[static_cast<size_t>(xIdx)])
                    << "point_copy_c_unaligned_neg h=" << h << " w=" << w << " c=" << c;
            }
        }
    }
}
