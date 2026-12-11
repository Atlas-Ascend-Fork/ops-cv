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
 * \file test_upsample_trilinear3d_backward.cpp
 * \brief ascend950 regbase(SIMT) kernel UT - direct class invocation, golden 由内置 scatter 参考实现生成
 */

// 本用例经 simt.h 引用 950 专用 simt_api 头(asc_simt.h), 仅可在 Ascend950PR 编译目标下编译,
// 故置于 arch35/ 子目录与 910b 用例隔离(见 ut/op_kernel/CMakeLists.txt 中的构建方式说明)
#include <cmath>
#include <limits>
#include <random>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#include "../../../../op_kernel/arch35/upsample_trilinear3d_backward_simt.h"
#include "../../../../op_kernel/arch35/upsample_trilinear3d_backward_tiling_data.h"

using namespace AscendC;
using namespace UpsampleTrilinear3dBackward;

namespace {
struct GoldenCtx {
    int64_t n;
    int64_t c;
    int64_t srcD;
    int64_t srcH;
    int64_t srcW;
    int64_t dstD;
    int64_t dstH;
    int64_t dstW;
    float scaleD;
    float scaleH;
    float scaleW;
    bool alignCorners;
};

inline float SrcRealIndex(int64_t srcIdx, float scale, bool alignCorners)
{
    if (alignCorners) {
        return static_cast<float>(srcIdx) * scale;
    }
    return std::max(0.0f, (static_cast<float>(srcIdx) + 0.5f) * scale - 0.5f);
}

// 与 910b Matmul 路径 radioTensor 权重一致的 scatter 参考实现(逐输出点散射到相邻 8 个输入点)
template <typename T>
void GenGolden(const std::vector<T>& gradOut, std::vector<double>& gradInput, const GoldenCtx& ctx)
{
    gradInput.assign(ctx.n * ctx.c * ctx.dstD * ctx.dstH * ctx.dstW, 0.0);
    auto oneDim = [](int64_t srcIdx, int64_t srcLen, int64_t dstLen, float scale, bool alignCorners, int64_t& i0,
                     int64_t& i1, double& lam0, double& lam1) {
        float realIndex = SrcRealIndex(srcIdx, scale, alignCorners);
        int64_t s0 = static_cast<int64_t>(realIndex);
        if (s0 > dstLen - 1) {
            s0 = dstLen - 1;
        }
        int64_t s1 = (s0 + 1 < dstLen - 1) ? (s0 + 1) : (dstLen - 1);
        float l1 = realIndex - static_cast<float>(s0);
        if (l1 < 0.0f) {
            l1 = 0.0f;
        }
        if (l1 > 1.0f) {
            l1 = 1.0f;
        }
        i0 = s0;
        i1 = s1;
        lam0 = (s0 == s1) ? 1.0 : (1.0 - static_cast<double>(l1));
        lam1 = (s0 == s1) ? 0.0 : static_cast<double>(l1);
    };
    for (int64_t nn = 0; nn < ctx.n; nn++) {
        for (int64_t cc = 0; cc < ctx.c; cc++) {
            for (int64_t x = 0; x < ctx.srcD; x++) {
                int64_t i0, i1;
                double ld0, ld1;
                oneDim(x, ctx.srcD, ctx.dstD, ctx.scaleD, ctx.alignCorners, i0, i1, ld0, ld1);
                for (int64_t y = 0; y < ctx.srcH; y++) {
                    int64_t j0, j1;
                    double lh0, lh1;
                    oneDim(y, ctx.srcH, ctx.dstH, ctx.scaleH, ctx.alignCorners, j0, j1, lh0, lh1);
                    for (int64_t z = 0; z < ctx.srcW; z++) {
                        int64_t k0, k1;
                        double lw0, lw1;
                        oneDim(z, ctx.srcW, ctx.dstW, ctx.scaleW, ctx.alignCorners, k0, k1, lw0, lw1);
                        double val = static_cast<double>(
                            gradOut[(((nn * ctx.c + cc) * ctx.srcD + x) * ctx.srcH + y) * ctx.srcW + z]);
                        for (int a = 0; a < 2; a++) {
                            double wd = (a == 0) ? ld0 : ld1;
                            if (wd == 0.0 || (a == 1 && i1 == i0)) {
                                continue;
                            }
                            int64_t di = (a == 0) ? i0 : i1;
                            for (int b = 0; b < 2; b++) {
                                double wh = (b == 0) ? lh0 : lh1;
                                if (wh == 0.0 || (b == 1 && j1 == j0)) {
                                    continue;
                                }
                                int64_t dj = (b == 0) ? j0 : j1;
                                for (int c2 = 0; c2 < 2; c2++) {
                                    double ww = (c2 == 0) ? lw0 : lw1;
                                    if (ww == 0.0 || (c2 == 1 && k1 == k0)) {
                                        continue;
                                    }
                                    int64_t dk = (c2 == 0) ? k0 : k1;
                                    gradInput[(((nn * ctx.c + cc) * ctx.dstD + di) * ctx.dstH + dj) * ctx.dstW +
                                              dk] += val * wd * wh * ww;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

inline bool CompareOut(const std::vector<double>& golden, const uint8_t* y, int64_t elemNum, int typeSize, double rtol,
                       double atol)
{
    bool pass = true;
    for (int64_t i = 0; i < elemNum; i++) {
        double out;
        if (typeSize == 4) {
            out = static_cast<double>(*reinterpret_cast<const float*>(y + i * 4));
        } else {
            out = static_cast<double>(*reinterpret_cast<const half*>(y + i * 2));
        }
        if (std::fabs(out - golden[i]) > atol + rtol * std::fabs(golden[i])) {
            printf("MISMATCH idx[%ld] out=%f golden=%f\n", i, out, golden[i]);
            pass = false;
            if (!pass && i > 8) {
                return false;
            }
        }
    }
    return pass;
}

// 按仿真环境构造单 block tiling: blkProcessNum=allNum, tailBlockNum=0
inline void FillTilingDataForSim(UpsampleTrilinear3dBackwardRegBaseTilingData& t, int64_t n, int64_t c, int64_t srcD,
                                 int64_t srcH, int64_t srcW, int64_t dstD, int64_t dstH, int64_t dstW, float sd,
                                 float sh, float sw, bool alignCorners, uint64_t schId)
{
    memset(&t, 0, sizeof(t));
    t.lenN = (schId == 1) ? (n * c) : n;
    t.lenC = c;
    t.inD = srcD;
    t.inH = srcH;
    t.inW = srcW;
    t.outD = dstD;
    t.outH = dstH;
    t.outW = dstW;
    t.scaleD = sd;
    t.scaleH = sh;
    t.scaleW = sw;
    t.alignCorners = alignCorners ? 1 : 0;
    t.tailBlockNum = 0;
    int64_t allNum = dstD * dstH * dstW;
    if (schId == 2) {
        allNum = c * allNum;
    } else if (schId == 3) {
        allNum = n * c * allNum;
    }
    t.blkProcessNum = allNum;
}
} // namespace

class upsample_trilinear3d_backward_950_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "upsample_trilinear3d_backward_950_test SetUp\n"; }
    static void TearDownTestCase() { std::cout << "upsample_trilinear3d_backward_950_test TearDown\n"; }
    // CPU 仿真下 blockIdx.x 装载自全局 block_idx(simt_stub.h), 该全局跨用例残留
    // (同进程先跑的用例可能经 set_block_dim 模拟多核后未复位); 本套件直接实例化 kernel 类
    // 调 Process(), 隐含 blockIdx==0 前提, 每个用例开始前复位, 对齐真机 per-launch 语义
    void SetUp() override { set_block_dim(0); }
    void TearDown() override { set_block_dim(0); }
};

// 用例1: fp32, alignCorners=false, 放大4x(16->4 反向), schId=1(DHW 分线程)
TEST_F(upsample_trilinear3d_backward_950_test, test_simt_dhw_fp32_upsample)
{
    constexpr int64_t n = 1, c = 1, srcD = 16, srcH = 16, srcW = 16, dstD = 4, dstH = 4, dstW = 4;
    constexpr uint64_t schId = 1;
    GoldenCtx ctx = {n, c, srcD, srcH, srcW, dstD, dstH, dstW, 0.25f, 0.25f, 0.25f, false};

    std::vector<float> gradOut(n * c * srcD * srcH * srcW);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : gradOut) {
        v = dist(rng);
    }

    size_t inBytes = gradOut.size() * sizeof(float);
    size_t outBytes = n * c * dstD * dstH * dstW * sizeof(float);
    uint8_t* x = static_cast<uint8_t*>(GmAlloc((inBytes + 31) / 32 * 32));
    uint8_t* y = static_cast<uint8_t*>(GmAlloc((outBytes + 31) / 32 * 32));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    memcpy(x, gradOut.data(), inBytes);
    memset(y, 0, outBytes);

    UpsampleTrilinear3dBackwardRegBaseTilingData tilingData;
    FillTilingDataForSim(tilingData, n, c, srcD, srcH, srcW, dstD, dstH, dstW, ctx.scaleD, ctx.scaleH, ctx.scaleW,
                         ctx.alignCorners, schId);
    Trilinear3dBackwardSimt<float, uint32_t, schId> op;
    op.Init(x, y, &tilingData);
    op.Process();

    std::vector<double> golden;
    GenGolden(gradOut, golden, ctx);
    EXPECT_TRUE(CompareOut(golden, y, n * c * dstD * dstH * dstW, 4, 1e-4, 1e-4));
    GmFree(x);
    GmFree(y);
}

// 用例2: fp32, alignCorners=true, schId=3(NCDHW 分线程)
TEST_F(upsample_trilinear3d_backward_950_test, test_simt_ncdhw_fp32_align_corners)
{
    constexpr int64_t n = 2, c = 2, srcD = 8, srcH = 8, srcW = 8, dstD = 3, dstH = 3, dstW = 3;
    constexpr uint64_t schId = 3;
    float scaleD = static_cast<float>(dstD - 1) / static_cast<float>(srcD - 1);
    GoldenCtx ctx = {n, c, srcD, srcH, srcW, dstD, dstH, dstW, scaleD, scaleD, scaleD, true};

    std::vector<float> gradOut(n * c * srcD * srcH * srcW);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : gradOut) {
        v = dist(rng);
    }

    size_t inBytes = gradOut.size() * sizeof(float);
    size_t outBytes = n * c * dstD * dstH * dstW * sizeof(float);
    uint8_t* x = static_cast<uint8_t*>(GmAlloc((inBytes + 31) / 32 * 32));
    uint8_t* y = static_cast<uint8_t*>(GmAlloc((outBytes + 31) / 32 * 32));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    memcpy(x, gradOut.data(), inBytes);
    memset(y, 0, outBytes);

    UpsampleTrilinear3dBackwardRegBaseTilingData tilingData;
    FillTilingDataForSim(tilingData, n, c, srcD, srcH, srcW, dstD, dstH, dstW, ctx.scaleD, ctx.scaleH, ctx.scaleW,
                         ctx.alignCorners, schId);
    Trilinear3dBackwardSimt<float, uint32_t, schId> op;
    op.Init(x, y, &tilingData);
    op.Process();

    std::vector<double> golden;
    GenGolden(gradOut, golden, ctx);
    EXPECT_TRUE(CompareOut(golden, y, n * c * dstD * dstH * dstW, 4, 1e-4, 1e-4));
    GmFree(x);
    GmFree(y);
}

// 用例3: fp32, alignCorners=false, 缩小场景(gradInput 大于 gradOut, scale>1), schId=2(CDHW 分线程)
TEST_F(upsample_trilinear3d_backward_950_test, test_simt_cdhw_fp32_downsample)
{
    constexpr int64_t n = 2, c = 1, srcD = 4, srcH = 4, srcW = 4, dstD = 8, dstH = 8, dstW = 8;
    constexpr uint64_t schId = 2;
    GoldenCtx ctx = {n, c, srcD, srcH, srcW, dstD, dstH, dstW, 2.0f, 2.0f, 2.0f, false};

    std::vector<float> gradOut(n * c * srcD * srcH * srcW);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : gradOut) {
        v = dist(rng);
    }

    size_t inBytes = gradOut.size() * sizeof(float);
    size_t outBytes = n * c * dstD * dstH * dstW * sizeof(float);
    uint8_t* x = static_cast<uint8_t*>(GmAlloc((inBytes + 31) / 32 * 32));
    uint8_t* y = static_cast<uint8_t*>(GmAlloc((outBytes + 31) / 32 * 32));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    memcpy(x, gradOut.data(), inBytes);
    memset(y, 0, outBytes);

    UpsampleTrilinear3dBackwardRegBaseTilingData tilingData;
    FillTilingDataForSim(tilingData, n, c, srcD, srcH, srcW, dstD, dstH, dstW, ctx.scaleD, ctx.scaleH, ctx.scaleW,
                         ctx.alignCorners, schId);
    Trilinear3dBackwardSimt<float, uint32_t, schId> op;
    op.Init(x, y, &tilingData);
    op.Process();

    std::vector<double> golden;
    GenGolden(gradOut, golden, ctx);
    EXPECT_TRUE(CompareOut(golden, y, n * c * dstD * dstH * dstW, 4, 1e-4, 1e-4));
    GmFree(x);
    GmFree(y);
}

// 用例4: fp16, alignCorners=false, schId=1
TEST_F(upsample_trilinear3d_backward_950_test, test_simt_dhw_fp16)
{
    constexpr int64_t n = 1, c = 2, srcD = 12, srcH = 8, srcW = 10, dstD = 3, dstH = 2, dstW = 5;
    constexpr uint64_t schId = 1;
    GoldenCtx ctx = {n, c, srcD, srcH, srcW, dstD, dstH, dstW, 0.25f, 0.25f, 0.5f, false};

    std::vector<half> gradOut(n * c * srcD * srcH * srcW);
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : gradOut) {
        v = static_cast<half>(dist(rng));
    }

    size_t inBytes = gradOut.size() * sizeof(half);
    size_t outBytes = n * c * dstD * dstH * dstW * sizeof(half);
    uint8_t* x = static_cast<uint8_t*>(GmAlloc((inBytes + 31) / 32 * 32));
    uint8_t* y = static_cast<uint8_t*>(GmAlloc((outBytes + 31) / 32 * 32));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    memcpy(x, gradOut.data(), inBytes);
    memset(y, 0, outBytes);

    UpsampleTrilinear3dBackwardRegBaseTilingData tilingData;
    FillTilingDataForSim(tilingData, n, c, srcD, srcH, srcW, dstD, dstH, dstW, ctx.scaleD, ctx.scaleH, ctx.scaleW,
                         ctx.alignCorners, schId);
    Trilinear3dBackwardSimt<half, uint32_t, schId> op;
    op.Init(x, y, &tilingData);
    op.Process();

    std::vector<double> golden;
    GenGolden(gradOut, golden, ctx);
    EXPECT_TRUE(CompareOut(golden, y, n * c * dstD * dstH * dstW, 2, 5e-3, 5e-3));
    GmFree(x);
    GmFree(y);
}

// 用例5: ±Inf 输入 + 整数倍缩放(λ=0 边界) — IEEE 语义对齐标杆(torch 全 NaN, 0*Inf=NaN 污染)
TEST_F(upsample_trilinear3d_backward_950_test, test_simt_inf_input_lambda_zero)
{
    constexpr int64_t n = 1, c = 1, srcD = 4, srcH = 4, srcW = 4, dstD = 2, dstH = 2, dstW = 2;
    constexpr uint64_t schId = 1;
    std::vector<float> gradOut(n * c * srcD * srcH * srcW, 0.0f);
    gradOut[0] = std::numeric_limits<float>::infinity();
    gradOut[srcD * srcH * srcW - 1] = -std::numeric_limits<float>::infinity();

    size_t inBytes = gradOut.size() * sizeof(float);
    size_t outBytes = n * c * dstD * dstH * dstW * sizeof(float);
    uint8_t* x = static_cast<uint8_t*>(GmAlloc((inBytes + 31) / 32 * 32));
    uint8_t* y = static_cast<uint8_t*>(GmAlloc((outBytes + 31) / 32 * 32));
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    memcpy(x, gradOut.data(), inBytes);
    memset(y, 0, outBytes);

    UpsampleTrilinear3dBackwardRegBaseTilingData tilingData;
    FillTilingDataForSim(tilingData, n, c, srcD, srcH, srcW, dstD, dstH, dstW, 0.5f, 0.5f, 0.5f, false, schId);
    Trilinear3dBackwardSimt<float, uint32_t, schId> op;
    op.Init(x, y, &tilingData);
    op.Process();

    // 标杆行为(torch 同坐标实测): 单阶段 8 组合散射语义 ——
    //   +Inf(0,0,0) 的 λ=0 组合(其余 7 点)产生 0*Inf=NaN; λ 全 1 组合(0,0,0)为 +Inf;
    //   -Inf(3,3,3) 的散射目标恒为 (1,1,1)(dstLen=2 时 src 3 各轴映射到 dst 角标 1,
    //   无 {1,2} 选择), 该点收到的 -Inf 贡献被 +Inf 的 λ=0 组合 NaN 覆盖, 不影响断言。
    // 预期: 恰好 7 个 NaN + (0,0,0) 处 +Inf —— 与 910b radio matmul 语义一致。
    const float* out = reinterpret_cast<const float*>(y);
    int64_t nanCnt = 0;
    for (int64_t i = 0; i < n * c * dstD * dstH * dstW; i++) {
        nanCnt += std::isnan(out[i]) ? 1 : 0;
    }
    EXPECT_EQ(nanCnt, n * c * dstD * dstH * dstW - 1);
    EXPECT_TRUE(std::isinf(out[0]) && out[0] > 0); // (0,0,0) = +Inf
    printf("[inf-case] nan=%ld/%ld, out[0]=+Inf\n", nanCnt, (long)(n * c * dstD * dstH * dstW));
    GmFree(x);
    GmFree(y);
}
