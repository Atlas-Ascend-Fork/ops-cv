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
 * \file test_upsample_trilinear3d_backward_arch35_tiling.cpp
 * \brief ascend950 regbase tiling UT — 覆盖 schId 1~3 分档(dhw/cdhw/ncdhw)与分档边界、
 *        realCoreNum 收缩、tailBlockNum、uint32/uint64 索引 tilingKey 编码、
 *        scales 语义、退化维、维度上界校验
 */

#include <iostream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "image/upsample_trilinear3d_backward/op_kernel/arch35/upsample_trilinear3d_backward_tiling_data.h"
#include "image/upsample_trilinear3d_backward/op_kernel/arch35/upsample_trilinear3d_backward_tiling_key.h"

using namespace std;
using namespace ge;

constexpr int64_t kMaxDimSize = 1LL << 20;
constexpr uint64_t kCoreNum = 64;
constexpr uint64_t kUbSize = 262144;

struct Trilinear3dBackwardUtCompileInfo {};

static gert::TilingContextPara::TensorDescription MkTd(std::initializer_list<int64_t> shape, ge::DataType dtype,
                                                       ge::Format format = ge::FORMAT_ND)
{
    return gert::TilingContextPara::TensorDescription(gert::StorageShape(shape, shape), dtype, format);
}

// 构建 TilingContextPara: gradOut(输入) + gradInput(输出) + 6 个属性
static gert::TilingContextPara BuildPara(std::initializer_list<int64_t> gradOutShape,
                                         std::initializer_list<int64_t> gradInShape, std::vector<int64_t> outputSize,
                                         std::vector<int64_t> inputSize, bool alignCorners, float scaleD, float scaleH,
                                         float scaleW, ge::DataType dtype = ge::DT_FLOAT)
{
    static Trilinear3dBackwardUtCompileInfo compileInfo;
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {MkTd(gradOutShape, dtype)};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {MkTd(gradInShape, dtype)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        gert::TilingContextPara::OpAttr("output_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(outputSize)),
        gert::TilingContextPara::OpAttr("input_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>(inputSize)),
        gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(alignCorners)),
        gert::TilingContextPara::OpAttr("scale_d", Ops::Cv::AnyValue::CreateFrom<float>(scaleD)),
        gert::TilingContextPara::OpAttr("scale_h", Ops::Cv::AnyValue::CreateFrom<float>(scaleH)),
        gert::TilingContextPara::OpAttr("scale_w", Ops::Cv::AnyValue::CreateFrom<float>(scaleW)),
    };
    return gert::TilingContextPara("UpsampleTrilinear3dBackward", inputs, outputs, attrs, &compileInfo, "Ascend950",
                                   kCoreNum, kUbSize, 4096);
}

static void CheckTilingResult(const TilingInfo& info, uint64_t expectSchId, uint64_t expectBlockDim,
                              const UpsampleTrilinear3dBackwardRegBaseTilingData* tilingData)
{
    EXPECT_TRUE(info.tilingData != nullptr);
    uint64_t tilingKey = info.tilingKey;
    // tilingKey 编码见 ascendc/host_api/tiling/template_argument.h FastEncodeTilingKeyDirect:
    // UINT 参数按声明值列表的下标编码, 按 8bit 依次打包 ——
    // schId(声明值{1,2,3})占 bits0-7(下标=schId-1), isUint32(声明值{0,1})占 bits8-15(下标=isUint32)
    uint64_t actualSchId = (tilingKey & 0xFFU) + 1U;
    EXPECT_EQ(actualSchId, expectSchId);
    if (expectBlockDim > 0) {
        EXPECT_LE(info.blockNum, expectBlockDim);
        EXPECT_GE(info.blockNum, 1U);
    }
    if (tilingData != nullptr) {
        EXPECT_GT(tilingData->blkProcessNum, 0);
    }
}

class UpsampleTrilinear3dBackwardArch35Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "UpsampleTrilinear3dBackwardArch35Tiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "UpsampleTrilinear3dBackwardArch35Tiling TearDown" << std::endl; }
};

// 用例1: 常规放大 — gradOut(1,1,16,16,16) → gradInput(1,1,4,4,4), scales=0.25, align=false
//        outNCDHW=64 < maxNum(kCoreNum*2048=131072), 走 ncdhw 分线程(schId=3)
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_upsample_schid_dhw)
{
    auto para = BuildPara({1, 1, 16, 16, 16}, {1, 1, 4, 4, 4}, {16, 16, 16}, {1, 1, 4, 4, 4}, false, 0.25f, 0.25f,
                          0.25f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 3, kCoreNum, td);
    EXPECT_FLOAT_EQ(td->scaleD, 0.25f);
    EXPECT_EQ(td->alignCorners, 0);
}

// 用例2: 常规缩小 — gradOut(1,1,4,4,4) → gradInput(1,1,8,8,8), scales=2.0, align=false
//        outNCDHW=512 < maxNum(131072), 走 ncdhw 分线程(schId=3)
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_downsample_schid_dhw)
{
    auto para = BuildPara({1, 1, 4, 4, 4}, {1, 1, 8, 8, 8}, {4, 4, 4}, {1, 1, 8, 8, 8}, false, 2.0f, 2.0f, 2.0f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 3, kCoreNum, td);
    EXPECT_FLOAT_EQ(td->scaleD, 2.0f);
}

// 用例3: alignCorners=true + 退化维 — gradOut(1,1,7,6,5) → gradInput(1,1,3,2,2)
//        outNCDHW=12 < coreNum=64 → realCoreNum 收缩为 12
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_align_corners_degenerate)
{
    auto para = BuildPara({1, 1, 7, 6, 5}, {1, 1, 3, 2, 2}, {7, 6, 5}, {1, 1, 3, 2, 2}, true, 0.0f, 0.0f, 0.0f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 3, kCoreNum, td);
    EXPECT_EQ(info.blockNum, 12U);
}

// 用例4: 混合 scales — scalesD>0, scalesH=0, scalesW>0, outputSize 主导
//        outNCDHW=64 < maxNum(131072), 走 ncdhw 分线程(schId=3)
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_mixed_scales)
{
    auto para = BuildPara({1, 1, 8, 8, 8}, {1, 1, 4, 4, 4}, {8, 8, 8}, {1, 1, 4, 4, 4}, false, 2.0f, 0.0f, 1.5f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 3, kCoreNum, td);
}

// 用例5: scales 全 0 — 尺寸语义, outputSize 独立取值
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_size_semantics)
{
    auto para = BuildPara({1, 1, 4, 4, 4}, {1, 1, 4, 4, 4}, {4, 4, 4}, {1, 1, 4, 4, 4}, false, 0.0f, 0.0f, 0.0f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    // 全等 shape → 无纯拷贝, 仍走 SIMT; scale=1
    EXPECT_FLOAT_EQ(td->scaleD, 1.0f);
}

// 用例6: output_size 元素个数错误(2个) — 应校验失败
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_output_size_wrong_count)
{
    auto para = BuildPara({1, 1, 4, 4, 4}, {1, 1, 2, 2, 2}, {4, 4}, {1, 1, 2, 2, 2}, false, 0.0f, 0.0f, 0.0f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_FALSE(ret); // 期望 tiling 失败
}

// 用例7: 维度超上界(2^20 + 1) — 应校验失败
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_dim_exceed_upper_bound)
{
    auto para = BuildPara({1, 1, kMaxDimSize + 1, 1, 1}, {1, 1, 1, 1, 1}, {kMaxDimSize + 1, 1, 1}, {1, 1, 1, 1, 1},
                          false, 0.0f, 0.0f, 0.0f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_FALSE(ret);
}

// 用例8: N*C 超上界导致 int64 溢出 — 应校验失败
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_total_overflow)
{
    auto para = BuildPara({1, 16, kMaxDimSize, kMaxDimSize, kMaxDimSize}, {1, 16, 1, 1, 1},
                          {kMaxDimSize, kMaxDimSize, kMaxDimSize}, {1, 16, 1, 1, 1}, false, 0.0f, 0.0f, 0.0f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_FALSE(ret);
}

// 用例9: schId=1(dhw 分线程) — outDHW=64*64*64=262144 ≥ maxNum(kCoreNum*2048=131072)
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_schid_dhw_thread_split)
{
    auto para = BuildPara({1, 1, 32, 32, 32}, {1, 1, 64, 64, 64}, {32, 32, 32}, {1, 1, 64, 64, 64}, false, 0.5f, 0.5f,
                          0.5f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 1, kCoreNum, td);
    // allNum=outDHW=262144, realCoreNum=kCoreNum → blkProcessNum=4096, tailBlockNum=0
    EXPECT_EQ(info.blockNum, kCoreNum);
    EXPECT_EQ(td->blkProcessNum, 4096);
    EXPECT_EQ(td->tailBlockNum, 0);
}

// 用例10: schId=2(cdhw 分线程) — outDHW=32768 < maxNum, outCDHW=32*32768=1048576 ≥ maxNum
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_schid_cdhw_thread_split)
{
    auto para = BuildPara({1, 32, 16, 16, 16}, {1, 32, 32, 32, 32}, {16, 16, 16}, {1, 32, 32, 32, 32}, false, 0.5f,
                          0.5f, 0.5f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 2, kCoreNum, td);
    // allNum=outCDHW=1048576, realCoreNum=kCoreNum → blkProcessNum=16384
    EXPECT_EQ(td->blkProcessNum, 16384);
    EXPECT_EQ(td->tailBlockNum, 0);
}

// 用例11: 分档边界 — outDHW=64*64*32=131072 == maxNum(kCoreNum*2048) → schId=1(>= 边界)
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_schid_boundary_equal_maxnum)
{
    auto para = BuildPara({1, 1, 32, 32, 16}, {1, 1, 64, 64, 32}, {32, 32, 16}, {1, 1, 64, 64, 32}, false, 0.5f, 0.5f,
                          0.5f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 1, kCoreNum, td);
    // allNum=131072, realCoreNum=kCoreNum → blkProcessNum=2048
    EXPECT_EQ(td->blkProcessNum, 2048);
}

// 用例12: schId=3 尾块 — outNCDHW=1000, 1000%64=40 → tailBlockNum>0 分支
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_schid_ncdhw_tail_block)
{
    auto para = BuildPara({1, 1, 5, 5, 5}, {1, 1, 10, 10, 10}, {5, 5, 5}, {1, 1, 10, 10, 10}, false, 2.0f, 2.0f, 2.0f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 3, kCoreNum, td);
    // allNum=1000, realCoreNum=kCoreNum → blkProcessNum=15, tailBlockNum=40
    EXPECT_EQ(td->blkProcessNum, 15);
    EXPECT_EQ(td->tailBlockNum, 40);
}

// 用例13: isUint32=0(uint64 索引) — 总元素数 1*1024*256*256*64=2^32 > uint32Max
TEST_F(UpsampleTrilinear3dBackwardArch35Tiling, tiling_key_isuint32_zero)
{
    auto para = BuildPara({1, 1024, 256, 256, 64}, {1, 1024, 256, 256, 64}, {256, 256, 64}, {1, 1024, 256, 256, 64},
                          false, 0.0f, 0.0f, 0.0f);
    TilingInfo info;
    auto ret = ExecuteTiling(para, info);
    EXPECT_TRUE(ret);
    auto* td = reinterpret_cast<UpsampleTrilinear3dBackwardRegBaseTilingData*>(info.tilingData.get());
    CheckTilingResult(info, 1, kCoreNum, td);
    // tilingKey 编码: schId=1(下标 0, bits0-7) + isUint32=0(下标 0, bits8-15) → 0
    EXPECT_EQ(info.tilingKey, 0);
    // allNum=outDHW=256*256*64=4194304, realCoreNum=kCoreNum → blkProcessNum=65536
    EXPECT_EQ(td->blkProcessNum, 65536);
}
