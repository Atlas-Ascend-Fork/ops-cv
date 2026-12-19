/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "../../../../op_kernel/arch35/grid_assign_positive_tiling_data.h"

namespace {

struct CompileInfo {};
CompileInfo g_compileInfo;

constexpr uint64_t kRefCoreNum = 56;
constexpr uint64_t kRefUbSize = 253952;

gert::TilingContextPara MakePara(int64_t k, int64_t n, ge::DataType mainDtype = ge::DT_FLOAT,
                                 bool gtMaxAssignAll = true, uint64_t coreNum = kRefCoreNum,
                                 uint64_t ubSize = kRefUbSize, int attrCount = 3, float posIouThr = 0.5f,
                                 float minPosIou = 0.0f)
{
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    if (attrCount > 0) {
        attrs.emplace_back("pos_iou_thr", Ops::Cv::AnyValue::CreateFrom<float>(posIouThr));
    }
    if (attrCount > 1) {
        attrs.emplace_back("min_pos_iou", Ops::Cv::AnyValue::CreateFrom<float>(minPosIou));
    }
    if (attrCount > 2) {
        attrs.emplace_back("gt_max_assign_all", Ops::Cv::AnyValue::CreateFrom<bool>(gtMaxAssignAll));
    }
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        {{{n}, {n}}, mainDtype, ge::FORMAT_ND},    {{{k, n}, {k, n}}, mainDtype, ge::FORMAT_ND},
        {{{n}, {n}}, ge::DT_UINT8, ge::FORMAT_ND}, {{{n}, {n}}, mainDtype, ge::FORMAT_ND},
        {{{n}, {n}}, ge::DT_INT32, ge::FORMAT_ND}, {{{k}, {k}}, mainDtype, ge::FORMAT_ND},
        {{{k}, {k}}, ge::DT_INT32, ge::FORMAT_ND}, {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
    };
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        {{{n}, {n}}, mainDtype, ge::FORMAT_ND},
    };
    return gert::TilingContextPara("GridAssignPositive", inputs, outputs, attrs, &g_compileInfo, "Ascend950", coreNum,
                                   ubSize);
}

bool RunTiling(const gert::TilingContextPara& para, TilingInfo& info, GridAssignPositiveTilingData& td)
{
    if (!ExecuteTiling(para, info)) {
        return false;
    }
    if (info.tilingDataSize < sizeof(GridAssignPositiveTilingData)) {
        return false;
    }
    std::memcpy(&td, info.tilingData.get(), sizeof(GridAssignPositiveTilingData));
    return true;
}

void ExpectFields(const GridAssignPositiveTilingData& got, int64_t dim0, int64_t coreNum, int64_t blockFormer,
                  int64_t blockNum, int64_t ubFormer, int64_t ubLoopOfFormerBlock, int64_t ubTailOfFormerBlock,
                  int64_t ubLoopOfTailBlock, int64_t ubTailOfTailBlock, int64_t k)
{
    EXPECT_EQ(got.dim0, dim0);
    EXPECT_EQ(got.coreNum, coreNum);
    EXPECT_EQ(got.blockFormer, blockFormer);
    EXPECT_EQ(got.blockNum, blockNum);
    EXPECT_EQ(got.ubFormer, ubFormer);
    EXPECT_EQ(got.ubLoopOfFormerBlock, ubLoopOfFormerBlock);
    EXPECT_EQ(got.ubTailOfFormerBlock, ubTailOfFormerBlock);
    EXPECT_EQ(got.ubLoopOfTailBlock, ubLoopOfTailBlock);
    EXPECT_EQ(got.ubTailOfTailBlock, ubTailOfTailBlock);
    EXPECT_EQ(got.k, k);
}

class GridAssignPositiveTiling : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

} // namespace

TEST_F(GridAssignPositiveTiling, route_key1_float16_pins_all_fields)
{
    auto para = MakePara(8, 10647, ge::DT_FLOAT16, true);
    TilingInfo info;
    GridAssignPositiveTilingData td;
    ASSERT_TRUE(RunTiling(para, info, td));
    ExpectFields(td, 10647, 29, 512, 21, 17920, 1, 512, 1, 407, 8);
    EXPECT_EQ(info.tilingKey, 1);
    EXPECT_EQ(info.blockNum, 21u);
    ASSERT_EQ(info.workspaceSizes.size(), 1u);
    EXPECT_EQ(info.workspaceSizes[0], 0);
}

TEST_F(GridAssignPositiveTiling, route_key0_float16_pins_all_fields)
{
    auto para = MakePara(8, 10647, ge::DT_FLOAT16, false);
    TilingInfo info;
    GridAssignPositiveTilingData td;
    ASSERT_TRUE(RunTiling(para, info, td));
    ExpectFields(td, 10647, 29, 512, 21, 14848, 1, 512, 1, 407, 8);
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.blockNum, 21u);
}

TEST_F(GridAssignPositiveTiling, route_key1_float32_pins_all_fields)
{
    auto para = MakePara(128, 6300, ge::DT_FLOAT, true);
    TilingInfo info;
    GridAssignPositiveTilingData td;
    ASSERT_TRUE(RunTiling(para, info, td));
    ExpectFields(td, 6300, 27, 512, 13, 12544, 1, 512, 1, 156, 128);
    EXPECT_EQ(info.tilingKey, 1);
    EXPECT_EQ(info.blockNum, 13u);
}

TEST_F(GridAssignPositiveTiling, route_key0_float32_pins_all_fields)
{
    auto para = MakePara(128, 6300, ge::DT_FLOAT, false);
    TilingInfo info;
    GridAssignPositiveTilingData td;
    ASSERT_TRUE(RunTiling(para, info, td));
    ExpectFields(td, 6300, 27, 512, 13, 11776, 1, 512, 1, 156, 128);
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.blockNum, 13u);
}

TEST_F(GridAssignPositiveTiling, block_split_business_shapes_match_design_table)
{
    struct Row {
        int64_t n;
        bool isF16;
        int64_t coreNum;
        int64_t blockNum;
        int64_t blockTail;
    };
    const Row rows[] = {
        {4, true, 1, 1, 4},          {4, false, 1, 1, 4},         {513, true, 2, 2, 1},
        {513, false, 3, 2, 1},       {6300, true, 17, 13, 156},   {6300, false, 27, 13, 156},
        {10647, true, 29, 21, 407},  {10647, false, 45, 21, 407}, {22743, true, 56, 45, 215},
        {22743, false, 56, 45, 215},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE("n=" + std::to_string(row.n) + (row.isF16 ? " float16" : " float32"));
        auto para = MakePara(128, row.n, row.isF16 ? ge::DT_FLOAT16 : ge::DT_FLOAT, false);
        TilingInfo info;
        GridAssignPositiveTilingData td;
        ASSERT_TRUE(RunTiling(para, info, td));
        EXPECT_EQ(td.dim0, row.n);
        EXPECT_EQ(td.coreNum, row.coreNum);
        EXPECT_EQ(td.blockFormer, 512);
        EXPECT_EQ(td.blockNum, row.blockNum);
        EXPECT_EQ(td.ubTailOfTailBlock, row.blockTail);
        EXPECT_EQ(info.blockNum, static_cast<size_t>(row.blockNum));
    }
}

TEST_F(GridAssignPositiveTiling, ub_former_design_table)
{
    struct Row {
        bool gtMaxAssignAll;
        bool isF16;
        int64_t k;
        int64_t ubFormer;
    };
    const Row rows[] = {
        {true, true, 1, 17920},    {true, false, 1, 12544},    {true, true, 128, 17920},  {true, false, 128, 12544},
        {true, true, 255, 17920},  {true, false, 255, 12288},  {false, true, 1, 14848},   {false, false, 1, 12032},
        {false, true, 128, 14848}, {false, false, 128, 11776}, {false, true, 255, 14592}, {false, false, 255, 11776},
    };
    for (const auto& row : rows) {
        SCOPED_TRACE(std::string("key=") + (row.gtMaxAssignAll ? "1 " : "0 ") + (row.isF16 ? "float16 " : "float32 ") +
                     "k=" + std::to_string(row.k));
        auto para = MakePara(row.k, 1000, row.isF16 ? ge::DT_FLOAT16 : ge::DT_FLOAT, row.gtMaxAssignAll);
        TilingInfo info;
        GridAssignPositiveTilingData td;
        ASSERT_TRUE(RunTiling(para, info, td));
        EXPECT_EQ(td.ubFormer, row.ubFormer);
        EXPECT_EQ(td.ubFormer % 256, 0);
    }
}

TEST_F(GridAssignPositiveTiling, ub_former_consumes_platform_ub_size)
{
    const uint64_t ubSizes[] = {245760, 253952, 262144};
    const int64_t expectUbFormer[] = {12032, 12544, 12800};
    for (size_t i = 0; i < 3; ++i) {
        auto para = MakePara(128, 6300, ge::DT_FLOAT, true, kRefCoreNum, ubSizes[i]);
        TilingInfo info;
        GridAssignPositiveTilingData td;
        ASSERT_TRUE(RunTiling(para, info, td));
        EXPECT_EQ(td.ubFormer, expectUbFormer[i]);
    }
}

TEST_F(GridAssignPositiveTiling, ub_loop_multi_tile_fp32_design_table)
{
    auto para = MakePara(8, 690688, ge::DT_FLOAT, false);
    TilingInfo info;
    GridAssignPositiveTilingData td;
    ASSERT_TRUE(RunTiling(para, info, td));
    ExpectFields(td, 690688, 56, 12800, 54, 12032, 2, 768, 2, 256, 8);
    EXPECT_EQ(info.blockNum, 54u);
}

TEST_F(GridAssignPositiveTiling, ub_loop_multi_tile_fp16_design_table)
{
    auto para = MakePara(8, 872448, ge::DT_FLOAT16, false);
    TilingInfo info;
    GridAssignPositiveTilingData td;
    ASSERT_TRUE(RunTiling(para, info, td));
    ExpectFields(td, 872448, 56, 15872, 55, 14848, 2, 1024, 2, 512, 8);
    EXPECT_EQ(info.blockNum, 55u);
}

TEST_F(GridAssignPositiveTiling, boundary_k255_n1_is_legal)
{
    auto para = MakePara(255, 1, ge::DT_FLOAT, true);
    TilingInfo info;
    GridAssignPositiveTilingData td;
    ASSERT_TRUE(RunTiling(para, info, td));
    ExpectFields(td, 1, 1, 512, 1, 12288, 1, 512, 1, 1, 255);
    EXPECT_EQ(info.blockNum, 1u);
    EXPECT_EQ(info.tilingKey, 1);
}

TEST_F(GridAssignPositiveTiling, attrs_passed_through_as_raw_float32)
{
    auto para = MakePara(4, 1000, ge::DT_FLOAT16, true, kRefCoreNum, kRefUbSize, 3, 0.30045f, -0.125f);
    TilingInfo info;
    GridAssignPositiveTilingData td;
    ASSERT_TRUE(RunTiling(para, info, td));
    EXPECT_EQ(td.posIouThr, 0.30045f);
    EXPECT_EQ(td.minPosIou, -0.125f);
}

TEST_F(GridAssignPositiveTiling, rejects_unsupported_primary_dtype)
{
    auto para = MakePara(2, 4, ge::DT_BF16);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_dtype_mismatch)
{
    auto para = MakePara(2, 4, ge::DT_FLOAT);
    para.inputTensorDesc_[1] = gert::TilingContextPara::TensorDescription({{2, 4}, {2, 4}}, ge::DT_FLOAT16,
                                                                          ge::FORMAT_ND);
    para.inputTensorDesc_[3] = gert::TilingContextPara::TensorDescription({{4}, {4}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    para.inputTensorDesc_[5] = gert::TilingContextPara::TensorDescription({{2}, {2}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    para.outputTensorDesc_[0] = gert::TilingContextPara::TensorDescription({{4}, {4}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_flags_not_uint8)
{
    auto para = MakePara(2, 4);
    para.inputTensorDesc_[2] = gert::TilingContextPara::TensorDescription({{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_overlaps_rank1)
{
    auto para = MakePara(1, 4);
    para.inputTensorDesc_[1] = gert::TilingContextPara::TensorDescription({{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_n_side_length_mismatch)
{
    auto para = MakePara(8, 100);
    para.inputTensorDesc_[3] = gert::TilingContextPara::TensorDescription({{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_num_gts_shape)
{
    auto para = MakePara(8, 100);
    para.inputTensorDesc_[7] = gert::TilingContextPara::TensorDescription({{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_k_exceeds_255)
{
    auto para = MakePara(256, 100);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_empty_tensors)
{
    auto paraN0 = MakePara(8, 0);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(paraN0, info));

    auto paraK0 = MakePara(0, 100);
    EXPECT_FALSE(ExecuteTiling(paraK0, info));
}

TEST_F(GridAssignPositiveTiling, rejects_missing_attrs)
{
    auto para = MakePara(8, 100, ge::DT_FLOAT, true, kRefCoreNum, kRefUbSize, 2);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_platform_core_num_zero)
{
    auto para = MakePara(8, 100, ge::DT_FLOAT, true, 0);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(GridAssignPositiveTiling, rejects_platform_ub_too_small)
{
    auto para = MakePara(8, 100, ge::DT_FLOAT, true, kRefCoreNum, 1024);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
