/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <gtest/gtest.h>
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_kernel/arch35/paste_sub_img_tiling_data.h"

class PasteSubImgTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "PasteSubImgTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "PasteSubImgTiling TearDown" << std::endl; }
};

struct PasteSubImgCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

using TTD = gert::TilingContextPara::TensorDescription;

static TilingInfo RunTiling(ge::DataType dtype, int64_t pH, int64_t pW, int64_t pC, int64_t cH, int64_t cW, int64_t cC,
                            const int32_t* patchCoord, const int32_t* coreAreaCoord, float scale, uint64_t coreNum = 64,
                            uint64_t ubSize = 262144, bool expectSuccess = true)
{
    PasteSubImgCompileInfo compileInfo;
    gert::StorageShape patchS({pH, pW, pC}, {pH, pW, pC});
    gert::StorageShape coordS({4}, {4});
    gert::StorageShape combineS({cH, cW, cC}, {cH, cW, cC});
    gert::TilingContextPara tilingContextPara(
        "PasteSubImg",
        {TTD(patchS, dtype, ge::FORMAT_ND),
         TTD(coordS, ge::DT_INT32, ge::FORMAT_ND, true, const_cast<int32_t*>(patchCoord)),
         TTD(coordS, ge::DT_INT32, ge::FORMAT_ND, true, const_cast<int32_t*>(coreAreaCoord)),
         TTD(combineS, dtype, ge::FORMAT_ND)},
        {TTD(combineS, dtype, ge::FORMAT_ND)},
        {gert::TilingContextPara::OpAttr("scale", Ops::Cv::AnyValue::CreateFrom<float>(scale))}, &compileInfo,
        "Ascend950", coreNum, ubSize, 4096);

    TilingInfo tilingInfo;
    EXPECT_EQ(ExecuteTiling(tilingContextPara, tilingInfo), expectSuccess);
    return tilingInfo;
}

// 平台信息 AI Vector Core 数量为 0：host 侧内部失败，tiling 必须以 GRAPH_FAILED 退出并以内部错误码 EZ9999 上报
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_core_num_zero_fails)
{
    int32_t patchCoord[] = {0, 0, 0, 0};
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, patchCoord, coreAreaCoord, 1.0f, 0, 262144, false);
}

// 平台信息 UB 大小为 0：host 侧内部失败，tiling 必须以 GRAPH_FAILED 退出并以内部错误码 EZ9999 上报
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_ub_size_zero_fails)
{
    int32_t patchCoord[] = {0, 0, 0, 0};
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, patchCoord, coreAreaCoord, 1.0f, 64, 0, false);
}

// 有效区域为空（scale 缩放后 activeH==activeW==0）：走 no-op 分支，tiling 成功且不下发实际搬运
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_noop_success)
{
    int32_t patchCoord[] = {0, 0, 0, 0};
    int32_t coreAreaCoord[] = {0, 0, 5, 5};
    auto info = RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, patchCoord, coreAreaCoord, 0.1f);
    EXPECT_EQ(info.blockNum, 1);
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
    auto* td = reinterpret_cast<const PasteSubImgTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->rank, 3);
    EXPECT_EQ(td->bufferSize, 32);
    EXPECT_EQ(td->dtypeBytes, 1);
    EXPECT_EQ(td->activeH, 0);
    EXPECT_EQ(td->activeW, 0);
}

// KEY=2 (UBAXIS_W): 常规区域按 W 轴切分，GetTilingKey -> index 1 -> tilingKey=1
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_key_w_split)
{
    int32_t patchCoord[] = {0, 0, 0, 0};
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    auto info = RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, patchCoord, coreAreaCoord, 1.0f);
    EXPECT_EQ(info.tilingKey, 1);
    auto* td = reinterpret_cast<const PasteSubImgTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->activeH, 4);
    EXPECT_EQ(td->activeW, 4);
    EXPECT_EQ(td->activeC, 3);
}

// KEY=2 (UBAXIS_W): 单行宽区域（activeH==1）按 W 轴切分，不再产生 W*C 合并轴
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_key_w_split_single_row)
{
    int32_t patchCoord[] = {0, 0, 0, 0};
    int32_t coreAreaCoord[] = {0, 0, 16, 1};
    auto info = RunTiling(ge::DT_UINT8, 16, 16, 3, 32, 32, 3, patchCoord, coreAreaCoord, 1.0f);
    EXPECT_EQ(info.tilingKey, 1);
    auto* td = reinterpret_cast<const PasteSubImgTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->activeH, 1);
    EXPECT_EQ(td->activeW, 16);
    EXPECT_EQ(td->activeC, 3);
}

// 超大 W（此前 W*C 合并轴 int32 窄化溢出）：现在按 W 轴切分走 int64，tiling 应成功。
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_wide_w_success)
{
    int32_t patchCoord[] = {0, 0, 0, 0};
    int32_t coreAreaCoord[] = {0, 0, 1000000000, 1};
    auto info = RunTiling(ge::DT_UINT8, 1, 1000000000, 3, 1, 1000000000, 3, patchCoord, coreAreaCoord, 1.0f);
    auto* td = reinterpret_cast<const PasteSubImgTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->activeH, 1);
    EXPECT_EQ(td->activeW, 1000000000);
    EXPECT_EQ(td->activeC, 3);
}

// 直接调用 TilingParse：按需注入 compileInfo，用于覆盖 TilingPrepareForPasteSubImg 的判空分支
// 注意：OpTilingParseContextBuilder 未设置 PlatformInfo 时 Build() 得到的 context 为空，故平台信息必须提供
static ge::graphStatus CallTilingParse(const void* compileInfo)
{
    fe::PlatFormInfos platform;
    platform.Init();
    std::map<std::string, std::string> socInfo = {
        {"ai_core_cnt", "64"}, {"vector_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aiCoreSpec = {{"ub_size", "262144"}};
    std::map<std::string, std::string> version = {{"NpuArch", "3510"}, {"Short_SoC_version", "Ascend950"}};
    platform.SetPlatformRes("SoCInfo", socInfo);
    platform.SetPlatformRes("AICoreSpec", aiCoreSpec);
    platform.SetCoreNumByCoreType("AICore");
    platform.SetPlatformRes("version", version);
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    EXPECT_NE(registry, nullptr);
    auto impl = registry->GetOpImpl("PasteSubImg");
    EXPECT_NE(impl, nullptr);
    EXPECT_NE(impl->tiling_parse, nullptr);
    auto parse = reinterpret_cast<ge::graphStatus (*)(gert::TilingParseContext*)>(impl->tiling_parse);
    gert::OpTilingParseContextBuilder builder;
    builder.OpType(ge::AscendString("PasteSubImg"))
        .OpName(ge::AscendString("PasteSubImg"))
        .IONum(1, 1)
        .CompiledJson("{}")
        .PlatformInfo(&platform);
    if (compileInfo != nullptr) {
        builder.CompiledInfo(compileInfo);
    }
    auto holder = builder.Build();
    return parse(holder.GetContext());
}

// TilingParse 常规场景：compileInfo 与 platformInfo 均有效，回填 coreNum / ubSize
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_parse_success)
{
    PasteSubImgCompileInfo compileInfo;
    EXPECT_EQ(CallTilingParse(&compileInfo), ge::GRAPH_SUCCESS);
    EXPECT_GT(compileInfo.coreNum, 0);
    EXPECT_GT(compileInfo.ubSize, 0);
}

// TilingParse 缺少 compileInfo：host 侧内部失败，以 GRAPH_FAILED 退出并以内部错误码 EZ9999 上报
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_parse_null_compile_info_fails)
{
    EXPECT_EQ(CallTilingParse(nullptr), ge::GRAPH_FAILED);
}
