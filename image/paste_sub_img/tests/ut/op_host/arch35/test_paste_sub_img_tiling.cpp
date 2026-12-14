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
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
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

namespace errmsg_test {
// 取走并丢弃已累积的上报记录，保证后续断言只包含本次调用的上报
inline void ClearErrorMessages() { (void)ErrorManager::GetInstance().GetRawErrorMessages(); }

// 一次故障只有一个首错：错误码与第一现场消息均需符合预期
inline void ExpectFirstError(const std::string& expectedCode, const std::string& expectedMsgFragment)
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1UL);
    EXPECT_EQ(errors.front().error_id, expectedCode);
    EXPECT_NE(errors.front().error_message.find(expectedMsgFragment), std::string::npos)
        << errors.front().error_message;
}

// 成功路径不得产生任何上报
inline void ExpectNoError()
{
    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_TRUE(errors.empty());
}

} // namespace errmsg_test

static TilingInfo RunTiling(ge::DataType dtype, int64_t pH, int64_t pW, int64_t pC, int64_t cH, int64_t cW, int64_t cC,
                            const int32_t* patchCoord, const int32_t* coreAreaCoord, float scale, uint64_t coreNum = 64,
                            uint64_t ubSize = 262144, bool expectSuccess = true, uint64_t tilingDataSize = 4096)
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
        "Ascend950", coreNum, ubSize, tilingDataSize);

    TilingInfo tilingInfo;
    EXPECT_EQ(ExecuteTiling(tilingContextPara, tilingInfo), expectSuccess);
    return tilingInfo;
}

static const int32_t* DefaultPatchCoord()
{
    static int32_t patchCoord[] = {0, 0, 0, 0};
    return patchCoord;
}

static void SetupPlatformRes(fe::PlatFormInfos* platformInfo)
{
    std::map<std::string, std::string> socInfo = {{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aiCoreSpec = {
        {"ub_size", "262144"},    {"l0_a_size", "65536"},     {"l0_b_size", "65536"},      {"l0_c_size", "131072"},
        {"l1_size", "524288"},    {"bt_size", "0"},           {"load3d_constraints", "1"}, {"cube_freq", "cube_freq"},
        {"vec_calc_size", "128"}, {"vector_reg_width", "256"}};
    std::map<std::string, std::string> vectorCoreSpec = {
        {"ubblock_size", "32"}, {"vec_calc_size", "128"}, {"vector_reg_width", "256"}};
    std::map<std::string, std::string> version = {{"NpuArch", "3510"}, {"Short_SoC_version", "Ascend950"}};
    platformInfo->SetPlatformRes("SoCInfo", socInfo);
    platformInfo->SetPlatformRes("AICoreSpec", aiCoreSpec);
    platformInfo->SetPlatformRes("VectorCoreSpec", vectorCoreSpec);
    platformInfo->SetPlatformRes("version", version);
    platformInfo->SetCoreNumByCoreType("AICore");
}

// 公共执行器总是注入 workspace，直接构造 TilingContext 以复现 workspace 缺失的内部失败
// 注意：TilingContextFaker 未设置 PlatformInfo 时 Build() 得到的 context 为空，"平台信息缺失"无法在 UT 中构造
static ge::graphStatus RunTilingDirect(float scale, const int32_t* coreAreaCoord, bool withWorkspace)
{
    PasteSubImgCompileInfo compileInfo;
    gert::StorageShape imgS({4, 4, 3}, {4, 4, 3});
    gert::StorageShape coordS({4}, {4});
    std::vector<std::unique_ptr<gert::Tensor>> keepAlive;
    auto makeTensor = [&](const gert::StorageShape& shape, ge::DataType dtype, const void* data) {
        auto tensor = std::make_unique<gert::Tensor>(
            shape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
            gert::TensorPlacement::kOnHost, dtype, const_cast<void*>(data));
        auto* raw = tensor.get();
        keepAlive.push_back(std::move(tensor));
        return raw;
    };
    std::vector<gert::Tensor*> inputs = {
        makeTensor(imgS, ge::DT_UINT8, nullptr), makeTensor(coordS, ge::DT_INT32, DefaultPatchCoord()),
        makeTensor(coordS, ge::DT_INT32, coreAreaCoord), makeTensor(imgS, ge::DT_UINT8, nullptr)};
    std::vector<gert::Tensor*> outputs = {makeTensor(imgS, ge::DT_UINT8, nullptr)};

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    SetupPlatformRes(&platformInfo);
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    gert::TilingContextFaker faker;
    faker.SetOpType("PasteSubImg")
        .NodeIoNum(4, 1)
        .InputTensors(inputs)
        .OutputTensors(outputs)
        .Attr("scale", scale)
        .CompileInfo(&compileInfo)
        .TilingData(tilingData.get())
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo));
    if (withWorkspace) {
        faker.Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    }
    auto holder = faker.Build();
    auto impl = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry()->GetOpImpl("PasteSubImg");
    EXPECT_NE(impl, nullptr);
    return impl->tiling(holder.GetContext());
}

// 平台信息 AI Vector Core 数量为 0：host 侧内部失败，tiling 以 GRAPH_FAILED 退出并上报内部错误码 EZ9999
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_core_num_zero_fails)
{
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    errmsg_test::ClearErrorMessages();
    RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, DefaultPatchCoord(), coreAreaCoord, 1.0f, 0, 262144, false);
    errmsg_test::ExpectFirstError("EZ9999", "GetCoreNumAiv is 0, must be > 0");
}

// 平台信息 UB 大小为 0：host 侧内部失败，tiling 以 GRAPH_FAILED 退出并上报内部错误码 EZ9999
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_ub_size_zero_fails)
{
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    errmsg_test::ClearErrorMessages();
    RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, DefaultPatchCoord(), coreAreaCoord, 1.0f, 64, 0, false);
    errmsg_test::ExpectFirstError("EZ9999", "GetCoreMemSize(UB) is 0, must be > 0");
}

// no-op 分支 tiling data 容量不足：host 侧内部失败，上报内部错误码 EZ9999
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_noop_tiling_data_too_small_fails)
{
    int32_t coreAreaCoord[] = {0, 0, 5, 5};
    errmsg_test::ClearErrorMessages();
    RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, DefaultPatchCoord(), coreAreaCoord, 0.1f, 64, 262144, false, 8);
    errmsg_test::ExpectFirstError("EZ9999", "GetTilingData is null");
}

// no-op 分支 workspace 缺失：host 侧内部失败，上报内部错误码 EZ9999
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_noop_workspace_missing_fails)
{
    int32_t coreAreaCoord[] = {0, 0, 5, 5};
    errmsg_test::ClearErrorMessages();
    EXPECT_EQ(RunTilingDirect(0.1f, coreAreaCoord, false), ge::GRAPH_FAILED);
    errmsg_test::ExpectFirstError("EZ9999", "GetWorkspaceSizes(1) is null");
}

// 常规分支 tiling data 容量不足：host 侧内部失败，上报内部错误码 EZ9999
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_tiling_data_too_small_fails)
{
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    errmsg_test::ClearErrorMessages();
    RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, DefaultPatchCoord(), coreAreaCoord, 1.0f, 64, 262144, false, 8);
    errmsg_test::ExpectFirstError("EZ9999", "GetTilingData is null");
}

// 常规分支 workspace 缺失：host 侧内部失败，上报内部错误码 EZ9999
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_workspace_missing_fails)
{
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    errmsg_test::ClearErrorMessages();
    EXPECT_EQ(RunTilingDirect(1.0f, coreAreaCoord, false), ge::GRAPH_FAILED);
    errmsg_test::ExpectFirstError("EZ9999", "GetWorkspaceSizes(1) is null");
}

TEST_F(PasteSubImgTiling, MissingCoordinateDataReportsParameterErrorOnce)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    errmsg_test::ClearErrorMessages();
    const int32_t coreAreaCoord[] = {0, 0, 4, 4};

    RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, nullptr, coreAreaCoord, 1.0f, 64, 262144, false);

    const auto reports = manager.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports.front().error_id, "EZ0037");
    EXPECT_EQ(reports.front().args_map.at("param_name"), "patch_coord");
}

// 用户输入非法（scale 越界）仍上报用户段正式错误码 EZ0026，不得上报内部错误码
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_scale_invalid_reports_user_code)
{
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    errmsg_test::ClearErrorMessages();
    RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, DefaultPatchCoord(), coreAreaCoord, -1.0f, 64, 262144, false);
    errmsg_test::ExpectFirstError("EZ0026", "Parameter scale of PasteSubImg has incorrect value");
}

// 有效区域为空（scale 缩放后 activeH==activeW==0）：走 no-op 分支，tiling 成功且不下发实际搬运
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_noop_success)
{
    int32_t coreAreaCoord[] = {0, 0, 5, 5};
    errmsg_test::ClearErrorMessages();
    auto info = RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, DefaultPatchCoord(), coreAreaCoord, 0.1f);
    errmsg_test::ExpectNoError();
    EXPECT_EQ(info.blockNum, 1);
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>({0}));
    ASSERT_NE(info.tilingData, nullptr);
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
    int32_t coreAreaCoord[] = {0, 0, 4, 4};
    errmsg_test::ClearErrorMessages();
    auto info = RunTiling(ge::DT_UINT8, 4, 4, 3, 4, 4, 3, DefaultPatchCoord(), coreAreaCoord, 1.0f);
    errmsg_test::ExpectNoError();
    EXPECT_EQ(info.tilingKey, 1);
    ASSERT_NE(info.tilingData, nullptr);
    auto* td = reinterpret_cast<const PasteSubImgTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->activeH, 4);
    EXPECT_EQ(td->activeW, 4);
    EXPECT_EQ(td->activeC, 3);
}

// KEY=2 (UBAXIS_W): 单行宽区域（activeH==1）按 W 轴切分，不再产生 W*C 合并轴
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_key_w_split_single_row)
{
    int32_t coreAreaCoord[] = {0, 0, 16, 1};
    errmsg_test::ClearErrorMessages();
    auto info = RunTiling(ge::DT_UINT8, 16, 16, 3, 32, 32, 3, DefaultPatchCoord(), coreAreaCoord, 1.0f);
    errmsg_test::ExpectNoError();
    EXPECT_EQ(info.tilingKey, 1);
    ASSERT_NE(info.tilingData, nullptr);
    auto* td = reinterpret_cast<const PasteSubImgTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->activeH, 1);
    EXPECT_EQ(td->activeW, 16);
    EXPECT_EQ(td->activeC, 3);
}

// 超大 W（此前 W*C 合并轴 int32 窄化溢出）：现在按 W 轴切分走 int64，tiling 应成功。
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_wide_w_success)
{
    int32_t coreAreaCoord[] = {0, 0, 1000000000, 1};
    errmsg_test::ClearErrorMessages();
    auto info = RunTiling(ge::DT_UINT8, 1, 1000000000, 3, 1, 1000000000, 3, DefaultPatchCoord(), coreAreaCoord, 1.0f);
    errmsg_test::ExpectNoError();
    ASSERT_NE(info.tilingData, nullptr);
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
    SetupPlatformRes(&platform);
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
    errmsg_test::ClearErrorMessages();
    EXPECT_EQ(CallTilingParse(&compileInfo), ge::GRAPH_SUCCESS);
    errmsg_test::ExpectNoError();
    EXPECT_GT(compileInfo.coreNum, 0);
    EXPECT_GT(compileInfo.ubSize, 0);
}

// TilingParse 缺少 compileInfo：host 侧内部失败，以 GRAPH_FAILED 退出并上报内部错误码 EZ9999
TEST_F(PasteSubImgTiling, paste_sub_img_tiling_parse_null_compile_info_fails)
{
    errmsg_test::ClearErrorMessages();
    EXPECT_EQ(CallTilingParse(nullptr), ge::GRAPH_FAILED);
    errmsg_test::ExpectFirstError("EZ9999", "GetCompiledInfo is null");
}
