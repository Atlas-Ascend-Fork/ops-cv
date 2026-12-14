/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <map>
#include <utility>
#include "platform/platform_infos_def.h"
#include <optional>
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "../../../../op_host/arch35/rasterizer_tiling_arch35.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

using namespace std;
using namespace ge;

class RasterizerTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RasterizerTilingArch35 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RasterizerTilingArch35 TearDown" << std::endl; }
};

struct RasterizerCompileInfo {};

static gert::TilingContextPara MakeTilingPara()
{
    gert::StorageShape v_shape = {{3, 4}, {3, 4}};
    gert::StorageShape f_shape = {{1, 3}, {1, 3}};
    gert::StorageShape d_shape = {{10, 10}, {10, 10}};
    gert::StorageShape findices_shape = {{10, 10}, {10, 10}};
    gert::StorageShape bary_shape = {{10, 10, 3}, {10, 10, 3}};
    static RasterizerCompileInfo compileInfo;
    return gert::TilingContextPara(
        "Rasterizer",
        {{v_shape, ge::DT_FLOAT, ge::FORMAT_ND},
         {f_shape, ge::DT_INT32, ge::FORMAT_ND},
         {d_shape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{findices_shape, ge::DT_INT32, ge::FORMAT_ND}, {bary_shape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("width", Ops::Cv::AnyValue::CreateFrom<int64_t>(10)),
         gert::TilingContextPara::OpAttr("height", Ops::Cv::AnyValue::CreateFrom<int64_t>(10)),
         gert::TilingContextPara::OpAttr("occlusion_truncation", Ops::Cv::AnyValue::CreateFrom<float>(0.0)),
         gert::TilingContextPara::OpAttr("use_depth_prior", Ops::Cv::AnyValue::CreateFrom<int64_t>(0))},
        &compileInfo, "Ascend950", 28, 253952);
}

TEST_F(RasterizerTilingArch35, rasterizer_tiling_arch35_001)
{
    const auto tilingContextPara = MakeTilingPara();
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.tilingDataSize, 96U);
    EXPECT_EQ(info.workspaceSizes.size(), 1U);

    const int64_t* data = reinterpret_cast<const int64_t*>(info.tilingData.get());
    EXPECT_EQ(data[0], 1);                                // numFaces
    EXPECT_EQ(data[1], 100);                              // totalPixels = height * width
    EXPECT_EQ(static_cast<uint32_t>(data[2]), 10U);       // height
    EXPECT_EQ(static_cast<uint32_t>(data[2] >> 32), 10U); // width
    EXPECT_GT(info.workspaceSizes[0], 0U);
}

TEST_F(RasterizerTilingArch35, RejectsNullTilingContext)
{
    const auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* op = registry->GetOpImpl("Rasterizer");
    ASSERT_NE(op, nullptr);
    ASSERT_NE(op->tiling, nullptr);
    EXPECT_EQ(op->tiling(nullptr), ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, RejectsNegativeOutputDimension)
{
    auto para = MakeTilingPara();
    para.outputTensorDesc_[0].shape_ = {{-1, 10}, {-1, 10}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, RejectsPlatformWithoutAivCores)
{
    auto para = MakeTilingPara();
    para.coreNum_ = 0;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, RejectsUbTooSmallForPixelDirect)
{
    auto para = MakeTilingPara();
    para.ubSize_ = 128;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, RejectsTilingDataBufferSmallerThanPayload)
{
    auto para = MakeTilingPara();
    para.tilingDataSize_ = sizeof(RasterizerTilingData) - 1;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

static ge::graphStatus RunTilingWithFault(const gert::TilingContextPara& para,
                                          std::optional<gert::TilingContext::TilingOutputIndex> outputSlot,
                                          uint64_t ubBlockSize = 32)
{
    const auto tensor = [](const auto& desc) {
        return gert::Tensor(desc.shape_, {desc.format_, desc.storageFormat_, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, desc.dtype_, desc.constValue_);
    };
    auto vertices = tensor(para.inputTensorDesc_[0]);
    auto faces = tensor(para.inputTensorDesc_[1]);
    auto depth = tensor(para.inputTensorDesc_[2]);
    auto findices = tensor(para.outputTensorDesc_[0]);
    auto barycentric = tensor(para.outputTensorDesc_[1]);

    fe::PlatFormInfos platform;
    platform.Init();
    std::map<std::string, std::string> socInfo = {{"ai_core_cnt", std::to_string(para.coreNum_)},
                                                  {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aiCore = {{"ub_size", std::to_string(para.ubSize_)},
                                                 {"vector_reg_width", "256"}};
    std::map<std::string, std::string> vectorCore = {{"ubblock_size", std::to_string(ubBlockSize)},
                                                     {"vector_reg_width", "256"}};
    std::map<std::string, std::string> version = {{"NpuArch", "3510"}, {"Short_SoC_version", "Ascend950"}};
    platform.SetPlatformRes("SoCInfo", socInfo);
    platform.SetPlatformRes("AICoreSpec", aiCore);
    platform.SetPlatformRes("VectorCoreSpec", vectorCore);
    platform.SetPlatformRes("version", version);
    platform.SetCoreNumByCoreType("AICore");
    const auto workspace = gert::ContinuousVector::Create<size_t>(1);
    auto holder = gert::OpTilingContextBuilder()
                      .OpType("Rasterizer")
                      .OpName("Rasterizer")
                      .IONum(3, 2)
                      .InputTensors({&vertices, &faces, &depth})
                      .OutputTensors({&findices, &barycentric})
                      .AppendAttr(*static_cast<const int64_t*>(para.attrs_[0].attr_.valuePtr_.get()))
                      .AppendAttr(*static_cast<const int64_t*>(para.attrs_[1].attr_.valuePtr_.get()))
                      .AppendAttr(*static_cast<const float*>(para.attrs_[2].attr_.valuePtr_.get()))
                      .AppendAttr(*static_cast<const int64_t*>(para.attrs_[3].attr_.valuePtr_.get()))
                      .CompileInfo(para.compileInfo_)
                      .PlatformInfo(&platform)
                      .TilingDataSize(para.tilingDataSize_)
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    auto* context = holder.GetContext();
    const auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    const auto* impl = registry ? registry->GetOpImpl("Rasterizer") : nullptr;
    if (context == nullptr || impl == nullptr || impl->tiling == nullptr) {
        ADD_FAILURE() << "Could not prepare Rasterizer tiling";
        return ge::GRAPH_FAILED;
    }
    if (!outputSlot.has_value()) {
        return impl->tiling(context);
    }
    static_assert(sizeof(gert::TilingContext) == sizeof(KernelRunContext));
    auto* runtime = reinterpret_cast<KernelRunContext*>(context);
    const auto index = *outputSlot;
    if (index >= runtime->output_size || runtime->values[runtime->input_size + index] == nullptr) {
        ADD_FAILURE() << "SDK did not allocate tiling output " << index;
        return ge::GRAPH_FAILED;
    }
    auto& slot = runtime->values[runtime->input_size + index];
    auto* present = std::exchange(slot, nullptr);
    const auto status = impl->tiling(context);
    slot = present;
    return status;
}

TEST_F(RasterizerTilingArch35, MissingFrameworkTilingOutputsFail)
{
    const auto para = MakeTilingPara();
    for (const auto output : {gert::TilingContext::kOutputTilingKey, gert::TilingContext::kOutputSimdNumBlocks,
                              gert::TilingContext::kOutputScheduleMode}) {
        SCOPED_TRACE(output);
        EXPECT_EQ(RunTilingWithFault(para, output), ge::GRAPH_FAILED);
    }
}

TEST_F(RasterizerTilingArch35, RejectsPlatformResourcesThatOverflowPixelTileLength)
{
    auto para = MakeTilingPara();
    // Malformed hardware resource metadata allows a computed tile length larger than uint32_t.
    para.ubSize_ = 1ULL << 38;
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();

    EXPECT_EQ(RunTilingWithFault(para, std::nullopt, 1ULL << 36), ge::GRAPH_FAILED);

    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports.front().error_id, "EZ9999");
    EXPECT_NE(reports.front().error_message.find("Arithmetic overflow"), std::string::npos);
}
