/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <functional>
#include <limits>
#include <map>
#include <utility>
#include "platform/platform_infos_def.h"
#include <optional>
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "../../../../op_host/arch35/rasterizer_tiling_arch35.cpp"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

using namespace std;
using namespace ge;

namespace {
constexpr uint64_t DEFAULT_AIV_CORE_NUM = 28;
constexpr uint64_t DEFAULT_UB_BYTES = 253952;
constexpr uint64_t DEFAULT_SYSTEM_WORKSPACE_BYTES = 16777216;
constexpr uint64_t DEFAULT_BLOCK_BYTES = 32;
constexpr uint64_t DEFAULT_VECTOR_BYTES = 256;
constexpr uint64_t ABOVE_UINT32_LIMIT = 1ULL << 40;
constexpr uint64_t HUGE_WIDTH_VALUE = 1ULL << 62;
constexpr uint64_t UB_BLOCK_ABOVE_UINT32 = 1ULL << 36;
constexpr uint64_t UB_SIZE_ABOVE_PIXEL_TILE = 1ULL << 38;
} // namespace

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
        &compileInfo, "Ascend950", DEFAULT_AIV_CORE_NUM, DEFAULT_UB_BYTES);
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
                                          uint64_t ubBlockSize = 32, const std::string& vectorRegWidth = "256")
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
                                                 {"vector_reg_width", vectorRegWidth}};
    std::map<std::string, std::string> vectorCore = {{"ubblock_size", std::to_string(ubBlockSize)},
                                                     {"vector_reg_width", vectorRegWidth}};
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
    para.ubSize_ = UB_SIZE_ABOVE_PIXEL_TILE;
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();

    EXPECT_EQ(RunTilingWithFault(para, std::nullopt, UB_BLOCK_ABOVE_UINT32), ge::GRAPH_FAILED);

    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports.front().error_id, "EZ9999");
    EXPECT_NE(reports.front().error_message.find("Arithmetic overflow"), std::string::npos);
}

namespace {
void SetRasterizerAttr(gert::TilingContextPara& para, const std::string& name, const Ops::Cv::AnyValue& value)
{
    for (auto& attr : para.attrs_) {
        if (attr.attrName_ == name) {
            attr.attr_ = value;
            return;
        }
    }
}
} // namespace

TEST_F(RasterizerTilingArch35, TilingFuncRejectsUnsupportedDtype)
{
    auto para = MakeTilingPara();
    para.inputTensorDesc_[0].dtype_ = ge::DT_FLOAT16;
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[1].dtype_ = ge::DT_FLOAT;
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[2].dtype_ = ge::DT_INT32;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, TilingFuncRejectsInvalidShapesAndFormats)
{
    auto para = MakeTilingPara();
    para.inputTensorDesc_[0].shape_ = {{3}, {3}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[0].shape_ = {{3, 3}, {3, 3}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[0].shape_ = {{0, 4}, {0, 4}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[1].shape_ = {{1, 2}, {1, 2}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[1].shape_ = {{0, 3}, {0, 3}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[0].shape_ = {{-1, 4}, {-1, 4}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[2].shape_ = {{10, 10, 1}, {10, 10, 1}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[2].shape_ = {{9, 10}, {9, 10}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.outputTensorDesc_[0].shape_ = {{10, 9}, {10, 9}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.outputTensorDesc_[1].shape_ = {{10, 10, 2}, {10, 10, 2}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.outputTensorDesc_[0].shape_ = {{10, 10, 1, 1}, {10, 10, 1, 1}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[0].format_ = ge::FORMAT_NCHW;
    para.inputTensorDesc_[0].storageFormat_ = ge::FORMAT_NCHW;
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[1].format_ = ge::FORMAT_NCHW;
    para.inputTensorDesc_[1].storageFormat_ = ge::FORMAT_NCHW;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, TilingFuncRejectsOutOfRangeAttributes)
{
    auto para = MakeTilingPara();
    SetRasterizerAttr(para, "width", Ops::Cv::AnyValue::CreateFrom<int64_t>(0));
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    SetRasterizerAttr(para, "width", Ops::Cv::AnyValue::CreateFrom<int64_t>(4097));
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    SetRasterizerAttr(para, "height", Ops::Cv::AnyValue::CreateFrom<int64_t>(0));
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    SetRasterizerAttr(para, "height", Ops::Cv::AnyValue::CreateFrom<int64_t>(4097));
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    SetRasterizerAttr(para, "occlusion_truncation",
                      Ops::Cv::AnyValue::CreateFrom<float>(std::numeric_limits<float>::quiet_NaN()));
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    SetRasterizerAttr(para, "use_depth_prior", Ops::Cv::AnyValue::CreateFrom<int64_t>(1));
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, TilingFuncRejectsMalformedPlatformResources)
{
    auto para = MakeTilingPara();
    EXPECT_EQ(RunTilingWithFault(para, std::nullopt, 0), ge::GRAPH_FAILED);

    para = MakeTilingPara();
    EXPECT_EQ(RunTilingWithFault(para, std::nullopt, 32, "1099511627776"), ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, TilingFuncHandlesMissingOptionalDepthInput)
{
    gert::StorageShape vShape = {{3, 4}, {3, 4}};
    gert::StorageShape fShape = {{1, 3}, {1, 3}};
    gert::StorageShape findicesShape = {{10, 10}, {10, 10}};
    gert::StorageShape baryShape = {{10, 10, 3}, {10, 10, 3}};
    static RasterizerCompileInfo compileInfo;
    gert::TilingContextPara para(
        "Rasterizer", {{vShape, ge::DT_FLOAT, ge::FORMAT_ND}, {fShape, ge::DT_INT32, ge::FORMAT_ND}},
        {{findicesShape, ge::DT_INT32, ge::FORMAT_ND}, {baryShape, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("width", Ops::Cv::AnyValue::CreateFrom<int64_t>(10)),
         gert::TilingContextPara::OpAttr("height", Ops::Cv::AnyValue::CreateFrom<int64_t>(10)),
         gert::TilingContextPara::OpAttr("occlusion_truncation", Ops::Cv::AnyValue::CreateFrom<float>(0.0)),
         gert::TilingContextPara::OpAttr("use_depth_prior", Ops::Cv::AnyValue::CreateFrom<int64_t>(0))},
        &compileInfo, "Ascend950", DEFAULT_AIV_CORE_NUM, DEFAULT_UB_BYTES);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 0U);
}

namespace {
using namespace optiling;

RasterizerPublicTilingInputs MakeValidPublicTilingInputs()
{
    RasterizerPublicTilingInputs in;
    in.v = {true, RasterizerPublicDataType::kFloat32, 2U, {3U, 4U, 0U}, true};
    in.f = {true, RasterizerPublicDataType::kInt32, 2U, {1U, 3U, 0U}, true};
    in.findices = {true, RasterizerPublicDataType::kInt32, 2U, {10U, 10U, 0U}, true};
    in.barycentric = {true, RasterizerPublicDataType::kFloat32, 3U, {10U, 10U, 3U}, true};
    in.width = 10;
    in.height = 10;
    in.occlusionTruncation = 0.0;
    in.useDepthPrior = 0;
    in.aivCoreQuerySucceeded = true;
    in.ubQuerySucceeded = true;
    in.blockBytesQuerySucceeded = true;
    in.vectorBytesQuerySucceeded = true;
    in.systemWorkspaceQuerySucceeded = true;
    in.availableAivCores = DEFAULT_AIV_CORE_NUM;
    in.ubBytes = DEFAULT_UB_BYTES;
    in.blockBytes = DEFAULT_BLOCK_BYTES;
    in.vectorBytes = DEFAULT_VECTOR_BYTES;
    in.systemWorkspaceBytes = DEFAULT_SYSTEM_WORKSPACE_BYTES;
    in.outputAllocationSucceeded = true;
    in.workspaceAllocationSucceeded = true;
    in.runtimeSizeMax = UINT64_MAX;
    return in;
}

RasterizerBranch0TilingInputs MakeValidBranch0Inputs()
{
    RasterizerBranch0TilingInputs in;
    in.numFaces = 1U;
    in.height = 10U;
    in.width = 10U;
    in.forcePixelDirect = true;
    in.aivCoreQuerySucceeded = true;
    in.ubQuerySucceeded = true;
    in.blockBytesQuerySucceeded = true;
    in.vectorBytesQuerySucceeded = true;
    in.systemWorkspaceQuerySucceeded = true;
    in.availableAivCores = DEFAULT_AIV_CORE_NUM;
    in.ubBytes = DEFAULT_UB_BYTES;
    in.blockBytes = DEFAULT_BLOCK_BYTES;
    in.vectorBytes = DEFAULT_VECTOR_BYTES;
    in.systemWorkspaceBytes = DEFAULT_SYSTEM_WORKSPACE_BYTES;
    in.outputAllocationSucceeded = true;
    in.workspaceAllocationSucceeded = true;
    in.runtimeSizeMax = UINT64_MAX;
    return in;
}

RasterizerBranch1TilingInputs MakeValidBranch1Inputs()
{
    RasterizerBranch1TilingInputs in;
    in.numFaces = 100U;
    in.height = 4U;
    in.width = 4U;
    in.aivCoreQuerySucceeded = true;
    in.ubQuerySucceeded = true;
    in.blockBytesQuerySucceeded = true;
    in.vectorBytesQuerySucceeded = true;
    in.systemWorkspaceQuerySucceeded = true;
    in.availableAivCores = 64U;
    in.ubBytes = 262144U;
    in.blockBytes = DEFAULT_BLOCK_BYTES;
    in.vectorBytes = DEFAULT_VECTOR_BYTES;
    in.systemWorkspaceBytes = DEFAULT_SYSTEM_WORKSPACE_BYTES;
    in.outputAllocationSucceeded = true;
    in.workspaceAllocationSucceeded = true;
    in.scheduleModeSetSucceeded = true;
    in.runtimeSizeMax = UINT64_MAX;
    return in;
}
} // namespace

TEST_F(RasterizerTilingArch35, WhiteBoxPublicTilingSuccess)
{
    auto in = MakeValidPublicTilingInputs();
    RasterizerPublicTilingResult result;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kSuccess);
    EXPECT_TRUE(result.kernelDispatchAllowed);
    EXPECT_EQ(result.tilingKey, 0U);
    EXPECT_EQ(result.totalPixels, 100U);
    EXPECT_EQ(result.tilingData.totalPixels, 100U);
}

TEST_F(RasterizerTilingArch35, WhiteBoxPublicTilingRejectsInvalidInputs)
{
    auto in = MakeValidPublicTilingInputs();
    in.v.present = false;
    RasterizerPublicTilingResult result;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kNullInput);

    in = MakeValidPublicTilingInputs();
    in.f.present = false;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kNullInput);
}

TEST_F(RasterizerTilingArch35, WhiteBoxPublicTilingRejectsUnsupportedDtype)
{
    RasterizerPublicTilingResult result;
    auto in = MakeValidPublicTilingInputs();
    in.v.dtype = RasterizerPublicDataType::kFloat16;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kDtypeNotSupported);

    in = MakeValidPublicTilingInputs();
    in.f.dtype = RasterizerPublicDataType::kFloat32;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kDtypeNotSupported);

    in = MakeValidPublicTilingInputs();
    in.d = {true, RasterizerPublicDataType::kInt32, 2U, {10U, 10U, 0U}, true};
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kDtypeNotSupported);
}

TEST_F(RasterizerTilingArch35, WhiteBoxPublicTilingRejectsShapeMismatchVariants)
{
    RasterizerPublicTilingResult result;
    const std::vector<std::function<void(RasterizerPublicTilingInputs&)>> mutations = {
        [](auto& in) { in.v.rank = 3U; },
        [](auto& in) { in.v.dims[0] = 0U; },
        [](auto& in) { in.v.dims[1] = 3U; },
        [](auto& in) { in.f.rank = 1U; },
        [](auto& in) { in.f.dims[0] = 0U; },
        [](auto& in) { in.f.dims[1] = 2U; },
        [](auto& in) { in.v.ndContiguous = false; },
        [](auto& in) { in.f.ndContiguous = false; },
        [](auto& in) { in.d = {true, RasterizerPublicDataType::kFloat32, 2U, {10U, 10U, 0U}, false}; },
        [](auto& in) { in.findices.present = false; },
        [](auto& in) { in.findices.dtype = RasterizerPublicDataType::kFloat32; },
        [](auto& in) { in.findices.rank = 3U; },
        [](auto& in) { in.findices.ndContiguous = false; },
        [](auto& in) { in.barycentric.present = false; },
        [](auto& in) { in.barycentric.dtype = RasterizerPublicDataType::kInt32; },
        [](auto& in) { in.barycentric.rank = 2U; },
        [](auto& in) { in.barycentric.ndContiguous = false; },
    };
    for (const auto& mutate : mutations) {
        auto in = MakeValidPublicTilingInputs();
        mutate(in);
        ComputeRasterizerPublicTiling(in, result);
        EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kShapeMismatch);
    }
}

TEST_F(RasterizerTilingArch35, WhiteBoxPublicTilingRejectsOutOfRangeAttributes)
{
    RasterizerPublicTilingResult result;
    const std::vector<std::function<void(RasterizerPublicTilingInputs&)>> mutations = {
        [](auto& in) { in.width = 0; },
        [](auto& in) { in.width = 4097; },
        [](auto& in) { in.height = 0; },
        [](auto& in) { in.height = 4097; },
        [](auto& in) { in.occlusionTruncation = std::numeric_limits<double>::quiet_NaN(); },
        [](auto& in) { in.useDepthPrior = 1; },
    };
    for (const auto& mutate : mutations) {
        auto in = MakeValidPublicTilingInputs();
        mutate(in);
        ComputeRasterizerPublicTiling(in, result);
        EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kAttributeValueOutOfRange);
    }
}

TEST_F(RasterizerTilingArch35, WhiteBoxPublicTilingRejectsDepthAndOutputShapeMismatch)
{
    RasterizerPublicTilingResult result;
    auto in = MakeValidPublicTilingInputs();
    in.d = {true, RasterizerPublicDataType::kFloat32, 2U, {9U, 10U, 0U}, true};
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kShapeMismatch);

    in = MakeValidPublicTilingInputs();
    in.findices.dims[0] = 9U;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kShapeMismatch);

    in = MakeValidPublicTilingInputs();
    in.barycentric.dims[2] = 2U;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kShapeMismatch);
}

TEST_F(RasterizerTilingArch35, WhiteBoxPublicTilingRejectsAllocationAndWorkspaceFailures)
{
    RasterizerPublicTilingResult result;
    auto in = MakeValidPublicTilingInputs();
    in.outputAllocationSucceeded = false;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);

    in = MakeValidPublicTilingInputs();
    in.systemWorkspaceQuerySucceeded = false;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);

    in = MakeValidPublicTilingInputs();
    in.vectorBytes = ABOVE_UINT32_LIMIT;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidPublicTilingInputs();
    in.aivCoreQuerySucceeded = false;
    ComputeRasterizerPublicTiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kPlatformInvalid);
}

TEST_F(RasterizerTilingArch35, WhiteBoxBranch0SuccessAndNotSelected)
{
    RasterizerBranch0TilingResult result;
    auto in = MakeValidBranch0Inputs();
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kSuccess);
    EXPECT_TRUE(result.branchSelected);
    EXPECT_EQ(result.tilingKey, 0U);

    in = MakeValidBranch0Inputs();
    in.forcePixelDirect = false;
    in.height = 2U;
    in.width = 2U;
    in.numFaces = 8U;
    in.availableAivCores = 64U;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kSuccess);
    EXPECT_FALSE(result.branchSelected);
    EXPECT_EQ(result.tilingKey, 1U);
}

TEST_F(RasterizerTilingArch35, WhiteBoxBranch0RejectsInvalidInputsAndOverflows)
{
    RasterizerBranch0TilingResult result;
    auto in = MakeValidBranch0Inputs();
    in.height = 0U;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kShapeMismatch);

    in = MakeValidBranch0Inputs();
    in.outputAllocationSucceeded = false;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);

    in = MakeValidBranch0Inputs();
    in.vectorBytesQuerySucceeded = false;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kPlatformInvalid);

    in = MakeValidBranch0Inputs();
    in.systemWorkspaceBytes = 0U;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);

    in = MakeValidBranch0Inputs();
    in.height = UINT64_MAX;
    in.width = 2U;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch0Inputs();
    in.vectorBytes = ABOVE_UINT32_LIMIT;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch0Inputs();
    in.blockBytes = DEFAULT_BLOCK_BYTES;
    in.height = UINT64_MAX - 4U;
    in.width = 1U;
    in.availableAivCores = 1U;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch0Inputs();
    in.blockBytes = 1U;
    in.height = 1U;
    in.width = UINT64_MAX;
    in.availableAivCores = ABOVE_UINT32_LIMIT;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch0Inputs();
    in.runtimeSizeMax = 1U;
    ComputeRasterizerBranch0Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);
}

TEST_F(RasterizerTilingArch35, WhiteBoxBranch1SuccessAndNotSelected)
{
    RasterizerBranch1TilingResult result;
    auto in = MakeValidBranch1Inputs();
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kSuccess);
    EXPECT_TRUE(result.branchSelected);
    EXPECT_EQ(result.tilingKey, 1U);
    EXPECT_EQ(result.scheduleMode, 1U);

    in = MakeValidBranch1Inputs();
    in.numFaces = 1U;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kSuccess);
    EXPECT_FALSE(result.branchSelected);
    EXPECT_EQ(result.tilingKey, 0U);
}

TEST_F(RasterizerTilingArch35, WhiteBoxBranch1RejectsInvalidInputsAndOverflows)
{
    RasterizerBranch1TilingResult result;
    auto in = MakeValidBranch1Inputs();
    in.numFaces = 0U;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kShapeMismatch);

    in = MakeValidBranch1Inputs();
    in.outputAllocationSucceeded = false;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);

    in = MakeValidBranch1Inputs();
    in.blockBytesQuerySucceeded = false;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kPlatformInvalid);

    in = MakeValidBranch1Inputs();
    in.systemWorkspaceQuerySucceeded = false;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);

    in = MakeValidBranch1Inputs();
    in.height = UINT64_MAX;
    in.width = 2U;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch1Inputs();
    in.vectorBytes = ABOVE_UINT32_LIMIT;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch1Inputs();
    in.height = UINT64_MAX - 4U;
    in.width = 1U;
    in.availableAivCores = UINT64_MAX;
    in.numFaces = UINT64_MAX;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch1Inputs();
    in.ubBytes = 4U;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);

    in = MakeValidBranch1Inputs();
    in.height = 1U;
    in.width = 1U;
    in.availableAivCores = ABOVE_UINT32_LIMIT;
    in.numFaces = ABOVE_UINT32_LIMIT;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch1Inputs();
    in.height = 2U;
    in.width = HUGE_WIDTH_VALUE;
    in.blockBytes = 1U;
    in.availableAivCores = UINT64_MAX;
    in.numFaces = UINT64_MAX;
    in.systemWorkspaceBytes = 1024U;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kArithmeticOverflow);

    in = MakeValidBranch1Inputs();
    in.runtimeSizeMax = 1U;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kOutOfMemory);

    in = MakeValidBranch1Inputs();
    in.scheduleModeSetSucceeded = false;
    ComputeRasterizerBranch1Tiling(in, result);
    EXPECT_EQ(result.status, RasterizerPublicTilingStatus::kPlatformInvalid);
}

TEST_F(RasterizerTilingArch35, TilingFuncRejectsUnknownDtypeAndRankFourTensors)
{
    auto para = MakeTilingPara();
    para.inputTensorDesc_[0].dtype_ = ge::DT_BOOL;
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[0].shape_ = {{1, 3, 4, 1}, {1, 3, 4, 1}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_[2].shape_ = {{10, 10, 1, 1}, {10, 10, 1, 1}};
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(RasterizerTilingArch35, TilingFuncRejectsMissingAttributesAndInputs)
{
    auto para = MakeTilingPara();
    para.attrs_.erase(para.attrs_.begin() + 1, para.attrs_.end());
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.attrs_.clear();
    ExecuteTestCase(para, ge::GRAPH_FAILED);

    para = MakeTilingPara();
    para.inputTensorDesc_.erase(para.inputTensorDesc_.begin() + 1, para.inputTensorDesc_.end());
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}
