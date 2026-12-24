/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include "platform/platform_infos_def.h"

#include "../../../../op_host/arch35/resize_nearest_neighbor_v2_tiling_base.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace ge;
using namespace optiling;

namespace {
std::string IntToString(uint32_t value) { return std::to_string(value); }

void GetArch51PlatFormInfos(const char* compileInfoStr, std::map<std::string, std::string>& socInfos,
                            std::map<std::string, std::string>& aicoreSpec,
                            std::map<std::string, std::string>& intrinsics)
{
    std::string default_hardward_info = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 262144, "L2_SIZE": 33554432,
                          "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
                          "CORE_NUM": 32}})";
    nlohmann::json compileInfoJson = nlohmann::json::parse(compileInfoStr);
    if (compileInfoJson.type() != nlohmann::json::value_t::object) {
        compileInfoJson = nlohmann::json::parse(default_hardward_info.c_str());
    }

    std::map<std::string, std::string> socInfoKeys = {{"ai_core_cnt", "CORE_NUM"},
                                                      {"l2_size", "L2_SIZE"},
                                                      {"cube_core_cnt", "cube_core_cnt"},
                                                      {"vector_core_cnt", "vector_core_cnt"},
                                                      {"core_type_list", "core_type_list"}};
    socInfos["core_type_list"] = "AICore";

    for (auto& t : socInfoKeys) {
        if (compileInfoJson.contains("hardware_info") && compileInfoJson["hardware_info"].contains(t.second)) {
            auto& objJson = compileInfoJson["hardware_info"][t.second];
            if (objJson.is_number_integer()) {
                socInfos[t.first] = IntToString(objJson.get<uint32_t>());
            } else if (objJson.is_string()) {
                socInfos[t.first] = objJson.get<std::string>();
            }
        }
    }
    std::map<std::string, std::string> aicoreSpecKeys = {{"ub_size", "UB_SIZE"},
                                                         {"l0_a_size", "L0A_SIZE"},
                                                         {"l0_b_size", "L0B_SIZE"},
                                                         {"l0_c_size", "L0C_SIZE"},
                                                         {"l1_size", "L1_SIZE"},
                                                         {"bt_size", "BT_SIZE"},
                                                         {"load3d_constraints", "load3d_constraints"}};
    aicoreSpec["cube_freq"] = "cube_freq";
    aicoreSpec["vec_calc_size"] = "128";
    aicoreSpec["vector_reg_width"] = "256";
    for (auto& t : aicoreSpecKeys) {
        if (compileInfoJson.contains("hardware_info") && compileInfoJson["hardware_info"].contains(t.second)) {
            if (t.second == "load3d_constraints") {
                aicoreSpec[t.first] = compileInfoJson["hardware_info"][t.second].get<std::string>();
            } else {
                aicoreSpec[t.first] = IntToString(compileInfoJson["hardware_info"][t.second].get<uint32_t>());
            }
        }
    }

    std::string intrinsicsKeys[] = {"Intrinsic_data_move_l12ub",  "Intrinsic_data_move_l0c2ub",
                                    "Intrinsic_fix_pipe_l0c2out", "Intrinsic_data_move_out2l1_nd2nz",
                                    "Intrinsic_matmul_ub_to_ub",  "Intrinsic_conv_ub_to_ub",
                                    "Intrinsic_data_move_l12bt"};
    for (const std::string& key : intrinsicsKeys) {
        if (compileInfoJson.contains("hardware_info") && compileInfoJson["hardware_info"].contains(key) &&
            compileInfoJson["hardware_info"][key].get<bool>()) {
            intrinsics[key] = "float16";
            if (key.find("Intrinsic_data_move_l12bt") != std::string::npos) {
                intrinsics[key] = "bf16";
            }
        }
    }
}

bool ExecuteArch51Tiling(const gert::TilingContextPara& tilingContextPara, TilingInfo& tilingInfo,
                         const ResizeNearestNeighborV2CompileInfo& compileInfo)
{
    auto contextFaker = gert::TilingContextFaker();
    size_t inputNum = tilingContextPara.inputTensorDesc_.size();
    size_t outputNum = tilingContextPara.outputTensorDesc_.size();
    if (tilingContextPara.inputInstanceNum_.size() != 0 || tilingContextPara.outputInstanceNum_.size() != 0) {
        contextFaker.IrInstanceNum(tilingContextPara.inputInstanceNum_, tilingContextPara.outputInstanceNum_);
    } else {
        contextFaker.NodeIoNum(inputNum, outputNum);
    }
    std::vector<gert::Tensor*> inputTensors;
    std::vector<gert::Tensor*> outputTensors;
    std::vector<std::unique_ptr<gert::Tensor>> inputTensorsKeepAlive;
    std::vector<std::unique_ptr<gert::Tensor>> outputTensorsKeepAlive;
    for (size_t index = 0; index < inputNum; index++) {
        std::unique_ptr<gert::Tensor> curTensor = std::make_unique<gert::Tensor>(
            tilingContextPara.inputTensorDesc_[index].shape_,
            gert::StorageFormat(tilingContextPara.inputTensorDesc_[index].format_,
                                tilingContextPara.inputTensorDesc_[index].storageFormat_, gert::ExpandDimsType()),
            gert::TensorPlacement::kOnHost, tilingContextPara.inputTensorDesc_[index].dtype_,
            tilingContextPara.inputTensorDesc_[index].isConst_ ? tilingContextPara.inputTensorDesc_[index].constValue_ :
                                                                 nullptr);
        inputTensors.push_back(curTensor.get());
        inputTensorsKeepAlive.push_back(std::move(curTensor));
    }
    for (size_t index = 0; index < outputNum; index++) {
        std::unique_ptr<gert::Tensor> curTensor = std::make_unique<gert::Tensor>(
            tilingContextPara.outputTensorDesc_[index].shape_,
            gert::StorageFormat(tilingContextPara.outputTensorDesc_[index].format_,
                                tilingContextPara.outputTensorDesc_[index].storageFormat_, gert::ExpandDimsType()),
            gert::TensorPlacement::kOnHost, tilingContextPara.outputTensorDesc_[index].dtype_,
            tilingContextPara.outputTensorDesc_[index].isConst_ ?
                tilingContextPara.outputTensorDesc_[index].constValue_ :
                nullptr);
        outputTensors.push_back(curTensor.get());
        outputTensorsKeepAlive.push_back(std::move(curTensor));
    }
    contextFaker.InputTensors(inputTensors).OutputTensors(outputTensors);
    for (auto& attrInfo : tilingContextPara.attrs_) {
        switch (attrInfo.attr_.type_) {
            case Ops::Cv::AnyValue::ValueType::VT_BOOL: {
                contextFaker.Attr(attrInfo.attrName_, *reinterpret_cast<bool*>(attrInfo.attr_.valuePtr_.get()));
                break;
            }
            case Ops::Cv::AnyValue::ValueType::VT_INT: {
                contextFaker.Attr(attrInfo.attrName_, *reinterpret_cast<int64_t*>(attrInfo.attr_.valuePtr_.get()));
                break;
            }
            case Ops::Cv::AnyValue::ValueType::VT_FLOAT: {
                contextFaker.Attr(attrInfo.attrName_, *reinterpret_cast<float*>(attrInfo.attr_.valuePtr_.get()));
                break;
            }
            case Ops::Cv::AnyValue::ValueType::VT_STRING: {
                contextFaker.Attr(
                    attrInfo.attrName_,
                    ge::AscendString(reinterpret_cast<std::string*>(attrInfo.attr_.valuePtr_.get())->c_str()));
                break;
            }
            case Ops::Cv::AnyValue::ValueType::VT_LIST_BOOL: {
                contextFaker.Attr(attrInfo.attrName_,
                                  *reinterpret_cast<std::vector<bool>*>(attrInfo.attr_.valuePtr_.get()));
                break;
            }
            case Ops::Cv::AnyValue::ValueType::VT_LIST_INT: {
                contextFaker.Attr(attrInfo.attrName_,
                                  *reinterpret_cast<std::vector<int64_t>*>(attrInfo.attr_.valuePtr_.get()));
                break;
            }
            case Ops::Cv::AnyValue::ValueType::VT_LIST_LIST_INT: {
                contextFaker.Attr(attrInfo.attrName_, *reinterpret_cast<std::vector<std::vector<int64_t>>*>(
                                                          attrInfo.attr_.valuePtr_.get()));
                break;
            }
            case Ops::Cv::AnyValue::ValueType::VT_LIST_FLOAT: {
                contextFaker.Attr(attrInfo.attrName_,
                                  *reinterpret_cast<std::vector<float>*>(attrInfo.attr_.valuePtr_.get()));
                break;
            }
            default:
                std::cout << "[ERROR]" << __FILE__ << ":" << __LINE__ << "The ValueType " << attrInfo.attr_.type_
                          << "is not supported!" << std::endl;
        }
    }
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    auto tilingData = gert::TilingData::CreateCap(tilingContextPara.tilingDataSize_);
    auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    auto contextHolder = contextFaker.SetOpType(tilingContextPara.opName_.c_str())
                             .CompileInfo(tilingContextPara.compileInfo_)
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                             .TilingData(tilingData.get())
                             .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                             .Build();
    std::string compileInfoStringPrefix =
        R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": )";
    std::string compileInfoStringMiddle =
        R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": )";
    std::string compileInfoStringSuffix = R"(} })";
    std::string compileInfoString = compileInfoStringPrefix + std::to_string(tilingContextPara.ubSize_) +
                                    compileInfoStringMiddle + std::to_string(tilingContextPara.coreNum_) +
                                    compileInfoStringSuffix;
    std::map<std::string, std::string> socToArch = {{"Ascend310P", "2002"},
                                                    {"Ascend910B", "2201"},
                                                    {"Ascend910_93", "2201"},
                                                    {"Ascend950", "3510"},
                                                    {"Ascend910", "1001"}};
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socversions = {{"NpuArch", socToArch[tilingContextPara.socVersion_]},
                                                      {"Short_SoC_version", tilingContextPara.socVersion_}};
    GetArch51PlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    auto tilingContext = contextHolder.GetContext();
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    std::map<std::string, std::string> vectorCoreSpec;
    vectorCoreSpec["ubblock_size"] = "32";
    vectorCoreSpec["vec_calc_size"] = "128";
    vectorCoreSpec["vector_reg_width"] = "256";
    tilingContext->GetPlatformInfo()->SetPlatformRes("VectorCoreSpec", vectorCoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socversions);

    auto tilingRet = Tiling4ResizeNearestNeighborV2ForAscendC(tilingContext, &compileInfo);
    if (tilingRet != ge::GRAPH_SUCCESS) {
        return false;
    }

    tilingInfo.tilingKey = tilingContext->GetTilingKey();
    tilingInfo.blockNum = tilingContext->GetBlockDim();
    size_t workspaceCount = tilingContext->GetWorkspaceNum();
    if (workspaceCount > 0) {
        auto workSpaceSizes = tilingContext->GetWorkspaceSizes(workspaceCount);
        for (size_t i = 0; i < workspaceCount; i++) {
            tilingInfo.workspaceSizes.push_back(workSpaceSizes[i]);
        }
    }
    auto rawTilingData = tilingContext->GetRawTilingData();
    tilingInfo.tilingData = std::make_unique<uint8_t[]>(rawTilingData->GetDataSize());
    tilingInfo.tilingDataSize = rawTilingData->GetDataSize();
    std::memcpy(tilingInfo.tilingData.get(), rawTilingData->GetData(), rawTilingData->GetDataSize());

    return true;
}
} // namespace

class ResizeNearestNeighborV2TilingArch51Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ResizeNearestNeighborV2TilingArch51Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ResizeNearestNeighborV2TilingArch51Test TearDown" << std::endl; }
};

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_gather_all_hw_upscale)
{
    gert::StorageShape inputXShape = {{1, 64, 3, 32}, {1, 64, 3, 32}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 64, 6, 64}, {1, 64, 6, 64}};
    int size_value[2] = {6, 64};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, 39 * sizeof(int64_t));
    const auto* fields = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(fields[36], 1);
    EXPECT_EQ(fields[38], 0);
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_gather_cut_h_upscale)
{
    gert::StorageShape inputXShape = {{1, 64, 64, 144}, {1, 64, 64, 144}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 64, 128, 288}, {1, 64, 128, 288}};
    int size_value[2] = {128, 288};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, 39 * sizeof(int64_t));
    const auto* fields = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(fields[36], 1);
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_gather_cut_h_no_upscale)
{
    gert::StorageShape inputXShape = {{1, 64, 64, 144}, {1, 64, 64, 144}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 64, 127, 288}, {1, 64, 127, 288}};
    int size_value[2] = {127, 288};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, 39 * sizeof(int64_t));
    const auto* fields = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(fields[36], 0);
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_gather_non_integer_h_upscale_with_dma)
{
    gert::StorageShape inputXShape = {{1, 64, 16, 64}, {1, 64, 16, 64}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 64, 31, 64}, {1, 64, 31, 64}};
    int size_value[2] = {31, 64};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT16, ge::FORMAT_NCHW},
         {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT16, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, 39 * sizeof(int64_t));
    const auto* fields = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(fields[36], 0);
    EXPECT_EQ(fields[38], 1);
    EXPECT_EQ(fields[13], 1);
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_gather_dma_tail_core_count)
{
    gert::StorageShape inputXShape = {{2, 65, 16, 64}, {2, 65, 16, 64}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{2, 65, 31, 64}, {2, 65, 31, 64}};
    int size_value[2] = {31, 64};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, 39 * sizeof(int64_t));
    const auto* fields = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(fields[38], 1);
    EXPECT_EQ(fields[12], 3);
    EXPECT_EQ(fields[13], 1);
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_gather_non_integer_h_upscale_width_enlarged)
{
    gert::StorageShape inputXShape = {{1, 64, 16, 32}, {1, 64, 16, 32}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 64, 31, 64}, {1, 64, 31, 64}};
    int size_value[2] = {31, 64};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, 39 * sizeof(int64_t));
    const auto* fields = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(fields[36], 0);
    EXPECT_EQ(fields[38], 0);
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_gather_align_corners)
{
    gert::StorageShape inputXShape = {{1, 64, 4, 32}, {1, 64, 4, 32}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 64, 8, 64}, {1, 64, 8, 64}};
    int size_value[2] = {8, 64};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_gather_half_pixel_centers)
{
    gert::StorageShape inputXShape = {{1, 64, 4, 32}, {1, 64, 4, 32}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 64, 8, 64}, {1, 64, 8, 64}};
    int size_value[2] = {8, 64};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nhwc_half_pixel_centers_preserved)
{
    gert::StorageShape inputXShape = {{64, 4, 32, 48}, {64, 4, 32, 48}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{64, 4, 64, 48}, {64, 4, 64, 48}};
    int size_value[2] = {4, 64};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NHWC}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(true)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, 5 * sizeof(int64_t));
    const auto* fields = reinterpret_cast<const int64_t*>(tilingInfo.tilingData.get());
    EXPECT_EQ(fields[3], 1);
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nchw_downsample)
{
    gert::StorageShape inputXShape = {{1, 16, 64, 64}, {1, 16, 64, 64}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 16, 32, 32}, {1, 16, 32, 32}};
    int size_value[2] = {32, 32};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NCHW}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nhwc_small_c)
{
    gert::StorageShape inputXShape = {{1, 8, 32, 63}, {1, 8, 32, 63}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{1, 16, 75, 63}, {1, 16, 75, 63}};
    int size_value[2] = {16, 75};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NHWC}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
}

TEST_F(ResizeNearestNeighborV2TilingArch51Test, nhwc_ub2ub)
{
    gert::StorageShape inputXShape = {{64, 4, 32, 48}, {64, 4, 32, 48}};
    gert::StorageShape inputSizeShape = {{2}, {2}};
    gert::StorageShape outputShape = {{64, 4, 64, 48}, {64, 4, 64, 48}};
    int size_value[2] = {4, 64};

    ResizeNearestNeighborV2CompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "ResizeNearestNeighborV2",
        {{inputXShape, ge::DT_FLOAT, ge::FORMAT_NHWC}, {inputSizeShape, ge::DT_INT32, ge::FORMAT_ND, true, size_value}},
        {{outputShape, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::TilingContextPara::OpAttr("align_corners", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("half_pixel_centers", Ops::Cv::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("scales", Ops::Cv::AnyValue::CreateFrom<std::vector<float>>({0.0, 0.0}))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteArch51Tiling(tilingContextPara, tilingInfo, compileInfo));
}
