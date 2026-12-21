/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include "any_value.h"
#include "base/err_msg.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

namespace {
struct CompileInfo {
    uint32_t coreNum{64};
    uint64_t ubSize{262144};
};

gert::StorageShape ScalarShape() { return gert::StorageShape({}, {}); }

gert::TilingContextPara MakeContext(const gert::StorageShape& maxOutputShape, const gert::StorageShape& iouShape,
                                    const gert::StorageShape& scoreShape, int64_t boxesNum = 2,
                                    ge::DataType boxesDtype = ge::DT_FLOAT, uint64_t ubSize = 262144,
                                    ge::Format boxesFormat = ge::FORMAT_ND)
{
    static CompileInfo compileInfo;
    compileInfo = CompileInfo{64, ubSize};
    return gert::TilingContextPara(
        "SortedNMS",
        {
            {gert::StorageShape({boxesNum, 4}, {boxesNum, 4}), boxesDtype, boxesFormat},
            {gert::StorageShape({boxesNum}, {boxesNum}), boxesDtype, ge::FORMAT_ND},
            {gert::StorageShape({boxesNum}, {boxesNum}), ge::DT_INT32, ge::FORMAT_ND},
            {maxOutputShape, ge::DT_INT32, ge::FORMAT_ND},
            {iouShape, boxesDtype, ge::FORMAT_ND},
            {scoreShape, boxesDtype, ge::FORMAT_ND},
        },
        {{gert::StorageShape({boxesNum}, {boxesNum}), ge::DT_INT32, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("offset", Ops::Cv::AnyValue::CreateFrom<int64_t>(0))}, &compileInfo,
        "Ascend950", 64, compileInfo.ubSize);
}

gert::StorageShape OneElementShape() { return gert::StorageShape({1}, {1}); }

TEST(SortedNMSTiling, accepts_scalar_parameters)
{
    auto context = MakeContext(ScalarShape(), ScalarShape(), ScalarShape());
    TilingInfo info;
    EXPECT_TRUE(ExecuteTiling(context, info));
}

TEST(SortedNMSTiling, accepts_one_dimensional_single_element_parameters)
{
    const auto one = OneElementShape();
    auto context = MakeContext(one, one, one);
    TilingInfo info;
    EXPECT_TRUE(ExecuteTiling(context, info));
}

TEST(SortedNMSTiling, rejects_rank_two_single_element_parameter)
{
    const auto rankTwo = gert::StorageShape({1, 1}, {1, 1});
    const auto one = OneElementShape();
    auto context = MakeContext(rankTwo, one, one);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(context, info));
}

TEST(SortedNMSTiling, rejects_non_nd_storage_format)
{
    auto context = MakeContext(ScalarShape(), ScalarShape(), ScalarShape(), 2, ge::DT_FLOAT, 262144, ge::FORMAT_NCHW);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(context, info));
}

TEST(SortedNMSTiling, rejects_insufficient_ub_for_simt_reserve)
{
    // Pairwise-mask strategy (1025 boxes) with float16 boxes cannot reserve
    // the 128 KiB SIMT Data Cache from a 64 KiB UB.
    auto context = MakeContext(ScalarShape(), ScalarShape(), ScalarShape(), 1025, ge::DT_FLOAT16, 64U * 1024U);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(context, info));
}

TEST(SortedNMSTiling, reports_ez1008_for_platform_resource_failure)
{
    // Register the nnopbase error definition for standalone SortedNMS Host UT runs.
    constexpr char kEz1008Registry[] = R"({"error_info_list":[{
  "errClass": "Nnopbase Errors",
  "errTitle": "Execution_Error",
  "ErrCode": "EZ1008",
  "ErrMessage": "Failed to execute operator %s. Reason: %s.",
  "Arglist": "opName, reason",
  "suggestion": {"Possible Cause": "N/A", "Solution": "1.If the tiling function does not exist, check whether the tiling function is registered successfully. 2.If the tiling function fails to be executed, check the implementation logic of the tiling function."}
}]})";
    auto context = MakeContext(ScalarShape(), ScalarShape(), ScalarShape(), 1025, ge::DT_FLOAT16, 64U * 1024U);
    TilingInfo info;
    auto& errorManager = ErrorManager::GetInstance();
    ASSERT_EQ(errorManager.Init(), 0);
    ASSERT_EQ(error_message::RegisterFormatErrorMessage(kEz1008Registry, sizeof(kEz1008Registry) - 1), 0);
    errorManager.GenWorkStreamIdDefault();
    (void)errorManager.GetRawErrorMessages();
    EXPECT_FALSE(ExecuteTiling(context, info));

    const auto errors = errorManager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    const auto& error = errors.front();
    EXPECT_EQ(error.error_id, "EZ1008");
    EXPECT_EQ(error.args_map.size(), 2U);
    EXPECT_EQ(error.args_map.at("opName"), "SortedNMS");
    EXPECT_NE(error.args_map.at("reason").find("SIMT Data Cache"), std::string::npos);
}

TEST(SortedNMSTiling, classifies_shape_errors_as_shape_codes)
{
    const auto rankTwo = gert::StorageShape({1, 1}, {1, 1});
    const auto one = OneElementShape();
    auto context = MakeContext(rankTwo, one, one);
    TilingInfo info;
    auto& errorManager = ErrorManager::GetInstance();
    ASSERT_EQ(errorManager.Init(), 0);
    errorManager.GenWorkStreamIdDefault();
    (void)errorManager.GetRawErrorMessages();
    EXPECT_FALSE(ExecuteTiling(context, info));

    const auto errors = errorManager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    const auto& error = errors.front();
    EXPECT_EQ(error.error_id, "EZ0009");
    EXPECT_EQ(error.args_map.at("param_name"), "max_output_size");
}

TEST(SortedNMSTiling, classifies_dtype_errors_as_dtype_codes)
{
    auto context = MakeContext(ScalarShape(), ScalarShape(), ScalarShape(), 2, ge::DT_INT32);
    TilingInfo info;
    auto& errorManager = ErrorManager::GetInstance();
    ASSERT_EQ(errorManager.Init(), 0);
    errorManager.GenWorkStreamIdDefault();
    (void)errorManager.GetRawErrorMessages();
    EXPECT_FALSE(ExecuteTiling(context, info));

    const auto errors = errorManager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    const auto& error = errors.front();
    EXPECT_EQ(error.error_id, "EZ0019");
    EXPECT_EQ(error.args_map.at("param_name"), "boxes");
    EXPECT_EQ(error.args_map.at("incorrect_dtype"), "DT_INT32");
}
} // namespace
