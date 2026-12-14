/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include <algorithm>
#include <functional>
#include "tiling_case_executor.h"

#include <map>
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include <cstdarg>
#include <cstdio>
namespace errmsg_capture {
struct ReportedError {
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
    std::string message;
};

inline bool& Enabled()
{
    static bool enabled = false;
    return enabled;
}

inline std::vector<ReportedError>& Store()
{
    static std::vector<ReportedError> store;
    return store;
}
} // namespace errmsg_capture

// Test-side definitions that take precedence over the weak liberror_manager symbols. While a capture is enabled,
// every report is recorded with its error code, keys, values and message, so assertions do not depend on the
// toolkit error registry. Otherwise the report is passed to the real implementation unchanged.
namespace error_message {
__attribute__((weak)) int32_t ReportPredefinedErrMsg(const char* error_code, const std::vector<const char*>& key,
                                                     const std::vector<const char*>& value)
{
    if (!errmsg_capture::Enabled()) {
        std::map<std::string, std::string> argsMap;
        for (size_t i = 0; i < key.size() && i < value.size(); ++i) {
            argsMap.emplace(key[i] != nullptr ? key[i] : "", value[i] != nullptr ? value[i] : "");
        }
        return ErrorManager::GetInstance().ReportErrMessage(error_code != nullptr ? error_code : "", argsMap);
    }
    errmsg_capture::ReportedError error;
    error.code = error_code != nullptr ? error_code : "";
    for (const char* k : key) {
        error.keys.emplace_back(k != nullptr ? k : "");
    }
    for (const char* v : value) {
        error.values.emplace_back(v != nullptr ? v : "");
    }
    errmsg_capture::Store().push_back(std::move(error));
    return 0;
}

__attribute__((weak)) int32_t ReportInnerErrMsg(const char* file_name, const char* func, uint32_t line,
                                                const char* error_code, const char* format, ...)
{
    char message[2048] = {0};
    va_list args;
    va_start(args, format);
    (void)vsnprintf(message, sizeof(message), format != nullptr ? format : "", args);
    va_end(args);
    if (!errmsg_capture::Enabled()) {
        (void)func;
        (void)line;
        return ErrorManager::GetInstance().ReportInterErrMessage(error_code != nullptr ? error_code : "", message);
    }
    errmsg_capture::ReportedError error;
    error.code = error_code != nullptr ? error_code : "";
    error.message = message;
    errmsg_capture::Store().push_back(std::move(error));
    return 0;
}
} // namespace error_message

namespace {
namespace errmsg_test {
class CaptureGuard {
public:
    CaptureGuard()
    {
        errmsg_capture::Store().clear();
        errmsg_capture::Enabled() = true;
    }

    ~CaptureGuard()
    {
        errmsg_capture::Enabled() = false;
        errmsg_capture::Store().clear();
    }
};

inline void StopCapture()
{
    errmsg_capture::Enabled() = false;
    errmsg_capture::Store().clear();
}

inline std::string Describe(const errmsg_capture::ReportedError& report)
{
    std::string text = report.code;
    for (size_t i = 0; i < report.keys.size() && i < report.values.size(); ++i) {
        text += " " + report.keys[i] + "=" + report.values[i];
    }
    return text + " " + report.message;
}

inline void ExpectReport(const std::string& expectedCode, const std::map<std::string, std::string>& expectedArgs = {},
                         const std::vector<std::string>& expectedPhrases = {})
{
    const auto& reports = errmsg_capture::Store();
    ASSERT_FALSE(reports.empty()) << "no error report was captured";
    std::string captured;
    for (const auto& report : reports) {
        if (report.code == expectedCode) {
            bool matched = true;
            for (const auto& expected : expectedArgs) {
                bool found = false;
                for (size_t i = 0; i < report.keys.size() && i < report.values.size(); ++i) {
                    if (report.keys[i] == expected.first) {
                        found = true;
                        if (report.values[i] != expected.second) {
                            matched = false;
                        }
                    }
                }
                if (!found) {
                    matched = false;
                }
            }
            for (const auto& phrase : expectedPhrases) {
                if (report.message.find(phrase) == std::string::npos) {
                    matched = false;
                }
            }
            if (matched) {
                return;
            }
        }
        captured += "[" + Describe(report) + "]";
    }
    FAIL() << "error " << expectedCode << " with the expected arguments was not reported, captured: " << captured;
}
} // namespace errmsg_test

namespace errmsg_test {
inline void ClearErrorMessages()
{
    errmsg_capture::Store().clear();
    errmsg_capture::Enabled() = true;
}

inline std::string ArgOf(const errmsg_capture::ReportedError& item, const std::string& key)
{
    for (size_t i = 0; i < item.keys.size() && i < item.values.size(); ++i) {
        if (item.keys[i] == key) {
            return item.values[i];
        }
    }
    return "<missing>";
}

inline void ExpectErrorArg(const std::string& expectedCode, const std::string& key,
                           const std::function<bool(const std::string&)>& check, const std::string& what)
{
    const auto& reports = errmsg_capture::Store();
    ASSERT_FALSE(reports.empty()) << "no error message was reported";
    for (const auto& report : reports) {
        if (report.code == expectedCode && check(ArgOf(report, key))) {
            SUCCEED() << key << "=" << ArgOf(report, key);
            return;
        }
    }
    FAIL() << "no " << expectedCode << " error whose " << key << " " << what;
}
} // namespace errmsg_test
} // namespace

namespace {} // namespace

#include "any_value.h"

using namespace std;
using namespace ge;

namespace {
struct GridUnnormalCompileInfo {
} compileInfo;

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

static TilingInfo RunGridUnnormal(const std::vector<int64_t>& grid, const std::vector<int64_t>& assist)
{
    gert::StorageShape gridShape = MakeStorageShape(grid);
    gert::StorageShape assistShape = MakeStorageShape(assist);
    gert::TilingContextPara para("GridUnnormal",
                                 {
                                     {gridShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {assistShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {gridShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                     {gridShape, ge::DT_INT32, ge::FORMAT_ND},
                                 },
                                 {}, &compileInfo, "Ascend950", 48, 262144, 4096);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
    return info;
}
} // namespace

class GridUnnormalLogQualityTiling : public testing::Test {
public:
    void TearDown() override { errmsg_test::StopCapture(); }

protected:
protected:
    static void SetUpTestCase() { std::cout << "GridUnnormalLogQualityTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "GridUnnormalLogQualityTiling TearDown" << std::endl; }
};

// grid 维度为负：incorrect_shapes 需给出具体是哪一维、实际值是多少
TEST_F(GridUnnormalLogQualityTiling, errmsg_grid_negative_dim_reports_dim_and_value_ez0010)
{
    errmsg_test::ClearErrorMessages();
    RunGridUnnormal({1, 6, -1, 2}, {1, 6, -1, 2});
    errmsg_test::ExpectErrorArg(
        "EZ0010", "incorrect_shapes", [](const std::string& v) { return v == "dim 2 is -1"; }, "is \"dim 2 is -1\"");
}

// grid 与 assist shape 不一致：incorrect_shapes 需给出两侧实际 shape，而不是字面量 "not equal"
TEST_F(GridUnnormalLogQualityTiling, errmsg_grid_assist_shape_mismatch_reports_both_shapes_ez0010)
{
    errmsg_test::ClearErrorMessages();
    RunGridUnnormal({1, 6, 5, 2}, {1, 6, 4, 2});
    const auto& errors = errmsg_capture::Store();
    ASSERT_FALSE(errors.empty());
    const auto it = std::find_if(errors.begin(), errors.end(),
                                 [](const errmsg_capture::ReportedError& e) { return e.code == "EZ0010"; });
    ASSERT_NE(it, errors.end());
    EXPECT_EQ(errmsg_test::ArgOf(*it, "param_names"), "grid and assist");
    EXPECT_EQ(errmsg_test::ArgOf(*it, "reason"), "storage shapes must be equal");
    const std::string shapes = errmsg_test::ArgOf(*it, "incorrect_shapes");
    EXPECT_NE(shapes.find("vs"), std::string::npos) << shapes;
    EXPECT_NE(shapes.find("5"), std::string::npos) << shapes;
    EXPECT_NE(shapes.find("4"), std::string::npos) << shapes;
}

// grid rank 非 4：incorrect_shapes 需给出实际 rank 与期望值
TEST_F(GridUnnormalLogQualityTiling, errmsg_grid_rank_reports_actual_and_expected_ez0010)
{
    errmsg_test::ClearErrorMessages();
    RunGridUnnormal({1, 6, 2}, {1, 6, 2});
    errmsg_test::ExpectErrorArg(
        "EZ0010", "incorrect_shapes",
        [](const std::string& v) {
            return v.find("rank is 3") != std::string::npos && v.find("expected 4") != std::string::npos;
        },
        "contains \"rank is 3, expected 4\"");
}

// grid 末维非 2：incorrect_shapes 需给出实际末维值与期望值
TEST_F(GridUnnormalLogQualityTiling, errmsg_grid_last_dim_reports_actual_and_expected_ez0010)
{
    errmsg_test::ClearErrorMessages();
    RunGridUnnormal({1, 6, 3, 5}, {1, 6, 3, 5});
    errmsg_test::ExpectErrorArg(
        "EZ0010", "incorrect_shapes",
        [](const std::string& v) {
            return v.find("last dim is 5") != std::string::npos && v.find("expected 2") != std::string::npos;
        },
        "contains \"last dim is 5, expected 2\"");
}
